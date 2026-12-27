// OpenAI-compatible HTTP surface plus Oracle's own operational endpoints.
//
//   POST /v1/chat/completions   streaming (SSE) and buffered
//   POST /v1/completions
//   GET  /v1/models
//   GET  /health                liveness, no auth by default
//   GET  /cluster               nodes, pipeline, network, scheduler, security
//   GET  /metrics               Prometheus text format
//   GET  /                      the dashboard
//
// Every request passes through the security gate (auth -> size/rate -> slot)
// and then the scheduler (priority queue -> concurrency -> stage health) before
// it is allowed to touch the model.

#include "oracle/orch/pipeline_orchestrator.hpp"
#include "oracle/util/json.hpp"

#ifdef CPPHTTPLIB_OPENSSL_SUPPORT
#undef CPPHTTPLIB_OPENSSL_SUPPORT
#endif
#include "httplib.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace oracle {
namespace {

using json::escape;

std::string to_lower_ascii(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char c : s) {
    out.push_back(static_cast<char>(std::tolower(c)));
  }
  return out;
}

int trust_tier_rank(std::string_view tier) {
  if (tier == "standard") return 0;
  if (tier == "trusted") return 1;
  if (tier == "attested") return 2;
  return -1;
}

std::string format_credits(double v) {
  std::ostringstream os;
  os << std::fixed << std::setprecision(4) << v;
  std::string s = os.str();
  while (s.size() > 1 && s.back() == '0') {
    s.pop_back();
  }
  if (!s.empty() && s.back() == '.') {
    s.pop_back();
  }
  return s.empty() ? "0" : s;
}

struct ModelTierInfo {
  const char* label;
  economy::ModelTier billing;
};

ModelTierInfo resolve_model_tier(std::string_view requested_model) {
  if (requested_model == "oracle-fast") {
    return {"fast", economy::ModelTier::Small};
  }
  if (requested_model == "oracle-think") {
    return {"think", economy::ModelTier::Large};
  }
  return {"auto", economy::ModelTier::Large};
}

std::string client_ip(const httplib::Request& req) {
  // Trust a proxy header only for the left-most hop, and only as a label: it
  // affects rate-limit bucketing, never authorisation.
  const auto fwd = req.get_header_value("X-Forwarded-For");
  if (!fwd.empty()) {
    const auto comma = fwd.find(',');
    return comma == std::string::npos ? fwd : fwd.substr(0, comma);
  }
  return req.remote_addr.empty() ? "unknown" : req.remote_addr;
}

std::string error_body(const std::string& message, const std::string& type, const std::string& code) {
  std::ostringstream os;
  os << "{\"error\":{\"message\":\"" << escape(message) << "\",\"type\":\"" << escape(type)
     << "\",\"param\":null,\"code\":" << (code.empty() ? "null" : "\"" + escape(code) + "\"") << "}}";
  return os.str();
}

void send_error(httplib::Response& res, int status, const std::string& message,
                const std::string& type, const std::string& code, double retry_after = 0) {
  res.status = status;
  if (retry_after > 0) {
    res.set_header("Retry-After", std::to_string(static_cast<int>(retry_after + 0.999)));
  }
  res.set_content(error_body(message, type, code), "application/json");
}

bool apply_decision(const security::Decision& d, httplib::Response& res) {
  if (d.allowed) {
    return true;
  }
  std::string type = "invalid_request_error";
  if (d.http_status == 401 || d.http_status == 403) {
    type = "authentication_error";
  } else if (d.http_status == 429) {
    type = "rate_limit_error";
  } else if (d.http_status >= 500) {
    type = "server_error";
  }
  send_error(res, d.http_status, d.message, type, d.error_code, d.retry_after_seconds);
  return false;
}

std::string now_unix() {
  return std::to_string(
      std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch())
          .count());
}

struct ParsedChat {
  GenerateRequest gen;
  bool is_chat{true};
  size_t prompt_chars{0};
  size_t message_count{0};
};

// Accepts both the chat and legacy completion shapes.
Status parse_request(const std::string& body, bool chat, ParsedChat* out) {
  auto parsed = json::parse(body);
  if (!parsed.ok) {
    return Status::fail(Errc::invalid_argument, "request body is not valid JSON: " + parsed.error);
  }
  const auto& v = parsed.value;
  if (!v.is_object()) {
    return Status::fail(Errc::invalid_argument, "request body must be a JSON object");
  }

  GenerateRequest g;
  g.model = v.str("model");
  const double raw_max = v.num("max_tokens", v.num("max_completion_tokens", 256));
  if (!std::isfinite(raw_max) || raw_max < 0.0 || raw_max > 1000000.0) {
    return Status::fail(Errc::invalid_argument, "max_tokens must be a non-negative integer");
  }
  g.max_tokens = static_cast<uint32_t>(raw_max);
  g.temperature = static_cast<float>(v.num("temperature", 0.0));
  const double raw_top_p = v.num("top_p", 1.0);
  if (!std::isfinite(raw_top_p) || raw_top_p <= 0.0 || raw_top_p > 1.0) {
    return Status::fail(Errc::invalid_argument, "top_p must be in (0, 1]");
  }
  g.top_p = static_cast<float>(raw_top_p);
  const double raw_top_k = v.num("top_k", 0);
  if (!std::isfinite(raw_top_k) || raw_top_k < 0.0) {
    return Status::fail(Errc::invalid_argument, "top_k must be non-negative");
  }
  g.top_k = static_cast<uint32_t>(raw_top_k);
  if (v.find("repetition_penalty")) {
    const double rp = v.num("repetition_penalty", 1.0);
    if (!std::isfinite(rp) || rp <= 0.0) {
      return Status::fail(Errc::invalid_argument, "repetition_penalty must be > 0");
    }
    g.repeat_penalty = static_cast<float>(rp);
  } else {
    const double fp = v.num("frequency_penalty", 0.0);
    if (!std::isfinite(fp) || fp < -2.0 || fp > 2.0) {
      return Status::fail(Errc::invalid_argument, "frequency_penalty must be in [-2, 2]");
    }
    g.repeat_penalty = static_cast<float>(std::max(0.01, fp + 1.0));
  }
  const double raw_seed = v.num("seed", 0);
  if (!std::isfinite(raw_seed) || raw_seed < 0.0) {
    return Status::fail(Errc::invalid_argument, "seed must be non-negative");
  }
  g.seed = static_cast<uint64_t>(raw_seed);
  g.stream = v.boolean("stream", false);
  g.priority = static_cast<int>(v.num("priority", 0));

  if (const auto* stop = v.find("stop")) {
    if (stop->is_string()) {
      g.stop.push_back(stop->string_value());
    } else if (stop->is_array()) {
      for (const auto& s : stop->as_array()) {
        if (s.is_string()) {
          g.stop.push_back(s.string_value());
        }
      }
    }
  }

  size_t chars = 0;
  if (chat) {
    const auto* msgs = v.find("messages");
    if (!msgs || !msgs->is_array() || msgs->as_array().empty()) {
      return Status::fail(Errc::invalid_argument, "'messages' must be a non-empty array");
    }
    for (const auto& m : msgs->as_array()) {
      if (!m.is_object()) {
        return Status::fail(Errc::invalid_argument, "each message must be an object");
      }
      model::ChatMessage cm;
      cm.role = m.str("role", "user");
      const auto* content = m.find("content");
      if (content && content->is_string()) {
        cm.content = content->string_value();
      } else if (content && content->is_array()) {
        // OpenAI's multi-part content: keep the text parts, ignore the rest.
        for (const auto& part : content->as_array()) {
          if (part.str("type", "text") == "text") {
            cm.content += part.str("text");
          }
        }
      } else if (content && !content->is_null()) {
        return Status::fail(Errc::invalid_argument, "message content must be a string or an array");
      }
      if (cm.role != "system" && cm.role != "user" && cm.role != "assistant" && cm.role != "tool" &&
          cm.role != "developer") {
        return Status::fail(Errc::invalid_argument, "unsupported message role '" + cm.role + "'");
      }
      chars += cm.content.size();
      g.messages.push_back(std::move(cm));
    }
    out->message_count = g.messages.size();
  } else {
    const auto* prompt = v.find("prompt");
    if (prompt && prompt->is_string()) {
      g.prompt = prompt->string_value();
    } else if (prompt && prompt->is_array() && !prompt->as_array().empty() &&
               prompt->as_array()[0].is_string()) {
      g.prompt = prompt->as_array()[0].string_value();
    } else {
      return Status::fail(Errc::invalid_argument, "'prompt' must be a string");
    }
    chars = g.prompt.size();
    out->message_count = 1;
  }

  out->gen = std::move(g);
  out->is_chat = chat;
  out->prompt_chars = chars;
  return Status::OK();
}

// A multi-byte character can straddle two tokens, and half a UTF-8 sequence
// makes an SSE chunk invalid JSON for strict clients.  This holds back an
// incomplete trailing sequence until the remaining bytes arrive.
class Utf8Gate {
 public:
  std::string push(std::string_view piece) {
    buf_ += piece;
    const size_t cut = complete_prefix(buf_);
    std::string out = buf_.substr(0, cut);
    buf_.erase(0, cut);
    return out;
  }
  std::string flush() {
    std::string out;
    out.swap(buf_);
    return out;  // whatever is left is emitted as-is at end of stream
  }

 private:
  static size_t sequence_length(unsigned char c) {
    if (c < 0x80) return 1;
    if ((c & 0xE0) == 0xC0) return 2;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return 4;
    return 1;  // stray continuation byte: pass it through rather than stalling
  }
  static size_t complete_prefix(const std::string& s) {
    size_t i = 0;
    while (i < s.size()) {
      const size_t n = sequence_length(static_cast<unsigned char>(s[i]));
      if (i + n > s.size()) {
        break;
      }
      i += n;
    }
    return i;
  }

  std::string buf_;
};

std::string chunk_json(const std::string& id, const std::string& model, const std::string& delta,
                       const char* finish_reason, bool first, bool chat) {
  std::ostringstream os;
  if (chat) {
    os << "{\"id\":\"" << escape(id) << "\",\"object\":\"chat.completion.chunk\",\"created\":" << now_unix()
       << ",\"model\":\"" << escape(model) << "\",\"choices\":[{\"index\":0,\"delta\":{";
    if (first) {
      os << "\"role\":\"assistant\"";
      if (!delta.empty()) {
        os << ",";
      }
    }
    if (!delta.empty()) {
      os << "\"content\":\"" << escape(delta) << "\"";
    }
    os << "},\"finish_reason\":" << (finish_reason ? "\"" + std::string(finish_reason) + "\"" : "null")
       << "}]}";
  } else {
    os << "{\"id\":\"" << escape(id) << "\",\"object\":\"text_completion\",\"created\":" << now_unix()
       << ",\"model\":\"" << escape(model) << "\",\"choices\":[{\"index\":0,\"text\":\"" << escape(delta)
       << "\",\"finish_reason\":" << (finish_reason ? "\"" + std::string(finish_reason) + "\"" : "null")
       << "}]}";
  }
  return os.str();
}

}  // namespace

Status run_openai_server(PipelineOrchestrator& orch, uint16_t port) {
  httplib::Server svr;
  orch.set_http_stop_callback([&svr] { svr.stop(); });
  struct ClearStop {
    PipelineOrchestrator* o;
    ~ClearStop() { o->set_http_stop_callback({}); }
  } clear_stop{&orch};
  auto& gate = orch.security();

  svr.set_payload_max_length(static_cast<size_t>(
      std::max<uint64_t>(gate.config().max_request_bytes, 4096)));
  svr.set_read_timeout(60, 0);
  svr.set_write_timeout(600, 0);
  svr.set_keep_alive_max_count(64);

  svr.set_exception_handler([](const httplib::Request&, httplib::Response& res, std::exception_ptr ep) {
    std::string what = "internal error";
    try {
      if (ep) {
        std::rethrow_exception(ep);
      }
    } catch (const std::exception& e) {
      what = e.what();
    } catch (...) {
    }
    res.status = 500;
    res.set_content(error_body(what, "server_error", "internal_error"), "application/json");
  });

  // ---- open endpoints ----------------------------------------------------
  svr.Get("/health", [&orch, &gate](const httplib::Request& req, httplib::Response& res) {
    if (!gate.config().allow_anonymous_health) {
      security::RequestIdentity id;
      if (!apply_decision(gate.authenticate(req.get_header_value("Authorization"), client_ip(req), false,
                                            &id),
                          res)) {
        return;
      }
    }
    res.set_content(orch.health_json(), "application/json");
  });

  svr.Get("/", [](const httplib::Request&, httplib::Response& res) {
    res.set_content(dashboard_html(), "text/html; charset=utf-8");
  });

  svr.Get("/v1/models", [&orch, &gate](const httplib::Request& req, httplib::Response& res) {
    if (gate.config().require_api_key && !gate.config().allow_anonymous_health) {
      security::RequestIdentity id;
      if (!apply_decision(gate.authenticate(req.get_header_value("Authorization"), client_ip(req), false,
                                            &id),
                          res)) {
        return;
      }
    }
    res.set_content(orch.models_json(), "application/json");
  });

  svr.Get("/cluster", [&orch, &gate](const httplib::Request& req, httplib::Response& res) {
    security::RequestIdentity id;
    // The cluster view is readable by any valid key; only an admin key sees the
    // security detail (recent audit events, limits, key count).
    if (gate.config().require_api_key) {
      if (!apply_decision(gate.authenticate(req.get_header_value("Authorization"), client_ip(req), false,
                                            &id),
                          res)) {
        return;
      }
    }
    res.set_content(orch.cluster_json(id.admin), "application/json");
  });

  svr.Get("/metrics", [&orch](const httplib::Request&, httplib::Response& res) {
    res.set_content(orch.metrics_text(), "text/plain; version=0.0.4; charset=utf-8");
  });

  svr.Get("/v1/security", [&gate](const httplib::Request& req, httplib::Response& res) {
    security::RequestIdentity id;
    if (!apply_decision(gate.authenticate(req.get_header_value("Authorization"), client_ip(req), true,
                                          &id),
                        res)) {
      return;
    }
    res.set_content(gate.status_json(), "application/json");
  });

  svr.Get("/v1/credits", [&orch, &gate](const httplib::Request& req, httplib::Response& res) {
    security::RequestIdentity id;
    if (gate.config().require_api_key) {
      if (!apply_decision(gate.authenticate(req.get_header_value("Authorization"), client_ip(req), false,
                                            &id),
                          res)) {
        return;
      }
    }
    const std::string member_id = id.key_id.empty() ? "anonymous" : id.key_id;
    (void)orch.ledger().grant_verified_join(member_id);
    const auto pol = orch.ledger().config();
    std::ostringstream os;
    os << "{\"account\":" << orch.ledger().to_json(member_id)
       << ",\"balance\":" << format_credits(orch.ledger().balance(member_id))
       << ",\"quarantined\":" << (orch.ledger().is_quarantined(member_id) ? "true" : "false")
       << ",\"policy\":{\"small_multiplier\":" << pol.small_multiplier
       << ",\"large_multiplier\":" << pol.large_multiplier
       << ",\"prefill_discount\":" << pol.prefill_discount
       << ",\"starter_grant\":" << pol.starter_grant
       << ",\"work_credits_per_layer_token\":" << pol.work_credits_per_layer_token
       << ",\"standby_credits_per_minute\":" << pol.standby_credits_per_minute
       << ",\"enforce_balance\":" << (pol.enforce_balance ? "true" : "false") << "}}";
    res.set_content(os.str(), "application/json");
  });

  svr.Get("/v1/nodes", [&orch, &gate](const httplib::Request& req, httplib::Response& res) {
    security::RequestIdentity id;
    if (gate.config().require_api_key) {
      if (!apply_decision(gate.authenticate(req.get_header_value("Authorization"), client_ip(req), false,
                                            &id),
                          res)) {
        return;
      }
    }
    std::ostringstream os;
    os << "{\"local_backend\":" << orch.backends().to_json()
       << ",\"nodes\":" << orch.registry().to_json() << "}";
    res.set_content(os.str(), "application/json");
  });

  // ---- generation --------------------------------------------------------
  auto handle = [&orch, &gate](const httplib::Request& req, httplib::Response& res, bool chat) {
    const std::string ip = client_ip(req);
    security::RequestIdentity id;
    if (!apply_decision(gate.authenticate(req.get_header_value("Authorization"), ip, false, &id), res)) {
      return;
    }
    if (!apply_decision(gate.check_request(id, req.path, req.body.size()), res)) {
      return;
    }

    const std::string trust_hdr = to_lower_ascii(req.get_header_value("X-Oracle-Trust-Tier"));
    const std::string required_trust = trust_hdr.empty() ? "standard" : trust_hdr;
    const int required_rank = trust_tier_rank(required_trust);
    if (required_rank < 0) {
      send_error(res, 400,
                 "invalid X-Oracle-Trust-Tier '" + required_trust +
                     "' (allowed: standard, trusted, attested)",
                 "invalid_request_error", "invalid_trust_tier");
      return;
    }
    if (required_rank > 0) {
      const auto nodes = orch.registry().snapshot();
      bool all_eligible = !orch.dag().empty();
      for (const auto& stage : orch.dag()) {
        bool matched = false;
        for (const auto& w : nodes) {
          if (w.id == stage.id && w.healthy() && !w.quarantined &&
              trust_tier_rank(w.trust_tier) >= required_rank) {
            matched = true;
            break;
          }
        }
        if (!matched) {
          all_eligible = false;
          break;
        }
      }
      if (!all_eligible) {
        send_error(res, 503,
                   "no eligible healthy nodes satisfy trust tier '" + required_trust + "'",
                   "server_error", "trust_tier_unavailable");
        return;
      }
    }

    const std::string include_meta_hdr =
        to_lower_ascii(req.get_header_value("X-Oracle-Include-Metadata"));
    const bool include_metadata = (include_meta_hdr == "true" || include_meta_hdr == "1");

    ParsedChat parsed;
    auto st = parse_request(req.body, chat, &parsed);
    if (!st) {
      gate.audit().warn("request", id.key_id, st.message);
      send_error(res, 400, st.message, "invalid_request_error", "invalid_request");
      return;
    }
    st = gate.validate_generation(id, parsed.prompt_chars, parsed.gen.max_tokens,
                                  parsed.gen.temperature, parsed.message_count);
    if (!st) {
      send_error(res, 400, st.message, "invalid_request_error", "invalid_request");
      return;
    }

    const std::string member_id = id.key_id.empty() ? "anonymous" : id.key_id;
    (void)orch.ledger().grant_verified_join(member_id);
    if (orch.ledger().is_quarantined(member_id)) {
      send_error(res, 403, "member account is quarantined", "authentication_error",
                 "account_quarantined");
      return;
    }
    const ModelTierInfo tier = resolve_model_tier(parsed.gen.model);
    if (orch.ledger().config().enforce_balance) {
      const uint32_t est_prompt = static_cast<uint32_t>(parsed.prompt_chars / 4);
      const double est_cost = orch.ledger().estimate_cost(est_prompt, parsed.gen.max_tokens, tier.billing);
      if (!orch.ledger().can_afford(member_id, est_cost)) {
        send_error(res, 402, "insufficient credits for this request", "invalid_request_error",
                   "insufficient_credits");
        return;
      }
    }

    if (!parsed.gen.model.empty() && parsed.gen.model != orch.model_name() &&
        parsed.gen.model != "oracle-auto" && parsed.gen.model != "oracle-think" &&
        parsed.gen.model != "oracle-fast") {
      // Be permissive: clients often hard-code a model name.  Say which model
      // actually served the request in the response rather than refusing.
      gate.audit().info("request", id.key_id,
                        "asked for model '" + parsed.gen.model + "'; serving " + orch.model_name());
    }

    security::ConcurrencyLimiter::Lease lease;
    if (!apply_decision(gate.acquire_slot(id, &lease), res)) {
      return;
    }

    Status why;
    auto admission = orch.scheduler().admit(id.key_id, orch.model_name(),
                                            static_cast<uint32_t>(parsed.prompt_chars / 4),
                                            parsed.gen.max_tokens, parsed.gen.priority, &why);
    if (!admission.admitted()) {
      const int status = why.code == Errc::timeout ? 504 : 503;
      const char* code = why.code == Errc::timeout      ? "queue_timeout"
                         : why.code == Errc::worker_dead ? "cluster_degraded"
                                                         : "server_busy";
      gate.audit().warn("capacity", id.key_id, why.message);
      send_error(res, status, why.message, "server_error", code, 2.0);
      return;
    }

    parsed.gen.seq_id = admission.ticket().seq_id;
    parsed.gen.api_key_id = id.key_id;
    parsed.gen.request_id = admission.ticket().id;
    const std::string completion_id = (chat ? "chatcmpl-" : "cmpl-") + admission.ticket().id;
    const std::string model_name = orch.model_name();

    if (parsed.gen.stream) {
      res.set_header("Cache-Control", "no-cache");
      res.set_header("Connection", "keep-alive");
      res.set_header("X-Oracle-Request-Id", admission.ticket().id);
      res.set_header("X-Oracle-Model-Tier", tier.label);
      res.set_header("X-Oracle-Credits-Charged", "0");
      res.set_header("X-Oracle-Credits-Remaining", format_credits(orch.ledger().balance(member_id)));
      // The provider runs on the connection's own thread, so tokens are flushed
      // as they are produced and a disconnect stops generation promptly.
      auto shared_admission = std::make_shared<Admission>(std::move(admission));
      auto shared_lease = std::make_shared<security::ConcurrencyLimiter::Lease>(std::move(lease));
      auto gen = parsed.gen;
      const auto billing_tier = tier.billing;
      res.set_content_provider(
          "text/event-stream",
          [&orch, gen, completion_id, model_name, shared_admission, shared_lease, chat, member_id,
           billing_tier](size_t, httplib::DataSink& sink) {
            bool first = true;
            uint32_t emitted = 0;
            bool aborted = false;
            Utf8Gate utf8;
            auto write = [&](const std::string& payload) {
              const std::string frame = "data: " + payload + "\n\n";
              if (!sink.write(frame.data(), frame.size())) {
                aborted = true;
              }
            };
            GenerateResult result;
            auto st = orch.generate(
                gen,
                [&](const GenerateToken& t) {
                  if (aborted) {
                    return;
                  }
                  const std::string piece = utf8.push(t.text);
                  if (!piece.empty() || first) {
                    write(chunk_json(completion_id, model_name, piece, nullptr, first, chat));
                    first = false;
                  }
                  ++emitted;
                },
                &result);
            if (!st) {
              std::ostringstream os;
              os << "{\"error\":{\"message\":\"" << escape(st.message)
                 << "\",\"type\":\"server_error\",\"code\":\"" << errc_name(st.code) << "\"}}";
              write(os.str());
              shared_admission->fail(st.message);
            } else {
              write(chunk_json(completion_id, model_name, utf8.flush(),
                               result.finish_reason.empty() ? "stop" : result.finish_reason.c_str(),
                               first, chat));
              (void)orch.ledger().charge(member_id, result.prompt_tokens, result.completion_tokens,
                                         billing_tier);
              shared_admission->complete(result.completion_tokens);
            }
            orch.publish_local_status();
            const std::string done = "data: [DONE]\n\n";
            sink.write(done.data(), done.size());
            sink.done();
            shared_lease->release();
            (void)emitted;
            return true;
          });
      return;
    }

    GenerateResult result;
    st = orch.generate(parsed.gen, nullptr, &result);
    if (!st) {
      admission.fail(st.message);
      orch.publish_local_status();
      gate.audit().warn("request", id.key_id, "generation failed: " + st.message);
      const int status = st.code == Errc::worker_dead ? 503 : (st.code == Errc::timeout ? 504 : 500);
      send_error(res, status, st.message, "server_error", std::string(errc_name(st.code)));
      return;
    }
    admission.complete(result.completion_tokens);
    orch.publish_local_status();

    double charged = 0.0;
    double remaining = orch.ledger().balance(member_id);
    const auto charge_st = orch.ledger().charge(member_id, result.prompt_tokens,
                                                result.completion_tokens, tier.billing, &charged,
                                                &remaining);
    if (!charge_st && charge_st.code == Errc::pressure) {
      send_error(res, 402, "insufficient credits for this request", "invalid_request_error",
                 "insufficient_credits");
      return;
    }

    std::ostringstream os;
    os << "{\"id\":\"" << escape(completion_id) << "\",\"object\":\""
       << (chat ? "chat.completion" : "text_completion") << "\",\"created\":" << now_unix()
       << ",\"model\":\"" << escape(model_name) << "\",\"choices\":[{\"index\":0,";
    if (chat) {
      os << "\"message\":{\"role\":\"assistant\",\"content\":\"" << escape(result.text) << "\"}";
    } else {
      os << "\"text\":\"" << escape(result.text) << "\"";
    }
    os << ",\"finish_reason\":\"" << escape(result.finish_reason) << "\"}]"
       << ",\"usage\":{\"prompt_tokens\":" << result.prompt_tokens
       << ",\"completion_tokens\":" << result.completion_tokens
       << ",\"total_tokens\":" << (result.prompt_tokens + result.completion_tokens) << "}";
    if (include_metadata) {
      os << ",\"oracle\":{\"request_id\":\"" << escape(parsed.gen.request_id)
         << "\",\"model_tier\":\"" << tier.label
         << "\",\"credits_charged\":" << format_credits(charged)
         << ",\"credits_remaining\":" << format_credits(remaining)
         << ",\"prefill_ms\":" << result.prefill_ms << ",\"decode_ms\":" << result.decode_ms
         << ",\"tokens_per_second\":" << result.tokens_per_second << "}";
    }
    os << "}";
    res.set_header("X-Oracle-Request-Id", parsed.gen.request_id);
    res.set_header("X-Oracle-Model-Tier", tier.label);
    res.set_header("X-Oracle-Credits-Charged", format_credits(charged));
    res.set_header("X-Oracle-Credits-Remaining", format_credits(remaining));
    res.set_content(os.str(), "application/json");
  };

  svr.Post("/v1/chat/completions",
           [&handle](const httplib::Request& req, httplib::Response& res) { handle(req, res, true); });
  svr.Post("/v1/completions",
           [&handle](const httplib::Request& req, httplib::Response& res) { handle(req, res, false); });

  svr.Options(".*", [](const httplib::Request&, httplib::Response& res) {
    res.set_header("Access-Control-Allow-Origin", "*");
    res.set_header("Access-Control-Allow-Headers",
                   "Authorization, Content-Type, X-Oracle-Include-Metadata, X-Oracle-Trust-Tier");
    res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
    res.status = 204;
  });
  svr.set_post_routing_handler([](const httplib::Request&, httplib::Response& res) {
    res.set_header("Access-Control-Allow-Origin", "*");
    res.set_header("X-Content-Type-Options", "nosniff");
    res.set_header("Referrer-Policy", "no-referrer");
  });

  if (!svr.listen(orch.bind_host(), static_cast<int>(port))) {
    return Status::fail(Errc::io, "cannot bind the HTTP port " + orch.bind_host() + ":" +
                                      std::to_string(port));
  }
  return Status::OK();
}

}  // namespace oracle
