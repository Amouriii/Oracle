// oracle-model-info: recognise a GGUF file and print what Oracle would need to
// run it, including a suggested layer split across a set of RAM budgets.
#include "oracle/model/gguf.hpp"
#include "oracle/model/tokenizer.hpp"
#include "oracle/runner/gguf_runner.hpp"
#include "../tests/gguf_fixture.hpp"

#include <cctype>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string human(uint64_t bytes) {
  static const char* kUnits[] = {"B", "KiB", "MiB", "GiB", "TiB"};
  double v = static_cast<double>(bytes);
  int u = 0;
  while (v >= 1024.0 && u < 4) {
    v /= 1024.0;
    ++u;
  }
  std::ostringstream os;
  os << std::fixed << std::setprecision(v < 10 ? 2 : 1) << v << " " << kUnits[u];
  return os.str();
}

void usage() {
  std::cout << "oracle-model-info MODEL.gguf [options]\n"
               "  --json          machine-readable output\n"
               "  --tensors       list every tensor with its shape and quantisation\n"
               "  --split GB,..   propose a layer assignment for the given per-node RAM budgets\n"
               "  --logits IDS    run the model over a comma-separated token id list and print\n"
               "                  the resulting logits, one per line (for cross-checking against\n"
               "                  an independent implementation)\n"
               "  --encode TEXT   tokenise TEXT and print the ids\n"
               "\n"
               "oracle-model-info --generate-synthetic OUT.gguf [options]\n"
               "  --layers L      transformer blocks (default 4)\n"
               "  --hidden H      hidden dimension / n_embd (default 512)\n"
               "  --ff F          feed-forward dimension / n_ff (default 1024)\n"
               "  --heads NH      attention query heads (default 8)\n"
               "  --kv-heads NKV  attention KV heads (default 4)\n"
               "  --vocab NV      vocabulary size (default 512, must be >= 275)\n"
               "  --ctx C         context length (default 256)\n"
               "  --quant Q       Q4_0 | Q8_0 | F32 (default Q4_0)\n";
}

struct SyntheticConfig {
  std::string out_path;
  uint32_t layers = 4;
  uint32_t hidden = 512;
  uint32_t ff = 1024;
  uint32_t heads = 8;
  uint32_t kv_heads = 4;
  uint32_t vocab = 512;
  uint32_t ctx = 256;
  oracle_test::Quant quant = oracle_test::Quant::Q4_0;
};

bool parse_quant(const std::string& s, oracle_test::Quant* out) {
  std::string u;
  u.reserve(s.size());
  for (char c : s) {
    u.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
  }
  if (u == "Q4_0") {
    *out = oracle_test::Quant::Q4_0;
    return true;
  }
  if (u == "Q8_0") {
    *out = oracle_test::Quant::Q8_0;
    return true;
  }
  if (u == "F32") {
    *out = oracle_test::Quant::F32;
    return true;
  }
  return false;
}

bool parse_u32_flag(const char* flag, const char* raw, uint32_t* out) {
  try {
    std::string s(raw);
    if (s.empty() || s[0] == '-') {
      std::cerr << flag << " must be a positive integer: " << raw << "\n";
      return false;
    }
    size_t pos = 0;
    const unsigned long v = std::stoul(s, &pos, 10);
    if (pos != s.size() || v > 0xFFFFFFFFul) {
      std::cerr << flag << " must be a valid uint32: " << raw << "\n";
      return false;
    }
    *out = static_cast<uint32_t>(v);
    return true;
  } catch (...) {
    std::cerr << flag << " must be a valid uint32: " << raw << "\n";
    return false;
  }
}

int generate_synthetic(const SyntheticConfig& cfg) {
  if (cfg.layers == 0 || cfg.hidden == 0 || cfg.ff == 0 || cfg.heads == 0 || cfg.kv_heads == 0 ||
      cfg.ctx == 0) {
    std::cerr << "generate-synthetic: layers, hidden, ff, heads, kv-heads, and ctx must be >= 1\n";
    return 2;
  }
  if (cfg.hidden % cfg.heads != 0) {
    std::cerr << "generate-synthetic: hidden (" << cfg.hidden << ") must be divisible by heads ("
              << cfg.heads << ")\n";
    return 2;
  }
  if (cfg.heads % cfg.kv_heads != 0) {
    std::cerr << "generate-synthetic: heads (" << cfg.heads << ") must be divisible by kv-heads ("
              << cfg.kv_heads << ")\n";
    return 2;
  }
  const uint32_t head_dim = cfg.hidden / cfg.heads;
  if (head_dim == 0 || head_dim % 2 != 0) {
    std::cerr << "generate-synthetic: head_dim (" << head_dim << ") must be positive and even\n";
    return 2;
  }
  if (cfg.quant != oracle_test::Quant::F32) {
    if (cfg.hidden % 32 != 0) {
      std::cerr << "generate-synthetic: hidden (" << cfg.hidden
                << ") must be divisible by 32 for " << oracle_test::quant_name(cfg.quant) << "\n";
      return 2;
    }
    if (cfg.ff % 32 != 0) {
      std::cerr << "generate-synthetic: ff (" << cfg.ff << ") must be divisible by 32 for "
                << oracle_test::quant_name(cfg.quant) << "\n";
      return 2;
    }
  }

  auto vocab = oracle_test::tiny_vocab();
  const uint32_t base_vocab = static_cast<uint32_t>(vocab.size());
  if (cfg.vocab < base_vocab) {
    std::cerr << "generate-synthetic: vocab (" << cfg.vocab << ") must be >= " << base_vocab
              << " (base SentencePiece byte+word vocabulary size)\n";
    return 2;
  }
  if (cfg.vocab > base_vocab) {
    vocab.reserve(cfg.vocab);
    for (uint32_t i = base_vocab; i < cfg.vocab; ++i) {
      vocab.push_back("<tok_" + std::to_string(i) + ">");
    }
  }

  const uint32_t q_dim = cfg.heads * head_dim;
  const uint32_t kv_dim = cfg.kv_heads * head_dim;
  const uint32_t file_type =
      cfg.quant == oracle_test::Quant::F32 ? 0u : (cfg.quant == oracle_test::Quant::Q8_0 ? 7u : 2u);
  const std::string model_name = std::string("oracle-synthetic-") +
                                 oracle_test::quant_name(cfg.quant) + "-" +
                                 std::to_string(cfg.layers) + "l-" + std::to_string(cfg.hidden) +
                                 "h";

  oracle_test::GgufWriter w;
  w.kv_string("general.architecture", "llama");
  w.kv_string("general.name", model_name);
  w.kv_u32("general.file_type", file_type);
  w.kv_u32("llama.block_count", cfg.layers);
  w.kv_u32("llama.embedding_length", cfg.hidden);
  w.kv_u32("llama.feed_forward_length", cfg.ff);
  w.kv_u32("llama.attention.head_count", cfg.heads);
  w.kv_u32("llama.attention.head_count_kv", cfg.kv_heads);
  w.kv_u32("llama.context_length", cfg.ctx);
  w.kv_u32("llama.rope.dimension_count", head_dim);
  w.kv_f32("llama.rope.freq_base", 10000.0f);
  w.kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5f);

  w.kv_string("tokenizer.ggml.model", "llama");
  w.kv_str_array("tokenizer.ggml.tokens", vocab);
  std::vector<float> scores(vocab.size(), 0.f);
  std::vector<int32_t> types(vocab.size(), 1);
  types[0] = 2;  // UNKNOWN
  types[1] = 3;  // CONTROL
  types[2] = 3;  // CONTROL
  for (size_t i = 3; i < 3 + 256; ++i) {
    types[i] = 6;        // BYTE
    scores[i] = -100.f;  // byte fallback loses to any real merge
  }
  for (size_t i = 3 + 256; i < base_vocab; ++i) {
    scores[i] = 1.0f + static_cast<float>(i);
  }
  for (size_t i = base_vocab; i < vocab.size(); ++i) {
    types[i] = 1;  // NORMAL
    scores[i] = 0.0f;
  }
  w.kv_f32_array("tokenizer.ggml.scores", scores);
  w.kv_i32_array("tokenizer.ggml.token_type", types);
  w.kv_u32("tokenizer.ggml.bos_token_id", 1);
  w.kv_u32("tokenizer.ggml.eos_token_id", 2);
  w.kv_u32("tokenizer.ggml.unknown_token_id", 0);
  w.kv_bool("tokenizer.ggml.add_bos_token", true);

  const size_t h = cfg.hidden;
  const size_t ff = cfg.ff;
  const size_t qd = q_dim;
  const size_t kvd = kv_dim;
  const size_t nv = cfg.vocab;
  const std::vector<float> ones(h, 1.0f);

  w.tensor_quant("token_embd.weight", {h, nv}, oracle_test::weights(h * nv, 1), cfg.quant);
  for (uint32_t l = 0; l < cfg.layers; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    w.tensor_f32(p + "attn_norm.weight", {h}, ones);
    w.tensor_quant(p + "attn_q.weight", {h, qd}, oracle_test::weights(h * qd, 10 + l), cfg.quant);
    w.tensor_quant(p + "attn_k.weight", {h, kvd}, oracle_test::weights(h * kvd, 20 + l), cfg.quant);
    w.tensor_quant(p + "attn_v.weight", {h, kvd}, oracle_test::weights(h * kvd, 30 + l), cfg.quant);
    w.tensor_quant(p + "attn_output.weight", {qd, h}, oracle_test::weights(qd * h, 40 + l),
                   cfg.quant);
    w.tensor_f32(p + "ffn_norm.weight", {h}, ones);
    w.tensor_quant(p + "ffn_gate.weight", {h, ff}, oracle_test::weights(h * ff, 50 + l), cfg.quant);
    w.tensor_quant(p + "ffn_up.weight", {h, ff}, oracle_test::weights(h * ff, 60 + l), cfg.quant);
    w.tensor_quant(p + "ffn_down.weight", {ff, h}, oracle_test::weights(ff * h, 70 + l), cfg.quant);
  }
  w.tensor_f32("output_norm.weight", {h}, ones);
  w.tensor_quant("output.weight", {h, nv}, oracle_test::weights(h * nv, 99), cfg.quant);

  if (!w.write(cfg.out_path)) {
    std::cerr << "generate-synthetic: failed to write " << cfg.out_path << "\n";
    return 1;
  }

  std::error_code ec;
  const uint64_t fsize = std::filesystem::file_size(cfg.out_path, ec);
  std::cout << "generated " << cfg.out_path << ": " << model_name << " (" << cfg.layers
            << " layers, hidden=" << cfg.hidden << ", ff=" << cfg.ff << ", heads=" << cfg.heads
            << ", kv_heads=" << cfg.kv_heads << ", vocab=" << cfg.vocab << ", ctx=" << cfg.ctx
            << ", quant=" << oracle_test::quant_name(cfg.quant) << ", " << human(fsize) << ")\n";
  return 0;
}

// Runs the prompt through the whole model on this process and prints the
// next-token logits.  Used by tests/reference_llama.py to compare Oracle's
// forward pass against an independent NumPy implementation.
int dump_logits(const std::string& path, const std::vector<int32_t>& tokens) {
  oracle::ModelMeta meta;
  meta.path = path;
  meta.act_dtype = oracle::DType::F32;  // no f16 rounding between the stages
  oracle::GgufRunner runner;
  auto st = runner.load_layers(meta, {0, 0}, path);
  if (!st) {
    std::cerr << "load: " << st.message << "\n";
    return 1;
  }
  const auto& info = runner.info();

  oracle::KvLayout kv_layout;
  kv_layout.n_local_layers = info.n_layers;
  kv_layout.n_kv_heads = info.n_kv_heads;
  kv_layout.max_seq = std::max<uint32_t>(info.context_length, static_cast<uint32_t>(tokens.size()) + 1);
  kv_layout.head_dim = info.head_dim;
  kv_layout.dtype = oracle::DType::F32;
  kv_layout.bytes_k = static_cast<uint64_t>(kv_layout.n_local_layers) * kv_layout.n_kv_heads *
                      kv_layout.head_dim * kv_layout.max_seq * 4;
  kv_layout.bytes_v = kv_layout.bytes_k;
  kv_layout.bytes_total = kv_layout.bytes_k + kv_layout.bytes_v;

  oracle::KvCache kv;
  st = kv.allocate(kv_layout);
  if (!st) {
    std::cerr << "kv: " << st.message << "\n";
    return 1;
  }

  oracle::Tensor embedded, hidden, logits;
  st = runner.embed(tokens, &embedded);
  if (!st) {
    std::cerr << "embed: " << st.message << "\n";
    return 1;
  }
  st = runner.forward(embedded.payload, kv, &hidden);
  if (!st) {
    std::cerr << "forward: " << st.message << "\n";
    return 1;
  }
  st = runner.lm_head(hidden.payload, &logits);
  if (!st) {
    std::cerr << "lm_head: " << st.message << "\n";
    return 1;
  }
  const auto* v = reinterpret_cast<const float*>(logits.payload.data());
  const size_t n = logits.payload.size() / 4;
  std::cout << std::setprecision(9);
  for (size_t i = 0; i < n; ++i) {
    std::cout << v[i] << "\n";
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::string path;
  bool json = false;
  bool tensors = false;
  bool want_logits = false;
  bool want_generate = false;
  SyntheticConfig synth;
  std::string encode_text;
  bool want_encode = false;
  std::vector<int32_t> logit_tokens;
  std::vector<double> budgets;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--json") == 0) {
      json = true;
    } else if (std::strcmp(argv[i], "--tensors") == 0) {
      tensors = true;
    } else if (std::strcmp(argv[i], "--generate-synthetic") == 0 && i + 1 < argc) {
      want_generate = true;
      synth.out_path = argv[++i];
    } else if (std::strcmp(argv[i], "--layers") == 0 && i + 1 < argc) {
      if (!parse_u32_flag("--layers", argv[++i], &synth.layers)) return 2;
    } else if (std::strcmp(argv[i], "--hidden") == 0 && i + 1 < argc) {
      if (!parse_u32_flag("--hidden", argv[++i], &synth.hidden)) return 2;
    } else if (std::strcmp(argv[i], "--ff") == 0 && i + 1 < argc) {
      if (!parse_u32_flag("--ff", argv[++i], &synth.ff)) return 2;
    } else if (std::strcmp(argv[i], "--heads") == 0 && i + 1 < argc) {
      if (!parse_u32_flag("--heads", argv[++i], &synth.heads)) return 2;
    } else if (std::strcmp(argv[i], "--kv-heads") == 0 && i + 1 < argc) {
      if (!parse_u32_flag("--kv-heads", argv[++i], &synth.kv_heads)) return 2;
    } else if (std::strcmp(argv[i], "--vocab") == 0 && i + 1 < argc) {
      if (!parse_u32_flag("--vocab", argv[++i], &synth.vocab)) return 2;
    } else if (std::strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) {
      if (!parse_u32_flag("--ctx", argv[++i], &synth.ctx)) return 2;
    } else if (std::strcmp(argv[i], "--quant") == 0 && i + 1 < argc) {
      const std::string q = argv[++i];
      if (!parse_quant(q, &synth.quant)) {
        std::cerr << "bad --quant value: " << q << " (expected Q4_0, Q8_0, or F32)\n";
        return 2;
      }
    } else if (std::strcmp(argv[i], "--split") == 0 && i + 1 < argc) {
      std::stringstream ss(argv[++i]);
      std::string item;
      while (std::getline(ss, item, ',')) {
        try {
          budgets.push_back(std::stod(item));
        } catch (...) {
          std::cerr << "bad --split value: " << item << "\n";
          return 2;
        }
      }
    } else if (std::strcmp(argv[i], "--logits") == 0 && i + 1 < argc) {
      want_logits = true;
      std::stringstream ss(argv[++i]);
      std::string item;
      while (std::getline(ss, item, ',')) {
        try {
          logit_tokens.push_back(static_cast<int32_t>(std::stol(item)));
        } catch (...) {
          std::cerr << "bad --logits token id: " << item << "\n";
          return 2;
        }
      }
    } else if (std::strcmp(argv[i], "--encode") == 0 && i + 1 < argc) {
      want_encode = true;
      encode_text = argv[++i];
    } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
      usage();
      return 0;
    } else if (path.empty()) {
      path = argv[i];
    } else {
      std::cerr << "unknown option or extra argument: " << argv[i] << "\n";
      usage();
      return 2;
    }
  }
  if (want_generate) {
    return generate_synthetic(synth);
  }
  if (path.empty()) {
    usage();
    return 2;
  }

  if (want_logits) {
    if (logit_tokens.empty()) {
      std::cerr << "--logits needs at least one token id\n";
      return 2;
    }
    return dump_logits(path, logit_tokens);
  }

  oracle::model::GgufFile f;
  auto st = f.open(path);
  if (!st) {
    std::cerr << "error: " << st.message << "\n";
    return 1;
  }
  oracle::model::ModelInfo info;
  st = oracle::model::inspect_gguf(f, &info);
  if (!st) {
    std::cerr << "error: " << st.message << "\n";
    return 1;
  }

  if (want_encode) {
    oracle::model::Tokenizer tok;
    auto ts = tok.load(f);
    if (!ts) {
      std::cerr << "tokenizer: " << ts.message << "\n";
      return 1;
    }
    const auto ids = tok.encode(encode_text, tok.add_bos_default());
    for (size_t i = 0; i < ids.size(); ++i) {
      std::cout << (i ? "," : "") << ids[i];
    }
    std::cout << "\n";
    return 0;
  }

  if (json) {
    std::cout << info.to_json() << "\n";
    return 0;
  }

  std::cout << "model         " << info.name << "\n";
  std::cout << "path          " << info.path << "\n";
  std::cout << "architecture  " << info.architecture << "\n";
  std::cout << "quantisation  " << info.quantization << " (" << std::fixed << std::setprecision(2)
            << info.bits_per_weight << " bits/weight)\n";
  std::cout << "parameters    " << info.param_count_human() << " (" << info.param_count << ")\n";
  std::cout << "file          " << human(info.file_size_bytes) << ", " << info.tensor_count
            << " tensors, GGUF v" << f.version() << "\n";
  std::cout << "layers        " << info.n_layers << "\n";
  std::cout << "hidden/ffn    " << info.n_embd << " / " << info.n_ff << "\n";
  std::cout << "heads         " << info.n_heads << " q, " << info.n_kv_heads << " kv, head_dim "
            << info.head_dim << "\n";
  std::cout << "vocab/ctx     " << info.n_vocab << " / " << info.context_length << "\n";
  std::cout << "rope          base " << info.rope_freq_base << ", dim " << info.rope_dim
            << ", scale " << info.rope_freq_scale << "\n";
  std::cout << "tokenizer     " << (info.tokenizer_model.empty() ? "(none)" : info.tokenizer_model);
  oracle::model::Tokenizer tok;
  if (tok.load(f).ok()) {
    std::cout << " -> " << tok.kind_name() << ", bos=" << tok.bos() << " eos=" << tok.eos();
    if (!tok.chat_template().empty()) {
      std::cout << ", chat template present";
    }
  }
  std::cout << "\n";

  std::cout << "\nmemory\n";
  std::cout << "  weights            " << human(info.weight_bytes_total) << "\n";
  std::cout << "  per layer (mean)   " << human(info.bytes_per_layer) << "\n";
  std::cout << "  embeddings + head  " << human(info.non_layer_bytes) << "\n";
  std::cout << "  kv per token       " << human(info.kv_bytes_per_token) << " (f16, all layers)\n";
  std::cout << "  kv at full ctx     " << human(info.kv_bytes_per_token * info.context_length) << "\n";
  std::cout << "  activations        " << human(info.activation_bytes) << "\n";
  std::cout << "  recommended RAM    " << human(info.recommended_ram_bytes) << "\n";

  std::cout << "\nquantisation mix\n";
  for (const auto& [name, bytes] : info.type_bytes) {
    const auto it = info.type_histogram.find(name);
    std::cout << "  " << std::left << std::setw(10) << name << std::right << std::setw(6)
              << (it == info.type_histogram.end() ? 0 : it->second) << " tensors  " << human(bytes)
              << "\n";
  }

  if (!info.supported_for_inference) {
    std::cout << "\nNOT RUNNABLE BY ORACLE: " << info.unsupported_reason << "\n";
  } else {
    std::cout << "\nrunnable by Oracle's gguf runner\n";
  }

  if (tensors) {
    std::cout << "\ntensors\n";
    for (const auto& t : f.tensors()) {
      std::cout << "  " << std::left << std::setw(34) << t.name << std::right << std::setw(8)
                << oracle::model::ggml_type_info(t.type).name << "  [";
      for (size_t i = 0; i < t.ne.size(); ++i) {
        std::cout << (i ? ", " : "") << t.ne[i];
      }
      std::cout << "]  " << human(t.nbytes) << "\n";
    }
  }

  if (!budgets.empty() && info.n_layers) {
    std::cout << "\nproposed split across " << budgets.size() << " nodes\n";
    // Weight each node's share by its RAM budget, then keep layers contiguous so
    // activations only ever travel forward one hop.
    double total_budget = 0;
    for (double b : budgets) {
      total_budget += b;
    }
    uint32_t cursor = 0;
    bool feasible = true;
    for (size_t i = 0; i < budgets.size(); ++i) {
      const uint32_t remaining = info.n_layers - cursor;
      uint32_t take = (i + 1 == budgets.size())
                          ? remaining
                          : static_cast<uint32_t>(info.n_layers * (budgets[i] / total_budget) + 0.5);
      take = std::min(take, remaining);
      if (i + 1 < budgets.size() && take == 0 && remaining > 0) {
        take = 1;
      }
      const uint64_t need = info.bytes_per_layer * take +
                            (i == 0 || i + 1 == budgets.size() ? info.non_layer_bytes / 2 : 0) +
                            info.kv_bytes_per_token * take / std::max(1u, info.n_layers) *
                                info.context_length;
      const uint64_t budget_bytes = static_cast<uint64_t>(budgets[i] * (1ull << 30));
      const bool fits = need <= budget_bytes;
      feasible = feasible && fits;
      std::cout << "  node " << i << "  layers [" << cursor << ", " << cursor + take << ")  needs "
                << human(need) << " of " << human(budget_bytes) << (fits ? "  ok" : "  DOES NOT FIT")
                << "\n";
      cursor += take;
    }
    std::cout << (feasible ? "  plan is feasible\n" : "  plan is NOT feasible with these budgets\n");
  }
  return 0;
}
