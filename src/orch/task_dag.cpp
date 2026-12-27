#include "oracle/orch/task_dag.hpp"

#include "oracle/util/json.hpp"

#include <chrono>
#include <cmath>
#include <future>
#include <limits>
#include <queue>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace oracle {
namespace {

bool is_valid_trust_tier(std::string_view tier) {
  return tier == "standard" || tier == "trusted" || tier == "attested";
}

bool is_valid_risk_tier(std::string_view tier) {
  return tier == "read_only" || tier == "state_changing";
}

bool contains_nested_delegation(const json::Value& v) {
  if (v.is_object()) {
    for (const auto& [key, child] : v.as_object()) {
      if (key == "subtasks" || key == "delegate") {
        return true;
      }
      if ((child.is_object() || child.is_array()) && contains_nested_delegation(child)) {
        return true;
      }
    }
  } else if (v.is_array()) {
    for (const auto& elem : v.as_array()) {
      if (contains_nested_delegation(elem)) {
        return true;
      }
    }
  }
  return false;
}

void write_json_value(const json::Value& v, std::ostringstream& os) {
  switch (v.type()) {
    case json::Type::Null:
      os << "null";
      break;
    case json::Type::Bool:
      os << (v.bool_value() ? "true" : "false");
      break;
    case json::Type::Number: {
      const double d = v.number_value();
      if (!std::isfinite(d)) {
        os << "null";
      } else if (std::floor(d) == d && d >= static_cast<double>(std::numeric_limits<int64_t>::min()) &&
                 d <= static_cast<double>(std::numeric_limits<int64_t>::max())) {
        os << static_cast<int64_t>(d);
      } else {
        os << d;
      }
      break;
    }
    case json::Type::String:
      os << json::quote(v.string_value());
      break;
    case json::Type::Array: {
      os << "[";
      const auto& arr = v.as_array();
      for (size_t i = 0; i < arr.size(); ++i) {
        if (i > 0) {
          os << ",";
        }
        write_json_value(arr[i], os);
      }
      os << "]";
      break;
    }
    case json::Type::Object: {
      os << "{";
      bool first = true;
      for (const auto& [k, val] : v.as_object()) {
        if (!first) {
          os << ",";
        }
        first = false;
        os << json::quote(k) << ":";
        write_json_value(val, os);
      }
      os << "}";
      break;
    }
  }
}

std::string stringify_json(const json::Value& v) {
  std::ostringstream os;
  write_json_value(v, os);
  return os.str();
}

struct DagGraph {
  std::unordered_map<std::string, size_t> index_by_id;
  std::vector<std::vector<size_t>> unique_deps;
  std::vector<std::vector<size_t>> dependents;
};

Status validate_dag_structure(const std::vector<TaskSubtask>& subtasks, DagGraph* out_graph) {
  if (subtasks.empty()) {
    return Status::fail(Errc::invalid_argument, "delegate TaskDag must contain at least one subtask");
  }
  if (subtasks.size() > kMaxDagSubtasks) {
    return Status::fail(Errc::invalid_argument,
                        "TaskDag exceeds maximum subtask count of " + std::to_string(kMaxDagSubtasks));
  }

  DagGraph g;
  g.index_by_id.reserve(subtasks.size());
  g.unique_deps.resize(subtasks.size());
  g.dependents.resize(subtasks.size());

  for (size_t i = 0; i < subtasks.size(); ++i) {
    const auto& s = subtasks[i];
    if (s.id.empty()) {
      return Status::fail(Errc::invalid_argument, "subtask id must not be empty");
    }
    if (!g.index_by_id.emplace(s.id, i).second) {
      return Status::fail(Errc::invalid_argument, "duplicate subtask id: " + s.id);
    }
    if (s.max_tokens == 0 || s.max_tokens > kMaxSubtaskTokens) {
      return Status::fail(Errc::invalid_argument,
                          "subtask '" + s.id + "' max_tokens must be in [1, " +
                              std::to_string(kMaxSubtaskTokens) + "]");
    }
    if (!is_valid_trust_tier(s.trust_tier)) {
      return Status::fail(Errc::invalid_argument,
                          "subtask '" + s.id + "' has invalid trust_tier: " + s.trust_tier);
    }
    if (s.capability.empty()) {
      return Status::fail(Errc::invalid_argument,
                          "subtask '" + s.id + "' capability must not be empty");
    }
    if (s.prompt.empty()) {
      return Status::fail(Errc::invalid_argument,
                          "subtask '" + s.id + "' prompt must not be empty");
    }
  }

  std::vector<size_t> indegree(subtasks.size(), 0);
  for (size_t i = 0; i < subtasks.size(); ++i) {
    std::unordered_set<size_t> seen_deps;
    for (const auto& dep_id : subtasks[i].depends_on) {
      const auto it = g.index_by_id.find(dep_id);
      if (it == g.index_by_id.end()) {
        return Status::fail(Errc::invalid_argument,
                            "subtask '" + subtasks[i].id + "' depends on unknown id '" + dep_id + "'");
      }
      const size_t dep_idx = it->second;
      if (dep_idx == i) {
        return Status::fail(Errc::invalid_argument,
                            "TaskDag cycle detected: subtask '" + subtasks[i].id + "' depends on itself");
      }
      if (seen_deps.insert(dep_idx).second) {
        g.unique_deps[i].push_back(dep_idx);
        g.dependents[dep_idx].push_back(i);
        indegree[i] += 1;
      }
    }
  }

  // Kahn's algorithm for cycle detection.
  std::queue<size_t> q;
  for (size_t i = 0; i < subtasks.size(); ++i) {
    if (indegree[i] == 0) {
      q.push(i);
    }
  }
  size_t visited = 0;
  while (!q.empty()) {
    const size_t u = q.front();
    q.pop();
    ++visited;
    for (const size_t v : g.dependents[u]) {
      if (--indegree[v] == 0) {
        q.push(v);
      }
    }
  }
  if (visited != subtasks.size()) {
    return Status::fail(Errc::invalid_argument, "TaskDag contains a dependency cycle");
  }

  if (out_graph) {
    *out_graph = std::move(g);
  }
  return Status::OK();
}

TaskSubtask build_scoped_subtask(const TaskSubtask& orig,
                                 const std::vector<size_t>& unique_deps,
                                 const std::vector<TaskSubtask>& all_subtasks,
                                 const std::vector<SubtaskResult>& results) {
  TaskSubtask scoped = orig;
  if (!unique_deps.empty()) {
    std::ostringstream os;
    os << orig.prompt << "\n\n[Dependency outputs]";
    for (const size_t dep_idx : unique_deps) {
      os << "\n[" << all_subtasks[dep_idx].id << "]: " << results[dep_idx].output;
    }
    scoped.prompt = os.str();
  }
  return scoped;
}

SubtaskResult run_one_subtask(const TaskSubtask& scoped,
                              const SmallExecutorFn& small_exec,
                              const ThinkerFallbackFn& thinker_fallback,
                              const SubtaskExecutionOptions& opts) {
  SubtaskResult res;
  res.id = scoped.id;

  bool should_fallback = !small_exec;
  Status last_err = Status::fail(Errc::not_found, "no small executor configured");

  if (small_exec) {
    for (uint32_t attempt = 0; attempt <= opts.max_retries; ++attempt) {
      std::string output;
      std::string peer_used;
      const auto started = std::chrono::steady_clock::now();
      Status st = small_exec(scoped, attempt, &output, &peer_used);
      const auto elapsed_ms =
          std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - started)
              .count();

      if (st.ok() && opts.timeout_ms > 0 && static_cast<uint64_t>(elapsed_ms) > opts.timeout_ms) {
        st = Status::fail(Errc::timeout, "subtask '" + scoped.id + "' exceeded timeout_ms");
      }

      if (st.ok()) {
        res.output = std::move(output);
        res.executed_by = peer_used.empty() ? "small_executor" : std::move(peer_used);
        res.used_fallback = false;
        res.status = Status::OK();
        return res;
      }

      last_err = st;
      if (st.code == Errc::not_found || st.code == Errc::worker_dead) {
        should_fallback = true;
        break;
      }
    }
    should_fallback = true;
  }

  if (should_fallback && thinker_fallback) {
    std::string fb_output;
    const Status fb_st = thinker_fallback(scoped, &fb_output);
    if (fb_st.ok()) {
      res.output = std::move(fb_output);
      res.executed_by = "thinker_fallback";
      res.used_fallback = true;
      res.status = Status::OK();
      return res;
    }
    res.used_fallback = true;
    res.executed_by = "thinker_fallback";
    res.status = fb_st;
    return res;
  }

  res.status = last_err;
  return res;
}

}  // namespace

const char* dag_mode_name(DagMode m) {
  switch (m) {
    case DagMode::Direct:
      return "direct";
    case DagMode::Delegate:
      return "delegate";
  }
  return "unknown";
}

Status parse_and_validate_dag(std::string_view json_text, TaskDag* out) {
  if (!out) {
    return Status::fail(Errc::invalid_argument, "out pointer must not be null");
  }

  const auto parsed = json::parse(json_text);
  if (!parsed.ok) {
    return Status::fail(Errc::protocol, "invalid TaskDag JSON: " + parsed.error);
  }
  if (!parsed.value.is_object()) {
    return Status::fail(Errc::protocol, "TaskDag root must be a JSON object");
  }

  const auto& root = parsed.value;
  const auto* mode_val = root.find("mode");
  if (!mode_val || !mode_val->is_string()) {
    return Status::fail(Errc::invalid_argument, "TaskDag requires string field 'mode'");
  }

  TaskDag dag;
  const std::string& mode_str = mode_val->string_value();
  if (mode_str == "direct") {
    dag.mode = DagMode::Direct;
  } else if (mode_str == "delegate") {
    dag.mode = DagMode::Delegate;
  } else {
    return Status::fail(Errc::invalid_argument,
                        "TaskDag 'mode' must be 'direct' or 'delegate', got '" + mode_str + "'");
  }

  if (const auto* synth_val = root.find("synthesize")) {
    if (!synth_val->is_bool()) {
      return Status::fail(Errc::invalid_argument, "TaskDag 'synthesize' must be a boolean");
    }
    dag.synthesize = synth_val->bool_value();
  }

  if (const auto* resp_val = root.find("direct_response")) {
    if (!resp_val->is_string()) {
      return Status::fail(Errc::invalid_argument, "TaskDag 'direct_response' must be a string");
    }
    dag.direct_response = resp_val->string_value();
  }

  const auto* subtasks_val = root.find("subtasks");
  if (dag.mode == DagMode::Direct) {
    if (subtasks_val) {
      if (!subtasks_val->is_array()) {
        return Status::fail(Errc::invalid_argument, "TaskDag 'subtasks' must be an array");
      }
      if (!subtasks_val->as_array().empty()) {
        return Status::fail(Errc::invalid_argument,
                            "direct mode TaskDag must not include non-empty 'subtasks'");
      }
    }
    *out = std::move(dag);
    return Status::OK();
  }

  if (!subtasks_val || !subtasks_val->is_array()) {
    return Status::fail(Errc::invalid_argument, "delegate mode TaskDag requires array 'subtasks'");
  }
  const auto& arr = subtasks_val->as_array();
  if (arr.empty()) {
    return Status::fail(Errc::invalid_argument, "delegate mode TaskDag requires at least one subtask");
  }
  if (arr.size() > kMaxDagSubtasks) {
    return Status::fail(Errc::invalid_argument,
                        "TaskDag exceeds maximum subtask count of " + std::to_string(kMaxDagSubtasks));
  }

  dag.subtasks.reserve(arr.size());
  for (size_t i = 0; i < arr.size(); ++i) {
    const auto& item = arr[i];
    if (!item.is_object()) {
      return Status::fail(Errc::invalid_argument,
                          "subtask at index " + std::to_string(i) + " must be an object");
    }
    // Enforce single-level delegation depth: forbid nested subtasks/delegate anywhere inside.
    if (contains_nested_delegation(item)) {
      return Status::fail(Errc::invalid_argument,
                          "subtask at index " + std::to_string(i) +
                              " contains nested 'subtasks' or 'delegate' field (single-level depth only)");
    }

    TaskSubtask st;
    const auto* id_val = item.find("id");
    if (!id_val || !id_val->is_string() || id_val->string_value().empty()) {
      return Status::fail(Errc::invalid_argument,
                          "subtask at index " + std::to_string(i) + " requires non-empty string 'id'");
    }
    st.id = id_val->string_value();

    if (const auto* deps_val = item.find("depends_on")) {
      if (!deps_val->is_array()) {
        return Status::fail(Errc::invalid_argument,
                            "subtask '" + st.id + "' field 'depends_on' must be an array");
      }
      for (const auto& d : deps_val->as_array()) {
        if (!d.is_string() || d.string_value().empty()) {
          return Status::fail(Errc::invalid_argument,
                              "subtask '" + st.id + "' depends_on entries must be non-empty strings");
        }
        st.depends_on.push_back(d.string_value());
      }
    }

    if (const auto* cap_val = item.find("capability")) {
      if (!cap_val->is_string() || cap_val->string_value().empty()) {
        return Status::fail(Errc::invalid_argument,
                            "subtask '" + st.id + "' field 'capability' must be a non-empty string");
      }
      st.capability = cap_val->string_value();
    }

    if (const auto* tier_val = item.find("trust_tier")) {
      if (!tier_val->is_string()) {
        return Status::fail(Errc::invalid_argument,
                            "subtask '" + st.id + "' field 'trust_tier' must be a string");
      }
      st.trust_tier = tier_val->string_value();
    }

    if (const auto* tok_val = item.find("max_tokens")) {
      if (!tok_val->is_number()) {
        return Status::fail(Errc::invalid_argument,
                            "subtask '" + st.id + "' field 'max_tokens' must be a number");
      }
      const double d = tok_val->number_value();
      if (!std::isfinite(d) || d < 1.0 || d > static_cast<double>(kMaxSubtaskTokens) ||
          std::floor(d) != d) {
        return Status::fail(Errc::invalid_argument,
                            "subtask '" + st.id + "' field 'max_tokens' must be an integer in [1, " +
                                std::to_string(kMaxSubtaskTokens) + "]");
      }
      st.max_tokens = static_cast<uint32_t>(d);
    }

    const auto* prompt_val = item.find("prompt");
    if (!prompt_val || !prompt_val->is_string() || prompt_val->string_value().empty()) {
      return Status::fail(Errc::invalid_argument,
                          "subtask '" + st.id + "' requires non-empty string 'prompt'");
    }
    st.prompt = prompt_val->string_value();

    if (const auto* tools_val = item.find("declared_tools")) {
      if (!tools_val->is_array()) {
        return Status::fail(Errc::invalid_argument,
                            "subtask '" + st.id + "' field 'declared_tools' must be an array");
      }
      for (const auto& t : tools_val->as_array()) {
        if (!t.is_string() || t.string_value().empty()) {
          return Status::fail(Errc::invalid_argument,
                              "subtask '" + st.id + "' declared_tools entries must be non-empty strings");
        }
        st.declared_tools.push_back(t.string_value());
      }
    }

    dag.subtasks.push_back(std::move(st));
  }

  if (const Status st = validate_dag_structure(dag.subtasks, nullptr); !st.ok()) {
    return st;
  }

  *out = std::move(dag);
  return Status::OK();
}

Status execute_task_dag(const TaskDag& dag, const SmallExecutorFn& small_exec,
                        const ThinkerFallbackFn& thinker_fallback,
                        const SubtaskExecutionOptions& opts, DagExecutionResult* out) {
  if (!out) {
    return Status::fail(Errc::invalid_argument, "out pointer must not be null");
  }
  *out = DagExecutionResult{};

  if (dag.mode == DagMode::Direct) {
    out->combined_output = dag.direct_response;
    out->used_fallback = false;
    return Status::OK();
  }

  DagGraph graph;
  if (const Status st = validate_dag_structure(dag.subtasks, &graph); !st.ok()) {
    return st;
  }

  const size_t n = dag.subtasks.size();
  out->results.resize(n);
  std::vector<size_t> remaining(n, 0);
  std::vector<size_t> ready;
  for (size_t i = 0; i < n; ++i) {
    remaining[i] = graph.unique_deps[i].size();
    if (remaining[i] == 0) {
      ready.push_back(i);
    }
  }

  while (!ready.empty()) {
    std::vector<size_t> wave = std::move(ready);
    ready.clear();

    if (wave.size() == 1) {
      const size_t idx = wave[0];
      const TaskSubtask scoped =
          build_scoped_subtask(dag.subtasks[idx], graph.unique_deps[idx], dag.subtasks, out->results);
      out->results[idx] = run_one_subtask(scoped, small_exec, thinker_fallback, opts);
    } else {
      std::vector<std::future<SubtaskResult>> futures;
      futures.reserve(wave.size());
      for (const size_t idx : wave) {
        TaskSubtask scoped =
            build_scoped_subtask(dag.subtasks[idx], graph.unique_deps[idx], dag.subtasks, out->results);
        futures.push_back(std::async(std::launch::async,
                                     [scoped = std::move(scoped), &small_exec, &thinker_fallback, &opts]() {
                                       return run_one_subtask(scoped, small_exec, thinker_fallback, opts);
                                     }));
      }
      for (size_t k = 0; k < wave.size(); ++k) {
        out->results[wave[k]] = futures[k].get();
      }
    }

    for (const size_t idx : wave) {
      if (out->results[idx].used_fallback) {
        out->used_fallback = true;
      }
      if (!out->results[idx].status.ok()) {
        return out->results[idx].status;
      }
      for (const size_t dep_of : graph.dependents[idx]) {
        if (--remaining[dep_of] == 0) {
          ready.push_back(dep_of);
        }
      }
    }
  }

  std::ostringstream combined;
  for (size_t i = 0; i < n; ++i) {
    if (i > 0) {
      combined << "\n\n";
    }
    combined << out->results[i].output;
  }
  out->combined_output = combined.str();
  return Status::OK();
}

Status validate_tool_calls(std::string_view raw_json, const std::vector<ToolSpec>& declared_tools,
                           std::vector<ValidatedToolCall>* out) {
  if (!out) {
    return Status::fail(Errc::invalid_argument, "out pointer must not be null");
  }
  out->clear();

  std::unordered_map<std::string, const ToolSpec*> allowlist;
  allowlist.reserve(declared_tools.size());
  for (const auto& spec : declared_tools) {
    if (spec.name.empty()) {
      return Status::fail(Errc::invalid_argument, "declared ToolSpec name must not be empty");
    }
    if (!is_valid_risk_tier(spec.risk_tier)) {
      return Status::fail(Errc::invalid_argument,
                          "declared ToolSpec '" + spec.name + "' has invalid risk_tier: " + spec.risk_tier);
    }
    allowlist[spec.name] = &spec;
  }

  const auto parsed = json::parse(raw_json);
  if (!parsed.ok) {
    return Status::fail(Errc::protocol, "invalid tool_calls JSON: " + parsed.error);
  }

  const json::Array* calls = nullptr;
  if (parsed.value.is_array()) {
    calls = &parsed.value.as_array();
  } else if (parsed.value.is_object()) {
    const auto* tc = parsed.value.find("tool_calls");
    if (!tc || !tc->is_array()) {
      return Status::fail(Errc::invalid_argument,
                          "tool_calls object must contain an array field 'tool_calls'");
    }
    calls = &tc->as_array();
  } else {
    return Status::fail(Errc::invalid_argument,
                        "tool_calls payload must be a JSON array or {\"tool_calls\":[...]} object");
  }

  std::vector<ValidatedToolCall> validated;
  validated.reserve(calls->size());

  for (size_t i = 0; i < calls->size(); ++i) {
    const auto& entry = (*calls)[i];
    if (!entry.is_object()) {
      return Status::fail(Errc::invalid_argument,
                          "tool call at index " + std::to_string(i) + " must be an object");
    }

    if (const auto* type_val = entry.find("type")) {
      if (!type_val->is_string() || type_val->string_value() != "function") {
        return Status::fail(Errc::invalid_argument,
                            "tool call at index " + std::to_string(i) + " type must be 'function'");
      }
    }

    std::string id;
    if (const auto* id_val = entry.find("id")) {
      if (!id_val->is_string()) {
        return Status::fail(Errc::invalid_argument,
                            "tool call at index " + std::to_string(i) + " id must be a string");
      }
      id = id_val->string_value();
    }
    if (id.empty()) {
      id = "call_" + std::to_string(i);
    }

    // Support both OpenAI {"function": {"name": ..., "arguments": ...}}
    // and flat {"name": ..., "arguments": ...} shapes.
    const json::Value* fn_obj = &entry;
    if (const auto* fn_val = entry.find("function")) {
      if (!fn_val->is_object()) {
        return Status::fail(Errc::invalid_argument,
                            "tool call '" + id + "' field 'function' must be an object");
      }
      fn_obj = fn_val;
    }

    const auto* name_val = fn_obj->find("name");
    if (!name_val || !name_val->is_string() || name_val->string_value().empty()) {
      return Status::fail(Errc::invalid_argument,
                          "tool call '" + id + "' requires non-empty string 'name'");
    }
    const std::string& name = name_val->string_value();
    const auto spec_it = allowlist.find(name);
    if (spec_it == allowlist.end()) {
      return Status::fail(Errc::invalid_argument,
                          "tool call '" + id + "' references undeclared tool '" + name + "'");
    }
    const ToolSpec& spec = *spec_it->second;

    const auto* args_val = fn_obj->find("arguments");
    if (!args_val) {
      return Status::fail(Errc::invalid_argument,
                          "tool call '" + id + "' missing required 'arguments' field");
    }

    json::Value parsed_args_storage;
    const json::Value* args_obj = nullptr;
    if (args_val->is_string()) {
      const auto args_parsed = json::parse(args_val->string_value());
      if (!args_parsed.ok) {
        return Status::fail(Errc::invalid_argument,
                            "tool call '" + id + "' arguments string is invalid JSON: " +
                                args_parsed.error);
      }
      parsed_args_storage = std::move(args_parsed.value);
      args_obj = &parsed_args_storage;
    } else {
      args_obj = args_val;
    }

    if (!args_obj->is_object()) {
      return Status::fail(Errc::invalid_argument,
                          "tool call '" + id + "' arguments must be a JSON object");
    }

    for (const auto& req_key : spec.required_args) {
      if (!args_obj->find(req_key)) {
        return Status::fail(Errc::invalid_argument,
                            "tool call '" + id + "' for tool '" + name +
                                "' missing required argument '" + req_key + "'");
      }
    }

    ValidatedToolCall vc;
    vc.id = std::move(id);
    vc.name = name;
    vc.arguments_json = stringify_json(*args_obj);
    vc.risk_tier = spec.risk_tier;
    validated.push_back(std::move(vc));
  }

  *out = std::move(validated);
  return Status::OK();
}

}  // namespace oracle
