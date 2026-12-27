#pragma once

// Schema-constrained single-level Task DAG orchestration and client-side
// tool_calls validation.
//
// Privacy boundary: delegated subtasks carry ONLY their minimal scoped prompt
// and resolved outputs of declared direct dependencies -- never external chat
// history.  Neither the gateway nor any worker executes tools; validate_tool_calls
// only checks model output against the caller's declared_tools allowlist and
// attaches risk metadata for the client to enforce.

#include "oracle/types.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace oracle {

inline constexpr size_t kMaxDagSubtasks = 16;
inline constexpr uint32_t kMaxSubtaskTokens = 4096;

struct TaskSubtask {
  std::string id;
  std::vector<std::string> depends_on;
  std::string capability{"writer"};
  std::string trust_tier{"standard"};
  uint32_t max_tokens{256};
  std::string prompt;
  std::vector<std::string> declared_tools;
};

enum class DagMode { Direct, Delegate };

const char* dag_mode_name(DagMode m);

struct TaskDag {
  DagMode mode{DagMode::Direct};
  std::string direct_response;
  std::vector<TaskSubtask> subtasks;
  bool synthesize{false};
};

// Parses and validates a Task DAG JSON document:
// - mode must be "direct" or "delegate"
// - unique non-empty subtask IDs, <= 16 subtasks, 1 <= max_tokens <= 4096
// - single-level depth only (rejects nested "subtasks" / "delegate" fields)
// - trust_tier in {"standard", "trusted", "attested"}
// - all depends_on entries exist and graph is acyclic (Kahn's topological sort)
Status parse_and_validate_dag(std::string_view json_text, TaskDag* out);

struct SubtaskExecutionOptions {
  uint32_t timeout_ms{15000};
  uint32_t max_retries{1};
};

struct SubtaskResult {
  std::string id;
  std::string output;
  std::string executed_by;
  bool used_fallback{false};
  Status status;
};

struct DagExecutionResult {
  std::vector<SubtaskResult> results;
  std::string combined_output;
  bool used_fallback{false};
};

using SmallExecutorFn = std::function<Status(const TaskSubtask& scoped_task, uint32_t attempt,
                                             std::string* output, std::string* peer_used)>;
using ThinkerFallbackFn = std::function<Status(const TaskSubtask& scoped_task, std::string* output)>;

// Executes ready independent subtasks concurrently in topological order.
// Retries once (up to opts.max_retries) on transient failures for an alternate
// peer, and falls back to thinker_fallback when small_exec returns
// Errc::not_found / Errc::worker_dead or exhausts retries.
Status execute_task_dag(const TaskDag& dag, const SmallExecutorFn& small_exec,
                        const ThinkerFallbackFn& thinker_fallback,
                        const SubtaskExecutionOptions& opts, DagExecutionResult* out);

struct ToolSpec {
  std::string name;
  std::vector<std::string> required_args;
  std::string risk_tier{"read_only"};  // "read_only" | "state_changing"
};

struct ValidatedToolCall {
  std::string id;
  std::string name;
  std::string arguments_json;
  std::string risk_tier;
};

// Strictly validates OpenAI-shaped tool_calls emitted by a model against the
// request's declared_tools allowlist.  Zero server-side execution.
Status validate_tool_calls(std::string_view raw_json, const std::vector<ToolSpec>& declared_tools,
                           std::vector<ValidatedToolCall>* out);

}  // namespace oracle
