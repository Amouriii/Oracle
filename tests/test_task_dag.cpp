#include "check.hpp"

#include "oracle/orch/task_dag.hpp"
#include "oracle/util/json.hpp"

#include <atomic>
#include <chrono>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace oracle;

namespace {

void check_parse_direct_and_delegate() {
  TaskDag direct;
  CHECK_OK(parse_and_validate_dag(
      R"({"mode":"direct","direct_response":"Hello!","synthesize":false})", &direct));
  CHECK(direct.mode == DagMode::Direct);
  CHECK(direct.direct_response == "Hello!");
  CHECK(std::string(dag_mode_name(direct.mode)) == "direct");

  // Direct mode rejects non-empty subtasks.
  TaskDag tmp;
  CHECK(!parse_and_validate_dag(
             R"({"mode":"direct","subtasks":[{"id":"a","prompt":"x"}]})", &tmp)
             .ok());

  TaskDag del;
  const std::string valid_dag = R"({
    "mode": "delegate",
    "synthesize": true,
    "subtasks": [
      {"id": "draft_a", "capability": "writer", "trust_tier": "standard", "max_tokens": 128, "prompt": "Write A"},
      {"id": "draft_b", "capability": "writer", "trust_tier": "trusted", "max_tokens": 256, "prompt": "Write B", "declared_tools": ["search"]},
      {"id": "merge", "depends_on": ["draft_a", "draft_b", "draft_a"], "trust_tier": "attested", "max_tokens": 512, "prompt": "Merge"}
    ]
  })";
  CHECK_OK(parse_and_validate_dag(valid_dag, &del));
  CHECK(del.mode == DagMode::Delegate);
  CHECK(del.synthesize);
  CHECK(del.subtasks.size() == 3);
  CHECK(del.subtasks[1].trust_tier == "trusted");
  CHECK(del.subtasks[1].declared_tools.size() == 1);
  CHECK(del.subtasks[2].trust_tier == "attested");
}

void check_parse_rejections() {
  TaskDag out;
  // Invalid JSON / mode.
  CHECK(!parse_and_validate_dag("{bad", &out).ok());
  CHECK(!parse_and_validate_dag("[]", &out).ok());
  CHECK(!parse_and_validate_dag(R"({"mode":"unknown"})", &out).ok());
  CHECK(!parse_and_validate_dag(R"({"mode":"delegate","subtasks":[]})", &out).ok());

  // Duplicate IDs.
  CHECK(!parse_and_validate_dag(
             R"({"mode":"delegate","subtasks":[{"id":"a","prompt":"p1"},{"id":"a","prompt":"p2"}]})",
             &out)
             .ok());

  // Missing dependency.
  CHECK(!parse_and_validate_dag(
             R"({"mode":"delegate","subtasks":[{"id":"a","depends_on":["ghost"],"prompt":"p1"}]})",
             &out)
             .ok());

  // Self-cycle and 2-node cycle (Kahn check).
  const Status self_cyc = parse_and_validate_dag(
      R"({"mode":"delegate","subtasks":[{"id":"a","depends_on":["a"],"prompt":"p1"}]})", &out);
  CHECK(!self_cyc.ok());
  CHECK(self_cyc.message.find("cycle") != std::string::npos);

  const Status two_cyc = parse_and_validate_dag(
      R"({"mode":"delegate","subtasks":[{"id":"a","depends_on":["b"],"prompt":"p1"},{"id":"b","depends_on":["a"],"prompt":"p2"}]})",
      &out);
  CHECK(!two_cyc.ok());
  CHECK(two_cyc.message.find("cycle") != std::string::npos);

  // Single-level delegation depth enforcement.
  CHECK(!parse_and_validate_dag(
             R"({"mode":"delegate","subtasks":[{"id":"a","prompt":"p1","subtasks":[{"id":"sub","prompt":"no"}]}]})",
             &out)
             .ok());
  CHECK(!parse_and_validate_dag(
             R"({"mode":"delegate","subtasks":[{"id":"a","prompt":"p1","delegate":true}]})", &out)
             .ok());

  // Invalid trust tier.
  CHECK(!parse_and_validate_dag(
             R"({"mode":"delegate","subtasks":[{"id":"a","trust_tier":"root","prompt":"p1"}]})", &out)
             .ok());

  // max_tokens bounds.
  CHECK(!parse_and_validate_dag(
             R"({"mode":"delegate","subtasks":[{"id":"a","max_tokens":4097,"prompt":"p1"}]})", &out)
             .ok());
  CHECK(!parse_and_validate_dag(
             R"({"mode":"delegate","subtasks":[{"id":"a","max_tokens":0,"prompt":"p1"}]})", &out)
             .ok());

  // > 16 subtasks rejected; exactly 16 accepted.
  std::string sixteen = R"({"mode":"delegate","subtasks":[)";
  std::string seventeen = R"({"mode":"delegate","subtasks":[)";
  for (int i = 0; i < 16; ++i) {
    if (i > 0) {
      sixteen += ",";
      seventeen += ",";
    }
    const std::string item =
        R"({"id":"s)" + std::to_string(i) + R"(","prompt":"work"})";
    sixteen += item;
    seventeen += item;
  }
  sixteen += "]}";
  seventeen += R"(,{"id":"s16","prompt":"too many"}]})";
  CHECK_OK(parse_and_validate_dag(sixteen, &out));
  CHECK(out.subtasks.size() == 16);
  CHECK(!parse_and_validate_dag(seventeen, &out).ok());
}

void check_concurrent_execution_and_scoping() {
  TaskDag dag;
  CHECK_OK(parse_and_validate_dag(R"({
    "mode": "delegate",
    "subtasks": [
      {"id": "a", "prompt": "SECRET_A_ONLY"},
      {"id": "b", "prompt": "SECRET_B_ONLY"},
      {"id": "c", "depends_on": ["a", "b"], "prompt": "COMBINE"}
    ]
  })",
                                  &dag));

  std::atomic<int> in_flight{0};
  std::atomic<int> max_in_flight{0};
  std::mutex mu;
  std::string seen_a, seen_b, seen_c;

  SmallExecutorFn exec = [&](const TaskSubtask& t, uint32_t attempt, std::string* output,
                             std::string* peer_used) -> Status {
    CHECK(attempt == 0);
    if (t.id == "a" || t.id == "b") {
      const int cur = in_flight.fetch_add(1) + 1;
      int prev = max_in_flight.load();
      while (cur > prev && !max_in_flight.compare_exchange_weak(prev, cur)) {
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(40));
      in_flight.fetch_sub(1);
    }
    {
      std::lock_guard<std::mutex> lk(mu);
      if (t.id == "a") seen_a = t.prompt;
      if (t.id == "b") seen_b = t.prompt;
      if (t.id == "c") seen_c = t.prompt;
    }
    *output = "out_" + t.id;
    *peer_used = "peer_" + t.id;
    return Status::OK();
  };

  ThinkerFallbackFn fallback = [](const TaskSubtask&, std::string*) -> Status {
    CHECK(false && "fallback should not be invoked");
    return Status::fail(Errc::protocol, "unexpected fallback");
  };

  DagExecutionResult res;
  CHECK_OK(execute_task_dag(dag, exec, fallback, SubtaskExecutionOptions{}, &res));
  CHECK(!res.used_fallback);
  CHECK(res.results.size() == 3);
  // Independent roots ran concurrently.
  CHECK(max_in_flight.load() >= 2);
  // Privacy compartmentalization: a and b never saw each other's prompt.
  CHECK(seen_a == "SECRET_A_ONLY");
  CHECK(seen_b == "SECRET_B_ONLY");
  // Dependent subtask received resolved dependency outputs.
  CHECK(seen_c.find("COMBINE") != std::string::npos);
  CHECK(seen_c.find("out_a") != std::string::npos);
  CHECK(seen_c.find("out_b") != std::string::npos);
  CHECK(seen_c.find("SECRET_A_ONLY") == std::string::npos);
  CHECK(seen_c.find("SECRET_B_ONLY") == std::string::npos);
}

void check_retry_and_fallback() {
  TaskDag dag;
  CHECK_OK(parse_and_validate_dag(R"({
    "mode": "delegate",
    "subtasks": [
      {"id": "retry_ok", "prompt": "transient"},
      {"id": "no_peer", "prompt": "missing"},
      {"id": "dead_peer", "prompt": "dead"},
      {"id": "always_fail", "prompt": "exhaust"}
    ]
  })",
                                  &dag));

  std::mutex mu;
  std::vector<std::pair<std::string, uint32_t>> calls;
  std::vector<std::string> fallbacks;

  SmallExecutorFn exec = [&](const TaskSubtask& t, uint32_t attempt, std::string* output,
                             std::string* peer_used) -> Status {
    {
      std::lock_guard<std::mutex> lk(mu);
      calls.emplace_back(t.id, attempt);
    }
    if (t.id == "retry_ok") {
      if (attempt == 0) {
        return Status::fail(Errc::io, "transient error");
      }
      *output = "recovered";
      *peer_used = "peer_alt";
      return Status::OK();
    }
    if (t.id == "no_peer") {
      return Status::fail(Errc::not_found, "no eligible peer");
    }
    if (t.id == "dead_peer") {
      return Status::fail(Errc::worker_dead, "peer died");
    }
    return Status::fail(Errc::timeout, "timed out");
  };

  ThinkerFallbackFn fallback = [&](const TaskSubtask& t, std::string* output) -> Status {
    std::lock_guard<std::mutex> lk(mu);
    fallbacks.push_back(t.id);
    *output = "thinker_" + t.id;
    return Status::OK();
  };

  DagExecutionResult res;
  SubtaskExecutionOptions opts;
  opts.max_retries = 1;
  CHECK_OK(execute_task_dag(dag, exec, fallback, opts, &res));
  CHECK(res.used_fallback);
  CHECK(res.results[0].status.ok());
  CHECK(!res.results[0].used_fallback);
  CHECK(res.results[0].output == "recovered");
  CHECK(res.results[0].executed_by == "peer_alt");

  CHECK(res.results[1].used_fallback && res.results[1].output == "thinker_no_peer");
  CHECK(res.results[2].used_fallback && res.results[2].output == "thinker_dead_peer");
  CHECK(res.results[3].used_fallback && res.results[3].output == "thinker_always_fail");

  auto count_calls = [&](const std::string& id) {
    int n = 0;
    for (const auto& c : calls) {
      if (c.first == id) ++n;
    }
    return n;
  };
  CHECK(count_calls("retry_ok") == 2);
  // not_found and worker_dead fall back immediately.
  CHECK(count_calls("no_peer") == 1);
  CHECK(count_calls("dead_peer") == 1);
  // Exhausted retries (attempt 0 and attempt 1).
  CHECK(count_calls("always_fail") == 2);
}

void check_validate_tool_calls() {
  const std::vector<ToolSpec> specs = {
      ToolSpec{"read_file", {"path"}, "read_only"},
      ToolSpec{"write_file", {"path", "content"}, "state_changing"},
  };

  // Array form with object and stringified arguments.
  std::vector<ValidatedToolCall> out;
  CHECK_OK(validate_tool_calls(
      R"([
        {"id":"c1","type":"function","function":{"name":"read_file","arguments":{"path":"/tmp/a"}}},
        {"id":"c2","name":"write_file","arguments":"{\"path\":\"/tmp/b\",\"content\":\"hi\"}"}
      ])",
      specs, &out));
  CHECK(out.size() == 2);
  CHECK(out[0].id == "c1");
  CHECK(out[0].name == "read_file");
  CHECK(out[0].risk_tier == "read_only");
  CHECK(json::parse(out[0].arguments_json).ok);
  CHECK(json::parse(out[0].arguments_json).value.str("path") == "/tmp/a");
  CHECK(out[1].risk_tier == "state_changing");
  CHECK(json::parse(out[1].arguments_json).value.str("content") == "hi");

  // Wrapper object {"tool_calls": [...]} form + auto-generated ID.
  CHECK_OK(validate_tool_calls(
      R"({"tool_calls":[{"name":"read_file","arguments":{"path":"x"}}]})", specs, &out));
  CHECK(out.size() == 1);
  CHECK(out[0].id == "call_0");
  CHECK(out[0].risk_tier == "read_only");

  // Reject undeclared tool.
  CHECK(!validate_tool_calls(
             R"([{"name":"exec_shell","arguments":{"cmd":"rm -rf /"}}])", specs, &out)
             .ok());

  // Reject non-object arguments.
  CHECK(!validate_tool_calls(
             R"([{"name":"read_file","arguments":["/tmp/a"]}])", specs, &out)
             .ok());
  CHECK(!validate_tool_calls(
             R"([{"name":"read_file","arguments":"not json"}])", specs, &out)
             .ok());

  // Reject missing required arg.
  CHECK(!validate_tool_calls(
             R"([{"name":"write_file","arguments":{"path":"/tmp/b"}}])", specs, &out)
             .ok());
}

}  // namespace

int main() {
  check_parse_direct_and_delegate();
  check_parse_rejections();
  check_concurrent_execution_and_scoping();
  check_retry_and_fallback();
  check_validate_tool_calls();
  std::cout << "test_task_dag ok\n";
  return 0;
}
