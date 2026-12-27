#include "oracle/economy/credit_ledger.hpp"

#include "oracle/util/json.hpp"

#include "check.hpp"

#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace {

bool approx_eq(double a, double b, double eps = 1e-9) { return std::fabs(a - b) <= eps; }

std::string temp_ledger_path(const char* tag) {
  return "/tmp/oracle_test_credit_ledger_" + std::string(tag) + "_" +
         std::to_string(static_cast<long>(::getpid())) + ".json";
}

void test_starter_grant_idempotency() {
  oracle::economy::CreditLedger ledger;
  CHECK(!ledger.grant_verified_join("").ok());
  CHECK_OK(ledger.grant_verified_join("alice"));
  CHECK(approx_eq(ledger.balance("alice"), 1000.0));
  const auto a1 = ledger.account("alice");
  CHECK(a1.joined_verified);
  CHECK(approx_eq(a1.earned_total, 1000.0));
  CHECK(approx_eq(a1.spent_total, 0.0));
  CHECK(!a1.quarantined);

  // Calling grant_verified_join repeatedly must not double-grant.
  CHECK_OK(ledger.grant_verified_join("alice"));
  CHECK_OK(ledger.grant_verified_join("alice"));
  CHECK(approx_eq(ledger.balance("alice"), 1000.0));
  CHECK(approx_eq(ledger.account("alice").earned_total, 1000.0));
}

void test_work_and_standby_earning() {
  oracle::economy::CreditLedger ledger;
  using oracle::economy::ModelTier;

  // Small tier: 4 layers * 10 tokens * 0.25 * 1.0 = 10.0
  CHECK_OK(ledger.credit_work("worker-s", 4, 10, ModelTier::Small));
  CHECK(approx_eq(ledger.balance("worker-s"), 10.0));

  // Large tier: 4 layers * 10 tokens * 0.25 * 20.0 = 200.0
  CHECK_OK(ledger.credit_work("worker-l", 4, 10, ModelTier::Large));
  CHECK(approx_eq(ledger.balance("worker-l"), 200.0));

  // Zero work is a no-op and succeeds.
  CHECK_OK(ledger.credit_work("worker-s", 0, 100, ModelTier::Large));
  CHECK(approx_eq(ledger.balance("worker-s"), 10.0));

  // Standby stipend: 3.5 minutes * 2.0/min = 7.0
  CHECK_OK(ledger.credit_standby("worker-s", 3.5));
  CHECK(approx_eq(ledger.balance("worker-s"), 17.0));
  CHECK(approx_eq(ledger.account("worker-s").earned_total, 17.0));

  // Reject invalid arguments.
  CHECK(!ledger.credit_work("", 1, 1, ModelTier::Small).ok());
  CHECK(!ledger.credit_standby("", 1.0).ok());
  CHECK(!ledger.credit_standby("worker-s", -1.0).ok());
  CHECK(!ledger.credit_standby("worker-s", std::numeric_limits<double>::quiet_NaN()).ok());
  CHECK(!ledger.credit_standby("worker-s", std::numeric_limits<double>::infinity()).ok());
  CHECK(approx_eq(ledger.balance("worker-s"), 17.0));
}

void test_compute_weighted_pricing_and_charging() {
  oracle::economy::PricingPolicy pol;
  pol.small_multiplier = 1.0;
  pol.large_multiplier = 20.0;
  pol.prefill_discount = 0.25;
  pol.starter_grant = 1000.0;
  pol.enforce_balance = true;
  oracle::economy::CreditLedger ledger(pol);
  using oracle::economy::ModelTier;

  // prompt=100 (discounted to 25), completion=10 -> 35 effective tokens
  // Small: 35 * 1.0 = 35.0; Large: 35 * 20.0 = 700.0
  CHECK(approx_eq(ledger.estimate_cost(100, 10, ModelTier::Small), 35.0));
  CHECK(approx_eq(ledger.estimate_cost(100, 10, ModelTier::Large), 700.0));
  CHECK(approx_eq(ledger.estimate_cost(100, 10, ModelTier::Large),
                  20.0 * ledger.estimate_cost(100, 10, ModelTier::Small)));

  // Unknown member with 0 balance is rejected when enforce_balance is true.
  CHECK(!ledger.can_afford("broke", 1.0));
  double charged = -1.0;
  double remaining = -1.0;
  const auto zero_st = ledger.charge("broke", 10, 10, ModelTier::Small, &charged, &remaining);
  CHECK(!zero_st.ok());
  CHECK(zero_st.code == oracle::Errc::pressure);
  CHECK(approx_eq(charged, 0.0));
  CHECK(approx_eq(remaining, 0.0));
  CHECK(approx_eq(ledger.account("broke").spent_total, 0.0));

  // Verified join grants 1000; charge Large (700) succeeds leaving 300.
  CHECK_OK(ledger.grant_verified_join("bob"));
  CHECK(ledger.can_afford("bob", 700.0));
  CHECK_OK(ledger.charge("bob", 100, 10, ModelTier::Large, &charged, &remaining));
  CHECK(approx_eq(charged, 700.0));
  CHECK(approx_eq(remaining, 300.0));
  CHECK(approx_eq(ledger.balance("bob"), 300.0));
  CHECK(approx_eq(ledger.account("bob").spent_total, 700.0));

  // Second Large charge (700) exceeds remaining 300 -> rejected without debit.
  CHECK(!ledger.can_afford("bob", 700.0));
  const auto over_st = ledger.charge("bob", 100, 10, ModelTier::Large, &charged, &remaining);
  CHECK(!over_st.ok());
  CHECK(over_st.code == oracle::Errc::pressure);
  CHECK(approx_eq(charged, 0.0));
  CHECK(approx_eq(remaining, 300.0));
  CHECK(approx_eq(ledger.balance("bob"), 300.0));

  // Exact-balance charge (0 prompt, 300 completion Small = 300) succeeds leaving 0.
  CHECK_OK(ledger.charge("bob", 0, 300, ModelTier::Small, &charged, &remaining));
  CHECK(approx_eq(charged, 300.0));
  CHECK(approx_eq(remaining, 0.0));
  CHECK(approx_eq(ledger.balance("bob"), 0.0));
  CHECK(!ledger.charge("bob", 0, 1, ModelTier::Small).ok());

  // With enforce_balance = false, 0-balance member can still proceed; spent_total tracks usage.
  pol.enforce_balance = false;
  ledger.configure(pol);
  CHECK(ledger.config().enforce_balance == false);
  CHECK(ledger.can_afford("free-tier", 500.0));
  CHECK_OK(ledger.charge("free-tier", 0, 50, ModelTier::Small, &charged, &remaining));
  CHECK(approx_eq(charged, 50.0));
  CHECK(approx_eq(remaining, 0.0));
  CHECK(approx_eq(ledger.account("free-tier").spent_total, 50.0));
}

void test_quarantine_and_forfeiture() {
  oracle::economy::CreditLedger ledger;
  using oracle::economy::ModelTier;

  CHECK_OK(ledger.grant_verified_join("mallory"));
  CHECK_OK(ledger.credit_work("mallory", 8, 10, ModelTier::Small));
  CHECK(ledger.balance("mallory") > 1000.0);
  CHECK(!ledger.is_quarantined("mallory"));

  CHECK(!ledger.forfeit_and_quarantine("", "bad").ok());
  CHECK_OK(ledger.forfeit_and_quarantine("mallory", "canary \"mismatch\"\nstrike=2"));
  CHECK(ledger.is_quarantined("mallory"));
  CHECK(approx_eq(ledger.balance("mallory"), 0.0));
  CHECK(ledger.account("mallory").quarantine_reason == "canary \"mismatch\"\nstrike=2");

  // Quarantined member cannot earn, join, afford, or spend.
  CHECK(!ledger.can_afford("mallory", 0.0));
  CHECK(!ledger.grant_verified_join("mallory").ok());
  CHECK(!ledger.credit_work("mallory", 1, 1, ModelTier::Small).ok());
  CHECK(!ledger.credit_standby("mallory", 1.0).ok());
  CHECK(!ledger.charge("mallory", 1, 1, ModelTier::Small).ok());
}

void test_atomic_save_load_and_json() {
  const std::string path = temp_ledger_path("roundtrip");
  const std::string bad_path = temp_ledger_path("corrupt");
  std::filesystem::remove(path);
  std::filesystem::remove(path + ".tmp");
  std::filesystem::remove(bad_path);

  oracle::economy::PricingPolicy pol;
  pol.small_multiplier = 1.5;
  pol.large_multiplier = 25.0;
  pol.prefill_discount = 0.2;
  pol.starter_grant = 500.0;
  pol.work_credits_per_layer_token = 0.5;
  pol.standby_credits_per_minute = 3.0;
  pol.enforce_balance = true;

  oracle::economy::CreditLedger src(pol);
  CHECK_OK(src.grant_verified_join("alice"));
  CHECK_OK(src.credit_work("alice", 2, 10, oracle::economy::ModelTier::Small));
  CHECK_OK(src.credit_standby("alice", 4.0));
  CHECK_OK(src.charge("alice", 10, 5, oracle::economy::ModelTier::Small));
  CHECK_OK(src.grant_verified_join("evil\"node\\1"));
  CHECK_OK(src.forfeit_and_quarantine("evil\"node\\1", "NaN canary output\tbad"));

  // Validate per-member JSON and summary JSON are strict JSON.
  const auto alice_json = oracle::json::parse(src.to_json("alice"));
  CHECK(alice_json.ok);
  CHECK(alice_json.value.str("member_id") == "alice");
  CHECK(approx_eq(alice_json.value.num("credits"), src.balance("alice")));
  CHECK(alice_json.value.boolean("joined_verified"));
  CHECK(!alice_json.value.boolean("quarantined"));

  const auto summary_json = oracle::json::parse(src.summary_json());
  CHECK(summary_json.ok);
  CHECK(approx_eq(summary_json.value.num("member_count"), 2.0));
  CHECK(approx_eq(summary_json.value.num("quarantined_count"), 1.0));
  CHECK(approx_eq(summary_json.value.num("total_credits"), src.balance("alice")));
  const auto* sum_pol = summary_json.value.find("policy");
  CHECK(sum_pol != nullptr && sum_pol->is_object());
  CHECK(sum_pol->boolean("enforce_balance"));

  // Atomic save leaves no .tmp file behind.
  CHECK(!src.save("").ok());
  CHECK_OK(src.save(path));
  CHECK(std::filesystem::exists(path));
  CHECK(!std::filesystem::exists(path + ".tmp"));

  // Fresh ledger loads exact state.
  oracle::economy::CreditLedger dst;
  CHECK(!dst.load("").ok());
  CHECK(dst.load(path + ".does_not_exist").code == oracle::Errc::not_found);
  CHECK_OK(dst.load(path));

  const auto loaded_pol = dst.config();
  CHECK(approx_eq(loaded_pol.small_multiplier, pol.small_multiplier));
  CHECK(approx_eq(loaded_pol.large_multiplier, pol.large_multiplier));
  CHECK(approx_eq(loaded_pol.prefill_discount, pol.prefill_discount));
  CHECK(approx_eq(loaded_pol.starter_grant, pol.starter_grant));
  CHECK(approx_eq(loaded_pol.work_credits_per_layer_token, pol.work_credits_per_layer_token));
  CHECK(approx_eq(loaded_pol.standby_credits_per_minute, pol.standby_credits_per_minute));
  CHECK(loaded_pol.enforce_balance == pol.enforce_balance);

  const auto a_src = src.account("alice");
  const auto a_dst = dst.account("alice");
  CHECK(a_dst.member_id == a_src.member_id);
  CHECK(approx_eq(a_dst.credits, a_src.credits));
  CHECK(approx_eq(a_dst.earned_total, a_src.earned_total));
  CHECK(approx_eq(a_dst.spent_total, a_src.spent_total));
  CHECK(a_dst.joined_verified == a_src.joined_verified);
  CHECK(a_dst.quarantined == a_src.quarantined);

  const auto e_dst = dst.account("evil\"node\\1");
  CHECK(e_dst.quarantined);
  CHECK(approx_eq(e_dst.credits, 0.0));
  CHECK(e_dst.quarantine_reason == "NaN canary output\tbad");

  // Loading a corrupt file must fail and preserve existing state.
  {
    std::ofstream bad(bad_path);
    bad << "{ not valid json";
  }
  const double before = dst.balance("alice");
  CHECK(!dst.load(bad_path).ok());
  CHECK(approx_eq(dst.balance("alice"), before));

  std::filesystem::remove(path);
  std::filesystem::remove(bad_path);
}

void test_thread_safety() {
  oracle::economy::CreditLedger ledger;
  CHECK_OK(ledger.grant_verified_join("shared"));

  constexpr int kThreads = 4;
  constexpr int kIters = 200;
  std::vector<std::thread> threads;
  threads.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&ledger]() {
      for (int i = 0; i < kIters; ++i) {
        CHECK_OK(ledger.credit_work("shared", 2, 2, oracle::economy::ModelTier::Small));
        CHECK_OK(ledger.credit_standby("shared", 0.5));
        CHECK_OK(ledger.charge("shared", 0, 1, oracle::economy::ModelTier::Small));
        (void)ledger.balance("shared");
      }
    });
  }
  for (auto& th : threads) {
    th.join();
  }
  // Each iter: +1.0 (work) + 1.0 (standby) - 1.0 (charge) = +1.0 net
  const double expected_net = 1000.0 + static_cast<double>(kThreads * kIters);
  CHECK(approx_eq(ledger.balance("shared"), expected_net));
  CHECK(approx_eq(ledger.account("shared").spent_total,
                  static_cast<double>(kThreads * kIters)));
}

}  // namespace

int main() {
  test_starter_grant_idempotency();
  test_work_and_standby_earning();
  test_compute_weighted_pricing_and_charging();
  test_quarantine_and_forfeiture();
  test_atomic_save_load_and_json();
  test_thread_safety();
  std::puts("test_credit_ledger: OK");
  return 0;
}
