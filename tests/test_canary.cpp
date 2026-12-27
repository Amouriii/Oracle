#include "oracle/security/canary.hpp"

#include "check.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <thread>
#include <vector>

namespace {

bool approx_eq(double a, double b, double eps = 1e-6) { return std::fabs(a - b) <= eps; }

void test_generate_canary_input() {
  const auto empty = oracle::security::generate_canary_input(42, 0);
  CHECK(empty.empty());

  const auto a = oracle::security::generate_canary_input(123456789ULL, 128);
  const auto b = oracle::security::generate_canary_input(123456789ULL, 128);
  const auto c = oracle::security::generate_canary_input(987654321ULL, 128);
  CHECK(a.size() == 128);
  CHECK(a == b);  // deterministic
  CHECK(a != c);  // seed-sensitive

  double norm_sq = 0.0;
  for (float x : a) {
    CHECK(std::isfinite(x));
    norm_sq += static_cast<double>(x) * static_cast<double>(x);
  }
  CHECK(approx_eq(std::sqrt(norm_sq), 1.0, 1e-5));
}

void test_metrics() {
  using oracle::security::cosine_similarity;
  using oracle::security::relative_l2_error;

  const std::vector<float> ref{1.0f, 2.0f, 3.0f, 4.0f};
  CHECK(approx_eq(cosine_similarity(ref, ref), 1.0));
  CHECK(approx_eq(relative_l2_error(ref, ref), 0.0));

  const std::vector<float> x{1.0f, 0.0f};
  const std::vector<float> y{0.0f, 1.0f};
  CHECK(approx_eq(cosine_similarity(x, y), 0.0));
  CHECK(approx_eq(relative_l2_error(x, y), std::sqrt(2.0)));

  const std::vector<float> neg{-1.0f, -2.0f, -3.0f, -4.0f};
  CHECK(approx_eq(cosine_similarity(ref, neg), -1.0));
  CHECK(approx_eq(relative_l2_error(ref, neg), 2.0));

  // Scaled vector keeps cosine=1.0 but increases relative L2 error.
  const std::vector<float> scaled{1.2f, 2.4f, 3.6f, 4.8f};
  CHECK(approx_eq(cosine_similarity(ref, scaled), 1.0));
  CHECK(approx_eq(relative_l2_error(ref, scaled), 0.2));

  // Degenerate / invalid cases.
  const std::vector<float> empty;
  const std::vector<float> short_v{1.0f, 2.0f};
  const std::vector<float> zero{0.0f, 0.0f};
  const std::vector<float> nan_v{1.0f, std::numeric_limits<float>::quiet_NaN()};
  const std::vector<float> inf_v{1.0f, std::numeric_limits<float>::infinity()};

  CHECK(cosine_similarity(empty, empty) == 0.0);
  CHECK(!std::isfinite(relative_l2_error(empty, empty)));
  CHECK(cosine_similarity(ref, short_v) == 0.0);
  CHECK(!std::isfinite(relative_l2_error(ref, short_v)));
  CHECK(cosine_similarity(zero, zero) == 0.0);
  CHECK(relative_l2_error(zero, zero) == 0.0);
  CHECK(!std::isfinite(relative_l2_error(zero, x)));
  CHECK(cosine_similarity(x, nan_v) == 0.0);
  CHECK(!std::isfinite(relative_l2_error(x, nan_v)));
  CHECK(cosine_similarity(x, inf_v) == 0.0);
  CHECK(!std::isfinite(relative_l2_error(x, inf_v)));
}

void test_verify_pass_and_rejections() {
  oracle::security::CanaryVerifier verifier;
  const auto ref = oracle::security::generate_canary_input(7, 64);

  // Exact match passes.
  const auto ok_exact = verifier.verify(1, ref, ref);
  CHECK(ok_exact.passed);
  CHECK(!ok_exact.quarantine_triggered);
  CHECK(approx_eq(ok_exact.cosine, 1.0));
  CHECK(approx_eq(ok_exact.rel_l2, 0.0));
  CHECK(verifier.strikes(1) == 0);

  // Tiny perturbation within default tolerance (cos >= 0.995, rel_l2 <= 0.05) passes.
  auto noisy = ref;
  for (size_t i = 0; i < noisy.size(); ++i) {
    noisy[i] *= (i % 2 == 0) ? 1.01f : 0.99f;
  }
  const auto ok_noisy = verifier.verify(1, ref, noisy);
  CHECK(ok_noisy.passed);
  CHECK(ok_noisy.cosine >= 0.995);
  CHECK(ok_noisy.rel_l2 <= 0.05);
  CHECK(verifier.strikes(1) == 0);

  // Empty vector rejected immediately.
  const auto bad_empty = verifier.verify(2, ref, {});
  CHECK(!bad_empty.passed);
  CHECK(!bad_empty.quarantine_triggered);
  CHECK(verifier.strikes(2) == 1);

  // Size mismatch rejected immediately and hits strike 2 -> quarantine.
  const std::vector<float> wrong_len(32, 0.1f);
  const auto bad_len = verifier.verify(2, ref, wrong_len);
  CHECK(!bad_len.passed);
  CHECK(bad_len.quarantine_triggered);
  CHECK(verifier.strikes(2) == 2);

  // NaN rejected immediately.
  auto with_nan = ref;
  with_nan[5] = std::numeric_limits<float>::quiet_NaN();
  const auto bad_nan = verifier.verify(3, ref, with_nan);
  CHECK(!bad_nan.passed);
  CHECK(!std::isfinite(bad_nan.rel_l2));
  CHECK(verifier.strikes(3) == 1);

  // +Inf and -Inf rejected immediately (in actual and expected).
  auto with_inf = ref;
  with_inf[0] = std::numeric_limits<float>::infinity();
  const auto bad_inf = verifier.verify(3, ref, with_inf);
  CHECK(!bad_inf.passed);
  CHECK(bad_inf.quarantine_triggered);
  CHECK(verifier.strikes(3) == 2);

  auto with_neginf = ref;
  with_neginf[3] = -std::numeric_limits<float>::infinity();
  const auto bad_exp_inf = verifier.verify(4, with_neginf, ref);
  CHECK(!bad_exp_inf.passed);
  CHECK(verifier.strikes(4) == 1);
}

void test_corrupted_scaling_and_strike_reset() {
  oracle::security::CanaryTolerance tol;
  tol.min_cosine = 0.995;
  tol.max_rel_l2 = 0.05;
  tol.max_strikes = 2;
  oracle::security::CanaryVerifier verifier(tol);

  const auto ref = oracle::security::generate_canary_input(99, 64);

  // Pure scaling fails rel_l2 even though cosine == 1.0.
  auto scaled = ref;
  for (float& x : scaled) {
    x *= 1.15f;
  }
  const auto v1 = verifier.verify(10, ref, scaled);
  CHECK(!v1.passed);
  CHECK(!v1.quarantine_triggered);
  CHECK(approx_eq(v1.cosine, 1.0));
  CHECK(v1.rel_l2 > tol.max_rel_l2);
  CHECK(verifier.strikes(10) == 1);

  // Passing a subsequent canary does NOT clear prior strikes.
  const auto ok = verifier.verify(10, ref, ref);
  CHECK(ok.passed);
  CHECK(verifier.strikes(10) == 1);

  // Other nodes remain unaffected.
  CHECK(verifier.strikes(11) == 0);

  // Second corruption triggers quarantine.
  auto flipped = ref;
  for (float& x : flipped) {
    x = -x;
  }
  const auto v2 = verifier.verify(10, ref, flipped);
  CHECK(!v2.passed);
  CHECK(v2.quarantine_triggered);
  CHECK(v2.cosine < tol.min_cosine);
  CHECK(verifier.strikes(10) == 2);

  // Manual reset clears strikes.
  verifier.reset_strikes(10);
  CHECK(verifier.strikes(10) == 0);

  // Single-strike policy quarantines on first failure.
  tol.max_strikes = 1;
  verifier.configure(tol);
  CHECK(verifier.tolerance().max_strikes == 1);
  const auto v3 = verifier.verify(10, ref, flipped);
  CHECK(!v3.passed);
  CHECK(v3.quarantine_triggered);
}

void test_thread_safety() {
  oracle::security::CanaryTolerance tol;
  tol.max_strikes = 1000;
  oracle::security::CanaryVerifier verifier(tol);
  const auto ref = oracle::security::generate_canary_input(5, 32);
  auto bad = ref;
  bad[0] = -bad[0];

  constexpr int kThreads = 4;
  constexpr int kIters = 100;
  std::vector<std::thread> threads;
  threads.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&verifier, &ref, &bad]() {
      for (int i = 0; i < kIters; ++i) {
        CHECK(verifier.verify(42, ref, ref).passed);
        CHECK(!verifier.verify(42, ref, bad).passed);
        (void)verifier.strikes(42);
      }
    });
  }
  for (auto& th : threads) {
    th.join();
  }
  CHECK(verifier.strikes(42) == static_cast<uint32_t>(kThreads * kIters));
}

}  // namespace

int main() {
  test_generate_canary_input();
  test_metrics();
  test_verify_pass_and_rejections();
  test_corrupted_scaling_and_strike_reset();
  test_thread_safety();
  std::puts("test_canary: OK");
  return 0;
}
