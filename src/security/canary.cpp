#include "oracle/security/canary.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace oracle::security {

namespace {

// Deterministic SplitMix64 generator (portable across platforms and stdlibs).
uint64_t splitmix64_next(uint64_t* state) noexcept {
  uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

bool all_finite(std::span<const float> v) noexcept {
  for (float x : v) {
    if (!std::isfinite(x)) {
      return false;
    }
  }
  return true;
}

}  // namespace

std::vector<float> generate_canary_input(uint64_t seed, uint32_t dim) {
  std::vector<float> out(dim, 0.0f);
  if (dim == 0) {
    return out;
  }

  uint64_t state = seed;
  double norm_sq = 0.0;
  for (uint32_t i = 0; i < dim; ++i) {
    const uint64_t r = splitmix64_next(&state);
    // Map top 53 bits uniformly into [-1.0, 1.0].
    const double u01 = static_cast<double>(r >> 11) * (1.0 / 9007199254740992.0);
    const double val = u01 * 2.0 - 1.0;
    out[i] = static_cast<float>(val);
    norm_sq += static_cast<double>(out[i]) * static_cast<double>(out[i]);
  }

  const double norm = std::sqrt(norm_sq);
  if (norm == 0.0 || !std::isfinite(norm)) {
    std::fill(out.begin(), out.end(), 0.0f);
    out[0] = 1.0f;
    return out;
  }
  const double inv_norm = 1.0 / norm;
  for (float& x : out) {
    x = static_cast<float>(static_cast<double>(x) * inv_norm);
  }
  return out;
}

double cosine_similarity(std::span<const float> a, std::span<const float> b) {
  if (a.empty() || a.size() != b.size()) {
    return 0.0;
  }
  double dot = 0.0;
  double norm_a_sq = 0.0;
  double norm_b_sq = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double x = static_cast<double>(a[i]);
    const double y = static_cast<double>(b[i]);
    if (!std::isfinite(x) || !std::isfinite(y)) {
      return 0.0;
    }
    dot += x * y;
    norm_a_sq += x * x;
    norm_b_sq += y * y;
  }
  const double denom = std::sqrt(norm_a_sq) * std::sqrt(norm_b_sq);
  if (denom == 0.0 || !std::isfinite(denom) || !std::isfinite(dot)) {
    return 0.0;
  }
  return dot / denom;
}

double relative_l2_error(std::span<const float> ref, std::span<const float> got) {
  constexpr double kInf = std::numeric_limits<double>::infinity();
  if (ref.empty() || ref.size() != got.size()) {
    return kInf;
  }
  double diff_sq = 0.0;
  double ref_sq = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double r = static_cast<double>(ref[i]);
    const double g = static_cast<double>(got[i]);
    if (!std::isfinite(r) || !std::isfinite(g)) {
      return kInf;
    }
    const double d = r - g;
    diff_sq += d * d;
    ref_sq += r * r;
  }
  const double ref_norm = std::sqrt(ref_sq);
  const double diff_norm = std::sqrt(diff_sq);
  if (!std::isfinite(ref_norm) || !std::isfinite(diff_norm)) {
    return kInf;
  }
  if (ref_norm == 0.0) {
    return diff_norm == 0.0 ? 0.0 : kInf;
  }
  return diff_norm / ref_norm;
}

CanaryVerifier::CanaryVerifier(CanaryTolerance tol) : tol_(tol) {}

void CanaryVerifier::configure(CanaryTolerance tol) {
  std::lock_guard<std::mutex> lock(mu_);
  tol_ = tol;
}

CanaryTolerance CanaryVerifier::tolerance() const {
  std::lock_guard<std::mutex> lock(mu_);
  return tol_;
}

CanaryVerdict CanaryVerifier::record_failure_locked(NodeId node, double cosine, double rel_l2,
                                                    std::string reason) {
  const uint32_t count = ++strikes_[node];
  CanaryVerdict verdict;
  verdict.passed = false;
  verdict.cosine = cosine;
  verdict.rel_l2 = rel_l2;
  verdict.quarantine_triggered = (count >= tol_.max_strikes);
  verdict.reason = std::move(reason);
  return verdict;
}

CanaryVerdict CanaryVerifier::verify(NodeId node, std::span<const float> expected,
                                     std::span<const float> actual) {
  constexpr double kInf = std::numeric_limits<double>::infinity();
  std::lock_guard<std::mutex> lock(mu_);

  if (expected.empty() || actual.empty()) {
    return record_failure_locked(node, 0.0, kInf, "empty canary vector");
  }
  if (expected.size() != actual.size()) {
    return record_failure_locked(node, 0.0, kInf, "canary vector size mismatch");
  }
  if (!all_finite(expected)) {
    return record_failure_locked(node, 0.0, kInf, "non-finite value in expected canary vector");
  }
  if (!all_finite(actual)) {
    return record_failure_locked(node, 0.0, kInf, "non-finite value in actual canary vector");
  }

  const double cosine = cosine_similarity(expected, actual);
  const double rel_l2 = relative_l2_error(expected, actual);
  if (!std::isfinite(cosine) || !std::isfinite(rel_l2)) {
    return record_failure_locked(node, 0.0, kInf, "non-finite canary error metric");
  }

  const bool cos_ok = cosine >= tol_.min_cosine;
  const bool l2_ok = rel_l2 <= tol_.max_rel_l2;
  if (cos_ok && l2_ok) {
    CanaryVerdict verdict;
    verdict.passed = true;
    verdict.cosine = cosine;
    verdict.rel_l2 = rel_l2;
    verdict.quarantine_triggered = false;
    verdict.reason = "ok";
    return verdict;
  }

  std::string reason;
  if (!cos_ok && !l2_ok) {
    reason = "cosine similarity below tolerance and relative L2 error above tolerance";
  } else if (!cos_ok) {
    reason = "cosine similarity below tolerance";
  } else {
    reason = "relative L2 error above tolerance";
  }
  return record_failure_locked(node, cosine, rel_l2, std::move(reason));
}

uint32_t CanaryVerifier::strikes(NodeId node) const {
  std::lock_guard<std::mutex> lock(mu_);
  const auto it = strikes_.find(node);
  return (it == strikes_.end()) ? 0u : it->second;
}

void CanaryVerifier::reset_strikes(NodeId node) {
  std::lock_guard<std::mutex> lock(mu_);
  strikes_.erase(node);
}

}  // namespace oracle::security
