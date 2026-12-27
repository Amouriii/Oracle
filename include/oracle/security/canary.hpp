#pragma once

// Probabilistic canary spot-checking and join-probe verification.
//
// Rejects empty, mismatched, or non-finite (NaN/Inf) activations immediately,
// evaluates cosine similarity and relative L2 error against a trusted reference
// in double precision, and tracks per-node strikes until quarantine triggers.

#include "oracle/types.hpp"

#include <cstdint>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace oracle::security {

// Generates a deterministic, finite, unit-L2-norm canary input vector of length dim.
[[nodiscard]] std::vector<float> generate_canary_input(uint64_t seed, uint32_t dim);

// Cosine similarity computed in double precision. Returns 0.0 for empty,
// mismatched, non-finite, or zero-norm inputs.
[[nodiscard]] double cosine_similarity(std::span<const float> a, std::span<const float> b);

// Relative L2 error ||ref - got||_2 / ||ref||_2 in double precision.
// Returns +inf for empty, mismatched, non-finite, or zero-ref/non-zero-got inputs.
[[nodiscard]] double relative_l2_error(std::span<const float> ref, std::span<const float> got);

struct CanaryTolerance {
  double min_cosine{0.995};
  double max_rel_l2{0.05};
  uint32_t max_strikes{2};
};

struct CanaryVerdict {
  bool passed{false};
  double cosine{0.0};
  double rel_l2{0.0};
  bool quarantine_triggered{false};
  std::string reason;
};

class CanaryVerifier {
 public:
  CanaryVerifier() = default;
  explicit CanaryVerifier(CanaryTolerance tol);

  void configure(CanaryTolerance tol);
  [[nodiscard]] CanaryTolerance tolerance() const;

  // Verifies a node's output activation against the trusted reference.
  // Passing checks do NOT automatically clear prior strikes; call reset_strikes().
  CanaryVerdict verify(NodeId node, std::span<const float> expected,
                       std::span<const float> actual);

  [[nodiscard]] uint32_t strikes(NodeId node) const;
  void reset_strikes(NodeId node);

 private:
  CanaryVerdict record_failure_locked(NodeId node, double cosine, double rel_l2,
                                      std::string reason);

  mutable std::mutex mu_;
  CanaryTolerance tol_{};
  std::unordered_map<NodeId, uint32_t> strikes_;
};

}  // namespace oracle::security
