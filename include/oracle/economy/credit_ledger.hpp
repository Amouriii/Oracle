#pragma once

// Persistent, thread-safe hybrid credit ledger for Oracle pools.
//
// Verified members receive an idempotent starter grant, continuously earn
// credits from verified forward-pass work and standby availability, and are
// charged on a compute-weighted schedule:
//   cost = (prompt_tokens * prefill_discount + completion_tokens) * tier_multiplier
//
// Persistence uses atomic write-temp-fsync-rename so a crash mid-write never
// corrupts the coordinator's ledger state.

#include "oracle/types.hpp"

#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>

namespace oracle::economy {

enum class ModelTier { Small, Large };

[[nodiscard]] inline const char* model_tier_name(ModelTier tier) noexcept {
  switch (tier) {
    case ModelTier::Small:
      return "small";
    case ModelTier::Large:
      return "large";
  }
  return "unknown";
}

struct PricingPolicy {
  double small_multiplier{1.0};
  double large_multiplier{20.0};
  double prefill_discount{0.25};
  double starter_grant{1000.0};
  double work_credits_per_layer_token{0.25};
  double standby_credits_per_minute{2.0};
  bool enforce_balance{false};
};

struct MemberAccount {
  std::string member_id;
  double credits{0.0};
  double earned_total{0.0};
  double spent_total{0.0};
  bool joined_verified{false};
  bool quarantined{false};
  std::string quarantine_reason;
};

class CreditLedger {
 public:
  CreditLedger() = default;
  explicit CreditLedger(PricingPolicy policy);

  void configure(const PricingPolicy& policy);
  [[nodiscard]] PricingPolicy config() const;

  // Idempotent starter grant awarded once a joining member passes verification.
  Status grant_verified_join(const std::string& member_id);

  // Credits earned for verified forward-pass work:
  //   layers * tokens * work_credits_per_layer_token * tier_multiplier
  Status credit_work(const std::string& member_id, uint32_t layers, uint32_t tokens,
                     ModelTier tier);

  // Passive standby stipend for keeping an assigned shard loaded and healthy.
  Status credit_standby(const std::string& member_id, double minutes);

  // Computes request credit cost without mutating any account.
  [[nodiscard]] double estimate_cost(uint32_t prompt_tokens, uint32_t completion_tokens,
                                     ModelTier tier) const;

  // Returns false for quarantined members or (when enforce_balance is true)
  // when the member's balance is below required_credits.
  [[nodiscard]] bool can_afford(const std::string& member_id, double required_credits) const;

  // Charges a request against member_id. Fails with Errc::pressure when
  // enforce_balance is true and balance < cost, and fails with Errc::protocol
  // if the member is quarantined.
  Status charge(const std::string& member_id, uint32_t prompt_tokens, uint32_t completion_tokens,
                ModelTier tier, double* charged_out = nullptr, double* remaining_out = nullptr);

  // Forfeits all accumulated credits and marks the member quarantined.
  Status forfeit_and_quarantine(const std::string& member_id, const std::string& reason);

  [[nodiscard]] double balance(const std::string& member_id) const;
  [[nodiscard]] bool is_quarantined(const std::string& member_id) const;
  [[nodiscard]] MemberAccount account(const std::string& member_id) const;

  // Atomic persistence: writes <path>.tmp (mode 0600), fsyncs, closes, renames.
  Status save(const std::string& path) const;
  // Parses persisted JSON via oracle::json::parse; swaps state only on success.
  Status load(const std::string& path);

  [[nodiscard]] std::string to_json(const std::string& member_id) const;
  [[nodiscard]] std::string summary_json() const;

 private:
  [[nodiscard]] double tier_multiplier_locked(ModelTier tier) const noexcept;
  [[nodiscard]] double estimate_cost_locked(uint32_t prompt_tokens, uint32_t completion_tokens,
                                            ModelTier tier) const noexcept;

  mutable std::mutex mu_;
  PricingPolicy policy_{};
  std::unordered_map<std::string, MemberAccount> accounts_;
};

}  // namespace oracle::economy
