#include "oracle/economy/credit_ledger.hpp"

#include "oracle/util/json.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <locale>
#include <sstream>

namespace oracle::economy {

namespace {

constexpr int kLedgerSchemaVersion = 1;

std::string format_double(double v) {
  if (!std::isfinite(v)) {
    v = 0.0;
  }
  if (v == 0.0) {
    v = 0.0;  // avoid "-0"
  }
  std::ostringstream oss;
  oss.imbue(std::locale::classic());
  oss << std::setprecision(17) << v;
  return oss.str();
}

std::string format_errno(const char* op, const std::string& path, int err) {
  return std::string(op) + " failed for '" + path + "': " + std::strerror(err);
}

std::string serialize_policy_json(const PricingPolicy& p) {
  std::string out;
  out.reserve(256);
  out += '{';
  out += "\"small_multiplier\":" + format_double(p.small_multiplier);
  out += ",\"large_multiplier\":" + format_double(p.large_multiplier);
  out += ",\"prefill_discount\":" + format_double(p.prefill_discount);
  out += ",\"starter_grant\":" + format_double(p.starter_grant);
  out += ",\"work_credits_per_layer_token\":" + format_double(p.work_credits_per_layer_token);
  out += ",\"standby_credits_per_minute\":" + format_double(p.standby_credits_per_minute);
  out += ",\"enforce_balance\":";
  out += (p.enforce_balance ? "true" : "false");
  out += '}';
  return out;
}

std::string serialize_account_json(const MemberAccount& a) {
  std::string out;
  out.reserve(192 + a.member_id.size() + a.quarantine_reason.size());
  out += '{';
  out += "\"member_id\":" + json::quote(a.member_id);
  out += ",\"credits\":" + format_double(a.credits);
  out += ",\"earned_total\":" + format_double(a.earned_total);
  out += ",\"spent_total\":" + format_double(a.spent_total);
  out += ",\"joined_verified\":";
  out += (a.joined_verified ? "true" : "false");
  out += ",\"quarantined\":";
  out += (a.quarantined ? "true" : "false");
  out += ",\"quarantine_reason\":" + json::quote(a.quarantine_reason);
  out += '}';
  return out;
}

bool read_non_neg_double(const json::Value& obj, const char* key, double* dst, std::string* err) {
  const json::Value* v = obj.find(key);
  if (!v) {
    return true;
  }
  if (!v->is_number()) {
    *err = std::string("field '") + key + "' must be a number";
    return false;
  }
  const double d = v->number_value();
  if (!std::isfinite(d) || d < 0.0) {
    *err = std::string("field '") + key + "' must be finite and non-negative";
    return false;
  }
  *dst = d;
  return true;
}

bool write_all(int fd, const char* data, size_t len) {
  size_t off = 0;
  while (off < len) {
    const ssize_t n = ::write(fd, data + off, len - off);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      return false;
    }
    off += static_cast<size_t>(n);
  }
  return true;
}

void fsync_parent_dir(const std::string& path) {
  const size_t slash = path.find_last_of('/');
  const std::string dir = (slash == std::string::npos) ? "." : (slash == 0 ? "/" : path.substr(0, slash));
  const int dfd = ::open(dir.c_str(), O_RDONLY);
  if (dfd >= 0) {
    (void)::fsync(dfd);
    (void)::close(dfd);
  }
}

}  // namespace

CreditLedger::CreditLedger(PricingPolicy policy) : policy_(policy) {}

void CreditLedger::configure(const PricingPolicy& policy) {
  std::lock_guard<std::mutex> lock(mu_);
  policy_ = policy;
}

PricingPolicy CreditLedger::config() const {
  std::lock_guard<std::mutex> lock(mu_);
  return policy_;
}

double CreditLedger::tier_multiplier_locked(ModelTier tier) const noexcept {
  switch (tier) {
    case ModelTier::Small:
      return policy_.small_multiplier;
    case ModelTier::Large:
      return policy_.large_multiplier;
  }
  return 0.0;
}

double CreditLedger::estimate_cost_locked(uint32_t prompt_tokens, uint32_t completion_tokens,
                                          ModelTier tier) const noexcept {
  const double mult = tier_multiplier_locked(tier);
  const double effective_tokens =
      static_cast<double>(prompt_tokens) * policy_.prefill_discount +
      static_cast<double>(completion_tokens);
  const double raw = effective_tokens * mult;
  if (!std::isfinite(raw) || raw < 0.0) {
    return raw;
  }
  return raw;
}

Status CreditLedger::grant_verified_join(const std::string& member_id) {
  if (member_id.empty()) {
    return Status::fail(Errc::invalid_argument, "member_id must not be empty");
  }
  std::lock_guard<std::mutex> lock(mu_);
  if (!std::isfinite(policy_.starter_grant) || policy_.starter_grant < 0.0) {
    return Status::fail(Errc::invalid_argument, "starter_grant must be finite and non-negative");
  }
  auto& acct = accounts_[member_id];
  if (acct.member_id.empty()) {
    acct.member_id = member_id;
  }
  if (acct.quarantined) {
    return Status::fail(Errc::protocol, "member is quarantined");
  }
  if (acct.joined_verified) {
    return Status::OK();  // idempotent: grant issued at most once
  }
  acct.joined_verified = true;
  acct.credits += policy_.starter_grant;
  acct.earned_total += policy_.starter_grant;
  return Status::OK();
}

Status CreditLedger::credit_work(const std::string& member_id, uint32_t layers, uint32_t tokens,
                                 ModelTier tier) {
  if (member_id.empty()) {
    return Status::fail(Errc::invalid_argument, "member_id must not be empty");
  }
  std::lock_guard<std::mutex> lock(mu_);
  const auto it = accounts_.find(member_id);
  if (it != accounts_.end() && it->second.quarantined) {
    return Status::fail(Errc::protocol, "member is quarantined");
  }
  const double mult = tier_multiplier_locked(tier);
  const double earned = static_cast<double>(layers) * static_cast<double>(tokens) *
                        policy_.work_credits_per_layer_token * mult;
  if (!std::isfinite(earned) || earned < 0.0) {
    return Status::fail(Errc::invalid_argument, "computed work credits must be finite and non-negative");
  }
  auto& acct = accounts_[member_id];
  if (acct.member_id.empty()) {
    acct.member_id = member_id;
  }
  acct.credits += earned;
  acct.earned_total += earned;
  return Status::OK();
}

Status CreditLedger::credit_standby(const std::string& member_id, double minutes) {
  if (member_id.empty()) {
    return Status::fail(Errc::invalid_argument, "member_id must not be empty");
  }
  if (!std::isfinite(minutes) || minutes < 0.0) {
    return Status::fail(Errc::invalid_argument, "minutes must be finite and non-negative");
  }
  std::lock_guard<std::mutex> lock(mu_);
  const auto it = accounts_.find(member_id);
  if (it != accounts_.end() && it->second.quarantined) {
    return Status::fail(Errc::protocol, "member is quarantined");
  }
  const double earned = minutes * policy_.standby_credits_per_minute;
  if (!std::isfinite(earned) || earned < 0.0) {
    return Status::fail(Errc::invalid_argument, "computed standby credits must be finite and non-negative");
  }
  auto& acct = accounts_[member_id];
  if (acct.member_id.empty()) {
    acct.member_id = member_id;
  }
  acct.credits += earned;
  acct.earned_total += earned;
  return Status::OK();
}

double CreditLedger::estimate_cost(uint32_t prompt_tokens, uint32_t completion_tokens,
                                   ModelTier tier) const {
  std::lock_guard<std::mutex> lock(mu_);
  const double cost = estimate_cost_locked(prompt_tokens, completion_tokens, tier);
  if (!std::isfinite(cost) || cost < 0.0) {
    return 0.0;
  }
  return cost;
}

bool CreditLedger::can_afford(const std::string& member_id, double required_credits) const {
  if (member_id.empty() || !std::isfinite(required_credits) || required_credits < 0.0) {
    return false;
  }
  std::lock_guard<std::mutex> lock(mu_);
  const auto it = accounts_.find(member_id);
  if (it != accounts_.end() && it->second.quarantined) {
    return false;
  }
  if (!policy_.enforce_balance) {
    return true;
  }
  const double bal = (it == accounts_.end()) ? 0.0 : it->second.credits;
  return bal >= required_credits;
}

Status CreditLedger::charge(const std::string& member_id, uint32_t prompt_tokens,
                            uint32_t completion_tokens, ModelTier tier, double* charged_out,
                            double* remaining_out) {
  if (charged_out) {
    *charged_out = 0.0;
  }
  if (remaining_out) {
    *remaining_out = 0.0;
  }
  if (member_id.empty()) {
    return Status::fail(Errc::invalid_argument, "member_id must not be empty");
  }

  std::lock_guard<std::mutex> lock(mu_);
  const auto it = accounts_.find(member_id);
  if (it != accounts_.end() && it->second.quarantined) {
    return Status::fail(Errc::protocol, "member is quarantined");
  }

  const double cost = estimate_cost_locked(prompt_tokens, completion_tokens, tier);
  if (!std::isfinite(cost) || cost < 0.0) {
    return Status::fail(Errc::invalid_argument, "computed cost must be finite and non-negative");
  }

  const double cur_bal = (it == accounts_.end()) ? 0.0 : it->second.credits;
  if (policy_.enforce_balance && cur_bal < cost) {
    if (remaining_out) {
      *remaining_out = cur_bal;
    }
    return Status::fail(Errc::pressure, "insufficient credits");
  }

  auto& acct = accounts_[member_id];
  if (acct.member_id.empty()) {
    acct.member_id = member_id;
  }
  acct.credits = std::max(0.0, acct.credits - cost);
  acct.spent_total += cost;
  if (charged_out) {
    *charged_out = cost;
  }
  if (remaining_out) {
    *remaining_out = acct.credits;
  }
  return Status::OK();
}

Status CreditLedger::forfeit_and_quarantine(const std::string& member_id,
                                            const std::string& reason) {
  if (member_id.empty()) {
    return Status::fail(Errc::invalid_argument, "member_id must not be empty");
  }
  std::lock_guard<std::mutex> lock(mu_);
  auto& acct = accounts_[member_id];
  acct.member_id = member_id;
  acct.credits = 0.0;
  acct.quarantined = true;
  acct.quarantine_reason = reason;
  return Status::OK();
}

double CreditLedger::balance(const std::string& member_id) const {
  std::lock_guard<std::mutex> lock(mu_);
  const auto it = accounts_.find(member_id);
  return (it == accounts_.end()) ? 0.0 : it->second.credits;
}

bool CreditLedger::is_quarantined(const std::string& member_id) const {
  std::lock_guard<std::mutex> lock(mu_);
  const auto it = accounts_.find(member_id);
  return (it != accounts_.end()) && it->second.quarantined;
}

MemberAccount CreditLedger::account(const std::string& member_id) const {
  std::lock_guard<std::mutex> lock(mu_);
  const auto it = accounts_.find(member_id);
  if (it != accounts_.end()) {
    return it->second;
  }
  MemberAccount empty;
  empty.member_id = member_id;
  return empty;
}

Status CreditLedger::save(const std::string& path) const {
  if (path.empty()) {
    return Status::fail(Errc::invalid_argument, "ledger path must not be empty");
  }

  std::string payload;
  {
    std::lock_guard<std::mutex> lock(mu_);
    payload.reserve(512 + accounts_.size() * 192);
    payload += "{\"version\":";
    payload += std::to_string(kLedgerSchemaVersion);
    payload += ",\"policy\":";
    payload += serialize_policy_json(policy_);
    payload += ",\"accounts\":{";
    bool first = true;
    for (const auto& [id, acct] : accounts_) {
      if (!first) {
        payload += ',';
      }
      first = false;
      payload += json::quote(id);
      payload += ':';
      payload += serialize_account_json(acct);
    }
    payload += "}}\n";
  }

  const std::string tmp_path = path + ".tmp";
  const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
  if (fd < 0) {
    return Status::fail(Errc::io, format_errno("open", tmp_path, errno));
  }

  if (!write_all(fd, payload.data(), payload.size())) {
    const int err = errno;
    (void)::close(fd);
    (void)::unlink(tmp_path.c_str());
    return Status::fail(Errc::io, format_errno("write", tmp_path, err));
  }
  if (::fsync(fd) != 0) {
    const int err = errno;
    (void)::close(fd);
    (void)::unlink(tmp_path.c_str());
    return Status::fail(Errc::io, format_errno("fsync", tmp_path, err));
  }
  if (::close(fd) != 0) {
    const int err = errno;
    (void)::unlink(tmp_path.c_str());
    return Status::fail(Errc::io, format_errno("close", tmp_path, err));
  }
  if (::rename(tmp_path.c_str(), path.c_str()) != 0) {
    const int err = errno;
    (void)::unlink(tmp_path.c_str());
    return Status::fail(Errc::io, format_errno("rename", path, err));
  }
  fsync_parent_dir(path);
  return Status::OK();
}

Status CreditLedger::load(const std::string& path) {
  if (path.empty()) {
    return Status::fail(Errc::invalid_argument, "ledger path must not be empty");
  }

  std::ifstream in(path, std::ios::binary);
  if (!in.is_open()) {
    const int err = errno;
    return Status::fail(err == ENOENT ? Errc::not_found : Errc::io,
                        format_errno("open", path, err));
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  if (!in.good() && !in.eof()) {
    return Status::fail(Errc::io, "failed to read ledger file '" + path + "'");
  }

  const json::ParseResult parsed = json::parse(ss.str());
  if (!parsed.ok) {
    return Status::fail(Errc::protocol, "failed to parse ledger JSON: " + parsed.error);
  }
  if (!parsed.value.is_object()) {
    return Status::fail(Errc::protocol, "ledger root must be a JSON object");
  }

  if (const auto* ver = parsed.value.find("version")) {
    if (!ver->is_number() || static_cast<int>(ver->number_value()) != kLedgerSchemaVersion) {
      return Status::fail(Errc::protocol, "unsupported ledger schema version");
    }
  }

  PricingPolicy next_policy{};
  {
    std::lock_guard<std::mutex> lock(mu_);
    next_policy = policy_;
  }
  if (const auto* pol = parsed.value.find("policy")) {
    if (!pol->is_object()) {
      return Status::fail(Errc::protocol, "ledger field 'policy' must be an object");
    }
    std::string err;
    if (!read_non_neg_double(*pol, "small_multiplier", &next_policy.small_multiplier, &err) ||
        !read_non_neg_double(*pol, "large_multiplier", &next_policy.large_multiplier, &err) ||
        !read_non_neg_double(*pol, "prefill_discount", &next_policy.prefill_discount, &err) ||
        !read_non_neg_double(*pol, "starter_grant", &next_policy.starter_grant, &err) ||
        !read_non_neg_double(*pol, "work_credits_per_layer_token",
                             &next_policy.work_credits_per_layer_token, &err) ||
        !read_non_neg_double(*pol, "standby_credits_per_minute",
                             &next_policy.standby_credits_per_minute, &err)) {
      return Status::fail(Errc::protocol, err);
    }
    if (const auto* enf = pol->find("enforce_balance")) {
      if (!enf->is_bool()) {
        return Status::fail(Errc::protocol, "field 'enforce_balance' must be a boolean");
      }
      next_policy.enforce_balance = enf->bool_value();
    }
  }

  const auto* accts = parsed.value.find("accounts");
  if (!accts || !accts->is_object()) {
    return Status::fail(Errc::protocol, "ledger field 'accounts' must be an object");
  }

  std::unordered_map<std::string, MemberAccount> next_accounts;
  for (const auto& [key, val] : accts->as_object()) {
    if (key.empty() || !val.is_object()) {
      return Status::fail(Errc::protocol, "invalid ledger account entry");
    }
    MemberAccount acct;
    acct.member_id = val.str("member_id", key);
    if (acct.member_id.empty()) {
      acct.member_id = key;
    }
    std::string err;
    if (!read_non_neg_double(val, "credits", &acct.credits, &err) ||
        !read_non_neg_double(val, "earned_total", &acct.earned_total, &err) ||
        !read_non_neg_double(val, "spent_total", &acct.spent_total, &err)) {
      return Status::fail(Errc::protocol, err);
    }
    acct.joined_verified = val.boolean("joined_verified", false);
    acct.quarantined = val.boolean("quarantined", false);
    acct.quarantine_reason = val.str("quarantine_reason", {});
    next_accounts.emplace(acct.member_id, std::move(acct));
  }

  std::lock_guard<std::mutex> lock(mu_);
  policy_ = next_policy;
  accounts_ = std::move(next_accounts);
  return Status::OK();
}

std::string CreditLedger::to_json(const std::string& member_id) const {
  return serialize_account_json(account(member_id));
}

std::string CreditLedger::summary_json() const {
  std::lock_guard<std::mutex> lock(mu_);
  size_t quarantined_count = 0;
  double total_credits = 0.0;
  double total_earned = 0.0;
  double total_spent = 0.0;
  for (const auto& [id, acct] : accounts_) {
    (void)id;
    if (acct.quarantined) {
      ++quarantined_count;
    }
    total_credits += acct.credits;
    total_earned += acct.earned_total;
    total_spent += acct.spent_total;
  }

  std::string out;
  out.reserve(512);
  out += '{';
  out += "\"member_count\":" + std::to_string(accounts_.size());
  out += ",\"quarantined_count\":" + std::to_string(quarantined_count);
  out += ",\"total_credits\":" + format_double(total_credits);
  out += ",\"total_earned\":" + format_double(total_earned);
  out += ",\"total_spent\":" + format_double(total_spent);
  out += ",\"policy\":" + serialize_policy_json(policy_);
  out += '}';
  return out;
}

}  // namespace oracle::economy
