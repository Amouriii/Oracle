#pragma once

// Mandatory TLS 1.3 mutual-authentication (mTLS) transport security layer.
//
// Backed by OpenSSL 3 (no hand-rolled cryptography).  Every inter-node link
// (WAN, LAN, Thunderbolt 3, and localhost loopback) must present valid TLS 1.3
// client and server certificates signed by the pinned cluster CA.

#include "oracle/types.hpp"

#include <openssl/ssl.h>

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace oracle::security {

struct TlsConfig {
  std::string ca_cert_path;
  std::string cert_path;
  std::string key_path;
  // Optional SHA-256 hex digest (64 hex chars, colons/spaces ignored) pinning
  // either the peer leaf certificate or a CA certificate in its verified chain.
  std::string ca_fingerprint_sha256;

  [[nodiscard]] bool complete() const noexcept {
    return !ca_cert_path.empty() && !cert_path.empty() && !key_path.empty();
  }
};

struct GeneratedPki {
  std::string ca_cert_path;
  std::string ca_key_path;
  std::string ca_fingerprint_sha256;
  std::vector<std::string> cert_paths;
  std::vector<std::string> key_paths;
};

// Securely clears sensitive buffers in host memory (calls OPENSSL_cleanse).
void secure_zero(void* ptr, size_t n) noexcept;

// Normalizes a SHA-256 fingerprint (strips ':' and spaces, lowercases hex).
std::string normalize_fingerprint(std::string_view fp);

// RAII wrapper around an OpenSSL 3 SSL_CTX configured strictly for TLS 1.3 mTLS.
class TlsContext {
 public:
  TlsContext() = default;
  ~TlsContext();
  TlsContext(const TlsContext&) = delete;
  TlsContext& operator=(const TlsContext&) = delete;
  TlsContext(TlsContext&& o) noexcept;
  TlsContext& operator=(TlsContext&& o) noexcept;

  static Status create_server(const TlsConfig& cfg, TlsContext* out);
  static Status create_client(const TlsConfig& cfg, TlsContext* out);

  [[nodiscard]] SSL_CTX* get() const noexcept { return ctx_; }
  [[nodiscard]] explicit operator bool() const noexcept { return ctx_ != nullptr; }

 private:
  static Status create_common(const TlsConfig& cfg, bool is_server, TlsContext* out);
  void reset() noexcept;

  SSL_CTX* ctx_{nullptr};
};

// Enforces TLS 1.3, X509_V_OK verification, and optional SHA-256 pin matching
// against the peer certificate or any certificate in its verified chain.
Status verify_peer_pin(SSL* ssl, std::string_view expected_sha256_hex);

// Computes the lowercase SHA-256 hex digest of an X509 certificate file.
Status cert_sha256_file(const std::string& cert_path, std::string* hex_out);

// Generates an ephemeral Ed25519 CA + CA-signed node certificates in `dir`
// (private keys chmod 0600) for tests, local meshes, and benchmarks.
Status generate_ephemeral_pki(const std::string& dir, const std::vector<std::string>& node_names,
                              GeneratedPki* out);

}  // namespace oracle::security
