#include "oracle/security/tls.hpp"

#include <openssl/crypto.h>
#include <openssl/err.h>
#include <openssl/evp.h>
#include <openssl/pem.h>
#include <openssl/x509.h>
#include <openssl/x509v3.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <sys/stat.h>

namespace oracle::security {
namespace {

using EvpPkeyPtr = std::unique_ptr<EVP_PKEY, decltype(&EVP_PKEY_free)>;
using X509Ptr = std::unique_ptr<X509, decltype(&X509_free)>;
using BioPtr = std::unique_ptr<BIO, decltype(&BIO_free)>;
using X509ExtPtr = std::unique_ptr<X509_EXTENSION, decltype(&X509_EXTENSION_free)>;
using X509NamePtr = std::unique_ptr<X509_NAME, decltype(&X509_NAME_free)>;

std::string openssl_last_error() {
  std::string out;
  unsigned long err = 0;
  while ((err = ERR_get_error()) != 0) {
    char buf[256]{};
    ERR_error_string_n(err, buf, sizeof(buf));
    if (!out.empty()) {
      out += "; ";
    }
    out += buf;
  }
  return out.empty() ? "unknown OpenSSL error" : out;
}

std::string hex_encode(const unsigned char* data, size_t n) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out(n * 2, '0');
  for (size_t i = 0; i < n; ++i) {
    out[i * 2] = kHex[data[i] >> 4];
    out[i * 2 + 1] = kHex[data[i] & 0x0Fu];
  }
  return out;
}

bool ct_equals(std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size()) {
    return false;
  }
  return CRYPTO_memcmp(a.data(), b.data(), a.size()) == 0;
}

std::string x509_sha256_hex(const X509* cert) {
  if (!cert) {
    return {};
  }
  std::array<unsigned char, EVP_MAX_MD_SIZE> md{};
  unsigned int md_len = 0;
  if (X509_digest(cert, EVP_sha256(), md.data(), &md_len) != 1 || md_len != 32) {
    return {};
  }
  return hex_encode(md.data(), 32);
}

bool write_cert_file(const std::string& path, X509* cert) {
  BioPtr bio(BIO_new_file(path.c_str(), "wb"), BIO_free);
  if (!bio) {
    return false;
  }
  return PEM_write_bio_X509(bio.get(), cert) == 1;
}

bool write_key_file(const std::string& path, EVP_PKEY* pkey) {
  BioPtr bio(BIO_new_file(path.c_str(), "wb"), BIO_free);
  if (!bio) {
    return false;
  }
  const bool ok = PEM_write_bio_PrivateKey(bio.get(), pkey, nullptr, nullptr, 0, nullptr, nullptr) == 1;
  if (ok) {
    ::chmod(path.c_str(), 0600);
  }
  return ok;
}

bool add_extension(X509* cert, X509* issuer, int nid, const char* value) {
  X509V3_CTX ctx{};
  X509V3_set_ctx_nodb(&ctx);
  X509V3_set_ctx(&ctx, issuer, cert, nullptr, nullptr, 0);
  X509ExtPtr ext(X509V3_EXT_conf_nid(nullptr, &ctx, nid, value), X509_EXTENSION_free);
  if (!ext) {
    return false;
  }
  return X509_add_ext(cert, ext.get(), -1) == 1;
}

Status make_cert(EVP_PKEY* subject_key, const std::string& cn, X509* issuer_cert, EVP_PKEY* issuer_key,
                 long serial, bool is_ca, X509Ptr* out) {
  X509Ptr cert(X509_new(), X509_free);
  if (!cert) {
    return Status::fail(Errc::oom, "X509_new failed");
  }
  if (X509_set_version(cert.get(), 2) != 1) {
    return Status::fail(Errc::protocol, "X509_set_version failed: " + openssl_last_error());
  }
  ASN1_INTEGER_set(X509_get_serialNumber(cert.get()), serial);
  X509_gmtime_adj(X509_getm_notBefore(cert.get()), -60);
  X509_gmtime_adj(X509_getm_notAfter(cert.get()), 60L * 60L * 24L * 365L);
  if (X509_set_pubkey(cert.get(), subject_key) != 1) {
    return Status::fail(Errc::protocol, "X509_set_pubkey failed: " + openssl_last_error());
  }

  X509NamePtr name(X509_NAME_new(), X509_NAME_free);
  if (!name ||
      X509_NAME_add_entry_by_txt(name.get(), "CN", MBSTRING_ASC,
                                 reinterpret_cast<const unsigned char*>(cn.c_str()), -1, -1,
                                 0) != 1 ||
      X509_set_subject_name(cert.get(), name.get()) != 1) {
    return Status::fail(Errc::protocol, "X509_set_subject_name failed: " + openssl_last_error());
  }
  X509* eff_issuer = issuer_cert ? issuer_cert : cert.get();
  if (X509_set_issuer_name(cert.get(), X509_get_subject_name(eff_issuer)) != 1) {
    return Status::fail(Errc::protocol, "X509_set_issuer_name failed: " + openssl_last_error());
  }

  if (is_ca) {
    if (!add_extension(cert.get(), eff_issuer, NID_basic_constraints, "critical,CA:TRUE") ||
        !add_extension(cert.get(), eff_issuer, NID_key_usage, "critical,keyCertSign,cRLSign") ||
        !add_extension(cert.get(), eff_issuer, NID_subject_key_identifier, "hash")) {
      return Status::fail(Errc::protocol, "failed to add CA extensions: " + openssl_last_error());
    }
  } else {
    if (!add_extension(cert.get(), eff_issuer, NID_basic_constraints, "CA:FALSE") ||
        !add_extension(cert.get(), eff_issuer, NID_key_usage, "critical,digitalSignature") ||
        !add_extension(cert.get(), eff_issuer, NID_ext_key_usage, "serverAuth,clientAuth") ||
        !add_extension(cert.get(), eff_issuer, NID_subject_alt_name,
                       "DNS:localhost,IP:127.0.0.1")) {
      return Status::fail(Errc::protocol, "failed to add leaf extensions: " + openssl_last_error());
    }
  }

  // Ed25519 signs with digest = nullptr (PureEdDSA).
  if (X509_sign(cert.get(), issuer_key, nullptr) <= 0) {
    return Status::fail(Errc::protocol, "X509_sign failed: " + openssl_last_error());
  }
  *out = std::move(cert);
  return Status::OK();
}

}  // namespace

void secure_zero(void* ptr, size_t n) noexcept {
  if (ptr && n > 0) {
    OPENSSL_cleanse(ptr, n);
  }
}

std::string normalize_fingerprint(std::string_view fp) {
  std::string out;
  out.reserve(fp.size());
  for (char c : fp) {
    if (c == ':' || c == ' ' || c == '\t' || c == '\r' || c == '\n') {
      continue;
    }
    out += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return out;
}

TlsContext::~TlsContext() { reset(); }

TlsContext::TlsContext(TlsContext&& o) noexcept : ctx_(o.ctx_) { o.ctx_ = nullptr; }

TlsContext& TlsContext::operator=(TlsContext&& o) noexcept {
  if (this != &o) {
    reset();
    ctx_ = o.ctx_;
    o.ctx_ = nullptr;
  }
  return *this;
}

void TlsContext::reset() noexcept {
  if (ctx_) {
    SSL_CTX_free(ctx_);
    ctx_ = nullptr;
  }
}

Status TlsContext::create_common(const TlsConfig& cfg, bool is_server, TlsContext* out) {
  if (!out) {
    return Status::fail(Errc::invalid_argument, "tls: null context out");
  }
  if (!cfg.complete()) {
    return Status::fail(
        Errc::invalid_argument,
        "TLS 1.3 mTLS credentials are required on all inter-node links (ca_cert, cert, key); "
        "plaintext fallback is disabled");
  }
  ERR_clear_error();
  const SSL_METHOD* method = is_server ? TLS_server_method() : TLS_client_method();
  SSL_CTX* ctx = SSL_CTX_new(method);
  if (!ctx) {
    return Status::fail(Errc::io, "SSL_CTX_new failed: " + openssl_last_error());
  }
  TlsContext holder;
  holder.ctx_ = ctx;

  // Strictly enforce TLS 1.3 only (no downgrade to 1.2 or earlier).
  if (SSL_CTX_set_min_proto_version(ctx, TLS1_3_VERSION) != 1 ||
      SSL_CTX_set_max_proto_version(ctx, TLS1_3_VERSION) != 1) {
    return Status::fail(Errc::protocol, "failed to enforce TLS 1.3: " + openssl_last_error());
  }
  SSL_CTX_set_mode(ctx, SSL_MODE_ENABLE_PARTIAL_WRITE | SSL_MODE_ACCEPT_MOVING_WRITE_BUFFER);

  if (SSL_CTX_load_verify_locations(ctx, cfg.ca_cert_path.c_str(), nullptr) != 1) {
    return Status::fail(Errc::invalid_argument,
                        "failed to load TLS CA cert '" + cfg.ca_cert_path + "': " + openssl_last_error());
  }
  if (SSL_CTX_use_certificate_chain_file(ctx, cfg.cert_path.c_str()) != 1) {
    return Status::fail(Errc::invalid_argument,
                        "failed to load TLS cert '" + cfg.cert_path + "': " + openssl_last_error());
  }
  if (SSL_CTX_use_PrivateKey_file(ctx, cfg.key_path.c_str(), SSL_FILETYPE_PEM) != 1) {
    return Status::fail(Errc::invalid_argument,
                        "failed to load TLS private key '" + cfg.key_path + "': " + openssl_last_error());
  }
  if (SSL_CTX_check_private_key(ctx) != 1) {
    return Status::fail(Errc::invalid_argument,
                        "TLS private key does not match certificate: " + openssl_last_error());
  }

  const int verify_mode =
      is_server ? (SSL_VERIFY_PEER | SSL_VERIFY_FAIL_IF_NO_PEER_CERT) : SSL_VERIFY_PEER;
  SSL_CTX_set_verify(ctx, verify_mode, nullptr);
  SSL_CTX_set_verify_depth(ctx, 4);

  *out = std::move(holder);
  return Status::OK();
}

Status TlsContext::create_server(const TlsConfig& cfg, TlsContext* out) {
  return create_common(cfg, true, out);
}

Status TlsContext::create_client(const TlsConfig& cfg, TlsContext* out) {
  return create_common(cfg, false, out);
}

Status verify_peer_pin(SSL* ssl, std::string_view expected_sha256_hex) {
  if (!ssl) {
    return Status::fail(Errc::invalid_argument, "tls: null SSL handle");
  }
  const int ver = SSL_version(ssl);
  if (ver < TLS1_3_VERSION) {
    return Status::fail(Errc::protocol, "tls: negotiated protocol below TLS 1.3");
  }
  const long vr = SSL_get_verify_result(ssl);
  if (vr != X509_V_OK) {
    return Status::fail(Errc::protocol,
                        std::string("tls: peer certificate verification failed: ") +
                            X509_verify_cert_error_string(vr));
  }
  X509* leaf = SSL_get1_peer_certificate(ssl);
  if (!leaf) {
    return Status::fail(Errc::protocol, "tls: peer did not present a certificate");
  }
  X509Ptr leaf_guard(leaf, X509_free);

  const std::string want = normalize_fingerprint(expected_sha256_hex);
  if (want.empty()) {
    return Status::OK();
  }
  if (want.size() != 64) {
    return Status::fail(Errc::invalid_argument, "tls: ca_fingerprint_sha256 must be 64 hex chars");
  }

  const std::string leaf_fp = x509_sha256_hex(leaf);
  if (!leaf_fp.empty() && ct_equals(leaf_fp, want)) {
    return Status::OK();
  }

  STACK_OF(X509)* chain = SSL_get0_verified_chain(ssl);
  if (chain) {
    const int n = sk_X509_num(chain);
    for (int i = 0; i < n; ++i) {
      X509* c = sk_X509_value(chain, i);
      const std::string fp = x509_sha256_hex(c);
      if (!fp.empty() && ct_equals(fp, want)) {
        return Status::OK();
      }
    }
  }
  return Status::fail(Errc::protocol, "tls: peer certificate/CA SHA-256 fingerprint does not match pin");
}

Status cert_sha256_file(const std::string& cert_path, std::string* hex_out) {
  if (!hex_out) {
    return Status::fail(Errc::invalid_argument, "null hex_out");
  }
  BioPtr bio(BIO_new_file(cert_path.c_str(), "rb"), BIO_free);
  if (!bio) {
    return Status::fail(Errc::not_found, "cannot open certificate " + cert_path);
  }
  X509Ptr cert(PEM_read_bio_X509(bio.get(), nullptr, nullptr, nullptr), X509_free);
  if (!cert) {
    return Status::fail(Errc::protocol, "cannot parse PEM certificate " + cert_path);
  }
  *hex_out = x509_sha256_hex(cert.get());
  return hex_out->empty() ? Status::fail(Errc::protocol, "failed to hash certificate") : Status::OK();
}

Status generate_ephemeral_pki(const std::string& dir, const std::vector<std::string>& node_names,
                              GeneratedPki* out) {
  if (!out || dir.empty() || node_names.empty()) {
    return Status::fail(Errc::invalid_argument, "generate_ephemeral_pki: invalid args");
  }
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  if (ec) {
    return Status::fail(Errc::io, "cannot create PKI directory " + dir + ": " + ec.message());
  }

  ERR_clear_error();
  EvpPkeyPtr ca_key(EVP_PKEY_Q_keygen(nullptr, nullptr, "ED25519"), EVP_PKEY_free);
  if (!ca_key) {
    return Status::fail(Errc::protocol, "ED25519 CA keygen failed: " + openssl_last_error());
  }
  X509Ptr ca_cert(nullptr, X509_free);
  auto st = make_cert(ca_key.get(), "Oracle-CA", nullptr, ca_key.get(), 1, true, &ca_cert);
  if (!st) {
    return st;
  }

  GeneratedPki pki;
  pki.ca_cert_path = (std::filesystem::path(dir) / "ca.crt").string();
  pki.ca_key_path = (std::filesystem::path(dir) / "ca.key").string();
  if (!write_cert_file(pki.ca_cert_path, ca_cert.get()) ||
      !write_key_file(pki.ca_key_path, ca_key.get())) {
    return Status::fail(Errc::io, "failed to write CA cert/key in " + dir);
  }
  pki.ca_fingerprint_sha256 = x509_sha256_hex(ca_cert.get());

  long serial = 2;
  for (const auto& name : node_names) {
    EvpPkeyPtr node_key(EVP_PKEY_Q_keygen(nullptr, nullptr, "ED25519"), EVP_PKEY_free);
    if (!node_key) {
      return Status::fail(Errc::protocol, "ED25519 node keygen failed: " + openssl_last_error());
    }
    X509Ptr node_cert(nullptr, X509_free);
    st = make_cert(node_key.get(), name, ca_cert.get(), ca_key.get(), serial++, false, &node_cert);
    if (!st) {
      return st;
    }
    const std::string cpath = (std::filesystem::path(dir) / (name + ".crt")).string();
    const std::string kpath = (std::filesystem::path(dir) / (name + ".key")).string();
    if (!write_cert_file(cpath, node_cert.get()) || !write_key_file(kpath, node_key.get())) {
      return Status::fail(Errc::io, "failed to write node cert/key for " + name);
    }
    pki.cert_paths.push_back(cpath);
    pki.key_paths.push_back(kpath);
  }

  *out = std::move(pki);
  return Status::OK();
}

}  // namespace oracle::security
