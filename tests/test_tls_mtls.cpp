#include "check.hpp"

#include "oracle/runner/node_runner.hpp"
#include "oracle/security/tls.hpp"
#include "oracle/tb3/socket_transport.hpp"

#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <netinet/in.h>
#include <openssl/ssl.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace oracle;

namespace {

int dial_raw(uint16_t port) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) {
    return -1;
  }
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    ::close(fd);
    return -1;
  }
  return fd;
}

security::TlsConfig tls_cfg(const security::GeneratedPki& pki, size_t idx,
                            const std::string& pin = {}) {
  security::TlsConfig c;
  c.ca_cert_path = pki.ca_cert_path;
  c.cert_path = pki.cert_paths[idx];
  c.key_path = pki.key_paths[idx];
  c.ca_fingerprint_sha256 = pin;
  return c;
}

void test_missing_tls_fails_closed() {
  TB3SocketTransport srv;
  TransportOptions opt;
  opt.port = 19300;
  opt.bind_host = "127.0.0.1";
  CHECK(!srv.listen(opt).ok());

  TB3SocketTransport cli;
  CHECK(!cli.connect(0, "127.0.0.1", 19300).ok());
}

void test_valid_mtls_and_pin(const security::GeneratedPki& pki) {
  const uint16_t port = 19301;
  TB3SocketTransport srv;
  TransportOptions opt;
  opt.port = port;
  opt.bind_host = "127.0.0.1";
  opt.tls = tls_cfg(pki, 0, pki.ca_fingerprint_sha256);
  CHECK_OK(srv.listen(opt));

  Status s_err;
  std::thread th([&] {
    s_err = srv.accept_one(1, 5000);
    if (!s_err) return;
    Tensor t;
    s_err = srv.recv_tensor(1, &t, 5000);
    if (!s_err) return;
    s_err = srv.send_tensor(1, t);
  });

  TB3SocketTransport cli;
  cli.set_tls_config(tls_cfg(pki, 1, pki.ca_fingerprint_sha256));
  CHECK_OK(cli.connect(0, "127.0.0.1", port));

  std::vector<std::byte> payload(128, std::byte{0x5A});
  TensorHeader hdr;
  hdr.dtype = static_cast<uint16_t>(DType::F16);
  hdr.rank = 1;
  hdr.shape[0] = 64;
  hdr.nbytes = payload.size();
  hdr.seq_id = 99;
  hdr.checksum = crc32(payload);
  CHECK_OK(cli.send_tensor(0, hdr, payload));

  Tensor echo;
  CHECK_OK(cli.recv_tensor(0, &echo, 5000));
  th.join();
  CHECK_OK(s_err);
  CHECK(echo.header.seq_id == 99);
  CHECK(echo.payload == payload);
}

void test_plaintext_rejected(const security::GeneratedPki& pki) {
  const uint16_t port = 19302;
  TB3SocketTransport srv;
  TransportOptions opt;
  opt.port = port;
  opt.bind_host = "127.0.0.1";
  opt.tls = tls_cfg(pki, 0);
  CHECK_OK(srv.listen(opt));

  std::atomic<bool> rejected{false};
  std::thread th([&] {
    auto st = srv.accept_one(1, 3000);
    rejected.store(!st.ok());
  });

  const int fd = dial_raw(port);
  CHECK(fd >= 0);
  TensorHeader hdr;
  hdr.nbytes = 0;
  const ssize_t w = ::write(fd, &hdr, sizeof(hdr));
  (void)w;
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  ::close(fd);
  th.join();
  CHECK(rejected.load());
}

void test_no_client_cert_rejected(const security::GeneratedPki& pki) {
  const uint16_t port = 19303;
  TB3SocketTransport srv;
  TransportOptions opt;
  opt.port = port;
  opt.bind_host = "127.0.0.1";
  opt.tls = tls_cfg(pki, 0);
  CHECK_OK(srv.listen(opt));

  std::atomic<bool> server_rejected{false};
  std::thread th([&] {
    auto st = srv.accept_one(1, 3000);
    server_rejected.store(!st.ok());
  });

  SSL_CTX* ctx = SSL_CTX_new(TLS_client_method());
  CHECK(ctx != nullptr);
  CHECK(SSL_CTX_set_min_proto_version(ctx, TLS1_3_VERSION) == 1);
  CHECK(SSL_CTX_load_verify_locations(ctx, pki.ca_cert_path.c_str(), nullptr) == 1);
  // Deliberately do NOT attach a client certificate.
  const int fd = dial_raw(port);
  CHECK(fd >= 0);
  SSL* ssl = SSL_new(ctx);
  SSL_set_fd(ssl, fd);
  const int rc = SSL_connect(ssl);
  // In TLS 1.3 the client may finish its flight before reading the server's
  // alert, so either connect fails or subsequent read fails.
  bool client_failed = rc != 1;
  if (!client_failed) {
    char buf[16];
    client_failed = SSL_read(ssl, buf, sizeof(buf)) <= 0;
  }
  SSL_free(ssl);
  ::close(fd);
  SSL_CTX_free(ctx);
  th.join();
  CHECK(server_rejected.load() && client_failed);
}

void test_untrusted_ca_rejected(const security::GeneratedPki& pki,
                                const security::GeneratedPki& rogue_pki) {
  const uint16_t port = 19304;
  TB3SocketTransport srv;
  TransportOptions opt;
  opt.port = port;
  opt.bind_host = "127.0.0.1";
  opt.tls = tls_cfg(pki, 0);
  CHECK_OK(srv.listen(opt));

  std::atomic<bool> server_rejected{false};
  std::thread th([&] {
    auto st = srv.accept_one(1, 3000);
    server_rejected.store(!st.ok());
  });

  TB3SocketTransport cli;
  cli.set_tls_config(tls_cfg(rogue_pki, 0));
  CHECK(!cli.connect(0, "127.0.0.1", port).ok());
  th.join();
  CHECK(server_rejected.load());
}

void test_bad_pin_rejected(const security::GeneratedPki& pki) {
  const uint16_t port = 19305;
  TB3SocketTransport srv;
  TransportOptions opt;
  opt.port = port;
  opt.bind_host = "127.0.0.1";
  opt.tls = tls_cfg(pki, 0);
  CHECK_OK(srv.listen(opt));

  std::thread th([&] { (void)srv.accept_one(1, 3000); });

  TB3SocketTransport cli;
  const std::string wrong_pin(64, '0');
  cli.set_tls_config(tls_cfg(pki, 1, wrong_pin));
  CHECK(!cli.connect(0, "127.0.0.1", port).ok());
  th.join();
}

void test_tls12_downgrade_rejected(const security::GeneratedPki& pki) {
  const uint16_t port = 19306;
  TB3SocketTransport srv;
  TransportOptions opt;
  opt.port = port;
  opt.bind_host = "127.0.0.1";
  opt.tls = tls_cfg(pki, 0);
  CHECK_OK(srv.listen(opt));

  std::atomic<bool> server_rejected{false};
  std::thread th([&] {
    auto st = srv.accept_one(1, 3000);
    server_rejected.store(!st.ok());
  });

  SSL_CTX* ctx = SSL_CTX_new(TLS_client_method());
  CHECK(ctx != nullptr);
  CHECK(SSL_CTX_set_max_proto_version(ctx, TLS1_2_VERSION) == 1);
  CHECK(SSL_CTX_load_verify_locations(ctx, pki.ca_cert_path.c_str(), nullptr) == 1);
  CHECK(SSL_CTX_use_certificate_chain_file(ctx, pki.cert_paths[1].c_str()) == 1);
  CHECK(SSL_CTX_use_PrivateKey_file(ctx, pki.key_paths[1].c_str(), SSL_FILETYPE_PEM) == 1);
  const int fd = dial_raw(port);
  CHECK(fd >= 0);
  SSL* ssl = SSL_new(ctx);
  SSL_set_fd(ssl, fd);
  const int rc = SSL_connect(ssl);
  SSL_free(ssl);
  ::close(fd);
  SSL_CTX_free(ctx);
  th.join();
  CHECK(rc != 1);
  CHECK(server_rejected.load());
}

void test_zeroization() {
  Tensor t;
  t.payload.assign(256, std::byte{0xAB});
  t.header.nbytes = 256;
  t.zeroize();
  for (auto b : t.payload) {
    CHECK(b == std::byte{0});
  }

  KvLayout l;
  l.n_local_layers = 1;
  l.n_kv_heads = 2;
  l.head_dim = 8;
  l.max_seq = 8;
  l.dtype = DType::F16;
  l.bytes_k = 256;
  l.bytes_v = 256;
  l.bytes_total = 512;
  KvCache kv;
  CHECK_OK(kv.allocate(l));
  std::memset(kv.k.data(), 0xEE, kv.k.size());
  std::memset(kv.v.data(), 0xDD, kv.v.size());
  kv.seq_len = 5;
  kv.zeroize();
  CHECK(kv.seq_len == 0);
  for (auto b : kv.k) CHECK(b == std::byte{0});
  for (auto b : kv.v) CHECK(b == std::byte{0});
}

}  // namespace

int main() {
  std::signal(SIGPIPE, SIG_IGN);
  const auto base = std::filesystem::temp_directory_path() / ("oracle-tls-test-" + std::to_string(::getpid()));
  const auto good_dir = (base / "good").string();
  const auto rogue_dir = (base / "rogue").string();
  security::GeneratedPki good_pki, rogue_pki;
  CHECK_OK(security::generate_ephemeral_pki(good_dir, {"master", "worker1"}, &good_pki));
  CHECK_OK(security::generate_ephemeral_pki(rogue_dir, {"rogue"}, &rogue_pki));

  test_missing_tls_fails_closed();
  test_valid_mtls_and_pin(good_pki);
  test_plaintext_rejected(good_pki);
  test_no_client_cert_rejected(good_pki);
  test_untrusted_ca_rejected(good_pki, rogue_pki);
  test_bad_pin_rejected(good_pki);
  test_tls12_downgrade_rejected(good_pki);
  test_zeroization();

  std::filesystem::remove_all(base);
  std::cout << "test_tls_mtls ok\n";
  return 0;
}
