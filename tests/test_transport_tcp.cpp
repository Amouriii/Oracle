#include "oracle/security/tls.hpp"
#include "oracle/tb3/socket_transport.hpp"

#include "check.hpp"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <thread>
#include <unistd.h>
#include <vector>

int main() {
  const auto pki_dir = (std::filesystem::temp_directory_path() /
                        ("oracle-tcp-pki-" + std::to_string(::getpid())))
                           .string();
  oracle::security::GeneratedPki pki;
  CHECK_OK(oracle::security::generate_ephemeral_pki(pki_dir, {"srv", "cli"}, &pki));

  oracle::security::TlsConfig srv_tls{pki.ca_cert_path, pki.cert_paths[0], pki.key_paths[0],
                                      pki.ca_fingerprint_sha256};
  oracle::security::TlsConfig cli_tls{pki.ca_cert_path, pki.cert_paths[1], pki.key_paths[1],
                                      pki.ca_fingerprint_sha256};

  const uint16_t port = 19200;
  std::atomic<bool> ok{false};
  std::string err;

  std::thread server([&] {
    oracle::TB3SocketTransport tx;
    oracle::TransportOptions opt;
    opt.port = port;
    opt.bind_host = "127.0.0.1";
    opt.tls = srv_tls;
    auto st = tx.listen(opt);
    if (!st) {
      err = st.message;
      return;
    }
    st = tx.accept_one(1, 5000);
    if (!st) {
      err = st.message;
      return;
    }
    oracle::Tensor t;
    st = tx.recv_tensor(1, &t, 5000);
    if (!st) {
      err = st.message;
      return;
    }
    st = tx.send_tensor(1, t);
    if (!st) {
      err = st.message;
      return;
    }
    ok = true;
  });

  std::this_thread::sleep_for(std::chrono::milliseconds(150));
  oracle::TB3SocketTransport client;
  client.set_tls_config(cli_tls);
  auto st = client.connect(0, "127.0.0.1", port);
  if (!st) {
    server.join();
    std::filesystem::remove_all(pki_dir);
    std::cerr << "connect " << st.message << "\n";
    return 1;
  }
  std::vector<std::byte> payload(64);
  for (size_t i = 0; i < payload.size(); ++i) {
    payload[i] = static_cast<std::byte>(i);
  }
  oracle::TensorHeader hdr;
  hdr.dtype = static_cast<uint16_t>(oracle::DType::F16);
  hdr.rank = 1;
  hdr.shape[0] = 32;
  hdr.nbytes = payload.size();
  hdr.seq_id = 7;
  hdr.flags = oracle::kFlagDecode;
  hdr.checksum = oracle::crc32(payload);
  st = client.send_tensor(0, hdr, payload);
  if (!st) {
    server.join();
    std::filesystem::remove_all(pki_dir);
    std::cerr << "send " << st.message << "\n";
    return 1;
  }
  oracle::Tensor echo;
  st = client.recv_tensor(0, &echo, 5000);
  server.join();
  std::filesystem::remove_all(pki_dir);
  if (!st) {
    std::cerr << "recv " << st.message << " err=" << err << "\n";
    return 1;
  }
  CHECK(echo.header.seq_id == 7);
  CHECK(echo.payload == payload);
  if (!ok && err.size()) {
    std::cerr << err << "\n";
    return 1;
  }
  std::cout << "test_transport_tcp ok (TLS 1.3 mTLS)\n";
  return 0;
}
