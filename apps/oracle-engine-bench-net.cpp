// Measures what the activation path between two nodes can actually do:
// round-trip latency at decode-sized payloads, one-way throughput at
// prefill-sized payloads, and the transfer time for one hidden-state frame.
//
//   node A:  oracle-engine-bench-net --listen --port 9200
//   node B:  oracle-engine-bench-net --host 10.10.0.1 --port 9200
#include "oracle/tb3/socket_transport.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

double percentile_sorted(const std::vector<double>& sorted, double p) {
  if (sorted.empty()) {
    return 0.0;
  }
  const double idx = p * static_cast<double>(sorted.size() - 1);
  const size_t lo = static_cast<size_t>(idx);
  const size_t hi = std::min(sorted.size() - 1, lo + 1);
  const double frac = idx - static_cast<double>(lo);
  return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

std::string human_rate(double mb_s, double gbps) {
  char buf[96];
  if (gbps >= 1.0) {
    std::snprintf(buf, sizeof(buf), "%.1f MB/s (%.2f Gb/s)", mb_s, gbps);
  } else {
    std::snprintf(buf, sizeof(buf), "%.1f MB/s (%.1f Mb/s)", mb_s, gbps * 1000.0);
  }
  return buf;
}

std::string format_bytes(uint32_t bytes) {
  if (bytes >= (1u << 20) && (bytes % (1u << 20)) == 0) {
    return std::to_string(bytes >> 20) + " MiB";
  }
  if (bytes >= 1024 && (bytes % 1024) == 0) {
    return std::to_string(bytes >> 10) + " KiB";
  }
  return std::to_string(bytes) + " B";
}

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned char>(c));
          out += buf;
        } else {
          out.push_back(c);
        }
    }
  }
  return out;
}

void usage() {
  std::cout <<
      "oracle-engine-bench-net [--listen] [--host H] [--port P] [--iters N] [--bytes N,...]\n"
      "  --listen        act as the echo side of the benchmark\n"
      "  --host H        peer address (client side)\n"
      "  --port P        transport port (default 9200)\n"
      "  --iters N       round trips per size (default 200)\n"
      "  --bytes N,...   comma-separated payload size(s) in bytes (default sweep)\n"
      "  --hidden N      hidden dimension used to label decode-sized frames (default 8192)\n"
      "  --json          emit structured JSON on stdout (client side)\n"
      "  --tls-ca PATH   CA certificate for mandatory TLS 1.3 mTLS\n"
      "  --tls-cert PATH node certificate for mandatory TLS 1.3 mTLS\n"
      "  --tls-key PATH  node private key for mandatory TLS 1.3 mTLS\n"
      "  --tls-pin HEX   expected CA/peer certificate SHA-256 fingerprint\n";
}

struct SizeResult {
  uint32_t bytes{0};
  int iters{0};
  double elapsed_s{0};
  double rtt_p50{0};
  double rtt_p95{0};
  double rtt_p99{0};
  double rtt_min{0};
  double one_way_mb_s{0};
  double one_way_mib_s{0};
  double one_way_gbps{0};
  double round_trip_mb_s{0};
  double round_trip_mib_s{0};
  double round_trip_gbps{0};
};

}  // namespace

int main(int argc, char** argv) {
  std::string host = "127.0.0.1";
  uint16_t port = 9200;
  bool server = false;
  bool json_out = false;
  int iters = 200;
  std::vector<uint32_t> explicit_sizes;
  uint32_t hidden = 8192;
  oracle::security::TlsConfig tls;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--listen") {
      server = true;
    } else if (a == "--json") {
      json_out = true;
    } else if (a == "--host" && i + 1 < argc) {
      host = argv[++i];
    } else if (a == "--port" && i + 1 < argc) {
      port = static_cast<uint16_t>(std::stoul(argv[++i]));
    } else if (a == "--iters" && i + 1 < argc) {
      iters = std::stoi(argv[++i]);
    } else if (a == "--bytes" && i + 1 < argc) {
      std::stringstream ss(argv[++i]);
      std::string item;
      while (std::getline(ss, item, ',')) {
        const unsigned long b = std::stoul(item);
        if (b == 0 || b > 0xFFFFFFFFul) {
          std::cerr << "invalid --bytes value: " << item << "\n";
          return 2;
        }
        explicit_sizes.push_back(static_cast<uint32_t>(b));
      }
    } else if (a == "--hidden" && i + 1 < argc) {
      hidden = static_cast<uint32_t>(std::stoul(argv[++i]));
    } else if (a == "--tls-ca" && i + 1 < argc) {
      tls.ca_cert_path = argv[++i];
    } else if (a == "--tls-cert" && i + 1 < argc) {
      tls.cert_path = argv[++i];
    } else if (a == "--tls-key" && i + 1 < argc) {
      tls.key_path = argv[++i];
    } else if (a == "--tls-pin" && i + 1 < argc) {
      tls.ca_fingerprint_sha256 = argv[++i];
    } else if (a == "--help" || a == "-h") {
      usage();
      return 0;
    }
  }
  if (iters <= 0) {
    std::cerr << "--iters must be >= 1\n";
    return 2;
  }

  // A decode step ships one hidden state; a prefill ships the whole prompt.
  std::vector<uint32_t> sizes;
  if (!explicit_sizes.empty()) {
    sizes = explicit_sizes;
  } else {
    const uint32_t candidates[] = {hidden * 2, hidden * 2 * 8, hidden * 2 * 64, 1u << 20, 8u << 20};
    for (uint32_t s : candidates) {
      if (std::find(sizes.begin(), sizes.end(), s) == sizes.end()) {
        sizes.push_back(s);
      }
    }
  }

  oracle::TB3SocketTransport tx;
  oracle::TransportOptions opt;
  opt.port = port;
  opt.bind_host = "0.0.0.0";
  opt.local_payload_bytes = *std::max_element(sizes.begin(), sizes.end());
  opt.max_payload_bytes = 64ull << 20;
  opt.send_timeout_ms = 30000;
  opt.recv_timeout_ms = 30000;
  opt.tls = tls;
  tx.set_tls_config(tls);

  if (server) {
    auto st = tx.listen(opt);
    if (!st) {
      std::cerr << st.message << "\n";
      return 1;
    }
    std::cout << "bench: listening on :" << port << ", echoing frames back\n" << std::flush;
    st = tx.accept_one(1, 120000);
    if (!st) {
      std::cerr << st.message << "\n";
      return 1;
    }
    for (;;) {
      oracle::Tensor t;
      st = tx.recv_tensor(1, &t, 120000);
      if (!st) {
        if (st.code == oracle::Errc::disconnected) {
          std::cout << "bench: peer finished\n";
          return 0;
        }
        std::cerr << "recv: " << st.message << "\n";
        return 1;
      }
      st = tx.send_tensor(1, t);
      if (!st) {
        std::cerr << "send: " << st.message << "\n";
        return 1;
      }
    }
  }

  auto st = tx.connect(0, host, port);
  if (!st) {
    std::cerr << "connect " << host << ":" << port << ": " << st.message << "\n";
    return 1;
  }
  if (!json_out) {
    std::cout << "bench: " << host << ":" << port << ", " << iters
              << " round trips per size (TLS 1.3 mTLS)\n";
    std::cout << "units: MB/s = 10^6 bytes/s, Gb/s = 10^9 bits/s\n\n";
    std::cout << std::left << std::setw(10) << "payload" << std::setw(10) << "rtt p50"
              << std::setw(10) << "rtt p95" << std::setw(10) << "rtt p99" << std::setw(10)
              << "rtt min" << std::setw(24) << "one-way"
              << "round-trip\n";
  }

  std::vector<SizeResult> results;
  for (uint32_t bytes : sizes) {
    std::vector<std::byte> payload(bytes);
    for (uint32_t i = 0; i < bytes; ++i) {
      payload[i] = static_cast<std::byte>(i & 0xFF);
    }
    oracle::TensorHeader hdr;
    hdr.dtype = static_cast<uint16_t>(oracle::DType::F16);
    hdr.rank = 1;
    hdr.shape[0] = bytes / 2;
    hdr.nbytes = bytes;
    hdr.checksum = oracle::crc32(payload);

    // A few untimed round trips first so TCP's window has grown before we
    // start recording; otherwise slow start dominates the large sizes.
    for (int i = 0; i < 5; ++i) {
      hdr.seq_id = 0;
      if (!tx.send_tensor(0, hdr, payload)) {
        break;
      }
      oracle::Tensor echo;
      (void)tx.recv_tensor(0, &echo, 30000);
    }

    std::vector<double> rtts;
    rtts.reserve(static_cast<size_t>(iters));
    const auto t_start = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
      hdr.seq_id = static_cast<uint64_t>(i);
      const auto t0 = std::chrono::steady_clock::now();
      st = tx.send_tensor(0, hdr, payload);
      if (!st) {
        std::cerr << "\nsend: " << st.message << "\n";
        return 1;
      }
      oracle::Tensor echo;
      st = tx.recv_tensor(0, &echo, 30000);
      if (!st) {
        std::cerr << "\nrecv: " << st.message << "\n";
        return 1;
      }
      rtts.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                         .count());
    }
    const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start)
                                 .count();
    std::sort(rtts.begin(), rtts.end());

    SizeResult r;
    r.bytes = bytes;
    r.iters = iters;
    r.elapsed_s = elapsed_s;
    r.rtt_p50 = percentile_sorted(rtts, 0.50);
    r.rtt_p95 = percentile_sorted(rtts, 0.95);
    r.rtt_p99 = percentile_sorted(rtts, 0.99);
    r.rtt_min = rtts.empty() ? 0 : rtts.front();
    const double total_bytes = static_cast<double>(bytes) * static_cast<double>(iters);
    const double safe_elapsed = elapsed_s > 0.0 ? elapsed_s : 1e-12;
    r.one_way_mb_s = (total_bytes / safe_elapsed) / 1e6;
    r.one_way_mib_s = (total_bytes / safe_elapsed) / static_cast<double>(1u << 20);
    r.one_way_gbps = (total_bytes * 8.0 / safe_elapsed) / 1e9;
    r.round_trip_mb_s = 2.0 * r.one_way_mb_s;
    r.round_trip_mib_s = 2.0 * r.one_way_mib_s;
    r.round_trip_gbps = 2.0 * r.one_way_gbps;
    results.push_back(r);

    if (!json_out) {
      std::cout << std::left << std::setw(10) << format_bytes(bytes) << std::fixed
                << std::setprecision(3) << std::setw(10) << r.rtt_p50 << std::setw(10) << r.rtt_p95
                << std::setw(10) << r.rtt_p99 << std::setw(10) << r.rtt_min << std::setw(24)
                << human_rate(r.one_way_mb_s, r.one_way_gbps)
                << human_rate(r.round_trip_mb_s, r.round_trip_gbps) << "\n";
    }
  }

  const auto& decode = results.front();
  const auto& bulk = results.back();
  const bool bulk_ok = bulk.one_way_gbps >= 8.0;
  const bool rtt_ok = decode.rtt_p50 < 5.0;

  if (json_out) {
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "{\n"
              << "  \"host\": \"" << json_escape(host) << "\",\n"
              << "  \"port\": " << port << ",\n"
              << "  \"iters\": " << iters << ",\n"
              << "  \"hidden\": " << hidden << ",\n"
              << "  \"tls_mtls\": true,\n"
              << "  \"tls_protocol\": \"TLSv1.3\",\n"
              << "  \"units\": {\"mb_s\": \"1e6 bytes/s\", \"mib_s\": \"1048576 bytes/s\", \"gbps\": \"1e9 bits/s\", \"rtt\": \"ms\"},\n"
              << "  \"results\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
      const auto& r = results[i];
      std::cout << "    {\n"
                << "      \"bytes\": " << r.bytes << ",\n"
                << "      \"label\": \"" << format_bytes(r.bytes) << "\",\n"
                << "      \"iters\": " << r.iters << ",\n"
                << "      \"elapsed_s\": " << std::setprecision(6) << r.elapsed_s << ",\n"
                << std::setprecision(4)
                << "      \"rtt_min_ms\": " << r.rtt_min << ",\n"
                << "      \"rtt_p50_ms\": " << r.rtt_p50 << ",\n"
                << "      \"rtt_p95_ms\": " << r.rtt_p95 << ",\n"
                << "      \"rtt_p99_ms\": " << r.rtt_p99 << ",\n"
                << "      \"one_way_mb_s\": " << std::setprecision(2) << r.one_way_mb_s << ",\n"
                << "      \"one_way_mib_s\": " << r.one_way_mib_s << ",\n"
                << "      \"one_way_gbps\": " << std::setprecision(4) << r.one_way_gbps << ",\n"
                << "      \"round_trip_mb_s\": " << std::setprecision(2) << r.round_trip_mb_s << ",\n"
                << "      \"round_trip_mib_s\": " << r.round_trip_mib_s << ",\n"
                << "      \"round_trip_gbps\": " << std::setprecision(4) << r.round_trip_gbps << "\n"
                << "    }" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    std::cout << "  ],\n"
              << "  \"decode_hop\": {\"bytes\": " << decode.bytes
              << ", \"rtt_p50_ms\": " << decode.rtt_p50
              << ", \"rtt_p95_ms\": " << decode.rtt_p95
              << ", \"rtt_p99_ms\": " << decode.rtt_p99
              << ", \"pass\": " << (rtt_ok ? "true" : "false") << "},\n"
              << "  \"bulk\": {\"bytes\": " << bulk.bytes
              << ", \"one_way_mb_s\": " << std::setprecision(2) << bulk.one_way_mb_s
              << ", \"one_way_mib_s\": " << bulk.one_way_mib_s
              << ", \"one_way_gbps\": " << std::setprecision(4) << bulk.one_way_gbps
              << ", \"pass\": " << (bulk_ok ? "true" : "false") << "}\n"
              << "}\n";
    return 0;
  }

  std::cout << "\ndecode hop  " << std::fixed << std::setprecision(3) << decode.rtt_p50
            << " ms p50 / " << decode.rtt_p95 << " ms p95 / " << decode.rtt_p99
            << " ms p99 at " << format_bytes(decode.bytes)
            << "  (one activation of a " << hidden << "-wide model in f16)\n";
  std::cout << "bulk        " << human_rate(bulk.one_way_mb_s, bulk.one_way_gbps)
            << " one-way (" << std::fixed << std::setprecision(1) << bulk.one_way_mib_s
            << " MiB/s) at " << format_bytes(bulk.bytes) << "\n";
  std::cout << "\ngates: Thunderbolt 3 bridge should clear 8 Gb/s bulk and keep the decode hop\n"
               "       well under 5 ms; a 1 Gb ethernet link will show ~0.9 Gb/s.\n";
  std::cout << "result: bulk " << (bulk_ok ? "PASS" : "below gate") << ", decode rtt "
            << (rtt_ok ? "PASS" : "above gate") << "\n";
  return 0;
}
