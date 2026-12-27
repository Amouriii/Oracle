#include "oracle/tb3/socket_transport.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <openssl/err.h>
#include <openssl/ssl.h>
#include <poll.h>
#include <sstream>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <unistd.h>

namespace oracle {
namespace {

constexpr const char* kHelloMagic = "ORACLE-HELLO";
constexpr const char* kAckOk = "OK";

int set_nonblock(int fd) {
  const int flags = fcntl(fd, F_GETFL, 0);
  if (flags < 0) {
    return -1;
  }
  return fcntl(fd, F_SETFL, flags | O_NONBLOCK);
}

Status io_err(const char* what) {
  return Status::fail(Errc::io, std::string(what) + ": " + std::strerror(errno));
}

bool wait_fd(int fd, short events, int timeout_ms) {
  pollfd pfd{};
  pfd.fd = fd;
  pfd.events = events;
  const int r = poll(&pfd, 1, timeout_ms);
  return r > 0 && (pfd.revents & (events | POLLHUP | POLLERR | POLLNVAL)) != 0;
}

// Accepts a dotted quad or a hostname.  Compose service names and mDNS names
// ("studio.local") are both normal ways to address a node, so the transport
// cannot assume a literal address.
bool resolve_host(const std::string& host, in_addr* out) {
  if (inet_pton(AF_INET, host.c_str(), out) == 1) {
    return true;
  }
  addrinfo hints{};
  hints.ai_family = AF_INET;
  hints.ai_socktype = SOCK_STREAM;
  addrinfo* res = nullptr;
  if (getaddrinfo(host.c_str(), nullptr, &hints, &res) != 0 || !res) {
    return false;
  }
  *out = reinterpret_cast<sockaddr_in*>(res->ai_addr)->sin_addr;
  freeaddrinfo(res);
  return true;
}

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

std::string next_line(std::string_view& s) {
  const auto nl = s.find('\n');
  if (nl == std::string_view::npos) {
    const std::string out(s);
    s = {};
    return out;
  }
  const std::string out(s.substr(0, nl));
  s.remove_prefix(nl + 1);
  return out;
}

}  // namespace

std::string Handshake::encode() const {
  std::ostringstream os;
  os << kHelloMagic << "\n"
     << node_id << "\n"
     << role << "\n"
     << protocol_version << "\n"
     << nonce << "\n"
     << signature << "\n"
     << runner << "\n"
     << layer_start << "\n"
     << layer_end << "\n";
  return os.str();
}

Status Handshake::decode(std::string_view blob, Handshake* out) {
  if (!out) {
    return Status::fail(Errc::invalid_argument, "handshake: null out");
  }
  std::string_view s = blob;
  if (next_line(s) != kHelloMagic) {
    return Status::fail(Errc::protocol, "handshake: bad magic");
  }
  Handshake h;
  try {
    h.node_id = static_cast<NodeId>(std::stoul(next_line(s)));
    h.role = next_line(s);
    h.protocol_version = static_cast<uint32_t>(std::stoul(next_line(s)));
    h.nonce = next_line(s);
    h.signature = next_line(s);
    h.runner = next_line(s);
    h.layer_start = static_cast<uint32_t>(std::stoul(next_line(s)));
    h.layer_end = static_cast<uint32_t>(std::stoul(next_line(s)));
  } catch (const std::exception&) {
    return Status::fail(Errc::protocol, "handshake: malformed field");
  }
  if (h.protocol_version != kProtocolVersion) {
    return Status::fail(Errc::protocol, "handshake: protocol version " +
                                            std::to_string(h.protocol_version) + " != " +
                                            std::to_string(kProtocolVersion));
  }
  *out = std::move(h);
  return Status::OK();
}

TB3SocketTransport::~TB3SocketTransport() { stop(); }

void TB3SocketTransport::set_recv_handler(RecvHandler h) {
  std::lock_guard<std::mutex> g(mu_);
  handler_ = std::move(h);
}

void TB3SocketTransport::set_auth_handler(AuthHandler h) {
  std::lock_guard<std::mutex> g(mu_);
  auth_ = std::move(h);
}

void TB3SocketTransport::set_handshake(Handshake h) {
  std::lock_guard<std::mutex> g(mu_);
  hello_ = std::move(h);
}

void TB3SocketTransport::set_tls_config(security::TlsConfig tls) {
  std::lock_guard<std::mutex> g(tls_mu_);
  tls_cfg_ = std::move(tls);
  opt_.tls = tls_cfg_;
  client_tls_ = security::TlsContext{};
  server_tls_ = security::TlsContext{};
}

Status TB3SocketTransport::ensure_client_tls() {
  std::lock_guard<std::mutex> g(tls_mu_);
  if (client_tls_) {
    return Status::OK();
  }
  const security::TlsConfig& cfg = tls_cfg_.complete() ? tls_cfg_ : opt_.tls;
  return security::TlsContext::create_client(cfg, &client_tls_);
}

Status TB3SocketTransport::tls_handshake(SSL* ssl, int fd, bool is_server, int timeout_ms) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  for (;;) {
    ERR_clear_error();
    const int rc = is_server ? SSL_accept(ssl) : SSL_connect(ssl);
    if (rc == 1) {
      break;
    }
    const int err = SSL_get_error(ssl, rc);
    if (err != SSL_ERROR_WANT_READ && err != SSL_ERROR_WANT_WRITE) {
      char buf[256]{};
      const unsigned long e = ERR_get_error();
      if (e != 0) {
        ERR_error_string_n(e, buf, sizeof(buf));
      }
      return Status::fail(Errc::protocol,
                          std::string("TLS 1.3 handshake failed: ") +
                              (buf[0] ? buf : "peer rejected or protocol mismatch"));
    }
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) {
      return Status::fail(Errc::timeout, "TLS 1.3 handshake timeout");
    }
    const int left = static_cast<int>(
        std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count()));
    const short ev = (err == SSL_ERROR_WANT_READ) ? POLLIN : POLLOUT;
    if (!wait_fd(fd, ev, left)) {
      return Status::fail(Errc::timeout, "TLS 1.3 handshake timeout");
    }
  }
  std::string pin;
  {
    std::lock_guard<std::mutex> g(tls_mu_);
    pin = tls_cfg_.ca_fingerprint_sha256.empty() ? opt_.tls.ca_fingerprint_sha256
                                                 : tls_cfg_.ca_fingerprint_sha256;
  }
  return security::verify_peer_pin(ssl, pin);
}

void TB3SocketTransport::set_heartbeat_payload(std::string payload) {
  std::lock_guard<std::mutex> g(hb_mu_);
  hb_payload_ = std::move(payload);
}

void TB3SocketTransport::close_conn(const std::shared_ptr<Conn>& c) {
  if (!c) {
    return;
  }
  const int fd_peek = c->fd.load(std::memory_order_acquire);
  if (fd_peek >= 0) {
    ::shutdown(fd_peek, SHUT_RDWR);
  }
  std::scoped_lock lk(c->send_mu, c->recv_mu, c->ssl_mu);
  if (c->ssl) {
    SSL_free(c->ssl);
    c->ssl = nullptr;
  }
  const int old = c->fd.exchange(-1, std::memory_order_acq_rel);
  if (old >= 0) {
    ::close(old);
  }
  {
    std::lock_guard<std::mutex> ag(c->ack_mu);
    c->ack_cv.notify_all();
  }
}

void TB3SocketTransport::stop() {
  running_.store(false);
  std::vector<std::shared_ptr<Conn>> to_close;
  {
    std::lock_guard<std::mutex> g(mu_);
    for (auto& [id, c] : conns_) {
      to_close.push_back(c);
    }
    conns_.clear();
  }
  for (const auto& c : to_close) {
    close_conn(c);
  }
  if (hb_thread_.joinable()) {
    hb_thread_.join();
  }
  if (listen_fd_ >= 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
  }
  if (hb_fd_ >= 0) {
    ::close(hb_fd_);
    hb_fd_ = -1;
  }
}

void TB3SocketTransport::disconnect(NodeId peer) {
  std::shared_ptr<Conn> c;
  {
    std::lock_guard<std::mutex> g(mu_);
    const auto it = conns_.find(peer);
    if (it == conns_.end()) {
      return;
    }
    c = it->second;
    conns_.erase(it);
  }
  close_conn(c);
}

std::shared_ptr<TB3SocketTransport::Conn> TB3SocketTransport::find(NodeId peer) const {
  std::lock_guard<std::mutex> g(mu_);
  const auto it = conns_.find(peer);
  return it == conns_.end() ? nullptr : it->second;
}

std::shared_ptr<TB3SocketTransport::Conn> TB3SocketTransport::adopt(NodeId peer, int fd, SSL* ssl,
                                                                    std::string host, uint16_t port) {
  auto c = std::make_shared<Conn>();
  c->peer = peer;
  c->fd.store(fd, std::memory_order_release);
  c->ssl = ssl;
  c->host = std::move(host);
  c->port = port;

  std::shared_ptr<Conn> old;
  {
    std::lock_guard<std::mutex> g(mu_);
    const auto it = conns_.find(peer);
    if (it != conns_.end()) {
      old = it->second;
      c->reconnects.store(old->reconnects.load() + 1);
      c->bytes_sent.store(old->bytes_sent.load());
      c->bytes_recv.store(old->bytes_recv.load());
      c->frames_sent.store(old->frames_sent.load());
      c->frames_recv.store(old->frames_recv.load());
      c->errors.store(old->errors.load());
    }
    conns_[peer] = c;
  }
  if (old) {
    close_conn(old);
    reconnects_.fetch_add(1, std::memory_order_relaxed);
  }
  return c;
}

void TB3SocketTransport::tune_socket(int fd) const {
  if (opt_.tcp_nodelay) {
    const int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
  }
  if (opt_.send_buffer_bytes > 0) {
    setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &opt_.send_buffer_bytes, sizeof(opt_.send_buffer_bytes));
  }
  if (opt_.recv_buffer_bytes > 0) {
    setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &opt_.recv_buffer_bytes, sizeof(opt_.recv_buffer_bytes));
  }
#ifdef SO_KEEPALIVE
  const int keep = 1;
  setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &keep, sizeof(keep));
#endif
#ifdef SO_NOSIGPIPE
  const int nosig = 1;
  setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig));
#endif
  set_nonblock(fd);
}

Status TB3SocketTransport::listen(const TransportOptions& opt) {
  {
    std::lock_guard<std::mutex> g(tls_mu_);
    opt_ = opt;
    if (opt_.tls.complete()) {
      tls_cfg_ = opt_.tls;
    } else if (tls_cfg_.complete()) {
      opt_.tls = tls_cfg_;
    }
    auto tst = security::TlsContext::create_server(opt_.tls, &server_tls_);
    if (!tst) {
      return tst;
    }
  }
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) {
    return io_err("socket");
  }
  if (opt.reuseaddr) {
    const int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
#ifdef SO_REUSEPORT
    setsockopt(fd, SOL_SOCKET, SO_REUSEPORT, &one, sizeof(one));
#endif
  }
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(opt.port);
  if (!resolve_host(opt.bind_host, &addr.sin_addr)) {
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
  }
  if (bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    const auto st = io_err("bind");
    ::close(fd);
    return st;
  }
  if (::listen(fd, opt.backlog) != 0) {
    const auto st = io_err("listen");
    ::close(fd);
    return st;
  }
  set_nonblock(fd);
  listen_fd_ = fd;

  auto st = LockFreeRingBuffer::create_anonymous(opt.local_ring_slots, opt.local_payload_bytes,
                                                &local_ring_);
  if (!st) {
    ::close(fd);
    listen_fd_ = -1;
    return st;
  }
  running_.store(true);
  return Status::OK();
}

Status TB3SocketTransport::connect(NodeId peer, const std::string& host, uint16_t port) {
  auto tst = ensure_client_tls();
  if (!tst) {
    return tst;
  }
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) {
    return io_err("socket");
  }
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  if (!resolve_host(host, &addr.sin_addr)) {
    ::close(fd);
    return Status::fail(Errc::not_found, "cannot resolve host '" + host + "'");
  }
  if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    const auto st = io_err("connect");
    ::close(fd);
    return st;
  }
  tune_socket(fd);

  SSL* ssl = nullptr;
  {
    std::lock_guard<std::mutex> g(tls_mu_);
    ssl = SSL_new(client_tls_.get());
  }
  if (!ssl) {
    ::close(fd);
    return Status::fail(Errc::oom, "SSL_new failed");
  }
  SSL_set_fd(ssl, fd);
  auto hst = tls_handshake(ssl, fd, false, opt_.send_timeout_ms > 0 ? opt_.send_timeout_ms : 5000);
  if (!hst) {
    SSL_free(ssl);
    ::close(fd);
    return hst;
  }
  adopt(peer, fd, ssl, host, port);
  return Status::OK();
}

Status TB3SocketTransport::ensure_connected(NodeId peer, const std::string& host, uint16_t port,
                                            int timeout_ms) {
  if (connected(peer)) {
    return Status::OK();
  }
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  int backoff_ms = 50;
  Status last = Status::fail(Errc::disconnected, "not attempted");
  for (;;) {
    last = connect(peer, host, port);
    if (last) {
      return last;
    }
    if (std::chrono::steady_clock::now() >= deadline) {
      return Status::fail(Errc::timeout, "could not reach node " + std::to_string(peer) + " at " + host +
                                             ":" + std::to_string(port) + " (" + last.message + ")");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(backoff_ms));
    backoff_ms = std::min(backoff_ms * 2, 1000);
  }
}

Status TB3SocketTransport::accept_one(NodeId expected_peer, int timeout_ms) {
  if (listen_fd_ < 0) {
    return Status::fail(Errc::invalid_argument, "not listening");
  }
  if (!wait_fd(listen_fd_, POLLIN, timeout_ms)) {
    return Status::fail(Errc::timeout, "accept timeout");
  }
  sockaddr_in peer{};
  socklen_t sl = sizeof(peer);
  const int cfd = accept(listen_fd_, reinterpret_cast<sockaddr*>(&peer), &sl);
  if (cfd < 0) {
    return io_err("accept");
  }
  tune_socket(cfd);
  SSL* ssl = nullptr;
  {
    std::lock_guard<std::mutex> g(tls_mu_);
    ssl = server_tls_ ? SSL_new(server_tls_.get()) : nullptr;
  }
  if (!ssl) {
    ::close(cfd);
    return Status::fail(Errc::protocol, "TLS server context unavailable");
  }
  SSL_set_fd(ssl, cfd);
  auto hst = tls_handshake(ssl, cfd, true, timeout_ms > 0 ? timeout_ms : 5000);
  if (!hst) {
    SSL_free(ssl);
    ::close(cfd);
    return hst;
  }
  char ip[INET_ADDRSTRLEN]{};
  inet_ntop(AF_INET, &peer.sin_addr, ip, sizeof(ip));
  adopt(expected_peer, cfd, ssl, ip, ntohs(peer.sin_port));
  return Status::OK();
}

Status TB3SocketTransport::accept_registration(int timeout_ms, Handshake* out) {
  if (listen_fd_ < 0) {
    return Status::fail(Errc::invalid_argument, "not listening");
  }
  if (!wait_fd(listen_fd_, POLLIN, timeout_ms)) {
    return Status::fail(Errc::timeout, "no node tried to register");
  }
  sockaddr_in peer{};
  socklen_t sl = sizeof(peer);
  const int cfd = accept(listen_fd_, reinterpret_cast<sockaddr*>(&peer), &sl);
  if (cfd < 0) {
    return io_err("accept");
  }
  tune_socket(cfd);
  SSL* ssl = nullptr;
  {
    std::lock_guard<std::mutex> g(tls_mu_);
    ssl = server_tls_ ? SSL_new(server_tls_.get()) : nullptr;
  }
  if (!ssl) {
    ::close(cfd);
    return Status::fail(Errc::protocol, "TLS server context unavailable");
  }
  SSL_set_fd(ssl, cfd);
  auto hst = tls_handshake(ssl, cfd, true, timeout_ms > 0 ? timeout_ms : 5000);
  if (!hst) {
    SSL_free(ssl);
    ::close(cfd);
    return hst;
  }
  char ip[INET_ADDRSTRLEN]{};
  inet_ntop(AF_INET, &peer.sin_addr, ip, sizeof(ip));

  // Read the hello on a temporary connection so an unauthenticated peer is
  // never registered under a node id it has not proved it owns.
  Conn tmp;
  tmp.fd.store(cfd, std::memory_order_release);
  tmp.ssl = ssl;
  tmp.host = ip;
  tmp.port = ntohs(peer.sin_port);
  Tensor frame;
  auto st = recv_fd(tmp, &frame, timeout_ms > 0 ? timeout_ms : 5000);
  if (!st) {
    SSL_free(ssl);
    ::close(cfd);
    return st;
  }
  if ((frame.header.flags & kFlagControl) == 0) {
    SSL_free(ssl);
    ::close(cfd);
    return Status::fail(Errc::protocol, "first frame from a joining node was not a handshake");
  }
  Handshake h;
  st = Handshake::decode(
      std::string_view(reinterpret_cast<const char*>(frame.payload.data()), frame.payload.size()), &h);
  if (!st) {
    SSL_free(ssl);
    ::close(cfd);
    return st;
  }

  AuthHandler auth;
  {
    std::lock_guard<std::mutex> g(mu_);
    auth = auth_;
  }
  std::string reason;
  const bool ok = auth ? auth(h, &reason) : true;

  TensorHeader ack{};
  ack.flags = kFlagControl | kFlagAck;
  const std::string body = ok ? std::string(kAckOk) : ("DENIED: " + (reason.empty() ? "rejected" : reason));
  ack.dtype = static_cast<uint16_t>(DType::I8);
  ack.rank = 1;
  ack.shape[0] = static_cast<uint32_t>(body.size());
  ack.nbytes = body.size();
  auto payload = std::span<const std::byte>(reinterpret_cast<const std::byte*>(body.data()), body.size());
  ack.checksum = crc32(payload);
  (void)send_fd(tmp, ack, payload);

  if (!ok) {
    SSL_free(ssl);
    ::close(cfd);
    return Status::fail(Errc::invalid_argument, "registration refused: " + reason);
  }
  tmp.ssl = nullptr;
  tmp.fd.store(-1, std::memory_order_release);  // ownership moves to the registry below
  adopt(h.node_id, cfd, ssl, ip, ntohs(peer.sin_port));
  if (out) {
    *out = h;
  }
  return Status::OK();
}

Status TB3SocketTransport::register_with(NodeId peer, const Handshake& hello, int timeout_ms) {
  auto c = find(peer);
  if (!c) {
    return Status::fail(Errc::disconnected, "no connection to node " + std::to_string(peer));
  }
  const std::string blob = hello.encode();
  TensorHeader hdr{};
  hdr.flags = kFlagControl;
  hdr.dtype = static_cast<uint16_t>(DType::I8);
  hdr.rank = 1;
  hdr.shape[0] = static_cast<uint32_t>(blob.size());
  hdr.nbytes = blob.size();
  auto payload = std::span<const std::byte>(reinterpret_cast<const std::byte*>(blob.data()), blob.size());
  hdr.checksum = crc32(payload);

  c->ack_waiting.store(true, std::memory_order_release);
  struct ClearWaiting {
    Conn* c;
    ~ClearWaiting() {
      c->ack_waiting.store(false, std::memory_order_release);
      std::lock_guard<std::mutex> g(c->ack_mu);
      c->ack_ready = false;
    }
  } clear_waiting{c.get()};

  auto st = send_tensor(peer, hdr, payload);
  if (!st) {
    return st;
  }
  // Wait for the ack.  Another thread may already be reading this connection
  // (the master's router loop), so either read it ourselves when the socket is
  // free or let that reader deposit the ack for us.
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  Tensor ack;
  for (;;) {
    {
      std::lock_guard<std::mutex> g(c->ack_mu);
      if (c->ack_ready) {
        ack = std::move(c->ack);
        c->ack_ready = false;
        break;
      }
    }
    if (std::chrono::steady_clock::now() >= deadline) {
      return Status::fail(Errc::timeout,
                          "node " + std::to_string(peer) + " did not acknowledge the handshake");
    }
    std::unique_lock<std::mutex> reader(c->recv_mu, std::try_to_lock);
    if (reader.owns_lock()) {
      Tensor t;
      auto rs = recv_fd(*c, &t, 50);
      if (!rs && rs.code == Errc::disconnected) {
        return rs;
      }
      // A data frame arriving mid-handshake belongs to a request that has
      // already given up on this node; there is nowhere to route it.
    } else {
      std::unique_lock<std::mutex> lk(c->ack_mu);
      c->ack_cv.wait_for(lk, std::chrono::milliseconds(50), [&] { return c->ack_ready; });
    }
  }

  const std::string body(reinterpret_cast<const char*>(ack.payload.data()), ack.payload.size());
  if ((ack.header.flags & kFlagAck) == 0 || body != kAckOk) {
    return Status::fail(Errc::invalid_argument,
                        body.empty() ? "registration refused by node " + std::to_string(peer) : body);
  }
  return Status::OK();
}

Status TB3SocketTransport::send_fd(Conn& c, const TensorHeader& hdr, std::span<const std::byte> payload) {
  const int fd = c.fd.load(std::memory_order_acquire);
  if (fd < 0 || !c.ssl) {
    return Status::fail(Errc::disconnected, "no TLS connection");
  }
  if (payload.size() != hdr.nbytes) {
    return Status::fail(Errc::invalid_argument, "nbytes != payload size");
  }
  std::byte hbuf[sizeof(TensorHeader)];
  auto st = encode_header(hdr, std::span<std::byte, sizeof(TensorHeader)>(hbuf, sizeof(hbuf)));
  if (!st) {
    return st;
  }
  const auto t0 = std::chrono::steady_clock::now();
  const auto deadline = t0 + std::chrono::milliseconds(opt_.send_timeout_ms > 0 ? opt_.send_timeout_ms : 5000);
  const size_t total = sizeof(TensorHeader) + payload.size();

  auto ssl_write_exact = [&](const std::byte* data, size_t n) -> Status {
    size_t sent = 0;
    while (sent < n) {
      int w = 0;
      int err = SSL_ERROR_NONE;
      {
        std::lock_guard<std::mutex> slk(c.ssl_mu);
        if (!c.ssl) {
          c.errors.fetch_add(1, std::memory_order_relaxed);
          return Status::fail(Errc::disconnected, "no TLS connection");
        }
        ERR_clear_error();
        const int chunk = static_cast<int>(std::min<size_t>(n - sent, 1u << 24));
        w = SSL_write(c.ssl, data + sent, chunk);
        if (w <= 0) {
          err = SSL_get_error(c.ssl, w);
        }
      }
      if (w > 0) {
        sent += static_cast<size_t>(w);
        continue;
      }
      if (err == SSL_ERROR_WANT_READ || err == SSL_ERROR_WANT_WRITE) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
          c.errors.fetch_add(1, std::memory_order_relaxed);
          return Status::fail(Errc::timeout, "TLS send timeout");
        }
        const int left = static_cast<int>(std::max<int64_t>(
            1, std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count()));
        if (!wait_fd(fd, err == SSL_ERROR_WANT_READ ? POLLIN : POLLOUT, left)) {
          c.errors.fetch_add(1, std::memory_order_relaxed);
          return Status::fail(Errc::timeout, "TLS send timeout");
        }
        continue;
      }
      c.errors.fetch_add(1, std::memory_order_relaxed);
      return Status::fail(Errc::disconnected, "TLS write failed");
    }
    return Status::OK();
  };

  // Coalesce small frames (all decode-sized activations) into a single TLS record
  // and immediately cleanse the temporary staging buffer afterwards.
  if (total <= (64u << 10)) {
    std::vector<std::byte> frame(total);
    std::memcpy(frame.data(), hbuf, sizeof(TensorHeader));
    if (!payload.empty()) {
      std::memcpy(frame.data() + sizeof(TensorHeader), payload.data(), payload.size());
    }
    st = ssl_write_exact(frame.data(), total);
    security::secure_zero(frame.data(), frame.size());
    if (!st) {
      return st;
    }
  } else {
    st = ssl_write_exact(hbuf, sizeof(TensorHeader));
    if (!st) {
      return st;
    }
    if (!payload.empty()) {
      st = ssl_write_exact(payload.data(), payload.size());
      if (!st) {
        return st;
      }
    }
  }
  c.bytes_sent.fetch_add(total, std::memory_order_relaxed);
  c.frames_sent.fetch_add(1, std::memory_order_relaxed);
  c.last_send_ms.store(ms_since(t0), std::memory_order_relaxed);
  return Status::OK();
}

Status TB3SocketTransport::recv_fd(Conn& c, Tensor* out, int timeout_ms) {
  if (!out) {
    return Status::fail(Errc::invalid_argument, "null out");
  }
  const int fd = c.fd.load(std::memory_order_acquire);
  if (fd < 0 || !c.ssl) {
    return Status::fail(Errc::disconnected, "no TLS connection");
  }
  const auto t0 = std::chrono::steady_clock::now();
  const auto deadline = t0 + std::chrono::milliseconds(timeout_ms);

  auto read_exact = [&](void* dst, size_t n) -> Status {
    auto* b = static_cast<uint8_t*>(dst);
    size_t off = 0;
    while (off < n) {
      // Check SSL_pending() before polling so already-decrypted TLS records
      // never deadlock wait_fd().
      int pending = 0;
      {
        std::lock_guard<std::mutex> slk(c.ssl_mu);
        pending = c.ssl ? SSL_pending(c.ssl) : 0;
      }
      if (pending == 0) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
          return Status::fail(Errc::timeout, "read timeout");
        }
        const int left = static_cast<int>(std::max<int64_t>(
            1, std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count()));
        if (!wait_fd(fd, POLLIN, left)) {
          return Status::fail(Errc::timeout, "read timeout");
        }
      }
      int r = 0;
      int err = SSL_ERROR_NONE;
      {
        std::lock_guard<std::mutex> slk(c.ssl_mu);
        if (!c.ssl) {
          return Status::fail(Errc::disconnected, "no TLS connection");
        }
        ERR_clear_error();
        const int chunk = static_cast<int>(std::min<size_t>(n - off, 1u << 24));
        r = SSL_read(c.ssl, b + off, chunk);
        if (r <= 0) {
          err = SSL_get_error(c.ssl, r);
        }
      }
      if (r > 0) {
        off += static_cast<size_t>(r);
        continue;
      }
      if (err == SSL_ERROR_WANT_READ || err == SSL_ERROR_WANT_WRITE) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
          return Status::fail(Errc::timeout, "read timeout");
        }
        const int left = static_cast<int>(std::max<int64_t>(
            1, std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count()));
        if (!wait_fd(fd, err == SSL_ERROR_WANT_READ ? POLLIN : POLLOUT, left)) {
          return Status::fail(Errc::timeout, "read timeout");
        }
        continue;
      }
      if (err == SSL_ERROR_ZERO_RETURN || r == 0) {
        return Status::fail(Errc::disconnected, "peer closed the TLS connection");
      }
      return Status::fail(Errc::disconnected, "TLS read failed");
    }
    return Status::OK();
  };

  std::byte hbuf[sizeof(TensorHeader)];
  auto st = read_exact(hbuf, sizeof(hbuf));
  if (!st) {
    if (st.code != Errc::timeout) {
      c.errors.fetch_add(1, std::memory_order_relaxed);
    }
    return st;
  }
  TensorHeader hdr{};
  st = decode_header(std::span<const std::byte>(hbuf, sizeof(hbuf)), &hdr);
  if (!st) {
    c.errors.fetch_add(1, std::memory_order_relaxed);
    return st;
  }
  if (opt_.max_payload_bytes && hdr.nbytes > opt_.max_payload_bytes) {
    // Refuse before allocating: a bogus length header is otherwise a one-packet
    // memory exhaustion attack.
    c.errors.fetch_add(1, std::memory_order_relaxed);
    return Status::fail(Errc::protocol, "frame declares " + std::to_string(hdr.nbytes) +
                                            " payload bytes, over the " +
                                            std::to_string(opt_.max_payload_bytes) + " byte limit");
  }
  out->header = hdr;
  try {
    out->payload.resize(static_cast<size_t>(hdr.nbytes));
  } catch (const std::bad_alloc&) {
    return Status::fail(Errc::oom, "cannot allocate " + std::to_string(hdr.nbytes) + " payload bytes");
  }
  if (hdr.nbytes > 0) {
    st = read_exact(out->payload.data(), static_cast<size_t>(hdr.nbytes));
    if (!st) {
      if (st.code != Errc::timeout) {
        c.errors.fetch_add(1, std::memory_order_relaxed);
      }
      return st;
    }
  }
  if (hdr.checksum != 0 && crc32(out->payload) != hdr.checksum) {
    c.errors.fetch_add(1, std::memory_order_relaxed);
    return Status::fail(Errc::protocol, "payload checksum mismatch");
  }
  c.bytes_recv.fetch_add(sizeof(TensorHeader) + out->payload.size(), std::memory_order_relaxed);
  c.frames_recv.fetch_add(1, std::memory_order_relaxed);
  c.last_recv_ms.store(ms_since(t0), std::memory_order_relaxed);

  if ((out->header.flags & kFlagAck) != 0 && c.ack_waiting.load(std::memory_order_acquire)) {
    // A registration is in progress on this connection: hand the ack to it and
    // tell this caller there was nothing for them.
    std::lock_guard<std::mutex> g(c.ack_mu);
    c.ack = std::move(*out);
    c.ack_ready = true;
    c.ack_cv.notify_all();
    return Status::fail(Errc::not_found, "frame consumed as a handshake ack");
  }
  return Status::OK();
}

Status TB3SocketTransport::send_tensor(NodeId peer, const TensorHeader& hdr,
                                       std::span<const std::byte> payload) {
  auto c = find(peer);
  if (!c) {
    return Status::fail(Errc::disconnected, "no connection to node " + std::to_string(peer));
  }
  std::lock_guard<std::mutex> g(c->send_mu);
  return send_fd(*c, hdr, payload);
}

Status TB3SocketTransport::send_tensor(NodeId peer, const Tensor& t) {
  return send_tensor(peer, t.header, t.payload);
}

Status TB3SocketTransport::recv_tensor(NodeId peer, Tensor* out, int timeout_ms) {
  auto c = find(peer);
  if (!c) {
    return Status::fail(Errc::disconnected, "no connection to node " + std::to_string(peer));
  }
  std::lock_guard<std::mutex> g(c->recv_mu);
  return recv_fd(*c, out, timeout_ms);
}

Status TB3SocketTransport::recv_any(NodeId* from, Tensor* out, int timeout_ms) {
  std::vector<std::shared_ptr<Conn>> live;
  {
    std::lock_guard<std::mutex> g(mu_);
    live.reserve(conns_.size());
    for (auto& [id, c] : conns_) {
      if (c && c->fd.load(std::memory_order_acquire) >= 0) {
        live.push_back(c);
      }
    }
  }
  if (live.empty()) {
    // Distinct from a peer closing on us: there is nothing to read from, but
    // no connection was just lost either.
    return Status::fail(Errc::not_found, "no connected peers");
  }
  // Service any connection that already has decrypted bytes buffered inside
  // OpenSSL before falling back to poll().
  for (const auto& c : live) {
    std::unique_lock<std::mutex> lk(c->recv_mu, std::try_to_lock);
    if (!lk.owns_lock()) {
      continue;
    }
    int pending = 0;
    {
      std::lock_guard<std::mutex> slk(c->ssl_mu);
      pending = c->ssl ? SSL_pending(c->ssl) : 0;
    }
    if (pending > 0) {
      if (from) {
        *from = c->peer;
      }
      return recv_fd(*c, out, timeout_ms);
    }
  }
  std::vector<pollfd> pfds;
  pfds.reserve(live.size());
  for (const auto& c : live) {
    pfds.push_back(pollfd{c->fd.load(std::memory_order_acquire), POLLIN, 0});
  }
  const int r = poll(pfds.data(), pfds.size(), timeout_ms);
  if (r < 0) {
    return io_err("poll");
  }
  if (r == 0) {
    return Status::fail(Errc::timeout, "no frame arrived");
  }
  for (size_t i = 0; i < pfds.size(); ++i) {
    if ((pfds[i].revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL)) == 0) {
      continue;
    }
    if (from) {
      *from = live[i]->peer;
    }
    if ((pfds[i].revents & POLLIN) == 0) {
      // Hung up with nothing left to read: report it rather than spinning on a
      // socket that will never become readable.
      return Status::fail(Errc::disconnected, "peer closed the connection");
    }
    std::lock_guard<std::mutex> g(live[i]->recv_mu);
    return recv_fd(*live[i], out, timeout_ms);
  }
  return Status::fail(Errc::timeout, "no readable peer");
}

Status TB3SocketTransport::send_local(const TensorHeader& hdr, std::span<const std::byte> payload) {
  if (!local_ring_.try_push(hdr, payload)) {
    return Status::fail(Errc::busy, "local ring full");
  }
  local_frames_.fetch_add(1, std::memory_order_relaxed);
  return Status::OK();
}

Status TB3SocketTransport::recv_local(Tensor* out) {
  if (!local_ring_.try_pop_into(out)) {
    return Status::fail(Errc::not_found, "local ring empty");
  }
  return Status::OK();
}

bool TB3SocketTransport::connected(NodeId peer) const {
  const auto c = find(peer);
  return c && c->fd.load(std::memory_order_acquire) >= 0;
}

std::vector<PeerStats> TB3SocketTransport::peers() const {
  std::vector<std::shared_ptr<Conn>> live;
  {
    std::lock_guard<std::mutex> g(mu_);
    for (const auto& [id, c] : conns_) {
      live.push_back(c);
    }
  }
  std::vector<PeerStats> out;
  out.reserve(live.size());
  for (const auto& c : live) {
    PeerStats p;
    p.id = c->peer;
    p.host = c->host;
    p.port = c->port;
    p.connected = c->fd.load(std::memory_order_acquire) >= 0;
    p.bytes_sent = c->bytes_sent.load();
    p.bytes_recv = c->bytes_recv.load();
    p.frames_sent = c->frames_sent.load();
    p.frames_recv = c->frames_recv.load();
    p.reconnects = c->reconnects.load();
    p.errors = c->errors.load();
    p.last_send_ms = c->last_send_ms.load();
    p.last_recv_ms = c->last_recv_ms.load();
    out.push_back(std::move(p));
  }
  std::sort(out.begin(), out.end(), [](const PeerStats& a, const PeerStats& b) { return a.id < b.id; });
  return out;
}

TransportTotals TB3SocketTransport::totals() const {
  TransportTotals t;
  for (const auto& p : peers()) {
    t.bytes_sent += p.bytes_sent;
    t.bytes_recv += p.bytes_recv;
    t.frames_sent += p.frames_sent;
    t.frames_recv += p.frames_recv;
    t.reconnects += p.reconnects;
    t.errors += p.errors;
    ++t.peers;
    if (p.connected) {
      ++t.connected_peers;
    }
  }
  t.local_frames = local_frames_.load();
  return t;
}

Status TB3SocketTransport::start_heartbeat(NodeId self,
                                           const std::vector<std::pair<std::string, uint16_t>>& peers) {
  self_id_ = self;
  hb_peers_ = peers;
  const int fd = ::socket(AF_INET, SOCK_DGRAM, 0);
  if (fd < 0) {
    return io_err("udp socket");
  }
  const int one = 1;
  setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(opt_.heartbeat_port);
  addr.sin_addr.s_addr = htonl(INADDR_ANY);
  if (bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    const auto st = io_err("udp bind");
    ::close(fd);
    return st;
  }
  set_nonblock(fd);
  hb_fd_ = fd;
  running_.store(true);
  hb_thread_ = std::thread([this] { hb_loop(); });
  return Status::OK();
}

void TB3SocketTransport::hb_loop() {
  // Datagram layout: magic | node id | payload (a short status blob the master
  // folds into worker load tracking).  Paced strictly by heartbeat_interval_ms
  // so incoming heartbeats cannot trigger a UDP ping-pong storm.
  const auto interval = std::chrono::milliseconds(std::max<uint32_t>(50, opt_.heartbeat_interval_ms));
  auto next_send = std::chrono::steady_clock::now();

  std::vector<sockaddr_in> dests;
  dests.reserve(hb_peers_.size());
  for (const auto& [host, port] : hb_peers_) {
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(port);
    if (resolve_host(host, &a.sin_addr)) {
      dests.push_back(a);
    }
  }

  while (running_.load()) {
    const auto now = std::chrono::steady_clock::now();
    if (now >= next_send) {
      std::string payload;
      {
        std::lock_guard<std::mutex> g(hb_mu_);
        payload = hb_payload_;
      }
      std::vector<uint8_t> buf(8 + payload.size());
      std::memcpy(buf.data(), &kTensorMagic, 4);
      std::memcpy(buf.data() + 4, &self_id_, 4);
      if (!payload.empty()) {
        std::memcpy(buf.data() + 8, payload.data(), payload.size());
      }
      for (const auto& a : dests) {
        (void)sendto(hb_fd_, buf.data(), buf.size(), 0, reinterpret_cast<const sockaddr*>(&a), sizeof(a));
      }
      next_send = now + interval;
    }

    const auto wait_ms = std::clamp<int>(
        static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(next_send - std::chrono::steady_clock::now())
                .count()),
        1, 50);
    pollfd pfd{hb_fd_, POLLIN, 0};
    if (poll(&pfd, 1, wait_ms) > 0 && (pfd.revents & POLLIN) != 0) {
      // Drain all ready datagrams in this tick without sending early.
      for (int drained = 0; drained < 32 && running_.load(); ++drained) {
        sockaddr_in from{};
        socklen_t sl = sizeof(from);
        uint8_t rbuf[1500];
        const ssize_t n = recvfrom(hb_fd_, rbuf, sizeof(rbuf), MSG_DONTWAIT,
                                   reinterpret_cast<sockaddr*>(&from), &sl);
        if (n < 8) {
          break;
        }
        uint32_t magic = 0;
        NodeId id = 0;
        std::memcpy(&magic, rbuf, 4);
        std::memcpy(&id, rbuf + 4, 4);
        RecvHandler handler;
        {
          std::lock_guard<std::mutex> g(mu_);
          handler = handler_;
        }
        if (magic == kTensorMagic && handler) {
          Tensor t;
          t.header.flags = kFlagHeartbeat;
          t.header.seq_id = id;
          t.payload.assign(reinterpret_cast<const std::byte*>(rbuf + 8),
                           reinterpret_cast<const std::byte*>(rbuf + n));
          t.header.nbytes = t.payload.size();
          handler(id, std::move(t));
        }
      }
    }
  }
}

}  // namespace oracle
