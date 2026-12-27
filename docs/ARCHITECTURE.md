# Oracle Architecture Specification

> **Status**: Authoritative target design specification (v0.3+).
> **Baseline**: Built on top of merged v0.2 (`oracle-distributed-inference`) and the original v0.1 technical report ([`oracle-technical-report.pdf`](oracle-technical-report.pdf)).
> **Milestone tracking**: Every section explicitly distinguishes what is **Implemented in Milestone 1** (this repository) from **Planned in Milestone 2+** (requires external `ggml` checkout, network shard hosting, or OS daemon installers).

---

## 1. Vision & Scope

**Oracle** is a universal hardware-pooling AI inference platform that turns heterogeneous member devices into a coordinated inference mesh. When a member joins a pool and contributes compute/memory, they receive a persistent token credit allocation and can consume both large reasoning models and fast small executor models.

The mesh organizes devices into **capability-tiered pools**:

| Tier | Typical Hardware | Role |
|---|---|---|
| **Large-Shard Pool** | High RAM / high-bandwidth links (TB3, LAN, fast WAN) | Holds replicated contiguous layer slices `[L_start, L_end)` of a large **Thinker** model (e.g., 70B Q4) |
| **Small-Executor Pool** | Lower RAM / higher-latency consumer devices | Holds complete **Small Writer/Actor** models (e.g., 1B–8B Q4) to execute delegated writing and structured `tool_calls` subtasks |
| **Trusted Gateway / Client** | Operator-controlled coordinator or user's local host | Owns plaintext prompts, tokenization, detokenization, `token_embd`, `output_norm` + `lm_head`, Task DAG orchestration, credit ledger, and canary verification |

---

## 2. Network & Trust Model

- **Target deployment**: Semi-trusted, opt-in pools / clubs over Thunderbolt 3, LAN, or WAN (e.g., friends, labs, startups, or gated communities) coordinated by a central hub. The architecture is intentionally expandable to broader open networks in future milestones.
- **Identity**: Every node generates a local Ed25519 / mTLS keypair on join (private key never leaves the node, stored with strict OS permissions `0600` or OS keychain). Onboarding pins the gateway's CA certificate SHA-256 fingerprint to prevent first-join MITM.
- **Authentication**:
  - Inter-node plane: Mutual TLS 1.3 (mTLS) + CA/cert pinning + optional HMAC-SHA256 cluster handshake.
  - Client plane: Bearer API keys (stored as SHA-256 digests, compared in constant time) or mTLS client certificates, plus per-key token-bucket rate limits, abuse bans, and concurrency caps.

---

## 3. Always-On Encryption & Zero Plaintext Bypass

- **Inter-node transport (`oracle_tb3`)**:
  - Enforces **TLS 1.3 minimum (and maximum)** via OpenSSL 3 (`find_package(OpenSSL 3 REQUIRED)`).
  - Enforces **mutual authentication (mTLS)** (`SSL_VERIFY_PEER | SSL_VERIFY_FAIL_IF_NO_PEER_CERT`) on **every** inter-node link: WAN, LAN, Thunderbolt 3, and localhost loopback.
  - **Zero plaintext bypass**: `TB3SocketTransport::listen()` and `connect()` fail closed when TLS credentials are absent or invalid.
  - Optional **SHA-256 certificate / CA fingerprint pinning** is checked after every handshake (`verify_peer_pin`).
  - No custom hand-rolled cryptography (no homemade Noise protocol over raw primitives).
- **Client HTTP edge**:
  - Non-loopback binds MUST use TLS 1.3 (HTTPS) unless an operator explicitly passes `--allow-insecure-http` for isolated dev/container setups.
  - Plaintext HTTP is permitted by default strictly on `127.0.0.1` / `::1` (loopback-only gateways).
- **Status**: Inter-node mandatory TLS 1.3 mTLS, pinning, and loopback-default HTTP binding are **Implemented in Milestone 1**. Native HTTPS listener termination on the client HTTP edge is **Planned in Milestone 2**.

---

## 4. Privacy, Activation Boundary & Zeroization

### 4.1 Gateway-Owned Embeddings & LM Head

To minimize what semi-trusted worker nodes can observe:

1. **Trusted Gateway / Client ONLY**:
   - Plaintext prompts and conversation history
   - Tokenization and detokenization
   - Input embedding lookup (`token_embd.weight`)
   - Final RMSNorm (`output_norm.weight`) and LM head projection (`output.weight`)
   - Sampling and `tool_calls` validation
2. **Worker Nodes (`i > 0`)**:
   - Load **only** their assigned middle layer range `[L_start, L_end)` — never `token_embd`, `output_norm`, or `output`.
   - Never receive raw token IDs or plaintext text, and never emit final logits.
   - The final worker stage returns **final hidden-state activations** to the gateway, which runs `lm_head` locally.

### 4.2 Immediate Post-Request Zeroization

- All host-RAM activation tensors (`Tensor::zeroize()`), per-sequence KV caches (`KvCache::zeroize()` and `~KvCache()`), forward-pass scratch buffers, and TLS write staging buffers are wiped via `OPENSSL_cleanse` (`oracle::security::secure_zero`) immediately after each request completes, fails, or aborts.
- In the `ggml` backend milestone, device VRAM tensors must likewise be zeroed via backend memset immediately after request completion or abort.
- Zero logging or disk persistence of prompts, activations, or KV caches.

### 4.3 Trust-Tier Routing & Documented Non-TEE Threat Model

- Clients control node eligibility with the `X-Oracle-Trust-Tier` header:
  - `standard` (default): any healthy, non-quarantined verified pool member.
  - `trusted`: operator-owned or explicitly trusted nodes only.
  - `attested`: reserved for Confidential Computing / TEE nodes presenting valid remote attestation quotes.
- **Explicit limitation**: On **non-TEE semi-trusted peers**, a compromised or malicious peer still processes mid-layer activations in memory during execution. Gateway-owned embeddings/LM head, zeroization, and TLS 1.3 raise the bar substantially and eliminate plaintext/disk/wire exposure, but they are **not** equivalent to homomorphic encryption or hardware TEEs. Users with strict confidentiality requirements must route with `X-Oracle-Trust-Tier: trusted` or `attested`.

---

## 5. Coordinator-Managed Shard Distribution

- A joining member runs `oracle join` (Milestone 2 daemon), probes local hardware, receives its assigned `[L_start, L_end)` range, and downloads/caches **only** the tensors needed for its shard via HTTP byte-range fetch from a GGUF URL/hub or pre-split shard manifest.
- Nodes that already have a full local GGUF file memory-map it and bind only their assigned tensors (`[L_start, L_end)`), avoiding full weight duplication in RAM.
- **Status**: Local partial-range binding from a full GGUF is **Implemented in Milestone 1**. Coordinator-managed HTTP byte-range shard fetching is **Planned in Milestone 2**.

---

## 6. Mandatory Dynamic `ggml` Compute Engine (Target Architecture)

In the target v0.3+ platform, **`ggml` dynamic backends** serve as the single mandatory compute engine across Windows, macOS, and Linux, retiring the in-tree custom `GgufRunner` so Oracle's C++20 core focuses strictly on encrypted transport, sharding, canary verification, credit accounting, and orchestration.

### 6.1 Build & Packaging Strategy (One Distribution per OS)

- `GGML_BACKEND_DL=ON` and `GGML_NATIVE=OFF` so backends compile as runtime-loadable shared plugins (`.dll` / `.dylib` / `.so`) rather than hard-linked dependencies.
- `GGML_CPU_ALL_VARIANTS=ON` on `x86_64` builds so `ggml` automatically selects the fastest supported SIMD tier (SSE4.2, AVX2, AVX-512, etc.) without `SIGILL` crashes on older CPUs.
- Bundled plugins per OS:
  - **macOS (Apple Silicon & Intel)**: `ggml-metal`, `ggml-blas` (Accelerate), `ggml-cpu`.
  - **Windows (x64 / ARM64)**: `ggml-cuda`, `ggml-vulkan`, `ggml-hip` (ROCm), `ggml-sycl`, `ggml-cpu-*`.
  - **Linux (x64 / ARM64)**: `ggml-cuda`, `ggml-vulkan`, `ggml-hip` (ROCm), `ggml-sycl`, `ggml-cpu-*` (with NEON / KleidiAI on ARM64).
- Missing GPU vendor drivers fail to load silently and cleanly fall back to Vulkan or `ggml-cpu` without crashing on startup.

### 6.2 Registry-Only C++20 Runtime

- Never link directly against backend-specific init APIs (e.g., `ggml_backend_cuda_init`).
- At startup, load plugins **exclusively** from Oracle's trusted application library directory via `ggml_backend_load_all_from_path()` — never from untrusted working directories (prevents DLL / shared-object hijacking).
- Enumerate hardware via `ggml_backend_dev_count()`, `ggml_backend_dev_get()`, `ggml_backend_dev_type()`, and `ggml_backend_dev_memory()`; prioritize discrete/integrated GPUs with automatic hybrid fallback to `ggml-cpu` via `ggml_backend_sched`.
- Expose discovered device capabilities (backend kind, free/total VRAM or unified memory) to the orchestrator on join so shard layer counts are allocated accurately.
- Honor `--device`, `--cpu-only`, and `--max-vram` overrides so contributors can isolate or cap hardware usage.

### 6.3 Split-Layer Sharding & Reference Determinism

- Oracle builds its `NodeRunner` directly on `ggml` tensors/graphs and GGUF metadata loading (not a monolithic full-model inference loop) to preserve exact `[L_start, L_end)` execution control.
- `ggml-cpu` is the canonical portable reference backend for deterministic CI verification and gateway-side canary precomputation.
- **Milestone 1 Status**: `BackendRegistry` (`include/oracle/compute/backend_registry.hpp`) enforces trusted absolute plugin directory validation, probes CPU/RAM and macOS Metal capabilities, honors `--device`/`--cpu-only`/`--max-vram`, and classifies nodes into `LargeShard` vs. `SmallExecutor`, backed by the in-tree portable `GgufRunner` until `ggml` is vendored in Milestone 2.

---

## 7. Capability-Tiered Pools & Churn Resilience

- Nodes are classified on join by available RAM/VRAM, compute throughput, and link latency:
  - **Large-Shard Pool**: High-RAM, low-latency nodes hold shards of the large Thinker model with **overlapping stage replicas** so multiple nodes can cover the same `[L_start, L_end)` range.
  - **Small-Executor Pool**: Smaller or higher-latency nodes serve whole small Writer/Actor models rather than bottlenecking the large pipeline.
- Dynamic per-request path routing selects the highest-scoring healthy replica per stage (considering RAM headroom, CPU load, active requests, queue depth, link latency, and trust tier), skips dead/quarantined peers, and supports request-level retry on mid-stream failure.
- **Milestone 1 Status**: Worker resource scoring, health/link separation, dead-stage refusal, trust tier, pool role, and quarantine state are **Implemented in Milestone 1**. Automatic multi-replica path switching and live epoch re-sharding are **Planned in Milestone 2**.

---

## 8. Hybrid Persistent Credit Ledger & Canary Verification

### 8.1 Credit Earning & Compute-Weighted Pricing

- **Starter grant**: Verified new members receive a small starter credit grant upon passing the deterministic join probe.
- **Continuous earning**: Work-weighted credits earned per verified forward pass (`layers × tokens × work_rate`), plus a small passive standby stipend for keeping an assigned shard loaded and healthy.
- **Persistence**: Atomic write-temp-fsync-rename persistence keyed by member identity/key on the coordinator.
- **Compute-weighted pricing**:
  - `credits = (prompt_tokens × prefill_discount + completion_tokens) × model_multiplier`
  - Typical defaults: `1×` for small executor (`oracle-fast`), `20×` for large thinker (`oracle-think` / `oracle-auto`), `0.25×` prefill discount.
- **Zero balance**: Requests return HTTP `402 Payment Required` with an OpenAI-shaped error (with optional fallback to small/local-only tier for active contributors).

### 8.2 Probabilistic Canary Spot-Checking

- **Join probe**: Before receiving a starter grant or serving traffic, a joining node must reproduce a deterministic test vector through its assigned shard within tolerance.
- **Steady-state spot checks**: Sample ~1–5% of traffic with canary activations and compare outputs against a trusted reference or precomputed digest using **cosine similarity** and **relative L2 error** (rejecting NaN/Inf immediately).
- **Enforcement**: Repeated or severe verification failures forfeit accumulated credits and quarantine/ban the node from scheduling.
- **Milestone 1 Status**: `CreditLedger` and `CanaryVerifier` primitives, atomic persistence, pricing enforcement, and `/v1/credits` are **Implemented in Milestone 1**. Live periodic canary injection across multi-node workers is **Planned in Milestone 2**.

---

## 9. Always-Thinker + Schema-Constrained Task DAG Orchestration

1. **Always-Thinker Entry Point**: Every request starts at the distributed Large Thinker unless the caller explicitly requests `model: "oracle-fast"`. No heuristic pre-router tries to guess prompt complexity. Short or trivial requests are answered directly in one pass.
2. **Schema-Constrained Task DAG**: For multi-step, long-form, or parallelizable tasks, the Large Thinker emits a compact, grammar-constrained JSON Task DAG specifying:
   - `subtasks`: bounded list (`<= 16`) with unique `id`, `depends_on` edges, target `capability`, `trust_tier`, `max_tokens`, minimal self-contained `prompt`, and optional `declared_tools`.
   - `synthesize`: optional Thinker synthesis/verification pass for merging parallel outputs.
3. **Privacy Compartmentalization**: Small Writer/Actor nodes receive **only** their scoped subtask payload and resolved dependency outputs — **never** the full user conversation history.
4. **Trust-Tier Enforcement**: Subtasks tagged `trusted` or `attested` route exclusively to eligible nodes; requests fail cleanly if no eligible healthy node exists.
5. **Bounded Execution & Fallback**:
   - Single-level delegation depth (Small models cannot recursively spawn sub-DAGs; validator rejects nested DAG directives).
   - Acyclic graph validation (Kahn topological sort) prevents deadlocks.
   - Per-subtask timeout and max **1 retry** on an alternate peer.
   - If no healthy Small Writer/Actor nodes are available, execution gracefully falls back to completing on the Large Thinker.
- **Milestone 1 Status**: `TaskDag` parser/validator, cycle/depth checks, concurrent DAG executor with retry/timeout/fallback, virtual model routing (`oracle-auto`, `oracle-think`, `oracle-fast`), and `tool_calls` validator are **Implemented in Milestone 1**. Constrained grammar sampling inside `ggml` for native Thinker DAG emission is **Planned in Milestone 2**.

---

## 10. Strictly Client-Side Action Boundary

- Neither the Oracle gateway nor any contributor node **ever** executes tools, shell commands, arbitrary code, file I/O, or outbound API calls.
- When the Large Thinker delegates an action step, the Small Writer/Actor model generates grammar-constrained, schema-validated OpenAI `tool_calls` / MCP action directives.
- The gateway validates every generated tool call against the request's `declared_tools` allowlist (rejecting undeclared names and non-object arguments) and tags each call with risk metadata (`read_only` vs. `state_changing`).
- The requesting client (or external user-controlled MCP host) enforces local approval/sandboxing policies, executes the action with local credentials/files, and sends the tool result back on the next turn.
- Remote sandboxed execution (code runner, web fetch) belongs strictly in an external client-configured MCP server outside Oracle's mesh.

---

## 11. Drop-In OpenAI API & Cross-OS CLI Daemon

### 11.1 OpenAI-Compatible HTTP API

- Endpoints:
  - `POST /v1/chat/completions` (buffered and SSE streaming, `tool_calls`)
  - `POST /v1/completions` (buffered and SSE streaming)
  - `GET /v1/models` (lists `oracle-auto`, `oracle-think`, `oracle-fast`, plus loaded model)
  - `GET /v1/credits` (authenticated member balance and pricing policy)
  - `GET /v1/nodes` (discovered backend devices, pool roles, trust tiers, quarantine & health)
  - `GET /health`, `GET /cluster`, `GET /metrics`, `GET /v1/security`, `GET /` (dashboard)
- **Strict SDK compatibility**: Default JSON responses emit **only** standard OpenAI fields (no custom `"oracle": {...}` block unless the caller explicitly sends `X-Oracle-Include-Metadata: true`).
- **Headers**:
  - Request: `Authorization: Bearer <key>`, `X-Oracle-Trust-Tier`, `X-Oracle-Include-Metadata`
  - Response: `X-Oracle-Request-Id`, `X-Oracle-Model-Tier`, `X-Oracle-Credits-Charged`, `X-Oracle-Credits-Remaining`

### 11.2 Cross-OS Contributor CLI Daemon (Milestone 2 Target)

- Single cross-OS CLI binary: `oracle join`, `oracle status`, `oracle leave`.
- Onboarding command:
  ```bash
  oracle join --gateway <addr> --invite <one-time-token> --ca-fingerprint <sha256> \
    [--device <filter>] [--max-vram <bytes>] [--cpu-only]
  ```
- Generates a local Ed25519/mTLS keypair, pins the gateway CA, auto-detects `ggml` hardware backends, passes the deterministic join probe, and serves assigned shards as a background daemon (`launchd` on macOS, `systemd` on Linux, Windows Service on Windows).
- Exposes a loopback-only control/status endpoint (Unix socket / named pipe / `127.0.0.1`) so an optional desktop tray UI can be added later without bloating the C++20 core.

---

## 12. Delivery Roadmap

| Milestone | Scope | Status |
|---|---|---|
| **M0 — v0.2 Baseline** | GGUF reader/quantizer/tokenizer, static linear mesh, HMAC handshake, API keys, rate limiter, priority scheduler, dashboard, CI, NumPy reference check | Merged onto `main` |
| **M1 — Architecture, mTLS & MVP Foundations** | This spec; PR bug/UB/race fixes; strict CMake (`-Wall -Wextra -Wpedantic`, sanitizer presets); mandatory OpenSSL 3 TLS 1.3 mTLS + cert pinning; gateway-owned `embed`+`lm_head`; `OPENSSL_cleanse` zeroization; `BackendRegistry` (`GGML_BACKEND_DL`-ready); `CreditLedger` + `/v1/credits`; `CanaryVerifier`; `TaskDag` + `validate_tool_calls`; strict OpenAI JSON + `X-Oracle-*` headers + `/v1/nodes`; ASan/UBSan/TSan verification; encrypted loopback + synthetic Q4_0 benchmarks | **In progress (this session)** |
| **M2 — Production `ggml` & Onboarding** | Vendor/link `ggml` with `GGML_BACKEND_DL=ON`, `GGML_NATIVE=OFF`, `GGML_CPU_ALL_VARIANTS=ON`; retire custom `GgufRunner`; VRAM buffer zeroization; grammar-constrained DAG/tool sampling; coordinator-managed HTTP byte-range shard downloads; multi-replica dynamic path routing; live periodic canary injection; native HTTPS client edge; `oracle join` daemon (`launchd`/`systemd`/Windows Service) | Planned |
| **M3 — Scale & Confidential Compute** | Multi-node TB3 + WAN real-world 70B Q4 benchmarks; continuous batching / paged KV cache; TEE remote-attestation quotes (`attested` trust tier); optional thin desktop tray UI | Future |
