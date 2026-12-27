# Oracle

**Oracle** is a distributed LLM inference engine that pools RAM and compute across
multiple machines. Each node holds a contiguous slice of a model's layers; the
master/gateway owns token embedding (`token_embd`) and the output head
(`lm_head`), so workers only ever process intermediate hidden states over
mandatory **TLS 1.3 mTLS** links with post-request memory zeroization. The
master exposes a strict **OpenAI-compatible HTTP API**.

- **Architecture (authoritative v0.3+ design):** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- **Historical technical report (v0.1, prior to v0.2/M1 changes):** [`docs/oracle-technical-report.pdf`](docs/oracle-technical-report.pdf)

```
  client (curl / OpenAI SDK / any chat UI)
       │  POST /v1/chat/completions          (SSE or buffered, default --bind 127.0.0.1)
       ▼
  ┌───────────────────── MASTER / GATEWAY · node 0 ──────────────────────┐
  │ API key → rate limit → credit check → trust tier → priority queue    │
  │ tokenise · embed · layers [0, a) · lm_head · sample · KV local       │
  └───────────────────────────────┬──────────────────────────────────────┘
                                  │ f16 hidden states, ORCL frame over TLS 1.3 mTLS
                                  ▼
                    WORKER 1 · layers [a, b) · KV local
                    (no embed, no lm_head, zeroized after forward)
                                  │
                                  ▼
                    WORKER 2 · layers [b, L) · KV local
                    (returns final hidden states to master)
                                  │
                                  ▼
                MASTER runs lm_head locally, samples, repeats
```

---

## Quick start

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
ctest --test-dir build --output-on-failure
scripts/e2e_test.sh
```

Or download a checkpoint and run single-node:

```bash
scripts/fetch_model.sh                 # ~1.1 GB TinyLlama Q4_K_M into models/
MODEL=models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf SINGLE=1 NO_AUTH=1 \
  scripts/run_master.sh
```

Open <http://127.0.0.1:8000/> for the dashboard.

---

## What is in the box

| Area | What it does |
|---|---|
| **Model** | GGUF v3 reader, model inspection, synthetic Q4_0/Q8_0/F32 generator, dequantisers, llama-family transformer, tokeniser |
| **Transport & TLS** | Packed `ORCL` tensor frames over **mandatory OpenSSL 3 TLS 1.3 mTLS** (Ed25519 CA + optional SHA-256 cert pinning, zero plaintext fallback), HMAC handshake, reconnect, shared-memory local hop |
| **Privacy & Security** | Gateway-owned `embed` + `lm_head`, `OPENSSL_cleanse` post-request/KV/scratch zeroization, `CanaryVerifier` tamper detection, API keys, rate limiting, abuse bans, audit log, loopback-by-default HTTP bind |
| **Economy** | Thread-safe persistent `CreditLedger` (idempotent starter grant, compute-weighted multipliers, prefill discount, atomic write/fsync/rename, quarantine forfeiture) |
| **Backends & DAG** | `BackendRegistry` (CPU/Accelerate/Metal/CUDA/Vulkan/HIP/SYCL discovery, `--device`, `--cpu-only`, `--max-vram`, plugin-dir traversal guard) and single-level `TaskDag` + `validate_tool_calls` |
| **Orchestration** | Priority queue, request IDs, concurrency, resource-aware scoring, `trust_tier` / `pool_role` / sticky `quarantined` heartbeats, multi-predecessor worker accept loop |
| **OpenAI API & UI** | `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/credits`, `/v1/nodes`, `/health`, `/cluster`, `/metrics`, `/v1/security`, dashboard |

---

## Build

### Prerequisites

- **CMake ≥ 3.20** and a **C++20** compiler (Apple Clang / Clang / GCC)
- **OpenSSL 3** (mandatory for TLS 1.3 mTLS — zero plaintext fallback):
  - **macOS:** `brew install openssl@3` (CMake auto-hints `/opt/homebrew/opt/openssl@3` and `/usr/local/opt/openssl@3`)
  - **Debian / Ubuntu:** `sudo apt-get install libssl-dev`
- `cpp-httplib` is vendored in `third_party/`; JSON, BLAS kernels, and `CreditLedger`/`CanaryVerifier` are all in-tree. On macOS, Accelerate is linked automatically and a Metal GEMM path is included.

### Release build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

### Strict-warning build (`-Werror`)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DORACLE_WERROR=ON
cmake --build build -j
```

### Sanitizer builds

```bash
# AddressSanitizer + UndefinedBehaviorSanitizer
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DORACLE_SANITIZER=ASAN_UBSAN -DORACLE_WERROR=ON
cmake --build build-asan -j
ctest --test-dir build-asan --output-on-failure

# ThreadSanitizer
cmake -S . -B build-tsan -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DORACLE_SANITIZER=TSAN -DORACLE_WERROR=ON
cmake --build build-tsan -j
ctest --test-dir build-tsan \
  -R "ring_buffer|transport_tcp|tls_mtls|scheduler|credit_ledger|task_dag|gguf|security|canary|backend_registry" \
  --output-on-failure
```

### Optional CMake flags

| Flag | Default | Description |
|---|---|---|
| `-DORACLE_WERROR=ON` | `OFF` | Treat compiler warnings as errors (`-Wall -Wextra -Wpedantic -Wnon-virtual-dtor -Werror`) |
| `-DORACLE_SANITIZER=ASAN_UBSAN\|TSAN` | `OFF` | Enable ASan+UBSan or TSan |
| `-DORACLE_BUILD_PYTHON=ON` | `OFF` | Build the `pybind11` Python extension |
| `-DORACLE_BUILD_TESTS=OFF` | `ON` | Skip building CTest unit/integration targets |
| `-DORACLE_NATIVE_ARCH=ON` | `OFF` | Compile `oracle_compute` with `-march=native` |
| `-DORACLE_HAS_LLAMA_CPP=ON` | `OFF` | Define `ORACLE_HAS_LLAMA_CPP=1` if linking llama.cpp |

---

## Test & Verify

```bash
# 16 unit and integration test suites (ring_buffer, protocol, shard_plan,
# pipeline_tiny, transport_tcp, tls_mtls, gguf, quant, tokenizer, security,
# scheduler, json, credit_ledger, canary, task_dag, backend_registry)
ctest --test-dir build --output-on-failure

# Compare forward pass against independent NumPy reference (~5.8e-07 max abs diff)
scripts/verify_reference.sh

# Full 2-node TLS 1.3 mTLS mesh end-to-end check (API, strict JSON, virtual
# models, trust tiers, credits, streaming, concurrency, kill/recovery, audit log)
scripts/e2e_test.sh

# Reproducible loopback transport + synthetic Q4_0 inference benchmarks
python3 scripts/benchmark.py
```

`scripts/benchmark.py` uses Python 3 stdlib only and supports `--iters N`,
`--runs N`, `--max-tokens N`, `--scenarios LIST` (default:
`small-1node,small-2node-mtls,small-3node-mtls,medium-2node-mtls`), and `--json`
for raw machine-readable output.

---

## Models & Running a Mesh

Generate or inspect GGUF files with `oracle-model-info`:

```bash
./build/oracle-model-info models/model.gguf --split 32,32,32
./build/oracle-model-info --generate-synthetic /tmp/small_q4_0.gguf \
  --layers 4 --hidden 512 --ff 1024 --heads 8 --kv-heads 4 --vocab 512 --ctx 256 --quant Q4_0
```

**Quantisations executed:** F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0,
Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K.
**Architectures executed:** llama family (`llama`, `mistral`, `qwen2`,
`minicpm`, `deepseek`, `olmo`).

### Mandatory Inter-Node TLS 1.3 mTLS

All inter-node links (including localhost loopback) require OpenSSL 3 **TLS 1.3
mTLS** — there is zero plaintext fallback. Generate an ephemeral Ed25519 CA and
node certificates for local meshes or testing:

```bash
./build/oracle-engine-master --generate-certs certs/
# Prints ca_cert, ca_fingerprint, and node{0,1,2}_{cert,key} paths (keys chmod 0600)
```

Pass the credentials on the command line (or via `[security]` in
`configs/cluster.toml` / `configs/compose.toml`):

```bash
export ORACLE_CLUSTER_SECRET=$(openssl rand -hex 32)
export ORACLE_API_KEYS="demo:$(openssl rand -hex 24)"

# Worker 1 & Worker 2 (also accept --device FILTER, --cpu-only, --max-vram BYTES)
./build/oracle-engine-worker --config configs/cluster.toml --id 1 --model /models/model.gguf \
  --tls-ca certs/ca.crt --tls-cert certs/node1.crt --tls-key certs/node1.key \
  --tls-pin "<ca_fingerprint>"

./build/oracle-engine-worker --config configs/cluster.toml --id 2 --model /models/model.gguf \
  --tls-ca certs/ca.crt --tls-cert certs/node2.crt --tls-key certs/node2.key \
  --tls-pin "<ca_fingerprint>"

# Master (defaults to --bind 127.0.0.1; also accepts --device, --cpu-only, --max-vram)
./build/oracle-engine-master --config configs/cluster.toml --id 0 --model /models/model.gguf \
  --tls-ca certs/ca.crt --tls-cert certs/node0.crt --tls-key certs/node0.key \
  --tls-pin "<ca_fingerprint>"
```

> **Loopback-by-default HTTP:** `oracle-engine-master` binds HTTP to
> `127.0.0.1` by default and refuses to bind plaintext HTTP to any non-loopback
> address (`--bind 0.0.0.0`, etc.) unless `--allow-insecure-http` is explicitly
> passed. Place a TLS terminator/proxy in front of the gateway for remote access.

---

## OpenAI-Compatible API

By default, responses from `/v1/chat/completions` and `/v1/completions` emit
**strict OpenAI JSON** with **no `"oracle"` extension field**. Pass
`X-Oracle-Include-Metadata: true` to opt in to the `"oracle"` timing/credit
object.

| Endpoint | Auth | Notes |
|---|---|---|
| `GET /health` | Open (configurable) | `ok` / `degraded` / `down`, live worker count, uptime |
| `GET /v1/models` | Open when health is open | Virtual models `oracle-auto`, `oracle-think`, `oracle-fast` + loaded model |
| `GET /v1/credits` | Bearer key | Authenticated member `account`, `balance`, `quarantined`, and `policy` |
| `GET /v1/nodes` | Bearer key | Local `BackendRegistry` devices + cluster nodes (`trust_tier`, `pool_role`, `quarantined`, health) |
| `POST /v1/chat/completions` | Bearer key | Streaming (SSE) & buffered; strict OpenAI JSON by default |
| `POST /v1/completions` | Bearer key | Legacy text completion; strict OpenAI JSON by default |
| `GET /cluster` | Bearer key | Pipeline DAG, node stats, links, scheduler (admin sees full audit log) |
| `GET /metrics` | Open | Prometheus text exposition format |
| `GET /v1/security` | Admin key | Full security state |
| `GET /` | Open | Single-page dashboard |

### Response & Request Headers

- **Response headers:** `X-Oracle-Request-Id`, `X-Oracle-Model-Tier` (`auto`|`think`|`fast`), `X-Oracle-Credits-Charged`, `X-Oracle-Credits-Remaining`
- **Request headers:**
  - `X-Oracle-Include-Metadata: true` — opt in to `"oracle":{...}` in JSON body
  - `X-Oracle-Trust-Tier: standard|trusted|attested` — returns `400` on invalid value, `503` if the pipeline has no eligible healthy non-quarantined nodes satisfying that tier

### `curl` Examples

```bash
export API_KEY="sk-oracle-..."
export BASE="http://127.0.0.1:8000"

# Health, models (lists oracle-auto, oracle-think, oracle-fast), credits, nodes
curl -sS "${BASE}/health"
curl -sS -H "Authorization: Bearer ${API_KEY}" "${BASE}/v1/models"
curl -sS -H "Authorization: Bearer ${API_KEY}" "${BASE}/v1/credits"
curl -sS -H "Authorization: Bearer ${API_KEY}" "${BASE}/v1/nodes"

# Strict OpenAI chat completion (no "oracle" field in JSON; metadata in X-Oracle-* headers)
curl -sSi -X POST "${BASE}/v1/chat/completions" \
  -H "Authorization: Bearer ${API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"model":"oracle-auto","messages":[{"role":"user","content":"hello"}],"max_tokens":16,"temperature":0}'

# Opt-in metadata block + explicit trust tier + fast tier
curl -sS -X POST "${BASE}/v1/chat/completions" \
  -H "Authorization: Bearer ${API_KEY}" \
  -H "Content-Type: application/json" \
  -H "X-Oracle-Include-Metadata: true" \
  -H "X-Oracle-Trust-Tier: standard" \
  -d '{"model":"oracle-fast","messages":[{"role":"user","content":"hi"}],"max_tokens":16,"temperature":0}'

# Legacy completions endpoint
curl -sS -X POST "${BASE}/v1/completions" \
  -H "Authorization: Bearer ${API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"model":"oracle-think","prompt":"hello","max_tokens":16}'
```

---

## Benchmarks

### Measured Local Loopback Benchmarks (Encrypted TLS 1.3 mTLS + Synthetic Q4_0 GGUF)

Captured via `python3 scripts/benchmark.py` on commit `4980903` (Release build,
`-DORACLE_WERROR=ON`, zero compiler warnings).

#### Host Environment

| Property | Value |
| --- | --- |
| OS | macOS 15.8.3 (24H241) |
| Kernel / Arch | `x86_64` — `Darwin ONouh.local 24.6.0 Darwin Kernel Version 24.6.0: Sun Oct 11 23:36:58 PDT 2026; root:xnu-11417.140.69.713.47~2/RELEASE_X86_64 x86_64` |
| CPU | Intel(R) Core(TM) i5-8259U CPU @ 2.30GHz |
| Cores (phys / logical) | 4 / 8 |
| RAM | 16.0 GiB |
| Compiler | `Apple clang version 17.0.0 (clang-1700.6.4.2)` |
| OpenSSL | `OpenSSL 3.6.3 9 Jun 2026 (Library: OpenSSL 3.6.3 9 Jun 2026)` |
| CMake | `cmake version 4.4.5` |
| Python | 3.15.2 |
| Git commit | `4980903` |

#### Benchmark A — Encrypted TLS 1.3 mTLS Loopback Transport

Iterations per payload: **200** | Protocol: **TLSv1.3 mTLS** | Units: `MB/s` = 10^6 B/s, `MiB/s` = 2^20 B/s, `Gb/s` = 10^9 b/s

| Payload | RTT p50 (ms) | RTT p95 (ms) | RTT p99 (ms) | RTT min (ms) | One-way MB/s | One-way Gb/s | Round-trip MB/s | Round-trip Gb/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 KiB | 0.182 | 0.286 | 0.359 | 0.160 | 84.0 | 0.67 | 168.1 | 1.34 |
| 128 KiB | 0.959 | 1.345 | 1.600 | 0.858 | 127.6 | 1.02 | 255.1 | 2.04 |
| 1 MiB | 6.991 | 8.154 | 8.347 | 6.542 | 146.9 | 1.18 | 293.9 | 2.35 |
| 8 MiB | 57.702 | 64.765 | 68.003 | 54.465 | 142.8 | 1.14 | 285.5 | 2.28 |

- The **16 KiB decode-hop** frame clears the `< 5 ms` gate comfortably at **0.182 ms p50** (0.286 ms p95, 0.359 ms p99).
- The **8 MiB bulk** loopback throughput (`142.8 MB/s` / `1.14 Gb/s` one-way, `285.5 MB/s` / `2.28 Gb/s` round-trip) reflects **single-core OpenSSL TLS 1.3 encryption/decryption over loopback** on this i5-8259U CPU — not Thunderbolt 3 NIC bandwidth.

#### Synthetic Q4_0 GGUF Models

| Model | Layers | Hidden | FF | Heads (Q/KV) | Vocab | Ctx | Quant | Size (MiB) | Gen (ms) |
| --- | ---: | ---: | ---: | :---: | ---: | ---: | :---: | ---: | ---: |
| small | 4 | 512 | 1024 | 8/4 | 512 | 256 | Q4_0 | 5.38 | 113.2 |
| medium | 8 | 1024 | 2048 | 16/4 | 512 | 256 | Q4_0 | 38.90 | 716.3 |

#### Benchmark B — Synthetic Q4_0 GGUF Inference Pipeline (OpenAI SSE)

1 warmup + 5 timed streaming requests per scenario (`max_tokens=24`).

| Scenario | Nodes | mTLS | TTFT p50/p95/p99 (ms) | Decode (tok/s) | ITL p50/p95/p99 (ms) | Peak Total RSS (MiB) |
| --- | ---: | :---: | ---: | ---: | ---: | ---: |
| `small-1node` | 1 | single | 240.2 / 245.1 / 245.9 | 205.80 | 4.6 / 7.1 / 10.4 | 11.5 |
| `small-2node-mtls` | 2 | yes | 221.1 / 272.6 / 280.8 | 212.59 | 4.4 / 8.0 / 9.2 | 21.6 |
| `small-3node-mtls` | 3 | yes | 326.3 / 357.1 / 360.1 | 150.94 | 6.3 / 9.3 / 14.8 | 29.2 |
| `medium-2node-mtls` | 2 | yes | 1685.3 / 1864.3 / 1883.1 | 34.38 | 28.4 / 35.1 / 37.2 | 57.3 |

#### Peak RSS Breakdown (MiB)

| Scenario | Peak Simultaneous Total (MiB) | Per-process Peak (MiB) |
| --- | ---: | --- |
| `small-1node` | 11.5 | `master-0`: 11.5 |
| `small-2node-mtls` | 21.6 | `master-0`: 11.2, `worker-1`: 10.4 |
| `small-3node-mtls` | 29.2 | `master-0`: 9.7, `worker-1`: 9.0, `worker-2`: 10.5 |
| `medium-2node-mtls` | 57.3 | `master-0`: 29.2, `worker-1`: 28.1 |

### Theoretical 70B Q4 Thunderbolt 3 Projections (Analytical / Not Measured)

> **Disclaimer:** The figures below are analytical back-of-the-envelope
> estimates only. Real 70B multi-node Thunderbolt 3 hardware benchmarks have
> **NOT** yet been measured on this platform.

- **Weights:** ~40 GiB at Q4 split across 3 nodes ≈ **13–14 GiB/node** resident RAM (plus local KV cache, scaled by `context_length` and `n_kv_heads`).
- **Decode activation payload:** 1 token × 8192 hidden dim × 2 B (F16) = **16 KiB** per pipeline hop (≈ 3.3 µs wire time at 40 Gb/s TB3 raw bandwidth, before TLS/TCP framing overhead).
- **Primary bottleneck:** On CPU-only nodes, per-token latency is dominated by local memory bandwidth reading ~40 GiB of weights per generated token across the cluster, not inter-node activation transfers.

---

## Layout

```
include/oracle/{types,compute,economy,model,tb3,shard,orch,runner,security,util}
src/{compute,economy,model,tb3-transport,mem-shard-manager,orchestrator-core,orch,metal-cpu-runner,security}
apps/       oracle-engine-master · oracle-engine-worker · oracle-engine-bench-net · oracle-model-info
configs/    cluster.toml · single.toml · compose.toml · api_keys.example
docs/       ARCHITECTURE.md · oracle-technical-report.pdf
scripts/    build.sh · benchmark.py · e2e_test.sh · verify_reference.sh · run_master.sh · run_worker.sh
tests/      16 CTest suites + NumPy reference + synthetic GGUF fixture
```

## License

See [LICENSE](LICENSE).
