#!/usr/bin/env python3
"""Reproducible loopback benchmark suite for Oracle Engine (stdlib only).

Runs:
  A. Encrypted TLS 1.3 mTLS loopback transport sweep via oracle-engine-bench-net
     at 16 KiB, 128 KiB, 1 MiB, and 8 MiB.
  B. Synthetic Q4_0 GGUF inference pipeline over real master/worker processes
     with TLS 1.3 mTLS loopback and streaming OpenAI HTTP SSE:
       - Small  (4L, H=512,  FF=1024, 8Q/4KV, Q4_0): 1-node, 2-node, 3-node
       - Medium (8L, H=1024, FF=2048, 16Q/4KV, Q4_0): 2-node

Emits host hardware/software specs, Markdown summary tables, and structured
JSON (raw JSON only when --json is passed).
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

NET_PAYLOAD_SIZES = [16384, 131072, 1048576, 8388608]
DEFAULT_PROMPT = "hello world the quick brown fox jumps over the lazy dog"


def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = p * (len(s) - 1)
    lo = int(idx)
    hi = min(len(s) - 1, lo + 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def summary_stats(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"min": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0, "mean": 0.0}
    return {
        "min": round(min(values), 3),
        "p50": round(percentile(values, 0.50), 3),
        "p95": round(percentile(values, 0.95), 3),
        "p99": round(percentile(values, 0.99), 3),
        "max": round(max(values), 3),
        "mean": round(sum(values) / len(values), 3),
    }


def run_cmd_line(args: List[str], timeout: float = 5.0) -> str:
    try:
        proc = subprocess.run(
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
            check=False,
        )
        for line in proc.stdout.splitlines():
            line = line.strip()
            if line:
                return line
    except Exception:
        pass
    return "unknown"


def read_text_file(path: str) -> Optional[str]:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None


def collect_system_specs(repo_root: Path) -> Dict[str, Any]:
    sys_name = platform.system()
    uname_full = run_cmd_line(["uname", "-a"])
    os_name = platform.platform()
    cpu_brand = platform.processor() or "unknown"
    physical_cores: Optional[int] = None
    logical_cores: Optional[int] = os.cpu_count()
    ram_bytes: Optional[int] = None

    if sys_name == "Darwin":
        prod = run_cmd_line(["sw_vers", "-productName"])
        ver = run_cmd_line(["sw_vers", "-productVersion"])
        build = run_cmd_line(["sw_vers", "-buildVersion"])
        if prod != "unknown" and ver != "unknown":
            os_name = f"{prod} {ver} ({build})" if build != "unknown" else f"{prod} {ver}"
        brand = run_cmd_line(["sysctl", "-n", "machdep.cpu.brand_string"])
        if brand != "unknown":
            cpu_brand = brand
        phys = run_cmd_line(["sysctl", "-n", "hw.physicalcpu"])
        if phys.isdigit():
            physical_cores = int(phys)
        logi = run_cmd_line(["sysctl", "-n", "hw.logicalcpu"])
        if logi.isdigit():
            logical_cores = int(logi)
        mem = run_cmd_line(["sysctl", "-n", "hw.memsize"])
        if mem.isdigit():
            ram_bytes = int(mem)
    elif sys_name == "Linux":
        os_rel = read_text_file("/etc/os-release")
        if os_rel:
            for line in os_rel.splitlines():
                if line.startswith("PRETTY_NAME="):
                    os_name = line.split("=", 1)[1].strip().strip('"')
                    break
        cpuinfo = read_text_file("/proc/cpuinfo")
        if cpuinfo:
            core_ids = set()
            phys_id = "0"
            for line in cpuinfo.splitlines():
                if line.startswith("model name") and cpu_brand in ("", "unknown", platform.processor()):
                    cpu_brand = line.split(":", 1)[1].strip()
                elif line.startswith("physical id"):
                    phys_id = line.split(":", 1)[1].strip()
                elif line.startswith("core id"):
                    core_ids.add((phys_id, line.split(":", 1)[1].strip()))
            if core_ids:
                physical_cores = len(core_ids)
        meminfo = read_text_file("/proc/meminfo")
        if meminfo:
            for line in meminfo.splitlines():
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        ram_bytes = int(parts[1]) * 1024
                    break

    openssl_bin = shutil.which("openssl") or ""
    if sys_name == "Darwin":
        for candidate in ("/opt/homebrew/opt/openssl@3/bin/openssl", "/usr/local/opt/openssl@3/bin/openssl"):
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                openssl_bin = candidate
                break

    git_sha = run_cmd_line(["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"])
    return {
        "os": os_name,
        "uname": uname_full,
        "machine": platform.machine(),
        "cpu_brand": cpu_brand,
        "physical_cores": physical_cores,
        "logical_cores": logical_cores,
        "ram_bytes": ram_bytes,
        "ram_gib": round(ram_bytes / float(1 << 30), 2) if ram_bytes is not None else None,
        "cxx_version": run_cmd_line(["c++", "--version"]),
        "openssl_version": run_cmd_line([openssl_bin, "version"]) if openssl_bin else "unknown",
        "cmake_version": run_cmd_line(["cmake", "--version"]),
        "python_version": platform.python_version(),
        "git_commit": git_sha,
    }


def pick_free_ports(count: int) -> List[int]:
    """Allocate `count` distinct ephemeral localhost TCP ports."""
    sockets: List[socket.socket] = []
    ports: List[int] = []
    try:
        while len(ports) < count:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
            if port in ports or port < 1024:
                s.close()
                continue
            sockets.append(s)
            ports.append(port)
    finally:
        for s in sockets:
            s.close()
    return ports


def generate_certs(master_bin: Path, pki_dir: Path) -> Dict[str, str]:
    proc = subprocess.run(
        [str(master_bin), "--generate-certs", str(pki_dir)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"--generate-certs failed (rc={proc.returncode}): {proc.stderr.strip()}")
    pki: Dict[str, str] = {}
    for line in proc.stdout.splitlines():
        line = line.strip()
        if "=" in line:
            k, v = line.split("=", 1)
            pki[k.strip()] = v.strip()
    required = ("ca_cert", "ca_fingerprint", "node0_cert", "node0_key", "node1_cert", "node1_key")
    missing = [k for k in required if k not in pki]
    if missing:
        raise RuntimeError(f"--generate-certs missing keys: {missing}; output={proc.stdout!r}")
    return pki


def generate_synthetic_model(
    model_info_bin: Path,
    out_path: Path,
    layers: int,
    hidden: int,
    ff: int,
    heads: int,
    kv_heads: int,
    vocab: int = 512,
    ctx: int = 256,
    quant: str = "Q4_0",
) -> Dict[str, Any]:
    cmd = [
        str(model_info_bin),
        "--generate-synthetic",
        str(out_path),
        "--layers",
        str(layers),
        "--hidden",
        str(hidden),
        "--ff",
        str(ff),
        "--heads",
        str(heads),
        "--kv-heads",
        str(kv_heads),
        "--vocab",
        str(vocab),
        "--ctx",
        str(ctx),
        "--quant",
        quant,
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    gen_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        raise RuntimeError(f"synthetic model gen failed (rc={proc.returncode}): {proc.stderr.strip()}")
    return {
        "path": str(out_path),
        "layers": layers,
        "hidden": hidden,
        "ff": ff,
        "heads": heads,
        "kv_heads": kv_heads,
        "vocab": vocab,
        "ctx": ctx,
        "quant": quant,
        "file_size_bytes": out_path.stat().st_size,
        "file_size_mib": round(out_path.stat().st_size / float(1 << 20), 2),
        "generation_ms": round(gen_ms, 1),
    }


def terminate_process(proc: subprocess.Popen[Any], timeout: float = 5.0) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
            proc.wait(timeout=timeout)
        except Exception:
            pass
    except Exception:
        pass


def tail_file(path: Path, max_lines: int = 30) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-max_lines:])
    except Exception:
        return ""


def get_rss_kib(pid: int) -> int:
    try:
        proc = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(pid)],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
            check=False,
        )
        raw = proc.stdout.strip()
        if raw:
            return int(raw.splitlines()[0].strip())
    except Exception:
        pass
    return 0


class RssSampler:
    """Polls `ps -o rss=` for a labeled set of live PIDs and tracks peak MiB."""

    def __init__(self, labeled_pids: List[Tuple[str, int]], interval_s: float = 0.05) -> None:
        self._pids = labeled_pids
        self._interval_s = interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._lock = threading.Lock()
        self.peak_per_proc_kib: Dict[str, int] = {label: 0 for label, _ in labeled_pids}
        self.peak_total_kib: int = 0
        self.samples: int = 0

    def sample_once(self) -> None:
        total = 0
        cur: Dict[str, int] = {}
        for label, pid in self._pids:
            rss = get_rss_kib(pid)
            cur[label] = rss
            total += rss
        with self._lock:
            self.samples += 1
            for label, rss in cur.items():
                if rss > self.peak_per_proc_kib[label]:
                    self.peak_per_proc_kib[label] = rss
            if total > self.peak_total_kib:
                self.peak_total_kib = total

    def _run(self) -> None:
        while not self._stop.is_set():
            self.sample_once()
            self._stop.wait(self._interval_s)

    def start(self) -> None:
        self.sample_once()
        self._thread.start()

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self.sample_once()
        with self._lock:
            per_proc_mib = {k: round(v / 1024.0, 2) for k, v in self.peak_per_proc_kib.items()}
            return {
                "samples": self.samples,
                "per_process_mib": per_proc_mib,
                "peak_total_mib": round(self.peak_total_kib / 1024.0, 2),
                "sum_of_peaks_mib": round(sum(self.peak_per_proc_kib.values()) / 1024.0, 2),
            }


def run_net_benchmark(
    bench_net_bin: Path,
    pki: Dict[str, str],
    iters: int,
    sizes: List[int],
) -> Dict[str, Any]:
    port = pick_free_ports(1)[0]
    server_cmd = [
        str(bench_net_bin),
        "--listen",
        "--port",
        str(port),
        "--tls-ca",
        pki["ca_cert"],
        "--tls-cert",
        pki["node0_cert"],
        "--tls-key",
        pki["node0_key"],
        "--tls-pin",
        pki["ca_fingerprint"],
    ]
    sizes_arg = ",".join(str(s) for s in sizes)
    client_cmd = [
        str(bench_net_bin),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--iters",
        str(iters),
        "--bytes",
        sizes_arg,
        "--json",
        "--tls-ca",
        pki["ca_cert"],
        "--tls-cert",
        pki["node1_cert"],
        "--tls-key",
        pki["node1_key"],
        "--tls-pin",
        pki["ca_fingerprint"],
    ]

    server_proc = subprocess.Popen(
        server_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        # Wait for the server to print its listening banner so we never hit a
        # non-TLS probe socket against the single-accept mTLS server.
        ready_event = threading.Event()
        server_lines: List[str] = []

        def read_server_stdout() -> None:
            assert server_proc.stdout is not None
            for line in server_proc.stdout:
                server_lines.append(line.rstrip("\n"))
                if "bench: listening on" in line:
                    ready_event.set()

        reader = threading.Thread(target=read_server_stdout, daemon=True)
        reader.start()

        deadline = time.monotonic() + 10.0
        while not ready_event.is_set() and time.monotonic() < deadline:
            if server_proc.poll() is not None:
                stderr = server_proc.stderr.read() if server_proc.stderr else ""
                raise RuntimeError(f"bench-net server exited early (rc={server_proc.returncode}): {stderr}")
            ready_event.wait(0.05)

        if not ready_event.is_set():
            raise RuntimeError("timed out waiting for bench-net server to listen")

        client_proc = subprocess.run(
            client_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=180.0,
            check=False,
        )
        if client_proc.returncode != 0:
            srv_err = server_proc.stderr.read() if server_proc.stderr else ""
            raise RuntimeError(
                f"bench-net client failed (rc={client_proc.returncode}): {client_proc.stderr.strip()} "
                f"(server stderr: {srv_err.strip()})"
            )
        return json.loads(client_proc.stdout)
    finally:
        terminate_process(server_proc)


@dataclass
class Scenario:
    name: str
    model_label: str
    model_meta: Dict[str, Any]
    num_nodes: int


def write_cluster_toml(
    path: Path,
    model_path: str,
    http_port: int,
    node_ports: List[Tuple[int, int]],
    max_seq: int,
    num_nodes: int,
) -> None:
    lines = [
        "[cluster]",
        'name = "oracle-bench"',
        f"http_port = {http_port}",
        "heartbeat_interval_ms = 250",
        "heartbeat_misses = 25",
        "max_sequences = 4",
        "",
        "[model]",
        f'path = "{model_path}"',
        f"max_seq = {max_seq}",
        'act_dtype = "f16"',
        "",
        "[server]",
        "max_concurrent = 4",
        "max_queue_depth = 8",
        "queue_timeout_ms = 30000",
        "request_timeout_ms = 180000",
        "",
        "[security]",
        "require_api_key = false",
        f"require_worker_auth = {'true' if num_nodes > 1 else 'false'}",
        'cluster_secret = "bench-cluster-secret"',
        "requests_per_minute = 6000",
        "burst = 200",
        "max_concurrent_requests = 8",
        "max_concurrent_per_key = 8",
        "",
    ]
    for node_id in range(num_nodes):
        tp, hp = node_ports[node_id]
        role = "master" if node_id == 0 else "worker"
        lines.extend([
            "[[nodes]]",
            f"id = {node_id}",
            f'role = "{role}"',
            'host = "127.0.0.1"',
            f"transport_port = {tp}",
            f"heartbeat_port = {hp}",
            "ram_budget_gb = 16",
            "",
        ])
    path.write_text("\n".join(lines), encoding="utf-8")


def wait_for_health(
    http_port: int,
    procs: List[Tuple[str, subprocess.Popen[Any], Path]],
    timeout_s: float = 90.0,
) -> Dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last_err = ""
    while time.monotonic() < deadline:
        for label, proc, log_path in procs:
            if proc.poll() is not None:
                raise RuntimeError(
                    f"{label} exited early (rc={proc.returncode}) while waiting for /health:\n"
                    f"{tail_file(log_path)}"
                )
        conn: Optional[http.client.HTTPConnection] = None
        try:
            conn = http.client.HTTPConnection("127.0.0.1", http_port, timeout=2.0)
            conn.request("GET", "/health")
            resp = conn.getresponse()
            body = resp.read().decode("utf-8", errors="replace")
            if resp.status == 200:
                data = json.loads(body)
                if data.get("status") == "ok":
                    return data
                last_err = f"status={data.get('status')!r}"
            else:
                last_err = f"HTTP {resp.status}: {body[:200]}"
        except Exception as exc:
            last_err = str(exc)
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
        time.sleep(0.2)
    logs = "\n".join(f"--- {label} ---\n{tail_file(log_path)}" for label, _, log_path in procs)
    raise RuntimeError(f"timed out waiting for /health on :{http_port} (last: {last_err})\n{logs}")


def stream_chat_completion(
    http_port: int,
    prompt: str,
    max_tokens: int,
    timeout_s: float = 180.0,
) -> Dict[str, Any]:
    payload = json.dumps(
        {
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": True,
        }
    ).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", http_port, timeout=timeout_s)
    try:
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "Content-Length": str(len(payload)),
        }
        t_send = time.perf_counter()
        conn.request("POST", "/v1/chat/completions", body=payload, headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            err_body = resp.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {resp.status} from /v1/chat/completions: {err_body[:400]}")

        token_times: List[float] = []
        first_chunk_time: Optional[float] = None
        finish_reason: Optional[str] = None
        done_seen = False

        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                done_seen = True
                break
            now = time.perf_counter()
            chunk = json.loads(data_str)
            if "error" in chunk:
                raise RuntimeError(f"SSE error chunk: {chunk['error']}")
            if first_chunk_time is None:
                first_chunk_time = now

            choices = chunk.get("choices") or []
            if choices:
                c0 = choices[0]
                if c0.get("finish_reason") is not None:
                    finish_reason = c0.get("finish_reason")
                text_piece = ""
                if isinstance(c0.get("delta"), dict):
                    val = c0["delta"].get("content")
                    if isinstance(val, str):
                        text_piece = val
                elif isinstance(c0.get("text"), str):
                    text_piece = c0["text"]
                if text_piece:
                    token_times.append(now)

        t_end = time.perf_counter()
        if not done_seen and not token_times:
            raise RuntimeError("SSE stream closed without emitting tokens or [DONE]")

        if token_times:
            ttft_ms = (token_times[0] - t_send) * 1000.0
            n_tokens = len(token_times)
        elif first_chunk_time is not None:
            ttft_ms = (first_chunk_time - t_send) * 1000.0
            n_tokens = 0
        else:
            ttft_ms = (t_end - t_send) * 1000.0
            n_tokens = 0

        itls_ms = [
            (token_times[i] - token_times[i - 1]) * 1000.0 for i in range(1, len(token_times))
        ]
        total_ms = (t_end - t_send) * 1000.0
        if len(token_times) >= 2:
            decode_window_s = token_times[-1] - token_times[0]
            decode_tps = (len(token_times) - 1) / decode_window_s if decode_window_s > 0 else 0.0
        else:
            decode_tps = 0.0
        e2e_tps = n_tokens / (t_end - t_send) if (t_end - t_send) > 0 else 0.0

        return {
            "ttft_ms": ttft_ms,
            "total_ms": total_ms,
            "tokens": n_tokens,
            "itls_ms": itls_ms,
            "decode_tps": decode_tps,
            "e2e_tps": e2e_tps,
            "finish_reason": finish_reason,
            "done_seen": done_seen,
        }
    finally:
        try:
            conn.close()
        except Exception:
            pass


def run_inference_scenario(
    scenario: Scenario,
    master_bin: Path,
    worker_bin: Path,
    pki: Dict[str, str],
    work_dir: Path,
    prompt: str,
    max_tokens: int,
    warmup_runs: int,
    timed_runs: int,
    threads: int,
) -> Dict[str, Any]:
    ports = pick_free_ports(1 + 2 * scenario.num_nodes)
    http_port = ports[0]
    node_ports = [(ports[1 + 2 * i], ports[2 + 2 * i]) for i in range(scenario.num_nodes)]

    cfg_path = work_dir / f"{scenario.name}.toml"
    write_cluster_toml(
        cfg_path,
        model_path=scenario.model_meta["path"],
        http_port=http_port,
        node_ports=node_ports,
        max_seq=int(scenario.model_meta["ctx"]),
        num_nodes=scenario.num_nodes,
    )

    procs: List[Tuple[str, subprocess.Popen[Any], Path]] = []
    log_handles: List[Any] = []
    try:
        # Start workers first so they are listening when the master connects.
        for node_id in range(1, scenario.num_nodes):
            log_path = work_dir / f"{scenario.name}.node{node_id}.log"
            lf = log_path.open("w", encoding="utf-8")
            log_handles.append(lf)
            cmd = [
                str(worker_bin),
                "--config",
                str(cfg_path),
                "--id",
                str(node_id),
                "--tls-ca",
                pki["ca_cert"],
                "--tls-cert",
                pki[f"node{node_id}_cert"],
                "--tls-key",
                pki[f"node{node_id}_key"],
                "--tls-pin",
                pki["ca_fingerprint"],
            ]
            if threads > 0:
                cmd.extend(["--threads", str(threads)])
            p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
            procs.append((f"worker-{node_id}", p, log_path))

        if scenario.num_nodes > 1:
            time.sleep(0.4)

        master_log_path = work_dir / f"{scenario.name}.node0.log"
        mlf = master_log_path.open("w", encoding="utf-8")
        log_handles.append(mlf)
        master_cmd = [
            str(master_bin),
            "--config",
            str(cfg_path),
            "--id",
            "0",
            "--no-auth",
        ]
        if scenario.num_nodes == 1:
            master_cmd.append("--single")
        else:
            master_cmd.extend([
                "--tls-ca",
                pki["ca_cert"],
                "--tls-cert",
                pki["node0_cert"],
                "--tls-key",
                pki["node0_key"],
                "--tls-pin",
                pki["ca_fingerprint"],
            ])
        if threads > 0:
            master_cmd.extend(["--threads", str(threads)])
        mp = subprocess.Popen(master_cmd, stdout=mlf, stderr=subprocess.STDOUT)
        procs.append(("master-0", mp, master_log_path))

        wait_for_health(http_port, procs, timeout_s=90.0)

        sampler = RssSampler([(label, p.pid) for label, p, _ in procs], interval_s=0.05)
        sampler.start()
        try:
            for _ in range(warmup_runs):
                stream_chat_completion(http_port, prompt, max_tokens)

            ttfts_ms: List[float] = []
            all_itls_ms: List[float] = []
            decode_tps_list: List[float] = []
            e2e_tps_list: List[float] = []
            total_ms_list: List[float] = []
            token_counts: List[int] = []

            for _ in range(timed_runs):
                res = stream_chat_completion(http_port, prompt, max_tokens)
                ttfts_ms.append(res["ttft_ms"])
                all_itls_ms.extend(res["itls_ms"])
                decode_tps_list.append(res["decode_tps"])
                e2e_tps_list.append(res["e2e_tps"])
                total_ms_list.append(res["total_ms"])
                token_counts.append(res["tokens"])
        except Exception as exc:
            logs = "\n".join(f"--- {label} ---\n{tail_file(lp)}" for label, _, lp in procs)
            raise RuntimeError(f"[{scenario.name}] {exc}\n{logs}") from exc
        finally:
            rss_info = sampler.stop()

        mean_decode_tps = sum(decode_tps_list) / len(decode_tps_list) if decode_tps_list else 0.0
        mean_e2e_tps = sum(e2e_tps_list) / len(e2e_tps_list) if e2e_tps_list else 0.0
        return {
            "scenario": scenario.name,
            "model": scenario.model_label,
            "nodes": scenario.num_nodes,
            "tls_mtls": scenario.num_nodes > 1,
            "warmup_runs": warmup_runs,
            "timed_runs": timed_runs,
            "max_tokens": max_tokens,
            "tokens_per_run": token_counts,
            "ttft_ms": summary_stats(ttfts_ms),
            "itl_ms": summary_stats(all_itls_ms),
            "total_ms": summary_stats(total_ms_list),
            "decode_tps_mean": round(mean_decode_tps, 2),
            "decode_tps_stats": summary_stats(decode_tps_list),
            "e2e_tps_mean": round(mean_e2e_tps, 2),
            "peak_rss": rss_info,
        }
    finally:
        for _, proc, _ in reversed(procs):
            terminate_process(proc)
        for lf in log_handles:
            try:
                lf.close()
            except Exception:
                pass


def render_markdown(report: Dict[str, Any]) -> str:
    specs = report["system"]
    lines: List[str] = []

    lines.append("# Oracle Engine Loopback Benchmark Report")
    lines.append("")
    lines.append("## Host Environment")
    lines.append("")
    lines.append("| Property | Value |")
    lines.append("| --- | --- |")
    lines.append(f"| OS | {specs['os']} |")
    lines.append(f"| Kernel / Arch | `{specs['machine']}` — `{specs['uname']}` |")
    lines.append(f"| CPU | {specs['cpu_brand']} |")
    lines.append(f"| Cores (phys / logical) | {specs['physical_cores']} / {specs['logical_cores']} |")
    lines.append(f"| RAM | {specs['ram_gib']} GiB |")
    lines.append(f"| Compiler | `{specs['cxx_version']}` |")
    lines.append(f"| OpenSSL | `{specs['openssl_version']}` |")
    lines.append(f"| CMake | `{specs['cmake_version']}` |")
    lines.append(f"| Python | {specs['python_version']} |")
    lines.append(f"| Git commit | `{specs['git_commit']}` |")
    lines.append("")

    net = report.get("net_benchmark")
    if net:
        lines.append("## Benchmark A — Encrypted TLS 1.3 mTLS Loopback Transport")
        lines.append("")
        lines.append(
            f"Iterations per payload: **{net['iters']}** | Protocol: **{net.get('tls_protocol', 'TLSv1.3')} mTLS** "
            "| Units: `MB/s` = 10^6 B/s, `MiB/s` = 2^20 B/s, `Gb/s` = 10^9 b/s"
        )
        lines.append("")
        lines.append(
            "| Payload | RTT p50 (ms) | RTT p95 (ms) | RTT p99 (ms) | RTT min (ms) "
            "| One-way MB/s | One-way Gb/s | Round-trip MB/s | Round-trip Gb/s |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in net["results"]:
            lines.append(
                f"| {r['label']} | {r['rtt_p50_ms']:.3f} | {r['rtt_p95_ms']:.3f} | "
                f"{r['rtt_p99_ms']:.3f} | {r['rtt_min_ms']:.3f} | {r['one_way_mb_s']:.1f} | "
                f"{r['one_way_gbps']:.2f} | {r['round_trip_mb_s']:.1f} | {r['round_trip_gbps']:.2f} |"
            )
        lines.append("")

    inf_models = report.get("models")
    inf_results = report.get("inference_benchmarks")
    if inf_models:
        lines.append("## Synthetic Q4_0 GGUF Models")
        lines.append("")
        lines.append("| Model | Layers | Hidden | FF | Heads (Q/KV) | Vocab | Ctx | Quant | Size (MiB) | Gen (ms) |")
        lines.append("| --- | ---: | ---: | ---: | :---: | ---: | ---: | :---: | ---: | ---: |")
        for label, m in inf_models.items():
            lines.append(
                f"| {label} | {m['layers']} | {m['hidden']} | {m['ff']} | "
                f"{m['heads']}/{m['kv_heads']} | {m['vocab']} | {m['ctx']} | {m['quant']} | "
                f"{m['file_size_mib']:.2f} | {m['generation_ms']:.1f} |"
            )
        lines.append("")

    if inf_results:
        lines.append("## Benchmark B — Synthetic Q4_0 GGUF Inference Pipeline (OpenAI SSE)")
        lines.append("")
        lines.append(
            "| Scenario | Nodes | mTLS | TTFT p50/p95/p99 (ms) | Decode (tok/s) "
            "| ITL p50/p95/p99 (ms) | Peak Total RSS (MiB) |"
        )
        lines.append("| --- | ---: | :---: | ---: | ---: | ---: | ---: |")
        for s in inf_results:
            t = s["ttft_ms"]
            itl = s["itl_ms"]
            mtls_lbl = "yes" if s["tls_mtls"] else "single"
            lines.append(
                f"| `{s['scenario']}` | {s['nodes']} | {mtls_lbl} | "
                f"{t['p50']:.1f} / {t['p95']:.1f} / {t['p99']:.1f} | "
                f"{s['decode_tps_mean']:.2f} | "
                f"{itl['p50']:.1f} / {itl['p95']:.1f} / {itl['p99']:.1f} | "
                f"{s['peak_rss']['peak_total_mib']:.1f} |"
            )
        lines.append("")
        lines.append("### Peak RSS Breakdown (MiB)")
        lines.append("")
        lines.append("| Scenario | Peak Simultaneous Total (MiB) | Per-process Peak (MiB) |")
        lines.append("| --- | ---: | --- |")
        for s in inf_results:
            procs_str = ", ".join(f"`{k}`: {v:.1f}" for k, v in sorted(s["peak_rss"]["per_process_mib"].items()))
            lines.append(f"| `{s['scenario']}` | {s['peak_rss']['peak_total_mib']:.1f} | {procs_str} |")
        lines.append("")

    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description="Oracle Engine loopback benchmark suite")
    p.add_argument("--build-dir", type=Path, default=repo_root / "build", help="CMake build directory")
    p.add_argument("--iters", type=int, default=200, help="bench-net round trips per payload size")
    p.add_argument("--runs", type=int, default=5, help="timed inference runs per scenario")
    p.add_argument("--warmup", type=int, default=1, help="warmup inference runs per scenario")
    p.add_argument("--max-tokens", type=int, default=24, help="max_tokens per SSE request")
    p.add_argument("--threads", type=int, default=0, help="compute threads override (0 = auto)")
    p.add_argument("--prompt", type=str, default=DEFAULT_PROMPT, help="prompt text for inference runs")
    p.add_argument(
        "--scenarios",
        type=str,
        default="small-1node,small-2node-mtls,small-3node-mtls,medium-2node-mtls",
        help="comma-separated inference scenarios to run",
    )
    p.add_argument("--json", action="store_true", help="emit raw JSON only")
    p.add_argument("--skip-net", action="store_true", help="skip Benchmark A (transport)")
    p.add_argument("--skip-inference", action="store_true", help="skip Benchmark B (inference)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    build_dir = args.build_dir.resolve()

    master_bin = build_dir / "oracle-engine-master"
    worker_bin = build_dir / "oracle-engine-worker"
    bench_net_bin = build_dir / "oracle-engine-bench-net"
    model_info_bin = build_dir / "oracle-model-info"

    for b in (master_bin, worker_bin, bench_net_bin, model_info_bin):
        if not (b.is_file() and os.access(b, os.X_OK)):
            print(f"error: missing executable {b}; build the project first", file=sys.stderr)
            return 1

    if args.iters < 1 or args.runs < 1 or args.warmup < 0 or args.max_tokens < 1:
        print("error: --iters, --runs, --max-tokens must be >= 1 and --warmup >= 0", file=sys.stderr)
        return 2

    report: Dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "system": collect_system_specs(repo_root),
        "config": {
            "iters": args.iters,
            "runs": args.runs,
            "warmup": args.warmup,
            "max_tokens": args.max_tokens,
            "threads": args.threads,
            "net_payload_sizes": NET_PAYLOAD_SIZES,
        },
    }

    with tempfile.TemporaryDirectory(prefix="oracle-bench-") as tmp:
        work_dir = Path(tmp)
        pki_dir = work_dir / "pki"
        if not args.json:
            print("Generating ephemeral Ed25519 TLS 1.3 mTLS PKI...", file=sys.stderr)
        pki = generate_certs(master_bin, pki_dir)

        if not args.skip_net:
            if not args.json:
                print(
                    f"Running Benchmark A: TLS 1.3 mTLS loopback sweep ({args.iters} iters/size)...",
                    file=sys.stderr,
                )
            report["net_benchmark"] = run_net_benchmark(
                bench_net_bin=bench_net_bin,
                pki=pki,
                iters=args.iters,
                sizes=NET_PAYLOAD_SIZES,
            )

        if not args.skip_inference:
            if not args.json:
                print("Generating synthetic Q4_0 GGUF models (small, medium)...", file=sys.stderr)
            small_meta = generate_synthetic_model(
                model_info_bin,
                work_dir / "small_q4_0.gguf",
                layers=4,
                hidden=512,
                ff=1024,
                heads=8,
                kv_heads=4,
                vocab=512,
                ctx=256,
                quant="Q4_0",
            )
            medium_meta = generate_synthetic_model(
                model_info_bin,
                work_dir / "medium_q4_0.gguf",
                layers=8,
                hidden=1024,
                ff=2048,
                heads=16,
                kv_heads=4,
                vocab=512,
                ctx=256,
                quant="Q4_0",
            )
            report["models"] = {"small": small_meta, "medium": medium_meta}

            all_scenarios = [
                Scenario("small-1node", "small", small_meta, 1),
                Scenario("small-2node-mtls", "small", small_meta, 2),
                Scenario("small-3node-mtls", "small", small_meta, 3),
                Scenario("medium-2node-mtls", "medium", medium_meta, 2),
            ]
            selected_names = [s.strip() for s in args.scenarios.split(",") if s.strip()]
            known = {sc.name: sc for sc in all_scenarios}
            unknown = [name for name in selected_names if name not in known]
            if unknown:
                print(
                    f"error: unknown scenario(s) {unknown}; valid: {sorted(known.keys())}",
                    file=sys.stderr,
                )
                return 2
            scenarios = [known[name] for name in selected_names]
            inf_results: List[Dict[str, Any]] = []
            for sc in scenarios:
                if not args.json:
                    print(
                        f"Running Benchmark B [{sc.name}] ({args.warmup} warmup + {args.runs} timed, "
                        f"max_tokens={args.max_tokens})...",
                        file=sys.stderr,
                    )
                inf_results.append(
                    run_inference_scenario(
                        scenario=sc,
                        master_bin=master_bin,
                        worker_bin=worker_bin,
                        pki=pki,
                        work_dir=work_dir,
                        prompt=args.prompt,
                        max_tokens=args.max_tokens,
                        warmup_runs=args.warmup,
                        timed_runs=args.runs,
                        threads=args.threads,
                    )
                )
            report["inference_benchmarks"] = inf_results

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(render_markdown(report))
        print("<!-- ORACLE_BENCH_JSON_START -->")
        print("```json")
        print(json.dumps(report, indent=2))
        print("```")
        print("<!-- ORACLE_BENCH_JSON_END -->")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
