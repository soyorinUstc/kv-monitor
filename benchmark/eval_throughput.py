#!/usr/bin/env python3
"""Throughput evaluation — compares tokens/sec with and without KV cache offloading.

Usage:
    python benchmark/eval_throughput.py
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

PROJECT = Path(__file__).resolve().parents[1]
MODEL = os.environ.get(
    "BENCH_MODEL",
    "/home/asanagi/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775",
)


def _start_vllm(offload: bool = False) -> subprocess.Popen | None:
    subprocess.run(["pkill", "-f", "vllm serve"], capture_output=True)
    time.sleep(2)
    env = os.environ.copy()
    env["CUDA_HOME"] = env.get("CUDA_HOME", "/usr")
    env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    cmd = [os.path.join(os.path.dirname(sys.executable), "vllm"), "serve", MODEL,
           "--gpu-memory-utilization", "0.80", "--port", "8000", "--max-model-len", "4096"]
    if offload:
        cmd.extend(["--kv-transfer-config",
                    '{"kv_connector":"HeatAwareConnector","kv_connector_module_path":"kv_monitor.vllm_connector","kv_role":"kv_both","kv_connector_extra_config":{"allocator_backend":"cuda"}}'])
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)


def _wait_vllm(timeout: int = 90) -> bool:
    for _ in range(timeout):
        try:
            requests.get("http://localhost:8000/health", timeout=2)
            return True
        except Exception:
            time.sleep(2)
    return False


def _gen_prompts(n: int) -> list[str]:
    base = ("The transformer architecture uses self-attention to compute contextual representations. "
            "Key-value caching stores computed keys and values during autoregressive decoding. "
            "This reduces redundant computation and improves throughput. ") * 5
    return [base + f" Request {i}." for i in range(n)]


def _send_one(session, prompt):
    t0 = time.perf_counter()
    resp = session.post("http://localhost:8000/v1/completions", json={
        "model": MODEL, "prompt": prompt, "max_tokens": 128,
    }, timeout=120)
    elapsed = time.perf_counter() - t0
    if resp.status_code == 200:
        tokens = resp.json().get("usage", {}).get("completion_tokens", 0)
        return tokens, elapsed
    return 0, elapsed


def _measure_throughput(concurrent: int = 4, count: int = 30) -> float:
    prompts = _gen_prompts(count)
    total_tokens, total_time = 0, 0.0
    with ThreadPoolExecutor(max_workers=concurrent) as ex, requests.Session() as s:
        futures = [ex.submit(_send_one, s, p) for p in prompts]
        for f in futures:
            tok, elap = f.result()
            total_tokens += tok
            total_time += elap
            sys.stderr.write("."); sys.stderr.flush()
    sys.stderr.write("\n")
    return total_tokens / total_time if total_time > 0 else 0.0


def main():
    parser = argparse.ArgumentParser(description="Throughput evaluation")
    parser.add_argument("--output", "-o", default="benchmark/results/throughput/")
    args = parser.parse_args()
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Throughput Evaluation ===", file=sys.stderr)

    print("Baseline (no offload)...", file=sys.stderr)
    vllm = _start_vllm(offload=False)
    if not vllm or not _wait_vllm():
        print("FAILED vLLM start", file=sys.stderr); return
    baseline_tps = _measure_throughput()
    vllm.terminate(); vllm.wait(timeout=30); time.sleep(2)

    print("Offloaded (with migration)...", file=sys.stderr)
    vllm2 = _start_vllm(offload=True)
    if not vllm2 or not _wait_vllm():
        print("FAILED vLLM start", file=sys.stderr); return
    offload_tps = _measure_throughput()
    vllm2.terminate(); vllm2.wait(timeout=30)

    improvement = (offload_tps - baseline_tps) / max(baseline_tps, 0.001) * 100
    report = {"baseline_tokens_per_sec": round(baseline_tps, 2),
              "offloaded_tokens_per_sec": round(offload_tps, 2),
              "improvement_pct": round(improvement, 2)}
    with open(out_dir / "throughput_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nBaseline: {baseline_tps:.1f} tok/s  Offloaded: {offload_tps:.1f} tok/s  "
          f"Improvement: {improvement:+.1f}%")
    print(f"Report: {out_dir / 'throughput_report.json'}")


if __name__ == "__main__":
    main()
