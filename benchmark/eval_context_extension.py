#!/usr/bin/env python3
"""Evaluate effective context length extension ratio.

Runs two passes: baseline (no offload) and offloaded (with migration),
sending progressively longer prompts until OOM.  Reports the maximum
sequence length each configuration can handle.

Usage:
    python benchmark/eval_context_extension.py
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import requests

PROJECT = Path(__file__).resolve().parents[1]
VLLM_BIN = os.path.join(os.path.dirname(sys.executable), "vllm")
MODEL = os.environ.get(
    "BENCH_MODEL",
    "/home/asanagi/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775",
)
TOKEN_LENS = [1024, 2048, 4096, 8192, 16384, 32768]
MAX_TOKENS = 32  # generate very few tokens, focus on prefill pressure


def _generate_prompt(target_tokens: int) -> str:
    pool = [
        "The transformer architecture revolutionized natural language processing. "
        "Self-attention computes relevance between all token pairs simultaneously. "
        "Key-value caching avoids redundant computation during autoregressive decoding. "
        "PagedAttention applies virtual memory techniques to manage KV cache blocks. ",
    ] * 200
    text, est = "", 0
    for p in pool:
        text += p; est += len(p.split())
        if est >= target_tokens: break
    return text


def _start_vllm(offload: bool = False) -> subprocess.Popen | None:
    subprocess.run(["pkill", "-f", "vllm serve"], capture_output=True)
    time.sleep(2)
    env = os.environ.copy()
    env["CUDA_HOME"] = env.get("CUDA_HOME", "/usr")
    env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    cmd = [os.path.join(os.path.dirname(sys.executable), "vllm"), "serve", MODEL,
           "--gpu-memory-utilization", "0.80", "--port", "8000", "--max-model-len", "8192"]
    if offload:
        cmd.extend(["--kv-transfer-config",
                    '{"kv_connector":"HeatAwareConnector","kv_connector_module_path":"kv_monitor.vllm_connector","kv_role":"kv_both","kv_connector_extra_config":{"allocator_backend":"cuda"}}'])
    log = open("/tmp/vllm_context.log", "w")
    return subprocess.Popen(cmd, stdout=log, stderr=log, env=env)


def _wait_vllm(timeout: int = 90) -> bool:
    for _ in range(timeout):
        try:
            requests.get("http://localhost:8000/health", timeout=2)
            return True
        except Exception:
            time.sleep(2)
    return False


def _try_prompt(prompt: str) -> bool:
    try:
        resp = requests.post("http://localhost:8000/v1/completions", json={
            "model": MODEL, "prompt": prompt, "max_tokens": MAX_TOKENS,
        }, timeout=120)
        return resp.status_code == 200
    except Exception:
        return False


def _find_max_len(offload: bool) -> int:
    print(f"  Testing {'offload' if offload else 'baseline'}...", file=sys.stderr)
    vllm = _start_vllm(offload)
    if not vllm:
        return 0
    if not _wait_vllm():
        vllm.terminate(); return 0

    max_ok = TOKEN_LENS[0]
    for length in TOKEN_LENS:
        prompt = _generate_prompt(length)
        ok = _try_prompt(prompt)
        print(f"    len={length:5d} -> {'OK' if ok else 'OOM'}", file=sys.stderr)
        if ok:
            max_ok = length
        else:
            break
    vllm.terminate(); vllm.wait(timeout=30); time.sleep(2)
    return max_ok


def main():
    parser = argparse.ArgumentParser(description="Evaluate context extension ratio")
    parser.add_argument("--output", "-o", default="benchmark/results/context_extension/")
    args = parser.parse_args()
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Context Extension Evaluation ===", file=sys.stderr)
    baseline = _find_max_len(offload=False)
    offloaded = _find_max_len(offload=True)

    ratio = offloaded / max(baseline, 1)
    report = {
        "baseline_max_len": baseline,
        "offloaded_max_len": offloaded,
        "extension_ratio": round(ratio, 2),
    }
    with open(out_dir / "extension_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nBaseline: {baseline}  Offloaded: {offloaded}  Ratio: {ratio:.2f}x")
    print(f"Report: {out_dir / 'extension_report.json'}")


if __name__ == "__main__":
    main()
