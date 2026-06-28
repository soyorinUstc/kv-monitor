#!/usr/bin/env python3
"""Migration policy grid search — compare max_migrations × nvme_quota.

Usage:
    python benchmark/compare_policies.py \
        --max-migrations-values 32 64 128 --nvme-quota-values 16 32 64 \
        --dataset local --output benchmark/results/policy_comparison/
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("pip install matplotlib", file=sys.stderr)
    sys.exit(1)

PROJECT = Path(__file__).resolve().parents[1]
VLLM_BIN = os.path.join(os.path.dirname(sys.executable), "vllm")
MODEL_LOCAL = os.environ.get(
    "BENCH_MODEL",
    "/home/asanagi/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775",
)


def run_policy_cycle(max_mig: int, nvme_q: int, model: str, result_dir: Path) -> Path | None:
    tag = f"max{max_mig}_nvme{nvme_q}"
    heat_path = result_dir / f"heat_{tag}.json"
    if heat_path.exists() and heat_path.stat().st_size > 0:
        print(f"  {tag}: cached", file=sys.stderr)
        return heat_path

    result_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["pkill", "-f", "vllm serve"], capture_output=True)
    time.sleep(2)

    print(f"  {tag}: starting vLLM...", file=sys.stderr)
    env = os.environ.copy()
    env["CUDA_HOME"] = env.get("CUDA_HOME", "/usr")
    env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    vllm = subprocess.Popen(
        [VLLM_BIN, "serve", model,
         "--gpu-memory-utilization", "0.80", "--port", "8000", "--max-model-len", "4096",
         "--kv-transfer-config",
         '{"kv_connector":"HeatAwareConnector","kv_connector_module_path":"kv_monitor.vllm_connector","kv_role":"kv_both","kv_connector_extra_config":{"allocator_backend":"cuda"}}'],
        stdout=open(str(result_dir / f"vllm_{tag}.log"), "w"), stderr=subprocess.STDOUT, env=env,
    )

    for _ in range(90):
        try:
            import urllib.request
            urllib.request.urlopen("http://localhost:8000/metrics", timeout=2)
            break
        except Exception:
            time.sleep(2)
    else:
        vllm.terminate(); return None

    monitor = subprocess.Popen(
        [sys.executable, "-m", "kv_monitor", "monitor",
         "--metrics-url", "http://localhost:8000/metrics", "--layers", "24",
         "--snapshot-seconds", "1", "--with-migration", "--with-allocator",
         "--max-migrations", str(max_mig), "--nvme-quota", str(nvme_q),
         "--max-snapshots", "140", "--format", "json", "--output", str(heat_path)],
        stdout=open(str(result_dir / f"mon_{tag}.log"), "w"), stderr=subprocess.STDOUT, env=env,
    )
    time.sleep(3)

    subprocess.run(
        [sys.executable, str(PROJECT / "benchmark" / "run_benchmark.py"),
         "--task", "all", "--concurrent", "4", "--prompts-per-task", "25",
         "--max-tokens", "128", "--cooldown", "60", "--gap", "0.5",
         "--model", model],
        cwd=str(PROJECT), env=env, check=False,
    )

    monitor.wait(timeout=180)
    vllm.terminate(); vllm.wait(timeout=30); time.sleep(2)
    return heat_path if (heat_path.exists() and heat_path.stat().st_size > 0) else None


def extract_arrays(path: Path) -> dict[str, np.ndarray] | None:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    snaps = data.get("snapshots", data if isinstance(data, list) else [])
    if not snaps:
        return None
    n = len(snaps)
    ts, gpu, cpu, stall, frag_g, frag_c = (np.zeros(n) for _ in range(6))
    for i, s in enumerate(snaps):
        ts[i] = s.get("timestamp", i)
        plan = s.get("migration_plan", {})
        gpu[i] = plan.get("gpu_used", 0)
        cpu[i] = plan.get("cpu_used", 0)
        a = s.get("allocator_metrics", {})
        stall[i] = a.get("migration_stall_us", 0)
        frag_g[i] = a.get("gpu_frag_pct", 0)
        frag_c[i] = a.get("cpu_frag_pct", 0)
    if ts[0] > 1e9: ts -= ts[0]
    elif ts[-1] - ts[0] < 10: ts = np.arange(n) * 2.0
    return {"ts": ts, "gpu": gpu, "cpu": cpu, "stall": stall, "frag_g": frag_g, "frag_c": frag_c}


def plot_gpu_occupancy(results: dict[str, dict], out_dir: Path) -> str:
    fig, ax = plt.subplots(figsize=(14, 6))
    for label, d in results.items():
        if d: ax.plot(d["ts"], d["gpu"], label=label, alpha=0.7, linewidth=1.5)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("GPU Blocks"); ax.set_title("GPU Occupancy by Policy")
    ax.legend(ncol=3, fontsize=7); ax.grid(alpha=0.3); fig.tight_layout()
    p = str(out_dir / "01_gpu_occupancy.png"); fig.savefig(p, dpi=150); plt.close(fig); return p


def plot_stall_distribution(results: dict[str, dict], out_dir: Path) -> str:
    fig, ax = plt.subplots(figsize=(14, 6))
    labels, data = [], []
    for label, d in results.items():
        if d and d["stall"].max() > 0:
            labels.append(label); data.append(d["stall"])
    ax.boxplot(data, labels=labels, showfliers=False)
    ax.set_ylabel("Stall (us)"); ax.set_title("Migration Stall Distribution by Policy")
    ax.tick_params(axis="x", rotation=45); ax.grid(axis="y", alpha=0.3); fig.tight_layout()
    p = str(out_dir / "02_stall_distribution.png"); fig.savefig(p, dpi=150); plt.close(fig); return p


def plot_fragmentation(results: dict[str, dict], out_dir: Path) -> str:
    fig, ax = plt.subplots(figsize=(14, 6))
    labels = list(results.keys())
    x = np.arange(len(labels)); w = 0.3
    ax.bar(x - w/2, [np.mean(d["frag_g"]) for _, d in results.items() if d is not None], w, label="GPU", color="#2ca02c")
    ax.bar(x + w/2, [np.mean(d["frag_c"]) for _, d in results.items() if d is not None], w, label="CPU", color="#9467bd")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Avg Fragmentation (%)"); ax.set_title("Avg Fragmentation by Policy")
    ax.legend(); ax.grid(axis="y", alpha=0.3); fig.tight_layout()
    p = str(out_dir / "03_fragmentation.png"); fig.savefig(p, dpi=150); plt.close(fig); return p


def main() -> None:
    parser = argparse.ArgumentParser(description="Migration policy grid search")
    parser.add_argument("--max-migrations-values", type=int, nargs="*", default=[32, 64, 128])
    parser.add_argument("--nvme-quota-values", type=int, nargs="*", default=[16, 32, 64])
    parser.add_argument("--dataset", choices=["local", "longbench"], default="local")
    parser.add_argument("--model", type=str, default=MODEL_LOCAL)
    parser.add_argument("--output", "-o", type=str, default="benchmark/results/policy_comparison/")
    args = parser.parse_args()

    out_dir = Path(args.output)
    results: dict[str, dict] = {}

    for max_mig in args.max_migrations_values:
        for nvme_q in args.nvme_quota_values:
            tag = f"max{max_mig}_nvme{nvme_q}"
            path = run_policy_cycle(max_mig, nvme_q, args.model, out_dir)
            if path:
                d = extract_arrays(path)
                if d:
                    results[tag] = d
                    print(f"  {tag}: avg_gpu={d['gpu'].mean():.0f} avg_stall={d['stall'].mean():.0f}us", file=sys.stderr)

    if not results:
        print("No results.", file=sys.stderr); sys.exit(1)

    p1 = plot_gpu_occupancy(results, out_dir)
    p2 = plot_stall_distribution(results, out_dir)
    p3 = plot_fragmentation(results, out_dir)

    summary = out_dir / "summary.txt"
    with open(summary, "w") as f:
        f.write("Policy | Avg GPU | Avg Stall us | Avg GPU Frag% | Avg CPU Frag%\n")
        f.write("-" * 65 + "\n")
        for tag, d in results.items():
            f.write(f"{tag:20s} | {d['gpu'].mean():8.0f} | {d['stall'].mean():12.0f} | "
                    f"{np.mean(d['frag_g']):12.1f} | {np.mean(d['frag_c']):12.1f}\n")
    print(f"\nPlots: {p1}\n       {p2}\n       {p3}\nSummary: {summary}")


if __name__ == "__main__":
    main()
