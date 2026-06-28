#!/usr/bin/env python3
"""Real-vLLM slab size grid search (connector mode).

For each slab size, starts vLLM with connector, runs a full benchmark cycle,
collects heat JSON, and extracts metrics.  Supports both local synthetic data
and LongBench.

Usage:
    python benchmark/slab_search_real.py --slab-sizes 64 128 256 512 1024 \
        --dataset local --output benchmark/results/slab_search_local/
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
VENV_BIN = os.path.join(os.path.dirname(sys.executable), "")
VLLM_BIN = os.path.join(os.path.dirname(sys.executable), "vllm")
MODEL_LOCAL = os.environ.get(
    "BENCH_MODEL",
    "/home/asanagi/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775",
)
MODEL_HF = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_SIZES = [64, 128, 256, 512, 1024]


def run_benchmark_cycle(slab_blocks: int, model: str, result_dir: Path) -> Path | None:
    heat_path = result_dir / f"heat_slab{slab_blocks}.json"
    if heat_path.exists():
        print(f"  slab={slab_blocks}: cached {heat_path}", file=sys.stderr)
        return heat_path

    result_dir.mkdir(parents=True, exist_ok=True)

    # kill any lingering vllm
    subprocess.run(["pkill", "-f", "vllm serve"], capture_output=True)
    time.sleep(2)

    print(f"  slab={slab_blocks}: starting vLLM...", file=sys.stderr)
    vllm_log = result_dir / f"vllm_slab{slab_blocks}.log"
    env = os.environ.copy()
    env["CUDA_HOME"] = env.get("CUDA_HOME", "/usr")
    env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    vllm = subprocess.Popen(
        [VLLM_BIN, "serve", model,
         "--gpu-memory-utilization", "0.80", "--port", "8000", "--max-model-len", "4096",
         "--kv-transfer-config",
         '{"kv_connector":"HeatAwareConnector","kv_connector_module_path":"kv_monitor.vllm_connector","kv_role":"kv_both","kv_connector_extra_config":{"allocator_backend":"cuda"}}'],
        stdout=open(str(vllm_log), "w"), stderr=subprocess.STDOUT, env=env,
    )

    # wait for vLLM
    for _ in range(90):
        try:
            import urllib.request
            urllib.request.urlopen("http://localhost:8000/metrics", timeout=2)
            break
        except Exception:
            time.sleep(2)
    else:
        print("    vLLM did not start", file=sys.stderr)
        vllm.terminate()
        return None

    # start monitor
    mon_log = result_dir / f"mon_slab{slab_blocks}.log"
    monitor = subprocess.Popen(
        [sys.executable, "-m", "kv_monitor", "monitor",
         "--metrics-url", "http://localhost:8000/metrics", "--layers", "24",
         "--snapshot-seconds", "1", "--with-migration", "--with-allocator",
         "--slab-blocks", str(slab_blocks), "--max-snapshots", "140",
         "--format", "json", "--output", str(heat_path)],
        stdout=open(str(mon_log), "w"), stderr=subprocess.STDOUT, env=env,
    )
    time.sleep(3)

    # run benchmark
    print(f"    running benchmark...", file=sys.stderr)
    subprocess.run(
        [sys.executable, str(PROJECT / "benchmark" / "run_benchmark.py"),
         "--task", "all", "--concurrent", "4", "--prompts-per-task", "25",
         "--max-tokens", "128", "--cooldown", "60", "--gap", "0.5",
         "--model", model],
        cwd=str(PROJECT), env=env, check=False,
    )

    # wait for monitor to finish
    monitor.wait(timeout=180)

    # cleanup
    vllm.terminate()
    vllm.wait(timeout=30)
    time.sleep(2)

    if heat_path.exists() and heat_path.stat().st_size > 0:
        print(f"    done -> {heat_path}", file=sys.stderr)
        return heat_path
    return None


def extract_metrics(path: Path) -> dict[str, float]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    snaps = data.get("snapshots", data if isinstance(data, list) else [])
    gpu_f, cpu_f, nvme_f, stall = [], [], [], []
    util_std_gpu, util_std_cpu, wasted_gpu, wasted_cpu = [], [], [], []
    for s in snaps:
        a = s.get("allocator_metrics", s.get("metrics", {}))
        gpu_f.append(a.get("gpu_frag_pct", 0))
        cpu_f.append(a.get("cpu_frag_pct", 0))
        nvme_f.append(a.get("nvme_frag_pct", 0))
        stall.append(a.get("migration_stall_us", 0))
        util_std_gpu.append(a.get("slab_util_std_gpu", 0))
        util_std_cpu.append(a.get("slab_util_std_cpu", 0))
        wasted_gpu.append(a.get("wasted_slabs_gpu", 0))
        wasted_cpu.append(a.get("wasted_slabs_cpu", 0))
    return {
        "avg_frag_gpu": float(np.mean(gpu_f)), "avg_frag_cpu": float(np.mean(cpu_f)),
        "peak_frag_gpu": float(np.max(gpu_f)), "peak_frag_cpu": float(np.max(cpu_f)),
        "avg_stall_us": float(np.mean(stall)), "peak_stall_us": float(np.max(stall)),
        "avg_util_std_gpu": float(np.mean(util_std_gpu)),
        "avg_util_std_cpu": float(np.mean(util_std_cpu)),
        "avg_wasted_gpu": float(np.mean(wasted_gpu)),
        "avg_wasted_cpu": float(np.mean(wasted_cpu)),
    }


def generate_plots(results: dict[int, dict], out_dir: Path) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    sizes = sorted(results.keys())
    x = np.arange(len(sizes)); w = 0.3; paths = []

    def _bar(ylabel, title, key_gpu, key_cpu, fname):
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(x - w/2, [results[s].get(key_gpu, 0) for s in sizes], w, label="GPU", color="#2ca02c")
        ax.bar(x + w/2, [results[s].get(key_cpu, 0) for s in sizes], w, label="CPU", color="#9467bd")
        ax.set_xticks(x); ax.set_xticklabels([str(s) for s in sizes])
        ax.set_xlabel("Slab size"); ax.set_ylabel(ylabel); ax.set_title(title)
        ax.legend(); ax.grid(axis="y", alpha=0.3); fig.tight_layout()
        p = str(out_dir / fname); fig.savefig(p, dpi=150); plt.close(fig)
        paths.append(p)

    _bar("Avg Frag %", "Avg Fragmentation by Slab Size", "avg_frag_gpu", "avg_frag_cpu", "slab_avg_frag.png")
    _bar("Peak Frag %", "Peak Fragmentation by Slab Size", "peak_frag_gpu", "peak_frag_cpu", "slab_peak_frag.png")
    _bar("Avg Util Std %", "Slab Utilization Balance by Slab Size", "avg_util_std_gpu", "avg_util_std_cpu", "slab_util_std.png")
    _bar("Avg Wasted Slabs", "Avg Wasted Slabs by Slab Size", "avg_wasted_gpu", "avg_wasted_cpu", "slab_wasted.png")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x, [results[s].get("avg_stall_us", 0) for s in sizes], color="#1f77b4")
    ax.set_xticks(x); ax.set_xticklabels([str(s) for s in sizes])
    ax.set_xlabel("Slab size"); ax.set_ylabel("Avg Stall (us)"); ax.set_title("Migration Stall by Slab Size")
    ax.grid(axis="y", alpha=0.3); fig.tight_layout()
    p = str(out_dir / "slab_stall.png"); fig.savefig(p, dpi=150); plt.close(fig)
    paths.append(p)

    summary = out_dir / "summary.txt"
    with open(summary, "w") as f:
        f.write("Size | Avg GPU% | Avg CPU% | Peak GPU% | Stall us | UtilStd GPU | Wasted GPU\n")
        f.write("-" * 80 + "\n")
        for s in sizes:
            r = results[s]
            f.write(f"{s:4d} | {r['avg_frag_gpu']:8.1f} | {r['avg_frag_cpu']:8.1f} | {r['peak_frag_gpu']:8.1f} | "
                    f"{r['avg_stall_us']:8.0f} | {r['avg_util_std_gpu']:10.1f} | {r['avg_wasted_gpu']:10.1f}\n")
        best = min(sizes, key=lambda s: results[s].get("avg_wasted_gpu", 0) + abs(results[s].get("avg_util_std_gpu", 0)))
        f.write(f"\nRecommended: {best}\n")
    paths.append(str(summary))
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-vLLM slab grid search")
    parser.add_argument("--slab-sizes", type=int, nargs="*", default=DEFAULT_SIZES)
    parser.add_argument("--dataset", choices=["local", "longbench"], default="local")
    parser.add_argument("--model", type=str, default=MODEL_LOCAL)
    parser.add_argument("--output", "-o", type=str, default="benchmark/results/slab_search/")
    parser.add_argument("--skip-real", action="store_true", help="Skip cycles with existing data")
    args = parser.parse_args()

    out_dir = Path(args.output)
    results: dict[int, dict] = {}
    for size in args.slab_sizes:
        path = run_benchmark_cycle(size, args.model, out_dir)
        if path:
            m = extract_metrics(path)
            if m:
                results[size] = m
                print(f"  slab={size}: frag_gpu={m['avg_frag_gpu']:.1f}% stall={m['avg_stall_us']:.0f}us", file=sys.stderr)

    if results:
        paths = generate_plots(results, out_dir)
        print(f"\nPlots saved to {out_dir}:")
        for p in paths:
            print(f"  {p}")
    else:
        print("No results collected.", file=sys.stderr)


if __name__ == "__main__":
    main()
