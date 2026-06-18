#!/usr/bin/env python3
"""Grid search over slab sizes to find the optimal configuration.

Runs benchmark with different slab sizes, collects heat JSON output,
and generates comparison plots.

Usage:
    python benchmark/slab_grid_search.py --slab-sizes 64 128 256 512 1024
"""

from __future__ import annotations

import argparse
import json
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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = Path(__file__).resolve().parent / "results"

DEFAULT_SLAB_SIZES = [64, 128, 256, 512, 1024]
METRICS = ["avg_frag_gpu", "avg_frag_cpu", "peak_frag_gpu", "peak_frag_cpu",
           "avg_stall_us", "peak_stall_us", "total_migrations",
           "slab_creations", "slab_max_gpu", "slab_max_cpu"]


def run_single(size: int, duration_s: int = 90) -> Path | None:
    out_path = RESULTS_DIR / f"heat_slab{size}.json"
    if out_path.exists():
        print(f"  slab={size}: cached {out_path}", file=sys.stderr)
        return out_path

    print(f"  slab={size}: running simulation ({duration_s}s)...", file=sys.stderr)
    t0 = time.perf_counter()
    proc = subprocess.run(
        [
            sys.executable, "-m", "kv_monitor", "simulate",
            "--blocks", "1024", "--layers", "4", "--steps", str(duration_s),
            "--request-interval", "1.5", "--request-length", "300",
            "--with-migration", "--with-allocator",
            "--slab-blocks", str(size),
            "--format", "json", "--output", str(out_path),
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True, text=True, timeout=max(duration_s * 2, 120),
    )
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        print(f"    FAILED in {elapsed:.0f}s: {proc.stderr[-200:]}", file=sys.stderr)
        return None
    print(f"    done in {elapsed:.0f}s -> {out_path}", file=sys.stderr)
    return out_path


def extract_metrics(path: Path) -> dict[str, float]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    snaps = data.get("snapshots", data if isinstance(data, list) else [])
    if not snaps:
        return {}

    gpu_f = []; cpu_f = []; nvme_f = []; stall = []
    promote = 0; demote_cpu = 0; demote_nvme = 0
    slabs_gpu = []; slabs_cpu = []

    for s in snaps:
        m = s.get("allocator_metrics", s.get("metrics", {}))
        gpu_f.append(m.get("gpu_frag_pct", 0))
        cpu_f.append(m.get("cpu_frag_pct", 0))
        nvme_f.append(m.get("nvme_frag_pct", 0))
        stall.append(m.get("migration_stall_us", 0))
        slabs_gpu.append(m.get("slab_count_gpu", 0))
        slabs_cpu.append(m.get("slab_count_cpu", 0))

        p = s.get("plan", {})
        promote += p.get("promote_count", 0)
        demote_cpu += p.get("demote_to_cpu_count", 0)
        demote_nvme += p.get("demote_to_nvme_count", 0)

    return {
        "avg_frag_gpu": float(np.mean(gpu_f)),
        "avg_frag_cpu": float(np.mean(cpu_f)),
        "peak_frag_gpu": float(np.max(gpu_f)),
        "peak_frag_cpu": float(np.max(cpu_f)),
        "avg_stall_us": float(np.mean(stall)),
        "peak_stall_us": float(np.max(stall)),
        "total_migrations": promote + demote_cpu + demote_nvme,
        "slab_max_gpu": int(np.max(slabs_gpu)),
        "slab_max_cpu": int(np.max(slabs_cpu)),
    }


def generate_comparison_plots(results: dict[int, dict], out_dir: Path) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    sizes = sorted(results.keys())
    paths = []

    # Plot 1: Avg fragmentation (grouped bar)
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(sizes))
    w = 0.3
    ax.bar(x - w/2, [results[s].get("avg_frag_gpu", 0) for s in sizes], w, label="GPU frag %", color="#2ca02c")
    ax.bar(x + w/2, [results[s].get("avg_frag_cpu", 0) for s in sizes], w, label="CPU frag %", color="#9467bd")
    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in sizes])
    ax.set_xlabel("Slab size (blocks)")
    ax.set_ylabel("Avg Fragmentation (%)")
    ax.set_title("Average Fragmentation by Slab Size")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p = str(out_dir / "slab_avg_frag.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(p)

    # Plot 2: Peak fragmentation
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - w/2, [results[s].get("peak_frag_gpu", 0) for s in sizes], w, label="GPU peak frag %", color="#2ca02c")
    ax.bar(x + w/2, [results[s].get("peak_frag_cpu", 0) for s in sizes], w, label="CPU peak frag %", color="#9467bd")
    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in sizes])
    ax.set_xlabel("Slab size (blocks)")
    ax.set_ylabel("Peak Fragmentation (%)")
    ax.set_title("Peak Fragmentation by Slab Size")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p = str(out_dir / "slab_peak_frag.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(p)

    # Plot 3: Avg stall
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x, [results[s].get("avg_stall_us", 0) for s in sizes], color="#1f77b4")
    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in sizes])
    ax.set_xlabel("Slab size (blocks)")
    ax.set_ylabel("Avg Migration Stall (us)")
    ax.set_title("Migration Stall by Slab Size")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p = str(out_dir / "slab_stall.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(p)

    # Plot 4: Max slabs
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - w/2, [results[s].get("slab_max_gpu", 0) for s in sizes], w, label="GPU max slabs", color="#2ca02c")
    ax.bar(x + w/2, [results[s].get("slab_max_cpu", 0) for s in sizes], w, label="CPU max slabs", color="#9467bd")
    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in sizes])
    ax.set_xlabel("Slab size (blocks)")
    ax.set_ylabel("Max Slab Count")
    ax.set_title("Max Slab Count by Slab Size")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p = str(out_dir / "slab_counts.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(p)

    # Text summary
    summary_path = out_dir / "slab_summary.txt"
    with open(summary_path, "w") as f:
        f.write("Slab Size | Avg GPU Frag | Avg CPU Frag | Peak GPU Frag | Avg Stall us | Max Slabs GPU\n")
        f.write("-" * 85 + "\n")
        for s in sizes:
            r = results[s]
            f.write(f"{s:9d} | {r.get('avg_frag_gpu',0):12.1f} | {r.get('avg_frag_cpu',0):12.1f} | "
                    f"{r.get('peak_frag_gpu',0):13.1f} | {r.get('avg_stall_us',0):12.0f} | "
                    f"{r.get('slab_max_gpu',0):13d}\n")
        # recommend
        best = min(sizes, key=lambda s: results[s].get("avg_frag_gpu", 100) + results[s].get("avg_frag_cpu", 100))
        f.write(f"\nRecommended slab size: {best} (lowest combined fragmentation)\n")
    paths.append(str(summary_path))

    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Grid search slab sizes")
    parser.add_argument("--slab-sizes", type=int, nargs="*", default=DEFAULT_SLAB_SIZES,
                        help="Slab sizes to test")
    parser.add_argument("--duration", type=int, default=60,
                        help="Simulation duration per slab size (seconds)")
    parser.add_argument("--output", "-o", default=None, help="Output directory")
    args = parser.parse_args()

    out_dir = Path(args.output) if args.output else RESULTS_DIR / "slab_search"
    out_dir.mkdir(parents=True, exist_ok=True)

    results: dict[int, dict] = {}
    for size in args.slab_sizes:
        path = run_single(size, args.duration)
        if path:
            metrics = extract_metrics(path)
            if metrics:
                results[size] = metrics
                print(f"  slab={size}: avg_frag_gpu={metrics['avg_frag_gpu']:.1f}% "
                      f"avg_stall={metrics['avg_stall_us']:.0f}us", file=sys.stderr)

    if not results:
        print("No results collected.", file=sys.stderr)
        sys.exit(1)

    paths = generate_comparison_plots(results, out_dir)
    print(f"\nPlots saved to {out_dir}:")
    for p in paths:
        print(f"  {p}")

    # Print summary table
    print(f"\n{'Size':>6} {'Avg GPU%':>10} {'Avg CPU%':>10} {'Peak GPU%':>10} {'Stall us':>10}")
    for s in sorted(results):
        r = results[s]
        print(f"{s:6d} {r['avg_frag_gpu']:10.1f} {r['avg_frag_cpu']:10.1f} "
              f"{r['peak_frag_gpu']:10.1f} {r['avg_stall_us']:10.0f}")


if __name__ == "__main__":
    main()
