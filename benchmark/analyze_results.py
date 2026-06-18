#!/usr/bin/env python3
"""Analyze kv_monitor heat JSON and generate 6 diagnostic plots.

Usage:
    python benchmark/analyze_results.py benchmark/results/heat.json
    python benchmark/analyze_results.py heat.json --output plots/
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
except ImportError:
    print("pip install matplotlib", file=sys.stderr)
    sys.exit(1)

STYLE = {
    "figure.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.3,
}


def load_snapshots(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data.get("snapshots", data if isinstance(data, list) else [])


def extract_arrays(snapshots: list[dict]) -> dict[str, np.ndarray]:
    n = len(snapshots)
    ts = np.zeros(n)
    hot = np.zeros(n); warm = np.zeros(n); cold = np.zeros(n)
    gpu_u = np.zeros(n); cpu_u = np.zeros(n); nvme_u = np.zeros(n)
    promote = np.zeros(n); demote_cpu = np.zeros(n); demote_nvme = np.zeros(n)
    avg_heat = np.zeros(n); pressure = np.zeros(n)
    frag_gpu = np.zeros(n); frag_cpu = np.zeros(n); frag_nvme = np.zeros(n)
    stall = np.zeros(n); bw = np.zeros(n)

    for i, s in enumerate(snapshots):
        ts[i] = s.get("timestamp", i)
        summ = s.get("summary", {})
        hot[i] = summ.get("hot_count", 0)
        warm[i] = summ.get("warm_count", 0)
        cold[i] = summ.get("cold_count", 0)
        avg_heat[i] = summ.get("avg_heat_score", 0)
        pressure[i] = summ.get("kv_cache_pressure", 0)

        plan = s.get("migration_plan", s.get("plan", {}))
        gpu_u[i] = plan.get("gpu_used", summ.get("total_blocks", 0))
        cpu_u[i] = plan.get("cpu_used", 0)
        nvme_u[i] = plan.get("nvme_used", 0)
        promote[i] = plan.get("promote_count", plan.get("promoted", 0))
        demote_cpu[i] = plan.get("demote_to_cpu_count", plan.get("demoted_to_cpu", 0))
        demote_nvme[i] = plan.get("demote_to_nvme_count", plan.get("demoted_to_nvme", 0))

        alloc = s.get("allocator_metrics", s.get("metrics", {}))
        frag_gpu[i] = alloc.get("gpu_frag_pct", 0)
        frag_cpu[i] = alloc.get("cpu_frag_pct", 0)
        frag_nvme[i] = alloc.get("nvme_frag_pct", 0)
        stall[i] = alloc.get("migration_stall_us", 0)
        bw[i] = alloc.get("migration_bandwidth_gbps", 0)

    if ts[0] > 1e9:
        ts = ts - ts[0]
    elif ts[-1] - ts[0] < 10:
        ts = np.arange(n) * 2.0  # assume ~2s snapshot interval

    return {
        "ts": ts, "hot": hot, "warm": warm, "cold": cold,
        "gpu_u": gpu_u, "cpu_u": cpu_u, "nvme_u": nvme_u,
        "promote": promote, "demote_cpu": demote_cpu, "demote_nvme": demote_nvme,
        "avg_heat": avg_heat, "pressure": pressure,
        "frag_gpu": frag_gpu, "frag_cpu": frag_cpu, "frag_nvme": frag_nvme,
        "stall": stall, "bw": bw,
    }


def plot_tier_heat(ax, d: dict) -> None:
    ax.stackplot(d["ts"], d["hot"], d["warm"], d["cold"],
                 labels=["HOT", "WARM", "COLD"],
                 colors=["#d62728", "#ff7f0e", "#1f77b4"], alpha=0.8)
    ax.set_ylabel("Blocks")
    ax.set_xlabel("Time (s)")
    ax.set_title("Heat Tier Distribution Over Time")
    ax.legend(loc="upper right")


def plot_tier_storage(ax, d: dict) -> None:
    ax.stackplot(d["ts"], d["gpu_u"], d["cpu_u"], d["nvme_u"],
                 labels=["GPU", "CPU", "NVMe"],
                 colors=["#2ca02c", "#9467bd", "#8c564b"], alpha=0.8)
    ax.set_ylabel("Blocks")
    ax.set_xlabel("Time (s)")
    ax.set_title("Storage Tier Distribution Over Time")
    ax.legend(loc="upper right")


def plot_migration_rate(ax, d: dict) -> None:
    ax.plot(d["ts"], d["promote"], label="Promote (CPU->GPU)", color="#2ca02c", marker=".")
    ax.plot(d["ts"], d["demote_cpu"], label="Demote (GPU->CPU)", color="#d62728", marker=".")
    ax.plot(d["ts"], d["demote_nvme"], label="Demote (CPU->NVMe)", color="#8c564b", marker=".")
    ax.set_ylabel("Migrations / cycle")
    ax.set_xlabel("Time (s)")
    ax.set_title("Migration Rate Over Time")
    ax.legend(loc="upper right")


def plot_fragmentation(ax, d: dict) -> None:
    ax.plot(d["ts"], d["frag_gpu"], label="GPU frag %", color="#2ca02c")
    ax.plot(d["ts"], d["frag_cpu"], label="CPU frag %", color="#9467bd")
    ax.plot(d["ts"], d["frag_nvme"], label="NVMe frag %", color="#8c564b")
    ax.set_ylabel("Fragmentation (%)")
    ax.set_xlabel("Time (s)")
    ax.set_title("Fragmentation Over Time")
    ax.legend(loc="upper right")


def plot_stall_bw(ax, d: dict) -> None:
    ax2 = ax.twinx()
    bars = ax.bar(d["ts"], d["stall"] / 1000, width=max(0.5, (d["ts"][-1]-d["ts"][0])/len(d["ts"])*0.8),
                  color="#1f77b4", alpha=0.6, label="Stall (ms)")
    line, = ax2.plot(d["ts"], d["bw"], color="#d62728", marker=".", label="Bandwidth (GB/s)")
    ax.set_ylabel("Stall (ms)")
    ax2.set_ylabel("Bandwidth (GB/s)")
    ax.set_xlabel("Time (s)")
    ax.set_title("Migration Stall & Bandwidth")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right")


def plot_heat_pressure(ax, d: dict) -> None:
    ax2 = ax.twinx()
    line1, = ax.plot(d["ts"], d["avg_heat"], color="#d62728", label="Avg Heat Score")
    line2, = ax2.plot(d["ts"], d["pressure"] * 100, color="#1f77b4", label="KV Cache Pressure (%)")
    ax.set_ylabel("Avg Heat Score")
    ax2.set_ylabel("Pressure (%)")
    ax.set_xlabel("Time (s)")
    ax.set_title("Average Heat & KV Cache Pressure")
    lines = [line1, line2]
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right")


def generate_plots(d: dict, output_dir: Path) -> list[str]:
    matplotlib.rcParams.update(STYLE)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []

    fig, ax = plt.subplots(figsize=(12, 5))
    plot_tier_heat(ax, d)
    fig.tight_layout()
    p = str(output_dir / "01_heat_tiers.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(p)

    fig, ax = plt.subplots(figsize=(12, 5))
    plot_tier_storage(ax, d)
    fig.tight_layout()
    p = str(output_dir / "02_storage_tiers.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(p)

    fig, ax = plt.subplots(figsize=(12, 5))
    plot_migration_rate(ax, d)
    fig.tight_layout()
    p = str(output_dir / "03_migration_rate.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(p)

    fig, ax = plt.subplots(figsize=(12, 5))
    plot_fragmentation(ax, d)
    fig.tight_layout()
    p = str(output_dir / "04_fragmentation.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(p)

    fig, ax = plt.subplots(figsize=(12, 5))
    plot_stall_bw(ax, d)
    fig.tight_layout()
    p = str(output_dir / "05_stall_bandwidth.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(p)

    fig, ax = plt.subplots(figsize=(12, 5))
    plot_heat_pressure(ax, d)
    fig.tight_layout()
    p = str(output_dir / "06_heat_pressure.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(p)

    return paths


def print_stats(d: dict) -> None:
    print("\n=== Summary Statistics ===")
    print(f"Snapshots: {len(d['ts'])}")
    print(f"Duration:  {d['ts'][-1] - d['ts'][0]:.1f}s")
    print(f"Max HOT:      {int(d['hot'].max()):6d}")
    print(f"Max WARM:     {int(d['warm'].max()):6d}")
    print(f"Max COLD:     {int(d['cold'].max()):6d}")
    print(f"Max GPU used: {int(d['gpu_u'].max()):6d}")
    print(f"Max CPU used: {int(d['cpu_u'].max()):6d}")
    print(f"Max NVMe used:{int(d['nvme_u'].max()):6d}")
    print(f"Total promote:       {int(d['promote'].sum()):6d}")
    print(f"Total demote GPU->CPU:{int(d['demote_cpu'].sum()):6d}")
    print(f"Total demote CPU->NVMe:{int(d['demote_nvme'].sum()):6d}")
    print(f"Avg GPU frag:  {d['frag_gpu'].mean():.1f}%")
    print(f"Avg CPU frag:  {d['frag_cpu'].mean():.1f}%")
    print(f"Avg NVMe frag: {d['frag_nvme'].mean():.1f}%")
    print(f"Avg stall: {d['stall'].mean():.0f} us")
    print(f"Peak stall: {d['stall'].max():.0f} us")
    print(f"Avg heat:  {d['avg_heat'].mean():.3f}")
    print(f"Max pressure: {d['pressure'].max():.1%}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze kv_monitor heat JSON")
    parser.add_argument("input", help="Path to heat JSON file")
    parser.add_argument("--output", "-o", default=None, help="Output directory for plots")
    args = parser.parse_args()

    snapshots = load_snapshots(args.input)
    if not snapshots:
        print(f"No snapshots found in {args.input}", file=sys.stderr)
        sys.exit(1)

    d = extract_arrays(snapshots)
    print_stats(d)

    out = Path(args.output) if args.output else Path(args.input).parent / "plots"
    paths = generate_plots(d, out)
    print(f"\nPlots saved to {out}:")
    for p in paths:
        print(f"  {p}")


if __name__ == "__main__":
    main()
