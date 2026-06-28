"""CLI entry point for KV monitor: simulate and monitor commands.

Usage:
    python -m kv_monitor simulate --blocks 2000 --requests 16 --steps 60
    python -m kv_monitor simulate --blocks 500 --requests 4 --steps 30 --format table
    python -m kv_monitor monitor --metrics-url http://localhost:8000/metrics
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

from .allocator import TieredAllocator
from .adaptive_config import AdaptiveConfig
from .config import MonitorConfig
from .exporter import Exporter
from .heat_calculator import HeatCalculator
from .heat_policy import HeatPolicy
from .metrics_collector import MetricsCollector
from .metrics_driver import MetricsDriver
from .migration_plan import MigrationEngine
from .models import SimulationsConfig, StorageTier
from .simulator import Simulator
from .state_tracker import StateTracker
from .tier_tracker import TierTracker
from .zmq_subscriber import ZmqSubscriber


def cmd_simulate(args: argparse.Namespace) -> int:
    sim_config = SimulationsConfig(
        num_blocks=args.blocks,
        num_requests=args.requests,
        num_layers=args.layers,
        max_steps=args.steps,
        block_size=args.block_size,
        max_seq_len=args.max_seq_len,
        mean_request_interval=args.request_interval,
        mean_request_length=args.request_length,
        prefix_hit_rate=args.prefix_hit_rate,
        sink_token_bonus=args.sink_bonus,
        recent_window=args.recent_window,
        seed=args.seed,
    )

    config_path = args.config
    if config_path:
        monitor_config = MonitorConfig.from_toml(config_path)
    else:
        monitor_config = MonitorConfig()

    state = StateTracker(num_layers=sim_config.num_layers)
    calculator = HeatCalculator(monitor_config)
    policy = HeatPolicy(monitor_config)
    simulator = Simulator(sim_config, monitor_config)

    tier_tracker: TierTracker | None = None
    engine: MigrationEngine | None = None
    allocator: TieredAllocator | None = None
    if getattr(args, "with_migration", False):
        tier_tracker = TierTracker(
            gpu_capacity=sim_config.num_blocks,
            cpu_capacity=sim_config.num_blocks * 2,
            cooling_off_cycles=3,
        )
        engine = MigrationEngine(tier_tracker, emergency_pressure=0.90, max_migrations_per_cycle=64)

        if getattr(args, "with_allocator", False):
            backend_name = "sim" if getattr(args, "sim_backend", False) else "auto"
            allocator = TieredAllocator(
                gpu_capacity=sim_config.num_blocks,
                cpu_capacity=sim_config.num_blocks * 2,
                backend=backend_name,
                slab_blocks=getattr(args, "slab_blocks", 256),
            )

    import math
    blocks_per_request = (
        math.ceil(sim_config.mean_request_length / sim_config.block_size)
        * sim_config.num_layers
    )
    max_fit = sim_config.num_blocks // max(blocks_per_request, 1)
    if max_fit < 1:
        print(
            f"WARNING: Each request needs ~{blocks_per_request} blocks but "
            f"only {sim_config.num_blocks} total available. "
            f"No requests can be scheduled. Use --blocks >= {blocks_per_request}.",
            file=sys.stderr,
        )

    snapshots: list = []

    def progress(step: int, total: int) -> None:
        if step % 10 == 0 or step == total - 1:
            theta_hot, theta_warm = policy.update(state.kv_cache_pressure)
            snap = calculator.snapshot(state, theta_hot, theta_warm)
            snapshots.append(snap)

            migr_info = ""
            if engine and tier_tracker:
                plan = engine.plan(snap)
                ts = plan.tier_snapshot
                frag_info = ""
                if allocator:
                    report = allocator.execute(plan)
                    alloc_metrics = report.metrics
                    frag_info = (
                        f"slabs:GPU={alloc_metrics.slab_count_gpu} "
                        f"CPU={alloc_metrics.slab_count_cpu} "
                        f"NVMe={alloc_metrics.slab_count_nvme}  "
                        f"frag:GPU={alloc_metrics.gpu_frag_pct:.1f}% "
                        f"CPU={alloc_metrics.cpu_frag_pct:.1f}% "
                        f"NVMe={alloc_metrics.nvme_frag_pct:.1f}%  "
                        f"stall={alloc_metrics.migration_stall_us:.0f}us "
                    )
                migr_info = (
                    f"GPU:{ts.gpu_used}/{ts.gpu_capacity}  "
                    f"CPU:{ts.cpu_used}/{ts.cpu_capacity}  "
                    f"NVMe:{ts.nvme_used}  "
                    f"↑{ts.promote_count} ↓{ts.demote_to_cpu_count} ⇣{ts.demote_to_nvme_count}  "
                    f"{frag_info}"
                )

            print(
                f"\rStep {step + 1:4d}/{total}  "
                f"blocks: {snap.summary.total_blocks:5d}  "
                f"hot: {snap.summary.hot_count:4d}  "
                f"warm: {snap.summary.warm_count:4d}  "
                f"cold: {snap.summary.cold_count:4d}  "
                f"avg_heat: {snap.summary.avg_heat_score:.3f}  "
                f"{migr_info}",
                end="",
                file=sys.stderr,
            )

    simulator.run(state, progress_callback=progress)
    print(file=sys.stderr)

    theta_hot, theta_warm = policy.update(state.kv_cache_pressure)
    snap = calculator.snapshot(state, theta_hot, theta_warm)
    snapshots.append(snap)

    exporter = Exporter(format=args.format, top_n=args.top_n)
    output_path = args.output
    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            exporter.export(snapshots, f)
        print(f"Results written to {output_path}", file=sys.stderr)

        if not output_path.endswith(".json") and not output_path.endswith(".csv"):
            table_exp = Exporter(format="table", top_n=args.top_n)
            table_exp.export(snapshots)
    else:
        exporter.export(snapshots)

    return 0


def cmd_monitor(args: argparse.Namespace) -> int:
    config_path = args.config
    if config_path:
        monitor_config = MonitorConfig.from_toml(config_path)
    else:
        monitor_config = MonitorConfig()

    state = StateTracker(num_layers=args.layers)
    calculator = HeatCalculator(monitor_config)
    policy = HeatPolicy(monitor_config)

    if getattr(args, "adaptive", False):
        ac = AdaptiveConfig.detect(num_layers=args.layers)
        setattr(args, "max_migrations", ac["max_migrations"])
        setattr(args, "nvme_quota", ac["nvme_quota"])
        setattr(args, "slab_blocks", ac["slab_blocks"])
        print(f"Adaptive config: layers={ac['layers']} max_mig={ac['max_migrations']} "
              f"nvme_q={ac['nvme_quota']} slab={ac['slab_blocks']}", file=sys.stderr)

    print(f"Scraping metrics from {args.metrics_url} ...", file=sys.stderr)
    collector = MetricsCollector(
        metrics_url=args.metrics_url,
        state_tracker=state,
        interval_seconds=args.metrics_interval,
    )
    collector.start()

    driver = MetricsDriver(
        metrics_collector=collector,
        state_tracker=state,
        num_layers=args.layers,
        block_size=args.block_size,
        estimated_total_blocks=args.estimated_blocks,
    )
    driver.set_assumed_seq_len(args.assumed_seq_len)
    driver.start()

    subscriber = None
    if args.events_url:
        print(f"Connecting to ZMQ events at {args.events_url} ...", file=sys.stderr)
        subscriber = ZmqSubscriber(
            events_address=args.events_url,
            state_tracker=state,
            num_layers=args.layers,
        )
        subscriber.start()

    tier_tracker: TierTracker | None = None
    engine: MigrationEngine | None = None
    allocator: TieredAllocator | None = None
    if getattr(args, "with_migration", False):
        total_blocks = getattr(args, "estimated_blocks", 4096)
        tier_tracker = TierTracker(
            gpu_capacity=total_blocks,
            cpu_capacity=total_blocks * 2,
            cooling_off_cycles=3,
        )
        engine = MigrationEngine(tier_tracker, emergency_pressure=0.90, max_migrations_per_cycle=getattr(args, "max_migrations", 64),
                                 nvme_quota=getattr(args, "nvme_quota", None))
        if getattr(args, "with_allocator", False):
            backend_name = "sim" if getattr(args, "sim_backend", False) else "auto"
            allocator = TieredAllocator(
                gpu_capacity=total_blocks,
                cpu_capacity=total_blocks * 2,
                backend=backend_name,
                slab_blocks=getattr(args, "slab_blocks", 256),
            )

    exporter = Exporter(format=args.format, top_n=getattr(args, "top_n", 20))
    snapshots: list = []
    shutdown_flag = False

    def _handle_signal(signum, frame):
        nonlocal shutdown_flag
        shutdown_flag = True
    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    max_snaps = getattr(args, "max_snapshots", 0)

    try:
        mode_parts = ["Prometheus"]
        if engine:
            mode_parts.append("Migration")
        if allocator:
            mode_parts.append(f"Allocator({allocator.backend_name})")
        print(
            f"Monitoring started ({' + '.join(mode_parts)}). "
            f"Snapshot every {args.snapshot_seconds}s. Press Ctrl-C to stop.",
            file=sys.stderr,
        )
        last_flush = time.time()

        while True:
            if shutdown_flag:
                break
            if max_snaps > 0 and len(snapshots) >= max_snaps:
                break
            time.sleep(0.1)

            if time.time() - last_flush >= args.snapshot_seconds:
                last_flush = time.time()
                state.advance_step()
                metrics_stats = collector.stats

                theta_hot, theta_warm = policy.update(state.kv_cache_pressure)
                snap = calculator.snapshot(state, theta_hot, theta_warm)

                migr_info = ""
                if engine and tier_tracker:
                    plan = engine.plan(snap)
                    snap.migration_plan = plan
                    ts = plan.tier_snapshot
                    # write heat signal for connector to read
                    try:
                        import json
                        heat_signal = {
                            "cold_count": snap.summary.cold_count,
                            "hot_count": snap.summary.hot_count,
                            "avg_heat": snap.summary.avg_heat_score,
                            "kv_cache_pressure": snap.summary.kv_cache_pressure,
                            "should_evict_aggressively": snap.summary.kv_cache_pressure > 0.85,
                            "step": snap.step,
                            "timestamp": snap.timestamp,
                        }
                        with open("/tmp/kvmon_heat.json", "w") as hf:
                            json.dump(heat_signal, hf)
                    except Exception:
                        pass
                    frag_info = ""
                    if allocator:
                        report = allocator.execute(plan)
                        snap.allocator_metrics = report.metrics
                        am = report.metrics
                        # inject cache_hit_rate from metrics collector
                        am.cache_hit_rate = metrics_stats.get("cache_hit_rate", 0)
                        # inject access latency from connector (if available)
                        try:
                            if os.path.exists("/tmp/kvmon_latency.json"):
                                with open("/tmp/kvmon_latency.json") as lf:
                                    lat = json.load(lf)
                                am.avg_save_latency_us = lat.get("avg_save_us", 0)
                                am.avg_load_latency_us = lat.get("avg_load_us", 0)
                                am.max_save_latency_us = lat.get("max_save_us", 0)
                                am.max_load_latency_us = lat.get("max_load_us", 0)
                        except Exception:
                            pass
                        frag_info = (
                            f"slabs:GPU={am.slab_count_gpu} "
                            f"CPU={am.slab_count_cpu} "
                            f"NVMe={am.slab_count_nvme}  "
                            f"frag:GPU={am.gpu_frag_pct:.1f}% "
                            f"CPU={am.cpu_frag_pct:.1f}% "
                            f"NVMe={am.nvme_frag_pct:.1f}%  "
                            f"stall={am.migration_stall_us:.0f}us "
                        )
                    migr_info = (
                        f"GPU:{ts.gpu_used}/{ts.gpu_capacity}  "
                        f"CPU:{ts.cpu_used}/{ts.cpu_capacity}  "
                        f"NVMe:{ts.nvme_used}  "
                        f"↑{ts.promote_count} ↓{ts.demote_to_cpu_count} ⇣{ts.demote_to_nvme_count}  "
                        f"{frag_info}"
                    )

                zmq_info = ""
                if subscriber:
                    zs = subscriber.stats
                    zmq_info = (
                        f"zmq:stored={zs.get('blocks_stored', 0)} "
                        f"removed={zs.get('blocks_removed', 0)} "
                    )

                print(
                    f"blocks={snap.summary.total_blocks:5d}  "
                    f"hot={snap.summary.hot_count:4d}  "
                    f"warm={snap.summary.warm_count:4d}  "
                    f"cold={snap.summary.cold_count:4d}  "
                    f"avg_heat={snap.summary.avg_heat_score:.3f}  "
                    f"pressure={snap.summary.kv_cache_pressure:.1%}  "
                    f"running={metrics_stats.get('running', 0):.0f}  "
                    f"{migr_info}"
                    f"{zmq_info}",
                    file=sys.stderr,
                )

                snapshots.append(snap)

                if getattr(args, "auto_defrag", False) and len(snapshots) % 10 == 0 and allocator:
                    for tier in [StorageTier.GPU, StorageTier.CPU, StorageTier.NVMe]:
                        m = allocator.defragment(tier)
                        if m > 0:
                            print(f"  [defrag {tier.value}] compacted {m} blocks", file=sys.stderr)

                if args.format in ("table",):
                    exporter.export([snap])

    except KeyboardInterrupt:
        print("\nShutting down...", file=sys.stderr)
    finally:
        driver.stop()
        collector.stop()
        if subscriber:
            subscriber.stop()

        if args.output and snapshots:
            with open(args.output, "w", encoding="utf-8") as f:
                exp = Exporter(format="json", top_n=getattr(args, "top_n", 20))
                exp.export(snapshots, f)
            print(f"Exported {len(snapshots)} snapshots to {args.output}", file=sys.stderr)

    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="kv-monitor",
        description="KV-Cache heat monitoring and migration system",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sim_parser = sub.add_parser("simulate", help="Run with synthetic workload")
    sim_parser.add_argument("--blocks", type=int, default=4096, help="Total KV cache blocks")
    sim_parser.add_argument("--requests", type=int, default=8, help="Max concurrent requests")
    sim_parser.add_argument("--layers", type=int, default=8, help="Number of transformer layers")
    sim_parser.add_argument("--steps", type=int, default=60, help="Simulation steps")
    sim_parser.add_argument("--block-size", type=int, default=16, help="Tokens per block")
    sim_parser.add_argument("--max-seq-len", type=int, default=2048, help="Max sequence length")
    sim_parser.add_argument("--request-interval", type=float, default=2.0, help="Mean steps between arrivals")
    sim_parser.add_argument("--request-length", type=float, default=200.0, help="Mean request length in tokens")
    sim_parser.add_argument("--prefix-hit-rate", type=float, default=0.3, help="Prefix cache hit probability")
    sim_parser.add_argument("--sink-bonus", type=float, default=0.5, help="Sink token position bonus")
    sim_parser.add_argument("--recent-window", type=int, default=4, help="Recent token window for P bonus")
    sim_parser.add_argument("--seed", type=int, default=42, help="Random seed")
    sim_parser.add_argument("--format", choices=["json", "table", "csv"], default="table", help="Output format")
    sim_parser.add_argument("--top-n", type=int, default=20, help="Top N blocks to display in table")
    sim_parser.add_argument("--output", type=str, default=None, help="Output file path")
    sim_parser.add_argument("--config", type=str, default=None, help="TOML config for heat weights")
    sim_parser.add_argument("--with-migration", action="store_true", default=False, help="Enable migration planning (Task 2)")
    sim_parser.add_argument("--with-allocator", action="store_true", default=False, help="Enable storage allocator (Task 3)")
    sim_parser.add_argument("--slab-blocks", type=int, default=256, help="Blocks per slab for allocator")
    sim_parser.add_argument("--max-migrations", type=int, default=64, help="Max migrations per cycle for migration engine")
    sim_parser.add_argument("--nvme-quota", type=int, default=None, help="NVMe migration quota (default: max_migrations//2)")
    sim_parser.add_argument("--sim-backend", action="store_true", default=False, help="Force simulation backend (default: auto-detect CUDA)")

    mon_parser = sub.add_parser("monitor", help="Monitor a running vLLM instance")
    mon_parser.add_argument("--events-url", type=str, default="", help="ZMQ events PUB address (optional)")
    mon_parser.add_argument("--metrics-url", type=str, default="http://localhost:8000/metrics", help="Prometheus metrics URL")
    mon_parser.add_argument("--metrics-interval", type=float, default=0.1, help="Metrics polling interval in seconds")
    mon_parser.add_argument("--snapshot-seconds", type=float, default=2.0, help="Snapshot output interval in seconds")
    mon_parser.add_argument("--layers", type=int, default=32, help="Number of model layers")
    mon_parser.add_argument("--block-size", type=int, default=16, help="KV cache block size (tokens)")
    mon_parser.add_argument("--estimated-blocks", type=int, default=4096, help="Estimated total KV blocks")
    mon_parser.add_argument("--assumed-seq-len", type=int, default=256, help="Assumed avg sequence length for block estimation")
    mon_parser.add_argument("--format", choices=["json", "table", "csv"], default="table")
    mon_parser.add_argument("--top-n", type=int, default=20, help="Top N blocks in table display")
    mon_parser.add_argument("--output", type=str, default=None)
    mon_parser.add_argument("--config", type=str, default=None, help="TOML config file")
    mon_parser.add_argument("--with-migration", action="store_true", default=False, help="Enable migration planning (Task 2)")
    mon_parser.add_argument("--with-allocator", action="store_true", default=False, help="Enable storage allocator (Task 3)")
    mon_parser.add_argument("--slab-blocks", type=int, default=256, help="Blocks per slab for allocator")
    mon_parser.add_argument("--max-migrations", type=int, default=64, help="Max migrations per cycle for migration engine")
    mon_parser.add_argument("--nvme-quota", type=int, default=None, help="NVMe migration quota (default: max_migrations//2)")
    mon_parser.add_argument("--sim-backend", action="store_true", default=False, help="Force simulation backend (default: auto-detect CUDA)")
    mon_parser.add_argument("--max-snapshots", type=int, default=0, help="Auto-exit after N snapshots (0=run forever)")
    mon_parser.add_argument("--adaptive", action="store_true", default=True, help="Auto-detect optimal params from model structure")
    mon_parser.add_argument("--auto-defrag", action="store_true", default=True, help="Auto-defragment every 10 cycles")

    args = parser.parse_args(argv)

    if args.command == "simulate":
        return cmd_simulate(args)
    elif args.command == "monitor":
        return cmd_monitor(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
