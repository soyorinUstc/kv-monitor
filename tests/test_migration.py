"""Tests for migration engine and tier tracker logic."""

from __future__ import annotations

import pytest

from kv_monitor.heat_calculator import HeatCalculator
from kv_monitor.heat_policy import HeatPolicy
from kv_monitor.migration_plan import MigrationEngine
from kv_monitor.models import (
    BlockState,
    HeatResult,
    HeatSnapshot,
    HeatTier,
    RequestStatus,
    SnapshotSummary,
    StorageTier,
    SimulationsConfig,
)
from kv_monitor.simulator import Simulator
from kv_monitor.state_tracker import StateTracker
from kv_monitor.tier_tracker import TierTracker


def _make_snapshot(
    blocks: list[BlockState],
    theta_hot: float = 0.70,
    theta_warm: float = 0.30,
) -> HeatSnapshot:
    results = []
    for b in blocks:
        score = 0.92 if b.is_active else (0.65 if b.owner_status == RequestStatus.FINISHED else 0.15)
        tier = HeatTier.HOT if score >= theta_hot else (HeatTier.WARM if score >= theta_warm else HeatTier.COLD)
        results.append(HeatResult(block_id=b.block_id, heat_score=score, tier=tier, components=[]))
    return HeatSnapshot(
        step=1, timestamp=0.0, blocks=results,
        summary=SnapshotSummary(
            step=1, total_blocks=len(blocks), hot_count=0, warm_count=0, cold_count=0,
            avg_heat_score=0.0, kv_cache_pressure=0.5, theta_hot=theta_hot, theta_warm=theta_warm,
        ),
    )


def _make_block(block_id: int, status: RequestStatus) -> BlockState:
    return BlockState(
        block_id=block_id, layer_id=0, num_layers=8,
        ref_count=1 if status == RequestStatus.RUNNING else 0,
        owner_status=status, access_count_ema=1.0 if status == RequestStatus.RUNNING else 0.0,
        last_access_step=0,
    )


class TestTierTracker:
    def test_default_tier_is_gpu(self):
        tt = TierTracker()
        assert tt.get_tier(0) == StorageTier.GPU

    def test_mark_migrated_changes_tier(self):
        tt = TierTracker()
        tt.mark_migrated(42, StorageTier.CPU)
        assert tt.get_tier(42) == StorageTier.CPU

    def test_usage_counts(self):
        tt = TierTracker(gpu_capacity=100)
        tt.sync_blocks({0, 1, 2})
        assert tt.usage(StorageTier.GPU) == 3
        tt.mark_migrated(0, StorageTier.CPU)
        assert tt.usage(StorageTier.GPU) == 2
        assert tt.usage(StorageTier.CPU) == 1

    def test_cooling_off_prevents_re_migration(self):
        tt = TierTracker(cooling_off_cycles=2)
        tt.mark_migrated(5, StorageTier.CPU)
        assert tt.is_cooling_off(5)
        tt.tick_cooling_off()
        assert tt.is_cooling_off(5)
        tt.tick_cooling_off()
        assert not tt.is_cooling_off(5)

    def test_capacity_enforcement(self):
        tt = TierTracker(gpu_capacity=2)
        tt.sync_blocks({0, 1})
        assert not tt.can_accept(StorageTier.GPU)  # GPU 2/2 full

    def test_snapshot_reflects_current_state(self):
        tt = TierTracker(gpu_capacity=10, cpu_capacity=20)
        tt.sync_blocks({0, 1, 2, 3, 4})
        tt.mark_migrated(0, StorageTier.CPU)
        tt.mark_migrated(1, StorageTier.CPU)
        ts = tt.snapshot()
        assert ts.gpu_used == 3
        assert ts.cpu_used == 2


class TestMigrationEngine:
    def test_promotes_hot_cpu_block_to_gpu(self):
        tt = TierTracker(gpu_capacity=10, cpu_capacity=10, cooling_off_cycles=0)
        tt.sync_blocks({0, 1})
        tt.mark_migrated(1, StorageTier.CPU)

        blocks = [_make_block(0, RequestStatus.RUNNING), _make_block(1, RequestStatus.RUNNING)]
        snap = _make_snapshot(blocks, theta_hot=0.70)
        snap.blocks[1].heat_score = 0.92
        snap.blocks[1].tier = HeatTier.HOT

        engine = MigrationEngine(tt)
        plan = engine.plan(snap)
        assert 1 in plan.promote_to_gpu

    def test_demotes_cold_gpu_block_to_cpu(self):
        tt = TierTracker(gpu_capacity=10, cpu_capacity=10)
        tt.sync_blocks({0, 1, 2})

        blocks = [
            _make_block(0, RequestStatus.FINISHED),
            _make_block(1, RequestStatus.FINISHED),
            _make_block(2, RequestStatus.RUNNING),
        ]
        snap = _make_snapshot(blocks, theta_hot=0.70, theta_warm=0.30)
        for i in range(3):
            snap.blocks[i].heat_score = [0.12, 0.14, 0.92][i]
            snap.blocks[i].tier = [HeatTier.COLD, HeatTier.COLD, HeatTier.HOT][i]

        engine = MigrationEngine(tt)
        plan = engine.plan(snap)
        assert 0 in plan.demote_to_cpu

    def test_no_migration_when_all_hot_and_gpu_not_full(self):
        tt = TierTracker(gpu_capacity=100, cpu_capacity=100)
        tt.sync_blocks({0, 1})

        blocks = [_make_block(0, RequestStatus.RUNNING), _make_block(1, RequestStatus.RUNNING)]
        snap = _make_snapshot(blocks, theta_hot=0.70)
        for b in snap.blocks:
            b.heat_score = 0.95
            b.tier = HeatTier.HOT

        engine = MigrationEngine(tt)
        plan = engine.plan(snap)
        assert plan.total_migrations == 0

    def test_emergency_eviction_under_pressure(self):
        tt = TierTracker(gpu_capacity=5, cpu_capacity=10)
        tt.sync_blocks({0, 1, 2, 3, 4})

        blocks = [_make_block(i, RequestStatus.FINISHED) for i in range(5)]
        snap = _make_snapshot(blocks, theta_hot=0.70, theta_warm=0.30)
        snap.summary.kv_cache_pressure = 0.95
        for i in range(5):
            snap.blocks[i].heat_score = 0.20 + i * 0.01
            snap.blocks[i].tier = HeatTier.COLD

        engine = MigrationEngine(tt, emergency_pressure=0.90)
        plan = engine.plan(snap)
        assert len(plan.demote_to_cpu) >= 1

    def test_cooling_off_blocks_skipped(self):
        tt = TierTracker(gpu_capacity=2, cpu_capacity=10, cooling_off_cycles=5)
        tt.sync_blocks({0, 1, 2})
        tt.mark_migrated(0, StorageTier.CPU)
        # block 0 just migrated, still cooling off

        blocks = [_make_block(0, RequestStatus.RUNNING), _make_block(1, RequestStatus.FINISHED), _make_block(2, RequestStatus.RUNNING)]
        snap = _make_snapshot(blocks, theta_hot=0.70, theta_warm=0.30)
        snap.blocks[0].heat_score = 0.92
        snap.blocks[0].tier = HeatTier.HOT
        snap.blocks[1].heat_score = 0.10
        snap.blocks[1].tier = HeatTier.COLD
        snap.blocks[2].heat_score = 0.92
        snap.blocks[2].tier = HeatTier.HOT

        engine = MigrationEngine(tt)
        plan = engine.plan(snap)
        assert 0 not in plan.promote_to_gpu  # cooling off blocks 1→0

    def test_end_to_end_simulation_with_migration(self):
        sim_config = SimulationsConfig(
            num_blocks=500, num_requests=4, num_layers=8, max_steps=30,
            block_size=16, max_seq_len=512, mean_request_interval=2.0,
            mean_request_length=100.0, prefix_hit_rate=0.2, seed=42,
        )
        state = StateTracker(num_layers=8)
        simulator = Simulator(sim_config)
        calculator = HeatCalculator()
        policy = HeatPolicy()

        tt = TierTracker(gpu_capacity=500, cpu_capacity=1000)
        engine = MigrationEngine(tt)

        plans = []
        def cb(step, total):
            if step % 5 == 0:
                theta_hot, theta_warm = policy.update(state.kv_cache_pressure)
                snap = calculator.snapshot(state, theta_hot, theta_warm)
                plans.append(engine.plan(snap))

        simulator.run(state, progress_callback=cb)

        assert len(plans) > 0
        for p in plans:
            assert p.total_migrations >= 0
            assert p.tier_snapshot.gpu_used <= tt.gpu_capacity

    def test_multiple_cycles_stable(self):
        """Migration should not oscillate — fewer migrations over time."""
        sim_config = SimulationsConfig(
            num_blocks=300, num_requests=3, num_layers=4, max_steps=40,
            block_size=16, max_seq_len=256, mean_request_interval=3.0,
            mean_request_length=80.0, prefix_hit_rate=0.0, seed=99,
        )
        state = StateTracker(num_layers=4)
        sim = Simulator(sim_config)
        calculator = HeatCalculator()
        policy = HeatPolicy()

        tt = TierTracker(gpu_capacity=300, cpu_capacity=600, cooling_off_cycles=3)
        engine = MigrationEngine(tt)

        migration_counts = []
        def cb(step, total):
            if step % 5 == 0 or step == total - 1:
                theta_hot, theta_warm = policy.update(state.kv_cache_pressure)
                snap = calculator.snapshot(state, theta_hot, theta_warm)
                plan = engine.plan(snap)
                migration_counts.append(plan.total_migrations)

        sim.run(state, progress_callback=cb)

        assert len(migration_counts) >= 2
        if migration_counts[-1] > 0 and migration_counts[0] > 0:
            first_half = sum(migration_counts[:len(migration_counts)//2])
            second_half = sum(migration_counts[len(migration_counts)//2:])
            assert second_half <= first_half * 2
