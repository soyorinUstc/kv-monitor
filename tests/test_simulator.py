"""Tests for the simulator: synthetic event generation and end-to-end stability."""

from __future__ import annotations

import pytest

from kv_monitor.heat_calculator import HeatCalculator
from kv_monitor.heat_policy import HeatPolicy
from kv_monitor.models import HeatTier, SimulationsConfig
from kv_monitor.simulator import Simulator
from kv_monitor.state_tracker import StateTracker


class TestSimulator:
    """Verify simulator produces valid workloads and feeds heat calculation."""

    def test_simulation_produces_blocks(self, simulator, state_tracker):
        simulator.run(state_tracker)
        assert len(state_tracker.blocks) > 0

    def test_simulation_produces_requests(self, simulator, state_tracker):
        simulator.run(state_tracker)
        assert len(state_tracker.requests) > 0

    def test_end_to_end_snapshot_export(self, simulator, state_tracker, calculator):
        simulator.run(state_tracker)

        policy = HeatPolicy()
        theta_hot, theta_warm = policy.update(state_tracker.kv_cache_pressure)
        snap = calculator.snapshot(state_tracker, theta_hot, theta_warm)

        assert snap.summary.total_blocks > 0
        assert snap.summary.hot_count + snap.summary.warm_count + snap.summary.cold_count == snap.summary.total_blocks

    def test_snapshot_json_serializable(self, simulator, state_tracker, calculator):
        simulator.run(state_tracker)

        policy = HeatPolicy()
        theta_hot, theta_warm = policy.update(state_tracker.kv_cache_pressure)
        snap = calculator.snapshot(state_tracker, theta_hot, theta_warm)

        import json
        data = snap.to_dict()
        encoded = json.dumps(data)
        decoded = json.loads(encoded)
        assert decoded["summary"]["total_blocks"] == snap.summary.total_blocks

    def test_heat_tiers_assigned(self, simulator, state_tracker, calculator):
        simulator.run(state_tracker)

        policy = HeatPolicy()
        theta_hot, theta_warm = policy.update(state_tracker.kv_cache_pressure)
        snap = calculator.snapshot(state_tracker, theta_hot, theta_warm)

        tiers = {b.tier for b in snap.blocks}
        assert len(tiers) >= 1

    def test_hot_blocks_higher_than_warm(self, simulator, state_tracker, calculator):
        simulator.run(state_tracker)

        policy = HeatPolicy()
        theta_hot, theta_warm = policy.update(state_tracker.kv_cache_pressure)
        snap = calculator.snapshot(state_tracker, theta_hot, theta_warm)

        hot_scores = [b.heat_score for b in snap.blocks if b.tier == HeatTier.HOT]
        warm_scores = [b.heat_score for b in snap.blocks if b.tier == HeatTier.WARM]
        cold_scores = [b.heat_score for b in snap.blocks if b.tier == HeatTier.COLD]

        if hot_scores and warm_scores:
            assert min(hot_scores) >= max(warm_scores)
        if warm_scores and cold_scores:
            assert min(warm_scores) >= max(cold_scores)

    def test_pressure_reflects_usage(self, simulator, state_tracker):
        simulator.run(state_tracker)
        assert 0.0 <= state_tracker.kv_cache_pressure <= 1.0

    def test_multiple_runs_idempotent(self, simulator, small_sim_config):
        st1 = StateTracker(num_layers=8)
        sim1 = Simulator(small_sim_config)
        sim1.run(st1)
        c1 = len(st1.blocks)

        st2 = StateTracker(num_layers=8)
        sim2 = Simulator(small_sim_config)
        sim2.run(st2)
        c2 = len(st2.blocks)

        assert c1 == c2, f"Deterministic seed should produce same block count: {c1} vs {c2}"
