"""Test fixtures for KV monitor tests."""

from __future__ import annotations

import pytest

from kv_monitor.config import MonitorConfig
from kv_monitor.heat_calculator import HeatCalculator
from kv_monitor.heat_policy import HeatPolicy
from kv_monitor.models import SimulationsConfig
from kv_monitor.simulator import Simulator
from kv_monitor.state_tracker import StateTracker


@pytest.fixture
def default_config() -> MonitorConfig:
    return MonitorConfig()


@pytest.fixture
def small_sim_config() -> SimulationsConfig:
    return SimulationsConfig(
        num_blocks=500,
        num_requests=4,
        num_layers=8,
        max_steps=30,
        block_size=16,
        max_seq_len=512,
        mean_request_interval=2.0,
        mean_request_length=100.0,
        prefix_hit_rate=0.2,
        seed=42,
    )


@pytest.fixture
def state_tracker() -> StateTracker:
    return StateTracker(num_layers=8)


@pytest.fixture
def calculator(default_config: MonitorConfig) -> HeatCalculator:
    return HeatCalculator(default_config)


@pytest.fixture
def policy() -> HeatPolicy:
    return HeatPolicy()


@pytest.fixture
def simulator(small_sim_config: SimulationsConfig) -> Simulator:
    return Simulator(small_sim_config)
