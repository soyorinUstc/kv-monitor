"""Configuration loading for KV monitor."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


@dataclass
class HeatWeights:
    """Weight coefficients for the heat score formula H = αA + βR + γS + δP + εL."""

    alpha: float = 0.35
    beta: float = 0.20
    gamma: float = 0.25
    delta: float = 0.10
    epsilon: float = 0.10

    def validate(self) -> None:
        total = self.alpha + self.beta + self.gamma + self.delta + self.epsilon
        if abs(total - 1.0) > 0.01:
            raise ValueError(f"Heat weights must sum to 1.0, got {total}")


@dataclass
class HeatPolicyConfig:
    """Configuration for adaptive threshold policy."""

    target_pressure: float = 0.75
    min_pressure: float = 0.30
    max_pressure: float = 0.95
    theta_hot_default: float = 0.70
    theta_warm_default: float = 0.30
    pid_kp: float = 1.2
    pid_ki: float = 0.05
    pid_kd: float = 0.1


@dataclass
class ZMQConfig:
    """ZMQ connectivity configuration for real monitoring mode."""

    events_address: str = ""
    metrics_url: str = "http://localhost:8000/metrics"
    auto_discover: bool = True


@dataclass
class ExportConfig:
    """Export configuration."""

    output_path: Optional[str] = None
    format: str = "json"
    snapshot_interval_steps: int = 1
    top_n_blocks: int = 20


@dataclass
class MonitorConfig:
    """Master configuration for KV monitor."""

    weights: HeatWeights = field(default_factory=HeatWeights)
    policy: HeatPolicyConfig = field(default_factory=HeatPolicyConfig)
    zmq: ZMQConfig = field(default_factory=ZMQConfig)
    export: ExportConfig = field(default_factory=ExportConfig)

    @classmethod
    def from_toml(cls, path: str | Path) -> MonitorConfig:
        with open(path, "rb") as f:
            data = tomllib.load(f)

        weights_data = data.get("weights", {})
        weights = HeatWeights(
            alpha=weights_data.get("alpha", 0.35),
            beta=weights_data.get("beta", 0.20),
            gamma=weights_data.get("gamma", 0.25),
            delta=weights_data.get("delta", 0.10),
            epsilon=weights_data.get("epsilon", 0.10),
        )
        weights.validate()

        policy_data = data.get("policy", {})
        policy = HeatPolicyConfig(
            target_pressure=policy_data.get("target_pressure", 0.75),
            min_pressure=policy_data.get("min_pressure", 0.30),
            max_pressure=policy_data.get("max_pressure", 0.95),
            theta_hot_default=policy_data.get("theta_hot_default", 0.70),
            theta_warm_default=policy_data.get("theta_warm_default", 0.30),
            pid_kp=policy_data.get("pid_kp", 1.2),
            pid_ki=policy_data.get("pid_ki", 0.05),
            pid_kd=policy_data.get("pid_kd", 0.1),
        )

        zmq_data = data.get("zmq", {})
        zmq = ZMQConfig(
            events_address=zmq_data.get("events_address", ""),
            metrics_url=zmq_data.get("metrics_url", "http://localhost:8000/metrics"),
            auto_discover=zmq_data.get("auto_discover", True),
        )

        export_data = data.get("export", {})
        export = ExportConfig(
            output_path=export_data.get("output_path"),
            format=export_data.get("format", "json"),
            snapshot_interval_steps=export_data.get("snapshot_interval_steps", 1),
            top_n_blocks=export_data.get("top_n_blocks", 20),
        )

        return cls(weights=weights, policy=policy, zmq=zmq, export=export)


DEFAULT_CONFIG = MonitorConfig()
