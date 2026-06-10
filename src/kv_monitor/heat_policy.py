"""Adaptive threshold policy for hot/warm/cold classification.

Dynamic thresholds adjust based on KV cache pressure:
- Low pressure (plenty of free GPU memory): lower thresholds → keep more blocks hot
- High pressure (GPU memory tight): raise thresholds → aggressive eviction
- Uses a PID controller for smooth, stable threshold adjustment.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import DEFAULT_CONFIG, HeatPolicyConfig, MonitorConfig


@dataclass
class _PIDState:
    integral: float = 0.0
    prev_error: float = 0.0
    output: float = 0.0


class HeatPolicy:
    """Dynamic threshold controller for hot/warm/cold classification."""

    def __init__(self, config: MonitorConfig | None = None) -> None:
        cfg = (config or DEFAULT_CONFIG).policy
        self.target: float = cfg.target_pressure
        self.min_pressure: float = cfg.min_pressure
        self.max_pressure: float = cfg.max_pressure
        self.theta_hot: float = cfg.theta_hot_default
        self.theta_warm: float = cfg.theta_warm_default
        self._kp: float = cfg.pid_kp
        self._ki: float = cfg.pid_ki
        self._kd: float = cfg.pid_kd
        self._pid = _PIDState()
        self._theta_min_gap: float = 0.10

    def update(self, pressure: float) -> tuple[float, float]:
        pressure = max(0.0, min(1.0, pressure))
        error = pressure - self.target

        self._pid.integral += error
        self._pid.integral = max(-0.5, min(0.5, self._pid.integral))
        derivative = error - self._pid.prev_error
        self._pid.prev_error = error

        correction = (
            self._kp * error + self._ki * self._pid.integral + self._kd * derivative
        )

        if pressure > self.target:
            self.theta_hot += 0.02 * correction
            self.theta_warm += 0.01 * correction
        elif pressure < self.target - 0.1:
            base = self.theta_hot - 0.005 if correction > 0 else self.theta_hot
            self.theta_hot = base

        self.theta_hot = max(0.40, min(0.95, self.theta_hot))
        self.theta_warm = max(0.15, min(self.theta_hot - self._theta_min_gap, self.theta_warm))

        return self.theta_hot, self.theta_warm

    def reset(self) -> None:
        self._pid = _PIDState()
        self.theta_hot = HeatPolicyConfig.theta_hot_default
        self.theta_warm = HeatPolicyConfig.theta_warm_default
