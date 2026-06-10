"""Synthetic workload simulator for KV cache access pattern testing.

Generates realistic request-level events that feed the state_tracker,
enabling heat calculation without requiring a running vLLM instance.

Models:
- Request lifecycles: WAITING → RUNNING → FINISHED
- Block allocation per request (position in sequence, layer assignment)
- Prefix cache sharing (block reuse across requests)
- Attention sink token (position 0 always hot)
- Recency window (last N tokens get boost)
- Layer differentiation (deeper layers for long-range attention)
"""

from __future__ import annotations

import math
import random
import time
from typing import Optional

from .config import MonitorConfig
from .models import RequestStatus, SimulationsConfig
from .state_tracker import StateTracker


class Simulator:
    """Generates synthetic KV cache access events at request granularity."""

    def __init__(
        self,
        sim_config: SimulationsConfig | None = None,
        monitor_config: MonitorConfig | None = None,
    ) -> None:
        self.sim = sim_config or SimulationsConfig()
        self.monitor = monitor_config or MonitorConfig()
        self._rng = random.Random(self.sim.seed)
        self._next_request_id: int = 0
        self._next_block_id: int = 0
        self._step: int = 0

        self._request_pool: dict[str, dict] = {}
        self._pending_requests: list[str] = []
        self._running_requests: list[str] = []
        self._prefix_pool: dict[int, int] = {}
        self._base_block_id: int = 0

    def initialize(self, state: StateTracker) -> None:
        state.set_sink_bonus(self.sim.sink_token_bonus)
        state.set_recent_window(self.sim.recent_window)

    def step(self, state: StateTracker) -> None:
        self._step += 1

        self._maybe_spawn_requests()
        self._advance_running_requests(state)
        state.advance_step()

        active_blocks = len(state.get_active_blocks())
        total_blocks = len(state.blocks)
        pressure = active_blocks / max(self.sim.num_blocks, 1)
        pressure = max(0.0, min(1.0, pressure))
        state.set_kv_cache_pressure(pressure)

    def _maybe_spawn_requests(self) -> None:
        if self._rng.random() < 1.0 / self.sim.mean_request_interval:
            req_id = self._next_request_id
            self._next_request_id += 1
            name = f"req_{req_id}"
            seq_len = max(
                16,
                int(self._rng.gauss(
                    self.sim.mean_request_length,
                    self.sim.mean_request_length * 0.3,
                )),
            )
            self._request_pool[name] = {
                "seq_len": seq_len,
                "blocks_needed": math.ceil(seq_len / self.sim.block_size),
            }
            self._pending_requests.append(name)

    def _advance_running_requests(self, state: StateTracker) -> None:
        # Schedule waiting requests
        for req_id in list(self._pending_requests):
            info = self._request_pool[req_id]
            required = info["blocks_needed"] * self.sim.num_layers
            free = self.sim.num_blocks - len(state.blocks)
            if free >= required:
                self._pending_requests.remove(req_id)
                self._running_requests.append(req_id)
                state.set_request_status(req_id, RequestStatus.RUNNING)
                self._allocate_request_blocks(req_id, info, state)

        # Finish some running requests randomly
        for req_id in list(self._running_requests):
            if len(self._running_requests) > 2 and self._rng.random() < 0.05:
                self._running_requests.remove(req_id)
                state.free_request(req_id)
                self._request_pool.pop(req_id, None)

    def _allocate_request_blocks(
        self, req_id: str, info: dict, state: StateTracker
    ) -> None:
        num_blocks_needed = info["blocks_needed"]
        seq_len = info["seq_len"]

        for layer_id in range(self.sim.num_layers):
            for pos_idx in range(num_blocks_needed):
                is_prefix_hit = (
                    pos_idx == 0
                    and self._rng.random() < self.sim.prefix_hit_rate
                    and len(self._prefix_pool) > 0
                )

                if is_prefix_hit:
                    block_id = self._rng.choice(list(self._prefix_pool.values()))
                    is_shared = True
                else:
                    block_id = self._base_block_id
                    self._base_block_id += 1
                    if pos_idx == 0:
                        self._prefix_pool[layer_id] = block_id
                    is_shared = False

                position = pos_idx * self.sim.block_size

                state.allocate_block(
                    block_id=block_id,
                    layer_id=layer_id,
                    position_in_seq=position,
                    sequence_length=seq_len,
                    owner_request_id=req_id,
                    is_shared=is_shared,
                )

    def run(
        self,
        state: StateTracker,
        *,
        progress_callback: Optional[callable] = None,
    ) -> int:
        """Run the simulation for max_steps, advancing state each step.

        Returns the total number of steps executed.
        """
        self.initialize(state)
        for i in range(self.sim.max_steps):
            self.step(state)
            if progress_callback:
                progress_callback(i, self.sim.max_steps)
        return self.sim.max_steps

    @property
    def current_step(self) -> int:
        return self._step
