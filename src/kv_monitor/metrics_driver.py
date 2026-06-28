"""Metrics-driven state tracker: uses Prometheus metrics to drive block lifecycle.

Instead of relying on ZMQ KV events, this module estimates block state from
scheduler-level Prometheus metrics:

- num_requests_running  ->  allocate/free synthetic blocks
- kv_cache_usage_perc   ->  set pressure directly

The block lifecycle is driven entirely from the Prometheus metric value:
when running count increases, new blocks are allocated.
when running count decreases, the oldest requests are freed.
"""

from __future__ import annotations

import math
import threading
import time

from .models import RequestStatus


class MetricsDriver:
    """Drives state_tracker from Prometheus metrics."""

    def __init__(
        self,
        metrics_collector: object,
        state_tracker: object,
        num_layers: int = 32,
        block_size: int = 16,
        estimated_total_blocks: int = 4096,
        num_kv_heads: int = 32,
    ) -> None:
        self.collector = metrics_collector
        self.state = state_tracker
        self.num_layers = num_layers
        self.block_size = block_size
        self.estimated_total = estimated_total_blocks
        self.num_kv_heads = num_kv_heads

        self._running = False
        self._thread: threading.Thread | None = None
        self._prev_running: float = 0.0
        self._next_block_id: int = 0
        self._assumed_seq_len: int = 256
        self._request_queue: list[str] = []
        self._tick_counter: int = 0

    def set_assumed_seq_len(self, tokens: int) -> None:
        self._assumed_seq_len = tokens

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(
            target=self._drive_loop, daemon=True, name="metrics-driver",
        )
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _drive_loop(self) -> None:
        while self._running:
            time.sleep(0.5)
            try:
                self._tick()
            except Exception:
                pass

    def _tick(self) -> None:
        stats = self.collector.stats
        current_running = int(stats.get("running", 0))

        if current_running > self._prev_running:
            self._on_requests_started(current_running - self._prev_running)
        elif current_running < self._prev_running:
            self._on_requests_finished(self._prev_running - current_running)

        self._tick_counter += 1
        if self._tick_counter % 20 == 0:  # every ~10s
            running = int(stats.get("running", 1))
            usage = stats.get("kv_cache_usage", 0.01)
            active_blocks = len(self.state.get_active_blocks())
            if running > 0 and active_blocks > 0:
                blocks_per_req = active_blocks / running / self.num_layers
                new_seq = max(64, int(blocks_per_req * self.block_size * self.num_layers / max(running, 1)))
                new_seq = min(new_seq, 16384)
                self._assumed_seq_len = int(self._assumed_seq_len * 0.7 + new_seq * 0.3)

        self.state.advance_step()
        self._prev_running = current_running

    def _on_requests_started(self, count: int) -> None:
        blocks_per_request = math.ceil(self._assumed_seq_len / self.block_size)
        for _ in range(count):
            req_name = f"vllm_req_{len(self._request_queue)}"
            self._request_queue.append(req_name)
            self.state.set_request_status(req_name, RequestStatus.RUNNING)
            for layer_id in range(self.num_layers):
                for pos_idx in range(blocks_per_request):
                    block_id = self._next_block_id
                    self._next_block_id += 1
                    self.state.allocate_block(
                        block_id=block_id,
                        layer_id=layer_id,
                        position_in_seq=pos_idx * self.block_size,
                        sequence_length=self._assumed_seq_len,
                        owner_request_id=req_name,
                        is_shared=False,
                        head_id=layer_id % max(self.num_kv_heads, 1),
                        num_kv_heads=self.num_kv_heads,
                    )

    def _on_requests_finished(self, count: int) -> None:
        for _ in range(count):
            if self._request_queue:
                req_name = self._request_queue.pop(0)
                self.state.free_request(req_name)
