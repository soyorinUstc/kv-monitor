"""Prometheus metrics scraper for vLLM monitoring.

Polls vLLM's /metrics endpoint to extract scheduler-level signals
that feed the state_tracker: running/waiting request counts,
KV cache pressure, prefix cache hit rates.
"""

from __future__ import annotations

import threading
import time
import urllib.request
from typing import Optional


class MetricsCollector:
    """Periodically scrapes Prometheus metrics from a vLLM instance."""

    def __init__(
        self,
        metrics_url: str,
        state_tracker: object,
        interval_seconds: float = 0.1,
    ) -> None:
        self.metrics_url = metrics_url.rstrip("/")
        self.state = state_tracker
        self.interval = interval_seconds

        self._running = False
        self._thread: threading.Thread | None = None

        self._lock = threading.Lock()
        self.last_running: float = 0.0
        self.last_waiting: float = 0.0
        self.last_kv_cache_usage: float = 0.0
        self.last_prefix_queries: float = 0.0
        self.last_prefix_hits: float = 0.0
        self.last_cache_hit_rate: float = 0.0
        self._scrapes: int = 0
        self._errors: int = 0

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(
            target=self._poll_loop,
            daemon=True,
            name="metrics-collector",
        )
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    @property
    def stats(self) -> dict[str, float]:
        with self._lock:
            return {
                "running": self.last_running,
                "waiting": self.last_waiting,
                "kv_cache_usage": self.last_kv_cache_usage,
                "prefix_queries": self.last_prefix_queries,
                "prefix_hits": self.last_prefix_hits,
                "cache_hit_rate": self.last_cache_hit_rate,
                "scrapes": self._scrapes,
                "errors": self._errors,
            }

    def _poll_loop(self) -> None:
        while self._running:
            try:
                self._scrape()
                with self._lock:
                    self._scrapes += 1
            except Exception:
                with self._lock:
                    self._errors += 1
            time.sleep(self.interval)

    def _scrape(self) -> None:
        req = urllib.request.Request(
            self.metrics_url,
            headers={"Accept": "text/plain"},
        )
        with urllib.request.urlopen(req, timeout=2) as resp:
            text = resp.read().decode("utf-8")

        running = self._extract_metric(text, "vllm:num_requests_running")
        waiting = self._extract_metric(text, "vllm:num_requests_waiting")
        kv_cache_usage = self._extract_metric(text, "vllm:kv_cache_usage_perc")
        prefix_queries = self._extract_metric(text, "vllm:prefix_cache_queries")
        prefix_hits = self._extract_metric(text, "vllm:prefix_cache_hits")

        with self._lock:
            if running is not None:
                self.last_running = running
            if waiting is not None:
                self.last_waiting = waiting
            if kv_cache_usage is not None:
                self.last_kv_cache_usage = kv_cache_usage / 100.0 if kv_cache_usage > 1 else kv_cache_usage
            if prefix_queries is not None:
                self.last_prefix_queries = prefix_queries
            if prefix_hits is not None:
                self.last_prefix_hits = prefix_hits
            if self.last_prefix_queries > 0:
                self.last_cache_hit_rate = self.last_prefix_hits / self.last_prefix_queries

        self.state.set_kv_cache_pressure(self.last_kv_cache_usage)

    @staticmethod
    def _extract_metric(text: str, metric_name: str) -> Optional[float]:
        """Extract the first value for a metric from Prometheus text format."""
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("#"):
                continue
            if line.startswith(metric_name):
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        return float(parts[1])
                    except ValueError:
                        pass
                if len(parts) >= 1 and "{" in parts[0]:
                    brace_end = parts[0].find("}")
                    if brace_end >= 0:
                        rest = parts[0][brace_end + 1:]
                        try:
                            return float(rest)
                        except ValueError:
                            pass
        return None
