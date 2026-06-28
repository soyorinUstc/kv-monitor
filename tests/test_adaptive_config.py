"""Tests for adaptive configuration module."""

from __future__ import annotations

import pytest
from kv_monitor.adaptive_config import AdaptiveConfig


class TestAdaptiveConfig:
    def test_default_detection(self):
        cfg = AdaptiveConfig.detect()
        assert cfg["layers"] == 32
        assert cfg["max_migrations"] > 0
        assert cfg["nvme_quota"] > 0
        assert cfg["slab_blocks"] >= 128

    def test_small_model(self):
        cfg = AdaptiveConfig.detect(num_layers=8, num_kv_heads=8, gpu_blocks=512)
        assert cfg["max_migrations"] >= 16
        assert cfg["slab_blocks"] >= 128

    def test_large_model(self):
        cfg = AdaptiveConfig.detect(num_layers=80, num_kv_heads=64, gpu_blocks=4096)
        assert cfg["max_migrations"] >= 16
        assert cfg["slab_blocks"] <= 1024

    def test_slab_bounds(self):
        cfg = AdaptiveConfig.detect(gpu_blocks=128)
        assert cfg["slab_blocks"] == 128
        cfg2 = AdaptiveConfig.detect(gpu_blocks=4096)
        assert 128 <= cfg2["slab_blocks"] <= 1024

    def test_cooling_off_scales_with_layers(self):
        shallow = AdaptiveConfig.detect(num_layers=8)
        deep = AdaptiveConfig.detect(num_layers=64)
        assert deep["cooling_off_cycles"] >= shallow["cooling_off_cycles"]
