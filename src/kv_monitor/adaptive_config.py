#!/usr/bin/env python3
"""Adaptive configuration: auto-detects optimal parameters from model structure.

Detects model layers, KV heads, GPU blocks from vLLM config and computes
optimal max_migrations, nvme_quota, slab_blocks, and cooling_off_cycles.

Usage:
    from kv_monitor.adaptive_config import AdaptiveConfig
    cfg = AdaptiveConfig.detect(num_layers, num_kv_heads, gpu_blocks)
"""

from __future__ import annotations


class AdaptiveConfig:
    @staticmethod
    def detect(num_layers: int = 32, num_kv_heads: int = 32, gpu_blocks: int = 4096) -> dict:
        return {
            "layers": num_layers,
            "max_migrations": max(16, num_layers * num_kv_heads // 4),
            "nvme_quota": max(8, num_layers * num_kv_heads // 8),
            "slab_blocks": max(128, min(1024, gpu_blocks // 8)),
            "cooling_off_cycles": max(1, min(8, num_layers // 8)),
            "emergency_pressure": 0.90,
        }

    @staticmethod
    def from_vllm_config(vllm_config: object = None, kv_cache_config: object = None) -> dict:
        num_layers, num_kv_heads, gpu_blocks = 32, 32, 4096
        if vllm_config is not None:
            try:
                hf = vllm_config.model_config.hf_config
                num_layers = hf.num_hidden_layers
                num_kv_heads = getattr(hf, "num_key_value_heads", hf.num_attention_heads)
            except Exception:
                pass
        if kv_cache_config is not None:
            try:
                page = getattr(kv_cache_config, "page_size_bytes", 131072)
                total = sum(t.size for t in kv_cache_config.kv_cache_tensors)
                gpu_blocks = total // page
            except Exception:
                pass
        return AdaptiveConfig.detect(num_layers, num_kv_heads, gpu_blocks)
