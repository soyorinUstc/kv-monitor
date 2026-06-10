#!/bin/bash
# Server deployment script: start vLLM with HeatAwareConnector loaded.
# 
# Usage:
#   bash run_vllm_server.sh
#
# Prerequisites:
#   .venv/bin/vllm must be installed (uv pip install vllm)
#   Model weights downloaded to ~/.cache/huggingface/

set -euo pipefail

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"

.venv/bin/vllm serve Qwen/Qwen2.5-0.5B-Instruct \
  --gpu-memory-utilization 0.80 \
  --port 8000 \
  --kv-transfer-config '{"kv_connector":"HeatAwareConnector","kv_connector_module_path":"kv_monitor.vllm_connector","kv_role":"kv_both","kv_connector_extra_config":{"allocator_backend":"cuda"}}'
