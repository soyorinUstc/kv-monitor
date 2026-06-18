#!/bin/bash
set -e
MODEL=/home/asanagi/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775
VENV=/home/asanagi/vllm_explain/.venv/bin
PROJ=/home/asanagi/vllm_explain/kv_monitor

pkill -f 'vllm serve' 2>/dev/null || true
sleep 2

# Start vLLM
export CUDA_HOME=/usr VLLM_USE_FLASHINFER_SAMPLER=0
nohup $VENV/vllm serve $MODEL --gpu-memory-utilization 0.80 --port 8000 --max-model-len 4096 \
  --kv-transfer-config '{"kv_connector":"HeatAwareConnector","kv_connector_module_path":"kv_monitor.vllm_connector","kv_role":"kv_both","kv_connector_extra_config":{"allocator_backend":"cuda"}}' > /tmp/vllm_bench.log 2>&1 &

echo "Waiting for vLLM..."
for i in $(seq 1 90); do
  if curl -s http://localhost:8000/health > /dev/null 2>&1; then
    echo "vLLM ready"; break; fi; sleep 2
done

# Start kv_monitor with JSON export (auto-exits after 120 snapshots)
echo "Starting kv_monitor..."
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
nohup $VENV/python -m kv_monitor monitor \
  --metrics-url http://localhost:8000/metrics --layers 24 \
  --snapshot-seconds 1 --with-migration --with-allocator \
  --max-snapshots 140 \
  --format json --output $PROJ/benchmark/results/heat_${TIMESTAMP}.json \
  > /tmp/monitor_bench.log 2>&1 &
MONITOR_PID=$!
sleep 3

# Run benchmark
echo "Running benchmark (all tasks, 4 concurrent)..."
cd $PROJ
$VENV/python benchmark/run_benchmark.py --task all --concurrent 4 \
  --prompts-per-task 25 --max-tokens 128 --cooldown 60 --gap 0.5 \
  --model "$MODEL"

echo "Benchmark done. Waiting for cooldown..."
sleep 10

# Cleanup (monitor auto-exits via --max-snapshots)
echo "Waiting for monitor to finish..."
wait $MONITOR_PID 2>/dev/null || true
pkill -f 'vllm serve' 2>/dev/null

echo "Results in: $PROJ/benchmark/results/heat_${TIMESTAMP}.json"
ls -la $PROJ/benchmark/results/heat_${TIMESTAMP}.json

# Analyze
echo ""
echo "=== ANALYSIS ==="
$VENV/python benchmark/analyze_results.py $PROJ/benchmark/results/heat_${TIMESTAMP}.json \
  --output $PROJ/benchmark/results/plots_${TIMESTAMP}/
