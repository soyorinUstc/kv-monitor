#!/bin/bash
# Launch wrapper: starts kv_monitor daemon alongside vLLM server.
#
# Usage:
#   bash kv_monitor/launch/kvmon.sh --model meta-llama/Llama-3.2-1B
#
# The monitor connects to vLLM's ZMQ event publisher and Prometheus metrics.
# Requires vLLM to be run with KV cache events enabled:
#   vllm serve ... --kv-cache-config '{"enable_kv_cache_events": true, "publisher": "zmq"}'

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
ROOT_DIR="$(dirname "$PROJECT_DIR")"
VLLM_DIR="$ROOT_DIR/vllm"

MONITOR_LOG="${MONITOR_LOG:-$PROJECT_DIR/monitor.log}"

echo "[kvmon] Starting KV monitor daemon..."

python -m kv_monitor monitor "$@" &
MONITOR_PID=$!

echo "[kvmon] Monitor PID: $MONITOR_PID (log: $MONITOR_LOG)"

cleanup() {
    echo "[kvmon] Shutting down..."
    kill "$MONITOR_PID" 2>/dev/null || true
    wait "$MONITOR_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

wait "$MONITOR_PID"
