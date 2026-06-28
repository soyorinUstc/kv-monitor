#!/bin/bash
# KV Monitor — one-command full evaluation pipeline
# Usage: bash run_all_eval.sh
set -euo pipefail

VENV=".venv/bin/python"
[ -f "$VENV" ] || { echo "Run setup.sh first"; exit 1; }
BENCH="benchmark"
RES="benchmark/results"

mkdir -p "$RES/slab_search_local" "$RES/slab_search_longbench" \
         "$RES/policy_comparison" "$RES/context_extension" \
         "$RES/throughput" "$RES/final"

export CUDA_HOME="${CUDA_HOME:-/usr}"
export VLLM_USE_FLASHINFER_SAMPLER=0

echo "============================================"
echo "  KV Monitor Full Evaluation Pipeline"
echo "============================================"

echo ""
echo "[1/8] Unit Tests"
$VENV -m pytest tests/ -q

echo ""
echo "[2/8] Slab Search — Local Dataset"
$VENV $BENCH/slab_search_real.py --dataset local -o "$RES/slab_search_local/"

echo ""
echo "[3/8] Slab Search — LongBench"
$VENV $BENCH/slab_search_real.py --dataset longbench -o "$RES/slab_search_longbench/"

echo ""
echo "[4/8] Migration Policy Comparison"
$VENV $BENCH/compare_policies.py -o "$RES/policy_comparison/"

echo ""
echo "[5/8] Context Extension Ratio"
$VENV $BENCH/eval_context_extension.py -o "$RES/context_extension/"

echo ""
echo "[6/8] Throughput Comparison"
$VENV $BENCH/eval_throughput.py -o "$RES/throughput/"

echo ""
echo "[7/8] Final Analysis (8+2 plots)"
HEAT=$(ls -t "$RES/slab_search_longbench/heat_slab512.json" 2>/dev/null | head -1)
if [ -z "$HEAT" ]; then
    HEAT=$(ls -t "$RES/slab_search_local/heat_slab512.json" 2>/dev/null | head -1)
fi
if [ -n "$HEAT" ]; then
    $VENV $BENCH/analyze_results.py "$HEAT" --output "$RES/final/"
fi

echo ""
echo "[8/8] Summary"
echo "=== Slab Local ===" && cat "$RES/slab_search_local/summary.txt" 2>/dev/null || true
echo "=== Slab LongBench ===" && cat "$RES/slab_search_longbench/summary.txt" 2>/dev/null || true
echo "=== Policy ===" && cat "$RES/policy_comparison/summary.txt" 2>/dev/null || true
echo "=== Extension ===" && cat "$RES/context_extension/extension_report.json" 2>/dev/null || true
echo "=== Throughput ===" && cat "$RES/throughput/throughput_report.json" 2>/dev/null || true

echo ""
echo "============================================"
echo "  All results in $RES/"
echo "============================================"
