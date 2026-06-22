#!/usr/bin/env bash
# Start a vLLM server, sweep the benchmark, plot. Single-node convenience script.
# Usage: MODEL=Qwen/Qwen2.5-0.5B TP=2 ./scripts/run_local_bench.sh
set -euo pipefail
MODEL="${MODEL:-Qwen/Qwen2.5-0.5B}"
TP="${TP:-1}"

echo ">>> launching vLLM server (TP=${TP})"
vllm serve "${MODEL}" --tensor-parallel-size "${TP}" --port 8000 &
SERVER_PID=$!
trap 'kill ${SERVER_PID} 2>/dev/null || true' EXIT

echo ">>> waiting for /health"
until curl -sf http://localhost:8000/health >/dev/null; do sleep 3; done

python serving/benchmark.py \
    --model "${MODEL}" --base-url http://localhost:8000 \
    --concurrencies 1 4 16 64 --num-prompts 200 \
    --tensor-parallel "${TP}" --out "results/sweep_tp${TP}.csv"

python serving/plot_results.py --csv "results/sweep_tp${TP}.csv" --out-dir results/
