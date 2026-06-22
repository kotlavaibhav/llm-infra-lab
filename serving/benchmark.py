"""
vLLM serving benchmark sweep.

Drives the modern vLLM benchmark CLI (`vllm bench serve`) across a grid of
concurrency levels, captures the JSON each run emits, and writes one tidy CSV
you can plot. Assumes a vLLM OpenAI-compatible server is already running:

    vllm serve Qwen/Qwen2.5-0.5B --port 8000 --tensor-parallel-size 2

Then:

    python serving/benchmark.py \
        --model Qwen/Qwen2.5-0.5B \
        --base-url http://localhost:8000 \
        --concurrencies 1 4 16 64 \
        --num-prompts 200 \
        --tensor-parallel 2 \
        --out results/sweep.csv

We sweep concurrency because that's the axis that exposes how continuous
batching behaves: a good engine holds TTFT roughly flat while output-token
throughput climbs, until the GPU saturates. The CSV records that whole curve.
"""

import argparse
import csv
import glob
import json
import os
import subprocess
import tempfile
import time


# The fields `vllm bench serve --save-result` writes that we care about.
METRICS = [
    "request_throughput",
    "output_throughput",
    "total_token_throughput",
    "mean_ttft_ms",
    "median_ttft_ms",
    "p99_ttft_ms",
    "mean_tpot_ms",
    "p99_tpot_ms",
    "mean_itl_ms",
]


def run_one(args, concurrency: int) -> dict:
    """Run a single `vllm bench serve` invocation and parse its JSON result."""
    with tempfile.TemporaryDirectory() as result_dir:
        cmd = [
            "vllm", "bench", "serve",
            "--model", args.model,
            "--base-url", args.base_url,
            "--dataset-name", "random",
            "--random-input-len", str(args.input_len),
            "--random-output-len", str(args.output_len),
            "--num-prompts", str(args.num_prompts),
            "--max-concurrency", str(concurrency),
            "--save-result",
            "--result-dir", result_dir,
        ]
        print(f"\n>>> concurrency={concurrency}: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)

        # The CLI writes a timestamped JSON into result_dir.
        files = sorted(glob.glob(os.path.join(result_dir, "*.json")))
        if not files:
            raise RuntimeError("no result JSON produced by vllm bench serve")
        with open(files[-1]) as f:
            raw = json.load(f)

    row = {"concurrency": concurrency, "tensor_parallel": args.tensor_parallel}
    for m in METRICS:
        row[m] = raw.get(m)
    return row


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", default="http://localhost:8000")
    p.add_argument("--concurrencies", type=int, nargs="+", default=[1, 4, 16, 64])
    p.add_argument("--num-prompts", type=int, default=200)
    p.add_argument("--input-len", type=int, default=512)
    p.add_argument("--output-len", type=int, default=128)
    p.add_argument("--tensor-parallel", type=int, default=1,
                   help="recorded into the CSV for labeling; set it to match the server")
    p.add_argument("--out", default="results/sweep.csv")
    args = p.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    rows = []
    for c in args.concurrencies:
        rows.append(run_one(args, c))
        time.sleep(2)  # let the server settle between runs

    fieldnames = ["concurrency", "tensor_parallel", *METRICS]
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
