"""Turn the benchmark CSV into two plots an infra reader instantly understands:

  1. Output-token throughput vs concurrency  (does the engine scale with load?)
  2. TTFT p99 vs concurrency                 (does tail latency stay sane?)

    python serving/plot_results.py --csv results/sweep.csv --out-dir results/
"""

import argparse
import csv
import os

import matplotlib.pyplot as plt


def load(csv_path: str):
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    # group by tensor_parallel so multiple server configs overlay cleanly
    series: dict[str, list[dict]] = {}
    for r in rows:
        series.setdefault(r["tensor_parallel"], []).append(r)
    for tp in series:
        series[tp].sort(key=lambda r: int(r["concurrency"]))
    return series


def line_plot(series, y_field, ylabel, title, out_path):
    plt.figure(figsize=(7, 4.5))
    for tp, rows in series.items():
        x = [int(r["concurrency"]) for r in rows]
        y = [float(r[y_field]) for r in rows]
        plt.plot(x, y, marker="o", label=f"TP={tp}")
    plt.xlabel("max concurrency")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xscale("log", base=2)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()
    print(f"wrote {out_path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="results/sweep.csv")
    p.add_argument("--out-dir", default="results")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    series = load(args.csv)

    line_plot(
        series, "output_throughput", "output tokens / sec",
        "vLLM output throughput vs concurrency",
        os.path.join(args.out_dir, "throughput.png"),
    )
    line_plot(
        series, "p99_ttft_ms", "p99 TTFT (ms)",
        "vLLM tail latency (p99 TTFT) vs concurrency",
        os.path.join(args.out_dir, "ttft_p99.png"),
    )


if __name__ == "__main__":
    main()
