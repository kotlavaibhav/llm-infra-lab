"""Parse results/*.log into one tidy table + CSV for the writeup.

For each run we extract the median steady-state throughput (ignoring the first
two log lines, which include warmup), the peak GPU memory, and whether the run
OOM'd. OOM is a first-class outcome here, not an error.
"""

import csv
import glob
import os
import re
import statistics

TOK_GPU = re.compile(r"tok/s/gpu\s+([\d,]+)")
TOK_CLU = re.compile(r"tok/s/cluster\s+([\d,]+)")
PEAK = re.compile(r"peak_gpu_mem_alloc_gb\s+([\d.]+)")


def num(s):
    return int(s.replace(",", ""))


def parse(path):
    text = open(path, errors="ignore").read()
    oom = "OutOfMemoryError" in text
    gpu = [num(m) for m in TOK_GPU.findall(text)]
    clu = [num(m) for m in TOK_CLU.findall(text)]
    peak = PEAK.search(text)
    # drop first two readings (warmup) before taking the median
    steady_gpu = statistics.median(gpu[2:]) if len(gpu) > 2 else (gpu[-1] if gpu else None)
    steady_clu = statistics.median(clu[2:]) if len(clu) > 2 else (clu[-1] if clu else None)
    return {
        "run": os.path.basename(path)[:-4],
        "status": "OOM" if oom else ("ok" if steady_gpu else "?"),
        "tok_s_gpu": steady_gpu,
        "tok_s_cluster": steady_clu,
        "peak_mem_gb": float(peak.group(1)) if peak else None,
    }


def main():
    rows = [parse(p) for p in sorted(glob.glob("results/*.log"))
            if not p.endswith("bandwidth.log")]
    rows = [r for r in rows if r["status"] != "?" or r["run"].startswith(("A_", "B_", "C_"))]

    cols = ["run", "status", "tok_s_gpu", "tok_s_cluster", "peak_mem_gb"]
    widths = [34, 7, 11, 14, 12]
    print("".join(c.ljust(w) for c, w in zip(cols, widths)))
    for r in rows:
        print("".join(str(r[c] if r[c] is not None else "-").ljust(w)
                       for c, w in zip(cols, widths)))

    with open("results/summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print("\nwrote results/summary.csv")


if __name__ == "__main__":
    main()
