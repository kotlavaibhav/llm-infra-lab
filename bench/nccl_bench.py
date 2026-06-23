"""Measure the *achieved* inter-GPU collective bandwidth on this hardware.

This is the foundation of the whole study: distributed-training efficiency is
governed by how fast the GPUs can talk, and that number depends entirely on the
interconnect (PCIe vs NVLink vs NVSwitch). Published FSDP numbers are almost
always on NVLink/SXM; this measures what you actually have.

We benchmark the three collectives that matter for training:
  - all_reduce      -> DDP gradient sync
  - all_gather      -> FSDP parameter gather (ZeRO-3)
  - reduce_scatter  -> FSDP gradient reduce

For each we report:
  - algo bandwidth = bytes / time  (what the program sees)
  - bus  bandwidth = algo * factor (hardware-normalised; the comparable number)
    factor = 2*(n-1)/n for all_reduce, (n-1)/n for all_gather / reduce_scatter.

Run:
    torchrun --standalone --nproc_per_node=2 bench/nccl_bench.py
"""

import os
import time

import torch
import torch.distributed as dist


def setup():
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    return rank, local_rank, world_size


def time_op(fn, iters, warmup):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def bench(op, world_size, sizes_mb=(1, 4, 16, 64, 256, 512), iters=50, warmup=10):
    rows = []
    for mb in sizes_mb:
        n = mb * 1024 * 1024 // 2  # number of bf16 elements in `mb` megabytes
        x = torch.randn(n, dtype=torch.bfloat16, device="cuda")

        if op == "all_reduce":
            fn = lambda: dist.all_reduce(x)
            factor = 2 * (world_size - 1) / world_size
        elif op == "all_gather":
            out = [torch.empty_like(x) for _ in range(world_size)]
            fn = lambda: dist.all_gather(out, x)
            factor = (world_size - 1) / world_size
        elif op == "reduce_scatter":
            inp = [torch.randn_like(x) for _ in range(world_size)]
            out = torch.empty_like(x)
            fn = lambda: dist.reduce_scatter(out, inp)
            factor = (world_size - 1) / world_size
        else:
            raise ValueError(op)

        t = time_op(fn, iters, warmup)
        algo_bw = (n * 2) / t / 1e9       # GB/s
        bus_bw = algo_bw * factor
        rows.append((mb, t * 1e3, algo_bw, bus_bw))
    return rows


def main():
    rank, _, world_size = setup()
    for op in ("all_reduce", "all_gather", "reduce_scatter"):
        rows = bench(op, world_size)
        if rank == 0:
            print(f"\n== {op}  (world_size={world_size}) ==")
            print(f"{'size_MB':>9}{'time_ms':>10}{'algo_GBps':>11}{'bus_GBps':>10}")
            for mb, ms, a, b in rows:
                print(f"{mb:>9}{ms:>10.3f}{a:>11.1f}{b:>10.1f}")
            peak = max(b for *_, b in rows)
            print(f"-> peak bus bandwidth ({op}): {peak:.1f} GB/s")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
