"""A first-principles model of distributed-training scaling, to be validated
against the measured runs.

The idea: each step does a fixed amount of compute plus a fixed amount of
*communication*, and the communication volume differs by strategy. Given the
measured interconnect bandwidth (from bench/nccl_bench.py) we can PREDICT the
per-step communication time, hence the scaling efficiency, and then compare to
what we actually measured. Where the prediction is wrong is where the
interesting physics lives (compute/comms overlap, prefetch, kernel launch).

Per-step communication volume (bytes), P = #parameters, dtype = 2 bytes (bf16),
n = world size:

  DDP            : all_reduce of gradients          ~ 2*(n-1)/n * P * 2
  FSDP ZeRO-2    : reduce_scatter of gradients      ~   (n-1)/n * P * 2
  FSDP ZeRO-3    : ZeRO-2 + all_gather of params    ~ 3*(n-1)/n * P * 2
                   (gather in fwd, gather in bwd, reduce-scatter grads)

This is deliberately a *model*, not the truth -- stating it explicitly and then
showing the residual against measurement is the point.

Usage:
    python analysis/scaling_model.py --params 0.5e9 --bus-gbps 12 \
        --compute-tok-s-1gpu 22500 --tokens-per-step 4096
"""

import argparse

DTYPE_BYTES = 2  # bf16


def comm_bytes(strategy, params, n):
    base = (n - 1) / n * params * DTYPE_BYTES
    return {
        "ddp": 2 * base,
        "zero2": 1 * base,
        "zero3": 3 * base,
    }[strategy]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--params", type=float, required=True, help="parameter count, e.g. 0.5e9")
    p.add_argument("--bus-gbps", type=float, required=True, help="measured peak bus bandwidth (GB/s)")
    p.add_argument("--compute-tok-s-1gpu", type=float, required=True,
                   help="measured single-GPU throughput (tokens/sec)")
    p.add_argument("--tokens-per-step", type=float, required=True,
                   help="micro_batch_size * seq_len (per GPU)")
    p.add_argument("--world-size", type=int, default=2)
    args = p.parse_args()

    n = args.world_size
    compute_time = args.tokens_per_step / args.compute_tok_s_1gpu  # s/step on 1 GPU
    bus = args.bus_gbps * 1e9

    print(f"params={args.params:.2e}  world_size={n}  bus={args.bus_gbps} GB/s")
    print(f"compute time/step (1 GPU) = {compute_time*1e3:.2f} ms\n")
    print(f"{'strategy':>8}{'comm_MB':>10}{'comm_ms':>10}"
          f"{'pred_eff':>10}{'pred_tok/s/gpu':>16}")

    for strat in ("ddp", "zero2", "zero3"):
        cb = comm_bytes(strat, args.params, n)
        comm_time = cb / bus
        # Pessimistic (no overlap) per-GPU step time; real systems overlap some
        # comms with compute, so measured efficiency should sit ABOVE this floor.
        step_time = compute_time + comm_time
        eff = compute_time / step_time            # vs perfect linear scaling
        tok_s_gpu = args.tokens_per_step / step_time
        print(f"{strat:>8}{cb/1e6:>10.1f}{comm_time*1e3:>10.2f}"
              f"{eff:>10.2%}{tok_s_gpu:>16.0f}")

    print("\nInterpretation: this is the NO-OVERLAP floor. The gap between this "
          "and your measured efficiency = how well prefetch/overlap hides comms.")


if __name__ == "__main__":
    main()
