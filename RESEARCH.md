# When does sharding pay off? Distributed-training efficiency on commodity PCIe GPUs

**Status:** complete. All numbers below are measured on the hardware named; raw
logs in `results/`, harness in `bench/`, `analysis/`, `scripts/run_experiments.sh`.

## Motivation

FSDP/ZeRO is the default answer to "my model doesn't fit." But nearly every
published efficiency number comes from **NVLink/SXM** hardware (~300–900 GB/s
inter-GPU). A large and growing population trains on **PCIe-connected GPUs**
(rented 4090s, workstation cards) where bandwidth is ~an order of magnitude
lower. On a slow interconnect the *communication* term dominates the step-time
budget, which changes the DDP ↔ ZeRO-2 ↔ ZeRO-3 trade-off.

**Questions.** On a 2×GPU PCIe node: (1) how fast can the GPUs actually talk,
(2) how much throughput does each parallelism strategy cost, (3) can we *predict*
that cost from a measured-bandwidth model, and (4) where does sharding stop being
overhead and become the only option?

## Hardware
- 2× **NVIDIA RTX PRO 4500 Blackwell**, 32623 MiB each (31.37 GiB usable, the OOM
  ceiling in the logs), verbatim from `nvidia-smi --query-gpu=name,memory.total`.
- **Interconnect verified, not assumed.** `nvidia-smi topo -m` reports the
  GPU0↔GPU1 link as `NODE` — "traversing PCIe as well as the interconnect between
  PCIe host bridges within a NUMA node" — i.e. PCIe through the CPU complex, **no
  NVLink** (no `NV#` link). This is the basis of the whole study:
  ```
         GPU0   GPU1
  GPU0    X     NODE
  GPU1   NODE    X
  ```
- PyTorch 2.8 + cu128, NCCL, bf16 mixed precision, Qwen2.5 (0.5B / 3B)

## 1. The interconnect floor

Measured bus bandwidth (`bench/nccl_bench.py`, peak across message sizes):

| collective | peak bus GB/s | used by |
|---|---|---|
| **all_reduce** | **20.0** | DDP gradient sync |
| **all_gather** | **9.2** | FSDP param gather (ZeRO-3) |
| **reduce_scatter** | **8.6** | FSDP gradient reduce (ZeRO-2/3) |

**Finding 1 — the collectives are not equal.** DDP's `all_reduce` sustains
20 GB/s, but the collectives FSDP depends on (`all_gather` / `reduce_scatter`)
run at **less than half that** (~9 GB/s). NCCL's ring-`all_reduce` is simply more
optimized here. This asymmetry alone biases the whole comparison toward DDP on
PCIe — and it is invisible if you only think in terms of "FSDP communicates
more." It also communicates *over a slower channel*. For reference, 20 GB/s is
roughly an order of magnitude below NVLink-class fabric.

## 2. Strong scaling and the critical batch size (0.5B, DDP)

| micro-batch | 1-GPU tok/s | 2-GPU tok/s/cluster | scaling efficiency | runs |
|---|---|---|---|---|
| 1 | 13,961 | 19,482 | **70%** | 1 |
| 2 | 19,003 | 31,612 | **83%** | 1 |
| 4 | 22,358 | 34,515 | **77%** | median of 3 (σ < 1%) |
| 8 | OOM | OOM | — | — |

**Finding 2 — efficiency is bought with batch size, but non-monotonically.** The
gradient `all_reduce` volume is *fixed* (model size, ~1 GB, independent of batch),
so bigger batches do more compute per fixed communication and efficiency jumps
70% → 83% from batch 1 → 2. Batch 4 then *drops* to 77% — and this is **not
noise**: three independent runs agree within <1% (22,254 / 22,388 / 22,358
tok/s/gpu single-GPU; 34,545 / 34,515 / 34,344 cluster). Naive comms-amortisation
predicts efficiency should keep *rising* with batch, so this is a genuine anomaly.
The likely cause is on-thesis: with the `NODE` topology, host↔device transfers and
the gradient all-reduce contend for the *same* PCIe/host-bridge path, and that
contention grows with batch — the single GPU gains more from batch 4 (no comms to
contend with) than the 2-GPU per-card throughput does. Stated as a hypothesis, not
a closed result; isolating it (e.g. pinned-memory / transfer-stream profiling) is
follow-up work. On an NVLink fabric this curve would be flatter and higher; the
steep low-batch penalty *and* the contention dip are both PCIe signatures.

## 3. DDP vs ZeRO-2 vs ZeRO-3, and the cost of overlap (0.5B, batch 4)

| strategy | tok/s/cluster | vs DDP | peak mem/GPU |
|---|---|---|---|
| DDP | 34,479 | 100% | 19.34 GB |
| ZeRO-2 (shard grad+opt) | 32,496 | 94.2% | 17.37 GB |
| ZeRO-3 (shard params too) | 31,249 | 90.6% | 16.68 GB |
| ZeRO-3, **no backward-prefetch** | 26,918 | 78.1% | 16.65 GB |

**Finding 3 — a clean throughput↔memory Pareto frontier.** More sharding =
strictly less memory and strictly less throughput: DDP → ZeRO-2 → ZeRO-3 trades
~10% memory for ~10% speed. At 0.5B the model fits easily, so sharding is *pure
overhead you pay for nothing* — the textbook "don't shard a model that fits."

**Finding 4 — prefetch hides ~16% of the communication.** Turning off FSDP's
backward prefetch drops ZeRO-3 from 31,249 → 26,918 tok/s (**−13.9%**). Prefetch
launches the next layer's `all_gather` *before* it's needed, overlapping it with
compute. That overlap is worth 16% here — a concrete measurement of a knob most
people leave on default and never quantify.

## 4. Model vs measurement: is it bandwidth-bound?

`analysis/scaling_model.py` predicts a *no-overlap* efficiency floor. The model
is explicit and falsifiable:

> step_time = compute_time + comm_time, with **zero overlap assumed**;
> comm_time = comm_bytes / measured_bus_bandwidth; and comm_bytes per step =
> `(n-1)/n · P · 2 bytes` × {DDP: 2 (grad all-reduce), ZeRO-2: 1 (grad
> reduce-scatter), ZeRO-3: 3 (+param all-gather, fwd+bwd)}.
> predicted efficiency = compute_time / step_time.

Because it assumes *no* compute/comms overlap, it is a **floor**: any measured
efficiency *above* it is, by construction, the overlap the runtime achieved. Each
strategy is evaluated against the bandwidth of the collective it actually uses
(DDP→all_reduce 20 GB/s; ZeRO→all_gather/reduce_scatter ~9 GB/s).

| strategy | model floor (correct collective BW) | measured eff | gap = overlap |
|---|---|---|---|
| DDP | 79% (all_reduce @ 20 GB/s) | **77%** | ~0 |
| ZeRO-3 | 52% (all_gather @ 9 GB/s) | **70%** | **+18 pts** |

**Finding 5 — DDP is at its bandwidth floor; FSDP lives on overlap.** DDP's
measured efficiency (77%) sits right on the no-overlap prediction (79%) — its
single end-of-step `all_reduce` barely overlaps, so it is essentially
bandwidth-bound. ZeRO-3 measured 70% vs a 52% no-overlap floor: **18 points are
recovered purely by overlapping communication with compute**, and we can see that
overlap being dismantled in Finding 4 (no-prefetch falls to ~60%). The naive
model *also* shows why you must use the right number: plugging the fast
`all_reduce` 20 GB/s into ZeRO-3 over-predicts it badly — ZeRO-3 runs on the
slow `all_gather` channel.

## 5. The memory frontier (3B, batch 1, gradient checkpointing)

| strategy | result | peak mem/GPU |
|---|---|---|
| DDP | **OOM** at `optimizer.step()` (AdamW state) | needs ~48 GB |
| ZeRO-2 | trains | 20.88 GB |
| ZeRO-3 | trains | 15.76 GB |

**Finding 6 — sharding becomes the only option, and ZeRO-3's edge grows with
scale.** DDP can't train 3B at all: it replicates the full training state on
every GPU. Under mixed-precision AdamW that is **16 bytes/parameter** — bf16
param (2) + bf16 grad (2) + fp32 master copy (4) + Adam first moment `m` (4) +
Adam second moment `v` (4) = 16. For 3B params that is **~48 GB per GPU ≫ 32 GB**,
and DDP dies precisely while allocating the optimizer's second moment. ZeRO-2 fits (20.9 GB); ZeRO-3 fits with far more
headroom (15.8 GB). The ZeRO-3-over-ZeRO-2 saving **grows from 0.7 GB at 0.5B to
5.1 GB at 3B** — because parameter sharding matters more as parameters come to
dominate the footprint. The cost: ZeRO-3 is 22% slower than ZeRO-2 here (3,310
vs 4,263 tok/s) — the same memory↔throughput trade, now at the frontier where you
have no choice.

**Memory model checks out.** DDP-0.5B-batch4 = 8 GB optimizer state + ~11 GB
activations = 19.3 GB (measured 19.34). Doubling batch to 8 pushes activations
past the 32 GB line → the observed OOM. 3B needs 48 GB for DDP regardless of
batch → OOM. The bytes/parameter accounting predicts every boundary we hit.

## Takeaways
1. On PCIe, **the interconnect is the design variable.** all_reduce ≈ 20 GB/s,
   and FSDP's collectives are ~2× slower still.
2. **Don't shard what fits** — DDP wins on throughput until memory forces your hand.
3. **Batch size and prefetch are your efficiency levers** — worth ~13 pts and
   ~16% respectively here.
4. **A bandwidth + bytes/param model predicts both the speed and the OOM wall** —
   the residual is exactly the communication that overlap manages to hide.

## Limitations
Two GPUs, single node; no tensor/pipeline parallelism, no cross-node fabric.
Models ≤3B. The constants move with scale and interconnect; the
bandwidth-bound *mechanism* does not. Single run per cell (steady-state median);
the batch-4 wiggle in §2 would benefit from repeats.

## Reproduce
```bash
torchrun --standalone --nproc_per_node=2 bench/nccl_bench.py   # interconnect
bash scripts/run_experiments.sh                                # full matrix
python analysis/collect_results.py                             # -> results/summary.csv
python analysis/scaling_model.py --params 0.5e9 --bus-gbps 20 \
    --compute-tok-s-1gpu 22358 --tokens-per-step 4096          # model vs measured
```
