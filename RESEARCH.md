# When does sharding pay off? Distributed-training efficiency on commodity PCIe GPUs

**Status:** experiment harness complete; results being collected.

## Motivation

FSDP/ZeRO is the default answer to "my model doesn't fit." But almost every
published efficiency number comes from **NVLink/SXM** hardware, where inter-GPU
bandwidth is ~600–900 GB/s. A large and growing population trains on
**PCIe-connected GPUs** (rented 4090s, workstation cards) where bandwidth is an
order of magnitude lower. On slow interconnects the *communication* term in the
step-time budget dominates, which changes the DDP↔ZeRO-2↔ZeRO-3 trade-off.

**Question:** on a 2×GPU PCIe node, (1) how much throughput does each
parallelism strategy actually cost, (2) can we *predict* that cost from a
measured-bandwidth model, and (3) where exactly does sharding stop being
overhead and start being the only option?

## Hardware
- 2× NVIDIA RTX PRO 4500 Blackwell, 32 GB each, **PCIe** (no NVLink)
- PyTorch 2.8 + cu128, NCCL, bf16 mixed precision

## Method

1. **Interconnect floor** (`bench/nccl_bench.py`): measure achieved bus
   bandwidth for `all_reduce`, `all_gather`, `reduce_scatter` vs message size.
2. **Predictive model** (`analysis/scaling_model.py`): per-step comm volume
   (DDP = 2·grad all-reduce; ZeRO-2 = grad reduce-scatter; ZeRO-3 = +param
   all-gather) ÷ measured bandwidth ⇒ predicted no-overlap efficiency.
3. **End-to-end matrix** (`scripts/run_experiments.sh`):
   - **A. Critical batch size** — micro-batch ∈ {1,2,4,8}, 1 vs 2 GPU, DDP.
     Hypothesis: efficiency rises with batch as compute amortises fixed comms.
   - **B. Strategy ablation** — DDP vs ZeRO-2 vs ZeRO-3 (+prefetch on/off) at a
     size that fits all. Hypothesis: on PCIe, ZeRO-2 ≳ DDP ≳ ZeRO-3.
   - **C. Memory frontier** — 3B model: measure peak memory per strategy, locate
     the OOM boundary, validate the bytes/parameter memory equation.
4. **Validation**: compare measured efficiency to the model; attribute the
   residual to compute/comms overlap and prefetch.

All throughput is steady-state median (warmup discarded); memory is
`torch.cuda.max_memory_allocated` after stats reset post-load.

## Results (fill from `results/summary.csv` + `results/bandwidth.log`)

### Interconnect
| collective | peak bus GB/s | % of PCIe theoretical |
|---|---|---|
| all_reduce | | |
| all_gather | | |
| reduce_scatter | | |

### Strong scaling (0.5B)
| strategy | tok/s/gpu | tok/s/cluster | efficiency | predicted (no-overlap) |
|---|---|---|---|---|
| DDP 1-GPU | 22,500 | 22,500 | 1.00× | — |
| DDP 2-GPU | ~20,700 | ~41,400 | 92% | |
| ZeRO-2 2-GPU | | | | |
| ZeRO-3 2-GPU | ~20,100 | ~40,200 | 89% | |
| ZeRO-3 no-prefetch | | | | |

### Critical batch size
_efficiency vs micro-batch curve → the knee._

### Memory frontier (3B)
| strategy | peak mem/GPU | fits 32GB? |
|---|---|---|
| DDP | OOM @ optimizer.step (AdamW state) | ✗ |
| ZeRO-2 | | |
| ZeRO-3 | | |

## Findings (to be written)
- [ ] Measured PCIe bus bandwidth = ____ GB/s (vs NVLink ~____); the comms term.
- [ ] ZeRO-2 vs ZeRO-3 gap on PCIe = ____ ; explained by the param all-gather.
- [ ] Scaling efficiency model predicts ____ ; measured ____ ; overlap hides ____%.
- [ ] OOM boundary: DDP needs ~16 B/param; ZeRO-3 needs ~16/n B/param; matches.

## Limitations
Two GPUs, single node — no pipeline/tensor parallelism, no cross-node fabric.
Small models (≤3B); the constants shift with scale but the bandwidth-bound
mechanism does not.
