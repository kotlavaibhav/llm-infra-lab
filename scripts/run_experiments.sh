#!/usr/bin/env bash
# Full experiment matrix for the scaling study. Each run logs to results/<name>.log.
# NOTE: no `set -e` -- we WANT to capture OOM failures (they are data).
set -uo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p results

run() {  # name gpus strategy model micro_batch grad_ckpt [extra flags...]
  local name=$1 gpus=$2 strat=$3 model=$4 mb=$5 gc=$6; shift 6
  echo "================ ${name} ================"
  torchrun --standalone --nproc_per_node="${gpus}" training/train_fsdp.py \
      --config training/config.yaml --strategy "${strat}" \
      --model "${model}" --micro-batch "${mb}" --grad-checkpointing "${gc}" \
      --max-samples 4000 "$@" 2>&1 | tee "results/${name}.log"
}

M05=Qwen/Qwen2.5-0.5B
M3=Qwen/Qwen2.5-3B

# --- Experiment 0: interconnect bandwidth (the foundation) ---
echo "================ bandwidth ================"
torchrun --standalone --nproc_per_node=2 bench/nccl_bench.py 2>&1 | tee results/bandwidth.log

# --- Experiment A: critical batch size (scaling efficiency vs micro-batch) ---
for mb in 1 2 4 8; do
  run "A_0p5b_1gpu_ddp_mb${mb}" 1 ddp  "$M05" "$mb" false
  run "A_0p5b_2gpu_ddp_mb${mb}" 2 ddp  "$M05" "$mb" false
done

# --- Experiment B: DDP vs ZeRO-2 vs ZeRO-3, and the cost of no prefetch ---
run "B_0p5b_2gpu_ddp"              2 ddp  "$M05" 4 false
run "B_0p5b_2gpu_zero2"            2 fsdp "$M05" 4 false --zero 2
run "B_0p5b_2gpu_zero3"           2 fsdp "$M05" 4 false --zero 3
run "B_0p5b_2gpu_zero3_noprefetch" 2 fsdp "$M05" 4 false --zero 3 --no-backward-prefetch

# --- Experiment C: memory frontier at 3B (DDP expected to OOM) ---
run "C_3b_2gpu_ddp"   2 ddp  "$M3" 1 true
run "C_3b_2gpu_zero2" 2 fsdp "$M3" 1 true --zero 2
run "C_3b_2gpu_zero3" 2 fsdp "$M3" 1 true --zero 3

echo
echo "All runs done. Collect with:  python analysis/collect_results.py"
