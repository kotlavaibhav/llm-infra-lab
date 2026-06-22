"""
Distributed fine-tuning of a small causal LM with DDP or FSDP.

Launched by `torchrun`, which sets the env vars RANK / LOCAL_RANK / WORLD_SIZE
for each process. Each process drives exactly one GPU.

  Single node, 2 GPUs:
    torchrun --standalone --nproc_per_node=2 training/train_fsdp.py \
        --config training/config.yaml --strategy fsdp

  Multi node (handled by Kubeflow PyTorchJob / torchrun rendezvous):
    torchrun --nnodes=2 --nproc_per_node=8 \
        --rdzv_backend=c10d --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
        training/train_fsdp.py --config training/config.yaml --strategy fsdp

The point of this file is not to train a SOTA model. It is to demonstrate a
correct, readable distributed-training loop: process-group setup, sharded vs.
replicated parameters, a DistributedSampler, mixed precision, gradient
accumulation, throughput accounting (tokens/sec/GPU), and rank-aware
checkpointing. Those are the things an infra reviewer actually reads.
"""

import argparse
import functools
import os
import time
from dataclasses import dataclass

import torch
import torch.distributed as dist
import yaml
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision, ShardingStrategy
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer

from data import build_dataset


@dataclass
class DistInfo:
    rank: int
    local_rank: int
    world_size: int

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def setup_distributed() -> DistInfo:
    """Read torchrun's env vars and initialise the NCCL process group."""
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    torch.cuda.set_device(local_rank)
    # NCCL is the right backend for GPU collectives (all-reduce / all-gather).
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    return DistInfo(rank=rank, local_rank=local_rank, world_size=world_size)


def log(dist_info: DistInfo, msg: str) -> None:
    """Only rank 0 prints, so logs aren't multiplied by world_size."""
    if dist_info.is_main:
        print(f"[rank0] {msg}", flush=True)


def wrap_model(model, strategy: str, local_rank: int):
    """Wrap the model for data-parallel (DDP) or sharded (FSDP) training.

    DDP  : every GPU holds a full copy of the weights; gradients are
           all-reduced each step. Simple, memory-hungry.
    FSDP : parameters, gradients and optimizer state are sharded across GPUs
           and gathered just-in-time per layer. Scales to models that don't
           fit on one GPU, at the cost of extra communication.
    """
    if strategy == "ddp":
        return DDP(model, device_ids=[local_rank])

    if strategy == "fsdp":
        # Shard at the decoder-layer boundary: a standard, effective unit.
        auto_wrap = functools.partial(
            transformer_auto_wrap_policy,
            transformer_layer_cls={Qwen2DecoderLayer},
        )
        mp = MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.bfloat16,
            buffer_dtype=torch.bfloat16,
        )
        return FSDP(
            model,
            auto_wrap_policy=auto_wrap,
            mixed_precision=mp,
            sharding_strategy=ShardingStrategy.FULL_SHARD,  # ZeRO-3 equivalent
            device_id=torch.cuda.current_device(),
            use_orig_params=True,
        )

    raise ValueError(f"unknown strategy: {strategy}")


def save_checkpoint(model, strategy: str, dist_info: DistInfo, out_dir: str) -> None:
    """Gather the (possibly sharded) state dict onto rank 0 and write it once."""
    os.makedirs(out_dir, exist_ok=True)
    if strategy == "fsdp":
        from torch.distributed.fsdp import FullStateDictConfig, StateDictType

        cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, cfg):
            state = model.state_dict()
    else:
        state = model.module.state_dict()

    if dist_info.is_main:
        path = os.path.join(out_dir, "model.pt")
        torch.save(state, path)
        log(dist_info, f"saved checkpoint -> {path}")


def train(args) -> None:
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    dist_info = setup_distributed()
    log(dist_info, f"world_size={dist_info.world_size} strategy={args.strategy}")

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name"], torch_dtype=torch.bfloat16
    )
    if cfg.get("gradient_checkpointing", False):
        model.gradient_checkpointing_enable()
    model = model.to(dist_info.local_rank)
    model = wrap_model(model, args.strategy, dist_info.local_rank)

    dataset = build_dataset(
        tokenizer,
        name=cfg["dataset"],
        seq_len=cfg["seq_len"],
        max_samples=cfg.get("max_samples"),
    )
    # Each rank sees a disjoint shard of the data every epoch.
    sampler = DistributedSampler(
        dataset, num_replicas=dist_info.world_size, rank=dist_info.rank, shuffle=True
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg["micro_batch_size"],
        sampler=sampler,
        num_workers=cfg.get("dataloader_workers", 2),
        pin_memory=True,
        drop_last=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"])
    grad_accum = cfg.get("grad_accum_steps", 1)
    seq_len = cfg["seq_len"]
    micro_bs = cfg["micro_batch_size"]

    model.train()
    for epoch in range(cfg["epochs"]):
        sampler.set_epoch(epoch)  # reshuffle deterministically per epoch
        step_tokens = 0
        t0 = time.perf_counter()

        for step, batch in enumerate(loader):
            batch = {k: v.to(dist_info.local_rank) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss / grad_accum
            loss.backward()
            step_tokens += micro_bs * seq_len

            if (step + 1) % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            if dist_info.is_main and (step + 1) % cfg.get("log_every", 20) == 0:
                dt = time.perf_counter() - t0
                # tokens/sec processed by THIS rank; multiply by world_size
                # for the cluster-wide figure.
                tok_per_s = step_tokens / dt
                log(
                    dist_info,
                    f"epoch {epoch} step {step + 1} "
                    f"loss {out.loss.item():.4f} "
                    f"tok/s/gpu {tok_per_s:,.0f} "
                    f"tok/s/cluster {tok_per_s * dist_info.world_size:,.0f}",
                )
                step_tokens = 0
                t0 = time.perf_counter()

    save_checkpoint(model, args.strategy, dist_info, cfg["output_dir"])
    dist.barrier()
    dist.destroy_process_group()
    log(dist_info, "done")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="training/config.yaml")
    p.add_argument("--strategy", choices=["ddp", "fsdp"], default="fsdp")
    train(p.parse_args())


if __name__ == "__main__":
    main()
