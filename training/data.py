"""Dataset construction: load an instruction dataset, format it, tokenize,
and pack into fixed-length blocks for causal-LM training.

Kept deliberately small and dependency-light so the training job downloads
quickly. Swap `name` for any HF dataset with an instruction/response shape.
"""

from typing import Optional

import torch
from datasets import load_dataset
from torch.utils.data import Dataset

# Simple Alpaca-style template. Instruction tuning, not chat-template fidelity,
# is the point here.
_PROMPT = (
    "### Instruction:\n{instruction}\n\n"
    "{input_block}"
    "### Response:\n{output}"
)


def _format(example) -> str:
    inp = example.get("input") or ""
    input_block = f"### Input:\n{inp}\n\n" if inp.strip() else ""
    return _PROMPT.format(
        instruction=example.get("instruction", ""),
        input_block=input_block,
        output=example.get("output", ""),
    )


class PackedDataset(Dataset):
    """Concatenate all tokenized examples and slice into seq_len blocks.

    Packing keeps GPUs busy: no padding waste, every token contributes to the
    loss. Labels == input_ids (standard next-token objective; the model shifts
    internally).
    """

    def __init__(self, token_ids: list[int], seq_len: int):
        self.seq_len = seq_len
        n_blocks = len(token_ids) // seq_len
        usable = token_ids[: n_blocks * seq_len]
        self.data = torch.tensor(usable, dtype=torch.long).view(n_blocks, seq_len)

    def __len__(self) -> int:
        return self.data.size(0)

    def __getitem__(self, idx: int) -> dict:
        ids = self.data[idx]
        return {"input_ids": ids, "labels": ids.clone(), "attention_mask": torch.ones_like(ids)}


def build_dataset(
    tokenizer,
    name: str = "tatsu-lab/alpaca",
    seq_len: int = 1024,
    max_samples: Optional[int] = None,
) -> PackedDataset:
    split = "train" if max_samples is None else f"train[:{max_samples}]"
    raw = load_dataset(name, split=split)

    eos = tokenizer.eos_token or ""
    all_ids: list[int] = []
    for ex in raw:
        text = _format(ex) + eos
        all_ids.extend(tokenizer(text, add_special_tokens=False)["input_ids"])

    return PackedDataset(all_ids, seq_len)
