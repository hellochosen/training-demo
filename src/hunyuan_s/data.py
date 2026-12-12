from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset, IterableDataset


class JsonlCausalDataset(Dataset):
    """Each line: {"text": "..."} or {"messages": [...]} or {"input_ids": [...]}."""

    def __init__(self, paths: list[str], seq_len: int, tokenizer, pack: bool = True):
        self.seq_len = seq_len
        self.tokenizer = tokenizer
        self.pack = pack
        self.examples: list[list[int]] = []
        buffer: list[int] = []

        for path in paths:
            p = Path(path)
            if not p.exists():
                raise FileNotFoundError(f"missing data file: {p}")
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    ids = self._encode(obj)
                    if self.pack:
                        buffer.extend(ids + [tokenizer.eos_token_id])
                        while len(buffer) >= seq_len:
                            self.examples.append(buffer[:seq_len])
                            buffer = buffer[seq_len:]
                    else:
                        ids = ids[:seq_len]
                        if len(ids) < 2:
                            continue
                        ids = ids + [tokenizer.pad_token_id] * (seq_len - len(ids))
                        self.examples.append(ids)

        if self.pack and len(buffer) >= 2:
            buffer = buffer + [tokenizer.pad_token_id] * (seq_len - len(buffer))
            self.examples.append(buffer[:seq_len])

        if not self.examples:
            raise RuntimeError("no training examples decoded; check data/sample")

    def _encode(self, obj: dict) -> list[int]:
        if "input_ids" in obj:
            return list(obj["input_ids"])
        if "messages" in obj and hasattr(self.tokenizer, "apply_chat_template"):
            try:
                return self.tokenizer.apply_chat_template(
                    obj["messages"], tokenize=True, add_generation_prompt=False
                )
            except Exception:
                text = "\n".join(f"{m.get('role','')}: {m.get('content','')}" for m in obj["messages"])
                return self.tokenizer.encode(text, add_special_tokens=False)
        text = obj.get("text") or obj.get("content") or ""
        return self.tokenizer.encode(text, add_special_tokens=False)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int):
        ids = torch.tensor(self.examples[idx], dtype=torch.long)
        labels = ids.clone()
        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_id is not None:
            labels[labels == pad_id] = -100
        return {"input_ids": ids, "labels": labels}


class BinTokenDataset(Dataset):
    """Fixed-length chunks over pre-tokenized uint32 .bin files (see scripts/tokenize_to_bin.py).

    Chunks never straddle files; the tail shorter than seq_len in each file is dropped.
    """

    def __init__(self, bin_dir: str, seq_len: int):
        import numpy as np

        self.np = np
        self.seq_len = seq_len
        self.files = sorted(str(p) for p in Path(bin_dir).glob("*.bin"))
        if not self.files:
            raise FileNotFoundError(f"no .bin files in {bin_dir}")
        self.chunks_per_file = []
        for f in self.files:
            n_tokens = Path(f).stat().st_size // 4
            self.chunks_per_file.append(n_tokens // seq_len)
        self.cum = np.cumsum([0] + self.chunks_per_file)
        self.total = int(self.cum[-1])
        if self.total == 0:
            raise RuntimeError(f"{bin_dir} has fewer than seq_len={seq_len} tokens per file")
        self._mmaps: dict[int, object] = {}

    def __len__(self) -> int:
        return self.total

    def _mmap(self, file_idx: int):
        mm = self._mmaps.get(file_idx)
        if mm is None:
            mm = self.np.memmap(self.files[file_idx], dtype=self.np.uint32, mode="r")
            self._mmaps[file_idx] = mm
        return mm

    def __getitem__(self, idx: int):
        file_idx = int(self.np.searchsorted(self.cum, idx, side="right") - 1)
        local = idx - int(self.cum[file_idx])
        start = local * self.seq_len
        chunk = self._mmap(file_idx)[start : start + self.seq_len]
        ids = torch.from_numpy(chunk.astype(self.np.int64))
        return {"input_ids": ids, "labels": ids.clone()}


class RepeatingLoader:
    """Infinite iterator over a DataLoader for step-based training.

    When a DistributedSampler is provided, each pass calls set_epoch so shuffle
    order is deterministic and resume can seek without replaying all batches.
    """

    def __init__(self, loader, sampler=None):
        self.loader = loader
        self.sampler = sampler
        self.epoch = 0
        self._epoch_len = max(len(loader), 1)
        self._batches_in_epoch = 0
        self._it = None
        self._start_epoch()

    def _start_epoch(self):
        if self.sampler is not None and hasattr(self.sampler, "set_epoch"):
            self.sampler.set_epoch(self.epoch)
        self._it = iter(self.loader)
        self._batches_in_epoch = 0

    def seek(self, batches_done: int):
        batches_done = max(int(batches_done), 0)
        self.epoch = batches_done // self._epoch_len
        offset = batches_done % self._epoch_len
        self._start_epoch()
        for _ in range(offset):
            next(self._it)
            self._batches_in_epoch += 1

    def __iter__(self):
        return self

    def __next__(self):
        try:
            batch = next(self._it)
        except StopIteration:
            self.epoch += 1
            self._start_epoch()
            batch = next(self._it)
        self._batches_in_epoch += 1
        return batch


def build_tokenizer(path: str):
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    p = Path(path)
    if (p / "tokenizer.json").exists() or (p / "tokenizer_config.json").exists():
        tok = AutoTokenizer.from_pretrained(str(p), use_fast=True, trust_remote_code=True)
    else:
        # Byte-level fallback for smoke tests without Hunyuan tokenizer files.
        from tokenizers import ByteLevelBPETokenizer
        from tokenizers.processors import TemplateProcessing

        tmp = ByteLevelBPETokenizer()
        # tiny vocab bootstrap from sample letters; real runs must replace tokenizer/
        tmp.train_from_iterator(
            ["hello world", "你好世界", "question answer", "数学 代码"] * 200,
            vocab_size=1024,
            min_frequency=1,
            special_tokens=["<pad>", "<unk>", "<s>", "</s>"],
        )
        tok = PreTrainedTokenizerFast(
            tokenizer_object=tmp,
            unk_token="<unk>",
            pad_token="<pad>",
            bos_token="<s>",
            eos_token="</s>",
        )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if tok.eos_token is None:
        tok.eos_token = tok.pad_token
    return tok
