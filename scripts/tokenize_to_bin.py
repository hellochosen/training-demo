#!/usr/bin/env python3
"""Tokenize jsonl shards into flat uint32 token files (one .bin per shard).

    python scripts/tokenize_to_bin.py \
        --inputs "data/raw/*.jsonl" --out_dir data/bin \
        --tokenizer tokenizer --workers 32

Each document becomes [bos] + tokens + [eos]; documents are concatenated, and
the training dataset later slices the stream into fixed seq_len chunks.
uint32 is required because the vocabulary is larger than 65535.
"""
from __future__ import annotations

import argparse
import glob
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

_TOK = None
_BOS = None
_EOS = None


def _init(tokenizer_path: str):
    global _TOK, _BOS, _EOS
    from hunyuan_s.data import build_tokenizer

    _TOK = build_tokenizer(tokenizer_path)
    _BOS = getattr(_TOK, "bos_token_id", None)
    _EOS = _TOK.eos_token_id


def _flush(texts: list[str], out, stats: dict):
    for text in texts:
        try:
            ids = _TOK.encode(text, add_special_tokens=False)
        except Exception:
            stats["failed"] += 1
            continue
        if _BOS is not None:
            ids = [_BOS] + ids
        ids.append(_EOS)
        out.write(np.asarray(ids, dtype=np.uint32).tobytes())
        stats["docs"] += 1
        stats["tokens"] += len(ids)


def process_shard(job: tuple[str, str, int]) -> dict:
    src, dst, batch = job
    stats = {"src": src, "docs": 0, "tokens": 0, "failed": 0}
    tmp = dst + ".tmp"
    texts: list[str] = []
    with open(src, "r", encoding="utf-8") as fin, open(tmp, "wb") as out:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            text = obj.get("text") or obj.get("content") or ""
            if text:
                texts.append(text)
            if len(texts) >= batch:
                _flush(texts, out, stats)
                texts = []
        if texts:
            _flush(texts, out, stats)
    Path(tmp).rename(dst)
    return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", required=True, help="glob of jsonl files, quote it")
    p.add_argument("--out_dir", default="data/bin")
    p.add_argument("--tokenizer", default="tokenizer")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--batch", type=int, default=256)
    args = p.parse_args()

    files = sorted(glob.glob(args.inputs))
    if not files:
        raise SystemExit(f"no files match {args.inputs}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    for src in files:
        dst = out_dir / (Path(src).stem + ".bin")
        if dst.exists():
            print(f"skip (exists): {dst}")
            continue
        jobs.append((src, str(dst), args.batch))

    _init(args.tokenizer)
    print(f"bos={_BOS} eos={_EOS} files={len(jobs)} workers={args.workers}", flush=True)

    t0 = time.time()
    total = 0
    with mp.Pool(args.workers, initializer=_init, initargs=(args.tokenizer,)) as pool:
        for st in pool.imap_unordered(process_shard, jobs):
            total += st["tokens"]
            print(
                f"{Path(st['src']).name}: docs={st['docs']} tokens={st['tokens']/1e6:.1f}M "
                f"failed={st['failed']} | total={total/1e9:.3f}B elapsed={time.time()-t0:.0f}s",
                flush=True,
            )
    print(f"done: {total/1e9:.3f}B tokens -> {out_dir}")


if __name__ == "__main__":
    main()
