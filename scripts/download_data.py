#!/usr/bin/env python3
"""Download a bilingual (EN + ZH) pretraining subset as sharded jsonl.

Run this on a machine with internet access, then copy the output directory to
the GPU node (e.g. rsync/scp) under /nvme/yedc/training-demo/data/raw/.

    pip install -U datasets huggingface_hub
    # optional, for mainland China:  export HF_ENDPOINT=https://hf-mirror.com
    python scripts/download_data.py --out data/raw --en_tokens_b 1.5 --zh_tokens_b 1.5

Each output line is {"text": "..."}.  The token budget is approximate: it is
converted to a character budget with a rough chars/token ratio per language.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

PRESETS = {
    "en": {
        "path": "HuggingFaceFW/fineweb-edu",
        "name": "sample-10BT",
        "split": "train",
        "field": "text",
        "chars_per_token": 4.5,
    },
    "zh": {
        "path": "opencsg/chinese-fineweb-edu",
        "name": None,
        "split": "train",
        "field": "text",
        "chars_per_token": 1.5,
    },
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/raw")
    p.add_argument("--en_tokens_b", type=float, default=1.0, help="approx EN tokens (billions); 0 to skip")
    p.add_argument("--zh_tokens_b", type=float, default=1.0, help="approx ZH tokens (billions); 0 to skip")
    p.add_argument("--docs_per_shard", type=int, default=200_000)
    p.add_argument("--min_chars", type=int, default=200)
    p.add_argument("--en_dataset", default=None, help="override HF dataset path for EN")
    p.add_argument("--en_config", default=None)
    p.add_argument("--zh_dataset", default=None, help="override HF dataset path for ZH")
    p.add_argument("--zh_config", default=None)
    p.add_argument("--field", default=None, help="override text field name for both")
    return p.parse_args()


def download(lang: str, preset: dict, budget_chars: int, out_dir: Path, docs_per_shard: int, min_chars: int):
    from datasets import load_dataset

    out_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(preset["path"], name=preset["name"], split=preset["split"], streaming=True)

    total_chars = 0
    total_docs = 0
    shard_idx = 0
    shard_docs = 0
    f = None
    try:
        for row in ds:
            text = (row.get(preset["field"]) or "").strip()
            if len(text) < min_chars:
                continue
            if f is None:
                f = (out_dir / f"{lang}-part-{shard_idx:05d}.jsonl").open("w", encoding="utf-8")
            f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
            total_chars += len(text)
            total_docs += 1
            shard_docs += 1
            if shard_docs >= docs_per_shard:
                f.close()
                f = None
                shard_idx += 1
                shard_docs = 0
                print(f"[{lang}] shard {shard_idx} done: docs={total_docs} chars={total_chars/1e9:.2f}G", flush=True)
            if total_chars >= budget_chars:
                break
    finally:
        if f is not None:
            f.close()
    print(f"[{lang}] finished: docs={total_docs} chars={total_chars/1e9:.2f}G", flush=True)


def main():
    args = parse_args()
    out = Path(args.out)
    for lang, tokens_b, ds_path, ds_cfg in (
        ("en", args.en_tokens_b, args.en_dataset, args.en_config),
        ("zh", args.zh_tokens_b, args.zh_dataset, args.zh_config),
    ):
        if tokens_b <= 0:
            continue
        preset = dict(PRESETS[lang])
        if ds_path:
            preset["path"] = ds_path
            preset["name"] = ds_cfg
        if args.field:
            preset["field"] = args.field
        budget_chars = int(tokens_b * 1e9 * preset["chars_per_token"])
        print(f"[{lang}] {preset['path']} name={preset['name']} target~{tokens_b}B tokens (~{budget_chars/1e9:.1f}G chars)")
        download(lang, preset, budget_chars, out, args.docs_per_shard, args.min_chars)


if __name__ == "__main__":
    main()
