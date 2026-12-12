#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hunyuan_s.config import load_config
from hunyuan_s.data import BinTokenDataset, build_tokenizer
from hunyuan_s.model import HunyuanSForCausalLM

DEFAULT_PROMPTS = [
    # English
    "Question: What is the capital of France?\nAnswer:",
    "Question: Why is the ocean salty?\nAnswer:",
    "Question: What does MoE mean in large language models?\nAnswer:",
    "Question: Explain gravity in simple terms.\nAnswer:",
    "Question: Who wrote Hamlet?\nAnswer:",
    "Write a short English sentence about a sunny morning:",
    "Translate to English: 今天天气很好。\nEnglish:",
    "Complete the sentence: The quick brown fox",
    "Question: What is 12 times 8?\nAnswer:",
    "Give one tip for learning a new language:\n",
    # Chinese
    "问题：中国的首都是哪里？\n回答：",
    "问题：海水为什么是咸的？\n回答：",
    "问题：请用一句话介绍混合专家模型（MoE）。\n回答：",
    "问题：用简单的话解释什么是重力。\n回答：",
    "问题：谁写了《红楼梦》？\n回答：",
    "请写一句关于春天的中文短句：",
    "把下面句子翻译成中文：The weather is nice today.\n中文：",
    "补全句子：学而时习之，",
    "问题：12乘以8等于多少？\n回答：",
    "请给一个学习编程的小建议：\n",
]


def parse_args():
    p = argparse.ArgumentParser(description="Sample + perplexity eval for Hunyuan-S checkpoints")
    p.add_argument("--config", type=str, default="configs/s.yaml")
    p.add_argument("--output_dir", type=str, default="outputs/s-pretrain")
    p.add_argument(
        "--ckpt",
        type=str,
        default="auto",
        help="checkpoint path, or 'auto' to read output_dir/latest.json (final max_steps ckpt is saved by pretrain)",
    )
    p.add_argument("--tokenizer_path", type=str, default=None)
    p.add_argument("--prompt", type=str, default=None, help="single prompt override")
    p.add_argument("--prompts_file", type=str, default=None, help="one prompt per line")
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--repetition_penalty", type=float, default=1.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--bin_dir", type=str, default=None, help="override data.bin_dir for ppl")
    p.add_argument("--ppl_chunks", type=int, default=64, help="held-out last N bin chunks; 0 skips ppl")
    p.add_argument("--results_json", type=str, default=None)
    p.add_argument("--device", type=str, default=None, help="cuda:0 / cpu; default auto")
    p.add_argument(
        "--random_init",
        action="store_true",
        help="skip checkpoint load (tiny smoke / random weights)",
    )
    return p.parse_args()


def resolve_ckpt(ckpt: str, output_dir: str) -> Path:
    if ckpt == "auto":
        latest_path = Path(output_dir) / "latest.json"
        if not latest_path.exists():
            raise FileNotFoundError(
                f"ckpt=auto but missing {latest_path}. "
                "pretrain.py saves step_{max_steps}.pt and latest.json at the end of training."
            )
        with open(latest_path, "r", encoding="utf-8") as f:
            step = int(json.load(f)["step"])
        path = Path(output_dir) / f"step_{step}.pt"
    else:
        path = Path(ckpt)
    if not path.exists():
        raise FileNotFoundError(
            f"checkpoint not found: {path}. "
            "Note: pretrain always writes the final max_steps checkpoint via save_ckpt, "
            "even when max_steps is not a multiple of save_every_steps."
        )
    return path


def resolve_dtype(name: str, device: torch.device) -> torch.dtype:
    key = name.lower()
    mapping = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    dtype = mapping[key]
    if device.type == "cpu" and dtype == torch.float16:
        return torch.bfloat16
    return dtype


def load_prompts(args) -> list[str]:
    if args.prompt is not None:
        return [args.prompt]
    if args.prompts_file is not None:
        path = Path(args.prompts_file)
        lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()]
        prompts = [ln for ln in lines if ln and not ln.startswith("#")]
        if not prompts:
            raise ValueError(f"no prompts in {path}")
        return prompts
    return list(DEFAULT_PROMPTS)


def apply_repetition_penalty(logits: torch.Tensor, token_ids: torch.Tensor, penalty: float) -> torch.Tensor:
    if penalty == 1.0:
        return logits
    out = logits.clone()
    unique = torch.unique(token_ids)
    scored = out[unique]
    out[unique] = torch.where(scored > 0, scored / penalty, scored * penalty)
    return out


def sample_next(
    logits: torch.Tensor,
    temperature: float,
    top_p: float,
    top_k: int,
) -> int:
    logits = logits.float()
    if temperature <= 0:
        return int(torch.argmax(logits).item())
    logits = logits / max(temperature, 1e-5)
    if top_k > 0 and top_k < logits.numel():
        vals, idx = torch.topk(logits, top_k)
        masked = torch.full_like(logits, float("-inf"))
        masked.scatter_(0, idx, vals)
        logits = masked
    probs = F.softmax(logits, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum = torch.cumsum(sorted_probs, dim=-1)
        keep = cum <= top_p
        keep[..., 0] = True
        filtered = sorted_probs * keep.to(sorted_probs.dtype)
        filtered = filtered / filtered.sum().clamp_min(1e-12)
        choice = torch.multinomial(filtered, num_samples=1)
        return int(sorted_idx[choice].item())
    return int(torch.multinomial(probs, num_samples=1).item())


@torch.no_grad()
def generate_text(
    model: HunyuanSForCausalLM,
    tokenizer,
    prompt: str,
    device: torch.device,
    amp_dtype: torch.dtype,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float,
) -> dict:
    # Full-context recompute each step: model has no incremental KV-cache API
    # (CLA only reuses KV across adjacent layers within one forward).
    encode_kwargs = {"add_special_tokens": False}
    try:
        input_ids = tokenizer.encode(prompt, **encode_kwargs)
    except TypeError:
        input_ids = tokenizer.encode(prompt)
    if not input_ids:
        bos = getattr(tokenizer, "bos_token_id", None) or getattr(tokenizer, "bod_id", None)
        if bos is not None:
            input_ids = [int(bos)]
    ids = torch.tensor([input_ids], dtype=torch.long, device=device)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    generated: list[int] = []
    use_amp = amp_dtype in (torch.bfloat16, torch.float16)

    for _ in range(max_new_tokens):
        if ids.shape[1] >= model.cfg.max_seq_len:
            break
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(input_ids=ids)
            logits = out["logits"][0, -1]
        logits = apply_repetition_penalty(logits, ids[0], repetition_penalty)
        next_id = sample_next(logits, temperature, top_p, top_k)
        generated.append(next_id)
        ids = torch.cat([ids, torch.tensor([[next_id]], device=device, dtype=torch.long)], dim=1)
        if eos_id is not None and next_id == int(eos_id):
            break

    text = tokenizer.decode(generated, skip_special_tokens=True)
    return {
        "prompt": prompt,
        "completion": text,
        "full_text": tokenizer.decode(ids[0].tolist(), skip_special_tokens=True),
        "n_prompt_tokens": len(input_ids),
        "n_new_tokens": len(generated),
        "token_ids": generated,
    }


@torch.no_grad()
def held_out_perplexity(
    model: HunyuanSForCausalLM,
    bin_dir: str,
    seq_len: int,
    n_chunks: int,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> dict:
    dataset = BinTokenDataset(bin_dir, seq_len)
    if len(dataset) == 0:
        raise RuntimeError(f"empty bin dataset: {bin_dir}")
    n = min(int(n_chunks), len(dataset))
    start = len(dataset) - n
    use_amp = amp_dtype in (torch.bfloat16, torch.float16)
    total_nll = 0.0
    total_tokens = 0
    t0 = time.time()
    for i in range(start, len(dataset)):
        batch = dataset[i]
        input_ids = batch["input_ids"].unsqueeze(0).to(device)
        labels = batch["labels"].unsqueeze(0).to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(input_ids=input_ids, labels=labels)
        # ce_loss is mean over non-ignored tokens; here labels have no -100
        n_tok = labels.numel() - 1
        total_nll += float(out["ce_loss"].detach()) * n_tok
        total_tokens += n_tok
    mean_nll = total_nll / max(total_tokens, 1)
    ppl = math.exp(min(mean_nll, 100.0))
    return {
        "bin_dir": bin_dir,
        "seq_len": seq_len,
        "chunks": n,
        "chunk_start": start,
        "chunk_end": len(dataset) - 1,
        "tokens": total_tokens,
        "mean_nll": mean_nll,
        "perplexity": ppl,
        "seconds": time.time() - t0,
    }


def build_model(cfg, tokenizer, device: torch.device, amp_dtype: torch.dtype) -> HunyuanSForCausalLM:
    vocab = len(tokenizer)
    if vocab != cfg.model.vocab_size:
        print(
            f"[warn] tokenizer vocab={vocab} != config vocab={cfg.model.vocab_size}; using tokenizer size",
            flush=True,
        )
        cfg.model.vocab_size = vocab
    model = HunyuanSForCausalLM(cfg.model)
    model.to(device=device)
    # Keep params in fp32; autocast handles matmuls. Optional cast of buffers is unnecessary.
    model.eval()
    return model


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    amp_dtype = resolve_dtype(args.dtype, device)

    cfg = load_config(args.config)
    tok_path = args.tokenizer_path or cfg.tokenizer_path
    tokenizer = build_tokenizer(tok_path)
    model = build_model(cfg, tokenizer, device, amp_dtype)

    ckpt_path = None
    step = None
    if args.random_init:
        print("using random-init weights (no checkpoint)", flush=True)
    else:
        ckpt_path = resolve_ckpt(args.ckpt, args.output_dir)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
        step = int(ckpt.get("step", -1))
        print(
            f"loaded {ckpt_path} step={step} missing={len(missing)} unexpected={len(unexpected)}",
            flush=True,
        )
        model.to(device)

    prompts = load_prompts(args)
    samples = []
    print(f"\n=== Sampling ({len(prompts)} prompts, device={device}, dtype={args.dtype}) ===", flush=True)
    for i, prompt in enumerate(prompts, 1):
        t0 = time.time()
        result = generate_text(
            model,
            tokenizer,
            prompt,
            device,
            amp_dtype,
            args.max_new_tokens,
            args.temperature,
            args.top_p,
            args.top_k,
            args.repetition_penalty,
        )
        result["seconds"] = time.time() - t0
        samples.append(result)
        print(f"\n[{i}/{len(prompts)}] prompt: {prompt}", flush=True)
        print(f"completion: {result['completion']}", flush=True)
        print(
            f"(new_tokens={result['n_new_tokens']} seconds={result['seconds']:.2f})",
            flush=True,
        )

    ppl = None
    bin_dir = args.bin_dir if args.bin_dir is not None else cfg.data.bin_dir
    ppl_seq_len = min(int(cfg.seq_len), int(model.cfg.max_seq_len))
    if args.ppl_chunks > 0 and bin_dir:
        bin_path = Path(bin_dir)
        if bin_path.exists() and any(bin_path.glob("*.bin")):
            print(
                f"\n=== Held-out perplexity (last {args.ppl_chunks} chunks of {bin_dir}, seq_len={ppl_seq_len}) ===",
                flush=True,
            )
            ppl = held_out_perplexity(
                model,
                bin_dir,
                ppl_seq_len,
                args.ppl_chunks,
                device,
                amp_dtype,
            )
            print(
                f"ppl={ppl['perplexity']:.4f} mean_nll={ppl['mean_nll']:.4f} "
                f"tokens={ppl['tokens']} chunks={ppl['chunks']} "
                f"range=[{ppl['chunk_start']},{ppl['chunk_end']}] seconds={ppl['seconds']:.2f}",
                flush=True,
            )
        else:
            print(f"\n[skip ppl] bin_dir missing or empty: {bin_dir}", flush=True)
    else:
        print("\n[skip ppl] disabled or no bin_dir", flush=True)

    payload = {
        "ckpt": str(ckpt_path) if ckpt_path is not None else None,
        "step": step,
        "config": args.config,
        "device": str(device),
        "dtype": args.dtype,
        "sampling": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "repetition_penalty": args.repetition_penalty,
            "max_new_tokens": args.max_new_tokens,
        },
        "samples": samples,
        "perplexity": ppl,
        "note": (
            "pretrain.py always saves the final max_steps checkpoint "
            "(step_{max_steps}.pt + latest.json), even when max_steps % save_every_steps != 0"
        ),
    }
    out_json = Path(args.results_json) if args.results_json else Path(args.output_dir) / "generate_results.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {out_json}", flush=True)


if __name__ == "__main__":
    main()
