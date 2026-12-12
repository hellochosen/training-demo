#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.utils.data import DataLoader, DistributedSampler

# allow `python train/pretrain.py` without installing package
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hunyuan_s.config import load_config
from hunyuan_s.data import BinTokenDataset, JsonlCausalDataset, RepeatingLoader, build_tokenizer
from hunyuan_s.model import HunyuanSForCausalLM


def parse_args():
    p = argparse.ArgumentParser(description="Hunyuan-style S-tier pretrain")
    p.add_argument("--config", type=str, default="configs/s.yaml")
    p.add_argument("--local_rank", type=int, default=-1)
    p.add_argument("--max_steps", type=int, default=None, help="override; use 20 for smoke")
    p.add_argument("--tokens", type=float, default=None, help="override total training tokens, e.g. 3e9")
    p.add_argument("--micro_batch_size", type=int, default=None)
    p.add_argument("--log_every", type=int, default=None)
    p.add_argument("--output_dir", type=str, default=None)
    p.add_argument(
        "--resume",
        type=str,
        default=None,
        help="checkpoint path, or 'auto' to load step from output_dir/latest.json",
    )
    p.add_argument("--deepspeed", type=str, default=None, help="path to ds json; optional")
    return p.parse_args()


def setup_distributed():
    if "LOCAL_RANK" in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
        use_cuda = torch.cuda.is_available()
        if use_cuda:
            torch.cuda.set_device(local_rank)
        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(backend="nccl" if use_cuda else "gloo")
        return local_rank, torch.distributed.get_rank(), torch.distributed.get_world_size()
    return 0, 0, 1


def is_main(rank: int) -> bool:
    return rank == 0


_DTYPES = {
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
    "fp32": torch.float32,
    "float32": torch.float32,
}


def resolve_amp(dtype_name: str, device: torch.device):
    key = str(dtype_name or "bf16").lower()
    if key not in _DTYPES:
        raise ValueError(f"unsupported train.dtype: {dtype_name}")
    amp_dtype = _DTYPES[key]
    enabled = amp_dtype != torch.float32
    if enabled and device.type not in ("cuda", "cpu"):
        enabled = False
    use_scaler = amp_dtype == torch.float16 and enabled and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    return amp_dtype, enabled, scaler


def cosine_lr(step: int, total: int, warmup: int, base_lrs: list[float], min_ratio: float):
    if step < warmup:
        scale = (step + 1) / max(warmup, 1)
    else:
        progress = (step - warmup) / max(total - warmup, 1)
        scale = min_ratio + 0.5 * (1 - min_ratio) * (1 + math.cos(math.pi * progress))
    return [lr * scale for lr in base_lrs]


def save_ckpt(path: Path, model, optimizer, step: int, cfg_dict: dict):
    path.mkdir(parents=True, exist_ok=True)
    raw = model.module if hasattr(model, "module") else model
    torch.save(
        {
            "step": step,
            "model": raw.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": cfg_dict,
        },
        path / f"step_{step}.pt",
    )
    with open(path / "latest.json", "w", encoding="utf-8") as f:
        json.dump({"step": step}, f)


def resolve_resume_path(resume: str, output_dir: str) -> Path:
    if resume == "auto":
        latest_path = Path(output_dir) / "latest.json"
        if not latest_path.exists():
            raise FileNotFoundError(f"resume=auto but missing {latest_path}")
        with open(latest_path, "r", encoding="utf-8") as f:
            step = int(json.load(f)["step"])
        ckpt_path = Path(output_dir) / f"step_{step}.pt"
    else:
        ckpt_path = Path(resume)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"resume checkpoint not found: {ckpt_path}")
    return ckpt_path


def main():
    args = parse_args()
    local_rank, rank, world_size = setup_distributed()
    cfg = load_config(args.config)

    if args.max_steps is not None:
        cfg.max_steps = args.max_steps
    if args.tokens is not None:
        cfg.tokens = int(args.tokens)
    if args.micro_batch_size is not None:
        cfg.micro_batch_size = args.micro_batch_size
    if args.log_every is not None:
        cfg.log_every = args.log_every
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir

    torch.manual_seed(cfg.seed + rank)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    # Align vocab with tokenizer for smoke if fallback tokenizer is tiny
    tokenizer = build_tokenizer(cfg.tokenizer_path)
    vocab = len(tokenizer)
    if vocab != cfg.model.vocab_size:
        if is_main(rank):
            print(
                f"[warn] tokenizer vocab={vocab} != config vocab={cfg.model.vocab_size}; using tokenizer size",
                flush=True,
            )
        cfg.model.vocab_size = vocab

    model = HunyuanSForCausalLM(cfg.model).to(device)
    amp_dtype, amp_enabled, scaler = resolve_amp(cfg.dtype, device)
    if world_size > 1:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank] if device.type == "cuda" else None, find_unused_parameters=False
        )

    raw_model = model.module if hasattr(model, "module") else model
    groups = raw_model.param_groups(cfg.optim.lr_shared, cfg.optim.lr_routed_scale, cfg.optim.weight_decay)
    base_lrs = [g["lr"] for g in groups]
    optimizer = torch.optim.AdamW(groups, betas=tuple(cfg.optim.betas))

    start_step = 0
    resume_path = None
    if args.resume:
        resume_path = resolve_resume_path(args.resume, cfg.output_dir)
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt["step"])
        if is_main(rank):
            print(f"resume: {resume_path} step={start_step}", flush=True)

    if cfg.data.bin_dir:
        dataset = BinTokenDataset(cfg.data.bin_dir, cfg.seq_len)
        if is_main(rank):
            print(
                f"data: {len(dataset)} chunks x {cfg.seq_len} = {len(dataset) * cfg.seq_len / 1e9:.3f}B tokens from {cfg.data.bin_dir}",
                flush=True,
            )
    else:
        dataset = JsonlCausalDataset(cfg.data.train_paths, cfg.seq_len, tokenizer, pack=cfg.data.pack)
    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        seed=cfg.seed,
        drop_last=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg.micro_batch_size,
        sampler=sampler,
        shuffle=False,
        num_workers=2,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )
    data_iter = RepeatingLoader(loader, sampler=sampler)
    if start_step > 0:
        data_iter.seek(start_step * cfg.grad_accum)

    tokens_per_step = cfg.micro_batch_size * cfg.seq_len * cfg.grad_accum * world_size
    if cfg.max_steps is None:
        cfg.max_steps = max(1, cfg.tokens // max(tokens_per_step, 1))
    warmup = int(cfg.max_steps * cfg.optim.warmup_ratio)

    if start_step >= cfg.max_steps:
        if is_main(rank):
            print(
                f"resume step={start_step} already >= max_steps={cfg.max_steps}; nothing to do",
                flush=True,
            )
        return

    if is_main(rank):
        n_params = sum(p.numel() for p in raw_model.parameters())
        print(json.dumps({
            "world_size": world_size,
            "params_m": round(n_params / 1e6, 2),
            "max_steps": cfg.max_steps,
            "start_step": start_step,
            "tokens_per_step": tokens_per_step,
            "seq_len": cfg.seq_len,
            "experts": cfg.model.moe.num_experts,
            "dtype": cfg.dtype,
            "autocast": amp_enabled,
            "micro_batch_size": cfg.micro_batch_size,
            "grad_accum": cfg.grad_accum,
            "log_every": cfg.log_every,
            "resume": str(resume_path) if resume_path is not None else None,
        }, ensure_ascii=False), flush=True)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    t0 = time.time()
    running = 0.0
    window_steps = 0

    for step in range(start_step + 1, cfg.max_steps + 1):
        step_t0 = time.time()

        for g, lr in zip(optimizer.param_groups, cosine_lr(step, cfg.max_steps, warmup, base_lrs, cfg.optim.min_lr_ratio)):
            g["lr"] = lr

        loss_accum = 0.0
        ce_accum = 0.0
        for micro in range(cfg.grad_accum):
            batch = next(data_iter)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            sync_ctx = (
                model.no_sync()
                if world_size > 1 and micro < cfg.grad_accum - 1
                else nullcontext()
            )
            with sync_ctx:
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    out = model(input_ids=input_ids, labels=labels)
                    loss = out["loss"] / cfg.grad_accum
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
            loss_accum += float(out["loss"].detach())
            ce_accum += float(out["ce_loss"].detach())

        if scaler.is_enabled():
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optim.grad_clip)
        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        running += loss_accum / cfg.grad_accum
        window_steps += 1
        log_every = max(int(cfg.log_every), 1)
        first_resume_steps = step <= start_step + 3
        if is_main(rank) and (first_resume_steps or step % log_every == 0):
            step_dt = time.time() - step_t0
            dt = time.time() - t0
            tps = tokens_per_step * window_steps / max(dt, 1e-6)
            step_tps = tokens_per_step / max(step_dt, 1e-6)
            loss_val = (loss_accum / cfg.grad_accum) if first_resume_steps else (running / max(window_steps, 1))
            if device.type == "cuda":
                max_mem = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            else:
                max_mem = 0.0
            print(
                f"step={step}/{cfg.max_steps} loss={loss_val:.4f} "
                f"ce={ce_accum / cfg.grad_accum:.4f} lr={optimizer.param_groups[0]['lr']:.2e} "
                f"step_s={step_dt:.3f} tok/s={step_tps:.0f} avg_tok/s={tps:.0f} "
                f"max_mem_gb={max_mem:.2f}",
                flush=True,
            )
            running = 0.0
            window_steps = 0
            t0 = time.time()

        if is_main(rank) and step % cfg.save_every_steps == 0:
            save_ckpt(Path(cfg.output_dir), model, optimizer, step, {"model": cfg.model.__dict__})

    if is_main(rank):
        save_ckpt(Path(cfg.output_dir), model, optimizer, cfg.max_steps, {"model": cfg.model.__dict__})
        print("done", flush=True)


if __name__ == "__main__":
    main()
