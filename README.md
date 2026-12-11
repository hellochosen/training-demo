# Hunyuan-S Pretrain

From-scratch **S-tier** MoE language model inspired by
[Hunyuan-Large](https://arxiv.org/pdf/2411.02265) /
[Tencent-Hunyuan-Large](https://github.com/Tencent-Hunyuan/Tencent-Hunyuan-Large).

Not MiniMind. Not a 389B replica. Target: bilingual (ZH/EN) simple QA after
~40B pretrain tokens + light SFT.

## Layout

```text
configs/s.yaml          # full S config
configs/s_smoke.yaml    # tiny smoke config
train/pretrain.py       # torchrun entry (DDP + expert LR groups)
src/hunyuan_s/          # model / data / config
ds_configs/zero2.json   # DeepSpeed ZeRO-2 (optional later)
scripts/                # 4-GPU / nerdctl / smoke
data/sample/            # tiny bilingual QA sample
tokenizer/              # plug Hunyuan or HF tokenizer here
```

## Model features (paper-aligned)

- 1 shared expert + N routed experts, top-1 routing
- Recycle routing when an expert hits capacity (no hard drop)
- GQA + CLA every 2 layers (KV reuse)
- QK-Norm, RoPE, SwiGLU MLP experts
- Separate LR for routed experts (`lr_routed_scale=0.31`)

## Quick smoke (1 process)

```bash
pip install -r requirements.txt
bash scripts/smoke_1gpu.sh
# or:
PYTHONPATH=src python train/pretrain.py --config configs/s_smoke.yaml --max_steps 20
```

## 4-GPU pretrain (host or container)

```bash
# inside training env / container
export MASTER_PORT=29501   # avoid conflict if others use 29500
export NPROC=4
bash scripts/run_pretrain_4gpu.sh
```

Smoke with real S width but few steps:

```bash
MAX_STEPS=50 NPROC=4 bash scripts/run_pretrain_4gpu.sh
```

### nerdctl on offline GPU node

Build/load image (PyTorch 2.8 + CUDA 12.8 recommended for B200), then:

```bash
HOST_DIR=/path/to/this/repo IMAGE=hunyuan-s-pretrain:cu128 \
  GPUS='"device=0,1,2,3"' bash scripts/nerdctl_run.sh
# inside container:
bash scripts/run_pretrain_4gpu.sh
```

## Scale-up

| GPUs | change |
|------|--------|
| 4 | default `micro_batch=2`, `grad_accum=8` |
| 8 | `NPROC=8`; halve `grad_accum` to keep similar global batch, or keep it |
| multi-node | torchrun / deepspeed hostfile; same `configs/s.yaml` |

## Before the 40B run

1. Replace `tokenizer/` with Hunyuan / bilingual 128K tokenizer.
2. Point `data.train_paths` at real ZH/EN shards (see `docs/data-format.md`).
3. Confirm expert load logs stay balanced; recycle should keep drop≈0.
4. After pretrain: short chat SFT on messages JSONL, then evaluate simple QA.

## Cite

Hunyuan-Large technical report: https://arxiv.org/pdf/2411.02265
