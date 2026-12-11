from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class MoEConfig:
    num_experts: int = 8
    num_shared_expert: int = 1
    moe_topk: int = 1
    capacity_factor: float = 1.25
    recycle_routing: bool = True
    aux_loss_coef: float = 0.01
    z_loss_coef: float = 0.001


@dataclass
class ModelConfig:
    hidden_size: int = 1024
    num_layers: int = 20
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    intermediate_size: int = 2816
    vocab_size: int = 128000
    max_seq_len: int = 4096
    use_cla: bool = True
    cla_share_factor: int = 2
    use_qk_norm: bool = True
    rope_theta: float = 10000.0
    moe: MoEConfig = field(default_factory=MoEConfig)

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads


@dataclass
class OptimConfig:
    lr_shared: float = 3.0e-4
    lr_routed_scale: float = 0.31
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    warmup_ratio: float = 0.02
    min_lr_ratio: float = 0.1
    anneal_ratio: float = 0.05
    grad_clip: float = 1.0


@dataclass
class DataConfig:
    train_paths: list[str] = field(default_factory=lambda: ["data/sample/train.jsonl"])
    bin_dir: str | None = None
    mix: dict[str, float] = field(default_factory=dict)
    pack: bool = True
    chat_style_ratio_in_last_5pct: float = 0.4


@dataclass
class TrainConfig:
    tokens: int = 40_000_000_000
    seq_len: int = 4096
    micro_batch_size: int = 2
    grad_accum: int = 8
    dtype: str = "bf16"
    seed: int = 42
    log_every: int = 10
    save_every_steps: int = 500
    max_steps: int | None = None
    output_dir: str = "outputs/s-pretrain"
    tokenizer_path: str = "tokenizer"
    model: ModelConfig = field(default_factory=ModelConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    data: DataConfig = field(default_factory=DataConfig)


def _filter_kwargs(cls: type, raw: dict[str, Any]) -> dict[str, Any]:
    allowed = {f.name for f in fields(cls)}
    return {k: v for k, v in raw.items() if k in allowed}


def load_config(path: str | Path) -> TrainConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    model_raw = dict(raw.get("model") or {})
    moe_raw = dict(model_raw.pop("moe", {}) or {})
    model = ModelConfig(**_filter_kwargs(ModelConfig, model_raw), moe=MoEConfig(**_filter_kwargs(MoEConfig, moe_raw)))

    optim = OptimConfig(**_filter_kwargs(OptimConfig, raw.get("optim") or {}))
    data = DataConfig(**_filter_kwargs(DataConfig, raw.get("data") or {}))
    train_raw = dict(raw.get("train") or {})
    tok = (raw.get("tokenizer") or {}).get("path", "tokenizer")

    cfg = TrainConfig(
        **_filter_kwargs(TrainConfig, train_raw),
        tokenizer_path=tok,
        model=model,
        optim=optim,
        data=data,
    )
    return cfg
