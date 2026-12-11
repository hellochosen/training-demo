from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    # q,k: [B, H, T, D]
    cos = cos.unsqueeze(0).unsqueeze(0).to(dtype=q.dtype)
    sin = sin.unsqueeze(0).unsqueeze(0).to(dtype=q.dtype)
    q = (q * cos) + (_rotate_half(q) * sin)
    k = (k * cos) + (_rotate_half(k) * sin)
    return q, k


def chunked_cross_entropy(logits: torch.Tensor, labels: torch.Tensor, chunk_size: int = 1024) -> torch.Tensor:
    flat_logits = logits.reshape(-1, logits.size(-1))
    flat_labels = labels.reshape(-1)
    total = flat_logits.new_zeros((), dtype=torch.float32)
    for start in range(0, flat_labels.numel(), chunk_size):
        total = total + F.cross_entropy(
            flat_logits[start : start + chunk_size].float(),
            flat_labels[start : start + chunk_size],
            ignore_index=-100,
            reduction="sum",
        )
    denom = (flat_labels != -100).sum().clamp_min(1).to(dtype=torch.float32)
    return total / denom


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        var = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(var + self.eps)
        return (self.weight.float() * x).to(dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_seq_len: int, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int):
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, seq_len: int, device: torch.device):
        if seq_len > self.cos_cached.shape[0]:
            self._build_cache(seq_len)
        return self.cos_cached[:seq_len].to(device), self.sin_cached[:seq_len].to(device)


class Attention(nn.Module):
    """GQA + optional Cross-Layer Attention (CLA) KV reuse every `cla_share_factor` layers."""

    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.n_heads = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.use_qk_norm = cfg.use_qk_norm

        # CLA: odd layers can reuse previous layer KV when share_factor==2
        self.is_kv_owner = (not cfg.use_cla) or (layer_idx % cfg.cla_share_factor == 0)

        self.q_proj = nn.Linear(cfg.hidden_size, self.n_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.hidden_size, bias=False)
        if self.use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
        if self.is_kv_owner:
            self.k_proj = nn.Linear(cfg.hidden_size, self.n_kv * self.head_dim, bias=False)
            self.v_proj = nn.Linear(cfg.hidden_size, self.n_kv * self.head_dim, bias=False)
            if self.use_qk_norm:
                self.k_norm = RMSNorm(self.head_dim)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        shared_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ):
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)

        if self.is_kv_owner:
            k = self.k_proj(x).view(b, t, self.n_kv, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(b, t, self.n_kv, self.head_dim).transpose(1, 2)
            if self.use_qk_norm:
                q = self.q_norm(q)
                k = self.k_norm(k)
            q, k = apply_rope(q, k, cos, sin)
            produced_kv = (k, v)
        elif shared_kv is None:
            raise RuntimeError("CLA reuse layer requires shared key/value states")
        else:
            k, v = shared_kv
            if self.use_qk_norm:
                q = self.q_norm(q)
            # q still needs rope; k already roped from owner layer
            cos_q = cos.unsqueeze(0).unsqueeze(0)
            sin_q = sin.unsqueeze(0).unsqueeze(0)
            cos_q = cos_q.to(dtype=q.dtype)
            sin_q = sin_q.to(dtype=q.dtype)
            q = (q * cos_q) + (_rotate_half(q) * sin_q)
            produced_kv = shared_kv

        attn_dtype = q.dtype
        if k.dtype != attn_dtype:
            k = k.to(dtype=attn_dtype)
        if v.dtype != attn_dtype:
            v = v.to(dtype=attn_dtype)
        use_gqa = self.n_kv != self.n_heads
        if use_gqa and q.device.type == "cpu" and attn_dtype != torch.float32:
            rep = self.n_heads // self.n_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
            use_gqa = False
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=True,
            enable_gqa=use_gqa,
        )
        out = out.transpose(1, 2).contiguous().view(b, t, -1)
        return self.o_proj(out), produced_kv


class MLP(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.gate = nn.Linear(hidden, intermediate, bias=False)
        self.up = nn.Linear(hidden, intermediate, bias=False)
        self.down = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


@dataclass
class MoEOutput:
    hidden: torch.Tensor
    aux_loss: torch.Tensor
    z_loss: torch.Tensor
    load: torch.Tensor


class MixedMLPMoE(nn.Module):
    """1 shared expert + N routed experts, top-1, optional recycle routing."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        m = cfg.moe
        self.num_experts = m.num_experts
        self.topk = m.moe_topk
        self.capacity_factor = m.capacity_factor
        self.recycle = m.recycle_routing

        self.shared = nn.ModuleList(
            [MLP(cfg.hidden_size, cfg.intermediate_size) for _ in range(m.num_shared_expert)]
        )
        self.experts = nn.ModuleList(
            [MLP(cfg.hidden_size, cfg.intermediate_size) for _ in range(m.num_experts)]
        )
        self.router = nn.Linear(cfg.hidden_size, m.num_experts, bias=False)

    def forward(self, x: torch.Tensor) -> MoEOutput:
        b, t, h = x.shape
        flat = x.reshape(-1, h)
        n_tokens = flat.shape[0]

        shared_out = torch.zeros_like(flat)
        for exp in self.shared:
            shared_out = shared_out + exp(flat)

        logits = self.router(flat).float()
        z_loss = logits.pow(2).mean()
        probs = F.softmax(logits, dim=-1, dtype=torch.float32)
        top_v, top_i = torch.topk(probs, k=self.topk, dim=-1)

        # load balance aux (Switch-style)
        tokens_per_expert = F.one_hot(top_i.squeeze(-1), self.num_experts).float().mean(0)
        router_prob_mean = probs.mean(0)
        aux_loss = self.num_experts * (tokens_per_expert * router_prob_mean).sum()

        capacity = max(int(math.ceil(self.capacity_factor * n_tokens / self.num_experts)), 1)
        routed_out = torch.zeros_like(flat)

        scores = top_v[:, 0]
        expert_ids = top_i[:, 0]
        order = torch.argsort(scores, descending=True)
        sorted_experts = expert_ids[order]
        one_hot = F.one_hot(sorted_experts, self.num_experts)
        rank = (one_hot.cumsum(0) * one_hot).sum(-1)
        keep = rank <= capacity
        assignment = torch.full((n_tokens,), -1, device=flat.device, dtype=torch.long)
        assignment[order[keep]] = sorted_experts[keep]

        if self.recycle:
            assigned_now = assignment >= 0
            counts_now = torch.bincount(
                torch.where(assigned_now, assignment, torch.full_like(assignment, self.num_experts)),
                minlength=self.num_experts + 1,
            )[: self.num_experts]
            free = (capacity - counts_now).clamp(min=0)
            overflow_idx = torch.nonzero(assignment < 0, as_tuple=False).squeeze(-1)
            slot_experts = torch.repeat_interleave(
                torch.arange(self.num_experts, device=flat.device),
                free,
            )
            n_fill = min(int(overflow_idx.numel()), int(slot_experts.numel()))
            if n_fill > 0:
                overflow_idx = overflow_idx[torch.randperm(overflow_idx.numel(), device=flat.device)]
                slot_experts = slot_experts[torch.randperm(slot_experts.numel(), device=flat.device)]
                chosen = overflow_idx[:n_fill]
                dest = slot_experts[:n_fill]
                assignment[chosen] = dest
                top_v[chosen, 0] = probs[chosen, dest].to(dtype=top_v.dtype)

        mapped = torch.where(assignment >= 0, assignment, torch.full_like(assignment, self.num_experts))
        expert_counts = torch.bincount(mapped, minlength=self.num_experts + 1)[: self.num_experts]

        for e, expert in enumerate(self.experts):
            is_e = assignment == e
            slot = is_e.to(dtype=torch.long).cumsum(0) - 1
            valid = is_e & (slot >= 0) & (slot < capacity)
            dest = torch.where(valid, slot, torch.full_like(slot, capacity))
            buf = flat.new_zeros(capacity + 1, flat.size(-1))
            buf.index_add_(0, dest, flat)
            expert_out = expert(buf[:capacity])
            picked = expert_out.index_select(0, slot.clamp(0, capacity - 1))
            weight = top_v[:, 0].unsqueeze(-1).to(dtype=picked.dtype)
            contrib = (picked * weight).to(dtype=routed_out.dtype)
            routed_out = routed_out + torch.where(valid.unsqueeze(-1), contrib, torch.zeros_like(contrib))
            routed_out = routed_out + expert_out.reshape(-1)[:1].to(dtype=routed_out.dtype).sum() * 0

        hidden = (shared_out + routed_out).to(dtype=flat.dtype).view(b, t, h)
        load = expert_counts.float() / max(n_tokens, 1)
        return MoEOutput(hidden=hidden, aux_loss=aux_loss, z_loss=z_loss, load=load)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.hidden_size)
        self.attn = Attention(cfg, layer_idx)
        self.ffn_norm = RMSNorm(cfg.hidden_size)
        self.ffn = MixedMLPMoE(cfg)

    def forward(self, x, cos, sin, attn_mask=None, shared_kv=None):
        h, kv = self.attn(self.attn_norm(x), cos, sin, attn_mask, shared_kv)
        x = x + h
        moe_out = self.ffn(self.ffn_norm(x))
        x = x + moe_out.hidden
        return x, kv, moe_out.aux_loss, moe_out.z_loss, moe_out.load


class HunyuanSForCausalLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([TransformerBlock(cfg, i) for i in range(cfg.num_layers)])
        self.norm = RMSNorm(cfg.hidden_size)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.rope = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        # weight tying
        self.lm_head.weight = self.embed.weight
        self._init_weights()

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        own = nn.Module.state_dict(self)
        filtered = {}
        for key, value in state_dict.items():
            if key in own:
                filtered[key] = value
                continue
            parts = key.split(".")
            if (
                len(parts) >= 4
                and parts[0] == "layers"
                and parts[2] == "attn"
                and parts[3] in {"k_proj", "v_proj", "k_norm"}
            ):
                continue
            filtered[key] = value
        return super().load_state_dict(filtered, strict=strict, assign=assign)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def param_groups(self, lr_shared: float, lr_routed_scale: float, weight_decay: float):
        shared, routed, other = [], [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if ".ffn.experts." in name:
                routed.append(p)
            elif ".ffn.shared." in name or ".ffn.router." in name:
                shared.append(p)
            else:
                other.append(p)
        return [
            {"params": other, "lr": lr_shared, "weight_decay": weight_decay, "name": "backbone"},
            {"params": shared, "lr": lr_shared, "weight_decay": weight_decay, "name": "shared_expert"},
            {
                "params": routed,
                "lr": lr_shared * lr_routed_scale,
                "weight_decay": weight_decay,
                "name": "routed_experts",
            },
        ]

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None):
        b, t = input_ids.shape
        x = self.embed(input_ids)
        cos, sin = self.rope(t, x.device)

        aux_losses = []
        z_losses = []
        loads = []
        shared_kv = None
        for i, layer in enumerate(self.layers):
            use_shared = self.cfg.use_cla and (i % self.cfg.cla_share_factor != 0)
            x, kv, aux, z, load = layer(
                x, cos, sin, None, shared_kv if use_shared else None
            )
            if layer.attn.is_kv_owner:
                shared_kv = kv
            aux_losses.append(aux)
            z_losses.append(z)
            loads.append(load)

        x = self.norm(x)
        logits = self.lm_head(x)

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            ce = chunked_cross_entropy(shift_logits, shift_labels)
            aux = torch.stack(aux_losses).float().mean()
            z = torch.stack(z_losses).float().mean()
            coef_a = self.cfg.moe.aux_loss_coef
            coef_z = self.cfg.moe.z_loss_coef
            loss = ce + coef_a * aux + coef_z * z
            return {
                "loss": loss,
                "ce_loss": ce.detach(),
                "aux_loss": aux.detach(),
                "z_loss": z.detach(),
                "expert_load": torch.stack(loads).mean(0).detach(),
            }

        return {"logits": logits}
