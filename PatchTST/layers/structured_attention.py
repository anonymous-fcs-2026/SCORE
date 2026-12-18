import math
from typing import Optional, Tuple

import torch
from torch import nn
from torch import Tensor


__all__ = [
    "apply_attention_mask",
    "HardMaskedSelfAttention",
    "HardMaskedCrossAttention",
    "HardMaskedEncoderLayer",
    "HardMaskedCrossAttentionBlock",
]


def _mask_fill_value(scores: Tensor) -> float:
    if scores.dtype in (torch.float16, torch.bfloat16):
        return -1e4
    return torch.finfo(scores.dtype).min


def _expand_attention_mask(attn_mask: Tensor, scores: Tensor) -> Tensor:
    """Expand [Q,K], [B,Q,K], or [B,H,Q,K] masks to score layout."""

    if attn_mask.dim() == 2:
        return attn_mask.unsqueeze(0).unsqueeze(0)
    if attn_mask.dim() == 3:
        return attn_mask.unsqueeze(1)
    if attn_mask.dim() == 4:
        return attn_mask
    raise ValueError("attn_mask must have shape [Q,K], [B,Q,K], or [B,H,Q,K].")


def apply_attention_mask(scores: Tensor, attn_mask: Optional[Tensor] = None) -> Tuple[Tensor, Optional[Tensor]]:
    """Apply a boolean or additive mask to attention scores.

    Boolean masks use True for blocked edges. Additive masks are added
    directly to scores. The returned boolean mask is used after softmax to
    zero blocked entries and avoid NaNs for fully masked rows.
    """

    bool_mask = None
    if attn_mask is None:
        return scores, bool_mask

    expanded = _expand_attention_mask(attn_mask.to(scores.device), scores)
    if expanded.dtype == torch.bool:
        bool_mask = expanded
        scores = scores.masked_fill(bool_mask, _mask_fill_value(scores))
    else:
        scores = scores + expanded.to(dtype=scores.dtype)
    return scores, bool_mask


def _apply_key_padding_mask(scores: Tensor, key_padding_mask: Optional[Tensor]) -> Tuple[Tensor, Optional[Tensor]]:
    if key_padding_mask is None:
        return scores, None
    mask = key_padding_mask.to(device=scores.device, dtype=torch.bool).unsqueeze(1).unsqueeze(2)
    scores = scores.masked_fill(mask, _mask_fill_value(scores))
    return scores, mask


def _safe_softmax(scores: Tensor, blocked_mask: Optional[Tensor], dim: int = -1) -> Tensor:
    weights = torch.softmax(scores, dim=dim)
    if blocked_mask is not None:
        weights = weights.masked_fill(blocked_mask, 0.0)
        denom = weights.sum(dim=dim, keepdim=True).clamp_min(1e-6)
        weights = weights / denom
    return weights


class _BaseHardMaskedAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_k: Optional[int] = None,
        d_v: Optional[int] = None,
        attn_dropout: float = 0.0,
        proj_dropout: float = 0.0,
        qkv_bias: bool = True,
    ):
        super().__init__()
        if d_model % n_heads != 0 and d_k is None:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads if d_k is None else d_k
        self.d_v = d_model // n_heads if d_v is None else d_v

        self.W_Q = nn.Linear(d_model, self.d_k * n_heads, bias=qkv_bias)
        self.W_K = nn.Linear(d_model, self.d_k * n_heads, bias=qkv_bias)
        self.W_V = nn.Linear(d_model, self.d_v * n_heads, bias=qkv_bias)
        self.attn_dropout = nn.Dropout(attn_dropout)
        self.to_out = nn.Sequential(
            nn.Linear(self.d_v * n_heads, d_model),
            nn.Dropout(proj_dropout),
        )

    def _shape_q(self, x: Tensor) -> Tensor:
        batch_size = x.size(0)
        return self.W_Q(x).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)

    def _shape_k(self, x: Tensor) -> Tensor:
        batch_size = x.size(0)
        return self.W_K(x).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)

    def _shape_v(self, x: Tensor) -> Tensor:
        batch_size = x.size(0)
        return self.W_V(x).view(batch_size, -1, self.n_heads, self.d_v).transpose(1, 2)

    def _attention(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attn_mask: Optional[Tensor] = None,
        key_padding_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        q = self._shape_q(query)
        k = self._shape_k(key)
        v = self._shape_v(value)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)

        scores, mask_from_attn = apply_attention_mask(scores, attn_mask)
        scores, mask_from_padding = _apply_key_padding_mask(scores, key_padding_mask)

        blocked_mask = None
        if mask_from_attn is not None and mask_from_padding is not None:
            blocked_mask = mask_from_attn | mask_from_padding
        elif mask_from_attn is not None:
            blocked_mask = mask_from_attn
        elif mask_from_padding is not None:
            blocked_mask = mask_from_padding

        attn = _safe_softmax(scores, blocked_mask, dim=-1)
        attn = self.attn_dropout(attn)
        output = torch.matmul(attn, v)

        output = output.transpose(1, 2).contiguous()
        output = output.view(output.size(0), output.size(1), self.n_heads * self.d_v)
        output = self.to_out(output)
        return output, attn


class HardMaskedSelfAttention(_BaseHardMaskedAttention):
    """Multi-head self-attention with pre-softmax hard masks."""

    def forward(
        self,
        x: Tensor,
        attn_mask: Optional[Tensor] = None,
        key_padding_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        return self._attention(
            query=x,
            key=x,
            value=x,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
        )


class HardMaskedCrossAttention(_BaseHardMaskedAttention):
    """Multi-head cross-attention with pre-softmax hard masks."""

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Optional[Tensor] = None,
        attn_mask: Optional[Tensor] = None,
        key_padding_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        if value is None:
            value = key
        return self._attention(
            query=query,
            key=key,
            value=value,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
        )


class HardMaskedEncoderLayer(nn.Module):
    """Transformer encoder layer that accepts a hard attention mask."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        attn_dropout: float = 0.0,
        activation: str = "gelu",
        pre_norm: bool = False,
    ):
        super().__init__()
        self.self_attn = HardMaskedSelfAttention(
            d_model=d_model,
            n_heads=n_heads,
            attn_dropout=attn_dropout,
            proj_dropout=dropout,
        )
        self.dropout_attn = nn.Dropout(dropout)
        self.norm_attn = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU() if activation.lower() == "gelu" else nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.dropout_ffn = nn.Dropout(dropout)
        self.norm_ffn = nn.LayerNorm(d_model)
        self.pre_norm = pre_norm

    def forward(
        self,
        src: Tensor,
        attn_mask: Optional[Tensor] = None,
        key_padding_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        attn_input = self.norm_attn(src) if self.pre_norm else src
        src2, attn = self.self_attn(
            attn_input,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
        )
        src = src + self.dropout_attn(src2)
        if not self.pre_norm:
            src = self.norm_attn(src)

        ff_input = self.norm_ffn(src) if self.pre_norm else src
        src2 = self.ff(ff_input)
        src = src + self.dropout_ffn(src2)
        if not self.pre_norm:
            src = self.norm_ffn(src)
        return src, attn


class HardMaskedCrossAttentionBlock(nn.Module):
    """Cross-attention block for coarse-to-refine decoding."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        attn_dropout: float = 0.0,
        activation: str = "gelu",
        pre_norm: bool = False,
    ):
        super().__init__()
        self.cross_attn = HardMaskedCrossAttention(
            d_model=d_model,
            n_heads=n_heads,
            attn_dropout=attn_dropout,
            proj_dropout=dropout,
        )
        self.dropout_attn = nn.Dropout(dropout)
        self.norm_attn = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU() if activation.lower() == "gelu" else nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.dropout_ffn = nn.Dropout(dropout)
        self.norm_ffn = nn.LayerNorm(d_model)
        self.pre_norm = pre_norm

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Optional[Tensor] = None,
        attn_mask: Optional[Tensor] = None,
        key_padding_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        attn_input = self.norm_attn(query) if self.pre_norm else query
        ctx, attn = self.cross_attn(
            attn_input,
            key=key,
            value=value,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
        )
        query = query + self.dropout_attn(ctx)
        if not self.pre_norm:
            query = self.norm_attn(query)

        ff_input = self.norm_ffn(query) if self.pre_norm else query
        out = self.ff(ff_input)
        query = query + self.dropout_ffn(out)
        if not self.pre_norm:
            query = self.norm_ffn(query)
        return query, attn
