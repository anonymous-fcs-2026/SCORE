# model/aops.py
"""
Adaptive ODE-based Patch Segmentation (AOPS) - improved implementation

Provides:
- compute_curvature(z): torch -> (B, T) curvature estimates (no inplace .numpy())
- adaptive_segment(curv, cfg): returns list-of-list of (start, end) ints per batch
    (internally uses .detach().cpu().numpy() for Python-level segmentation logic)
- PatchFusion(nn.Module): fuse variable-length patch sequences into a fixed
    time-aligned representation using attention / conv / mean strategies.

Design choices:
- Keep curvature computation in torch for efficiency and possible GPU usage.
- Do segmentation in CPU/Python for simplicity and robustness; ensure safe .detach().
- PatchFusion uses batched torch operations, pads to max length and masks properly.
"""

from typing import List, Tuple, Optional
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class AOPSConfig:
    def __init__(self,
                 min_patch_len: int = 4,
                 max_patch_len: int = 64,
                 curvature_threshold: float = 0.01,
                 max_merge_gap: int = 2,
                 fusion_method: str = "attention",
                 device: str = "cpu"):
        self.min_patch_len = int(min_patch_len)
        self.max_patch_len = int(max_patch_len)
        self.curvature_threshold = float(curvature_threshold)
        self.max_merge_gap = int(max_merge_gap)
        self.fusion_method = fusion_method
        self.device = device


def compute_curvature(z: torch.Tensor) -> torch.Tensor:
    """
    Compute discrete curvature approximation for latent trajectory z.

    Args:
        z: Tensor (B, T, D)
    Returns:
        curvature: Tensor (B, T) non-negative values (L2 norm of second difference)
    """
    if z.dim() != 3:
        raise ValueError("z must be shape (B, T, D)")

    # pad endpoints by repeating edge values
    z0 = z[:, 0:1, :]
    zT = z[:, -1:, :]
    z_left = torch.cat([z0, z[:, :-1, :]], dim=1)
    z_right = torch.cat([z[:, 1:, :], zT], dim=1)

    second_diff = z_right - 2.0 * z + z_left  # B x T x D
    curvature = torch.norm(second_diff, p=2, dim=-1)  # B x T

    # curvature is non-negative; return as same dtype/device as input
    return curvature


def adaptive_segment(curv: torch.Tensor, cfg: AOPSConfig,
                     min_len: Optional[int] = None,
                     max_len: Optional[int] = None) -> List[List[Tuple[int, int]]]:
    """
    Greedy adaptive segmentation based on curvature.

    Args:
        curv: Tensor (B, T)
        cfg: AOPSConfig with thresholds and min/max lengths
        min_len, max_len: optional overrides

    Returns:
        List[ per-batch list of (start, end) ] where end is exclusive.
    """
    if curv.dim() != 2:
        raise ValueError("curv must be (B, T)")

    B, T = curv.shape
    min_len = int(cfg.min_patch_len if min_len is None else min_len)
    max_len = int(cfg.max_patch_len if max_len is None else max_len)
    threshold = float(cfg.curvature_threshold)

    # Convert to numpy safely (detach to avoid .numpy() on grad tensors)
    curv_np = curv.detach().cpu().numpy()

    all_segments: List[List[Tuple[int, int]]] = []
    for b in range(B):
        c = curv_np[b]  # shape (T,)

        patches: List[Tuple[int, int]] = []
        s = 0
        # Greedy: grow window until mean curvature >= threshold or hit max_len
        while s < T:
            # compute upper bound for this patch
            e_max = min(T, s + max_len)
            cut = None
            # try candidate end positions from s+min_len to e_max (inclusive)
            start_candidate = s + min_len
            if start_candidate > e_max:
                # can't satisfy min_len -> just take remainder
                patches.append((s, T))
                break

            # iterate to find earliest t where mean(curv[s:t]) >= threshold
            # use numpy mean (fast on small vectors)
            found = False
            # To avoid O(T^2) worst-case on extremely long sequences, step by small stride for large windows
            # but here T is small (like 24~48) so we can check every t
            for t in range(start_candidate, e_max + 1):
                if np.mean(c[s:t]) >= threshold:
                    cut = t
                    found = True
                    break
            if found:
                patches.append((s, cut))
                s = cut
            else:
                # no cut found inside [s+min_len, e_max]; decide:
                if T - s <= max_len:
                    # remainder fits -> finish
                    patches.append((s, T))
                    break
                else:
                    # take minimal step to allow further splitting
                    patches.append((s, s + min_len))
                    s = s + min_len

        # merge extremely short patches with neighbors if necessary
        merged: List[List[int]] = []
        for (a, b_end) in patches:
            if not merged:
                merged.append([a, b_end])
            else:
                prev = merged[-1]
                prev_len = prev[1] - prev[0]
                cur_len = b_end - a
                # if both prev and current are very short, merge them
                if cur_len <= cfg.max_merge_gap or prev_len <= cfg.max_merge_gap:
                    prev[1] = b_end
                else:
                    merged.append([a, b_end])

        # convert to list of tuples ints
        final = [(int(x[0]), int(x[1])) for x in merged if x[1] > x[0]]
        if len(final) == 0:
            final = [(0, T)]
        all_segments.append(final)

    return all_segments


class PatchFusion(nn.Module):
    """
    Fuse a list of per-patch sequences into a unified time-axis representation.

    x_list: list of (B, L_i, D)
    Returns: (B, L_out, D_out)
    - For 'attention': performs single-head self-attention across padded sequence (patches concatenated).
      Returns pooled sequence of length Lmax (conservative).
    - For 'conv': uses 1D conv across concatenated time to produce Lmax output then average across patch axis.
    - For 'mean': mean pooling across patches then expand to (B, 1, D)
    """

    def __init__(self, input_dim: int, hidden_dim: Optional[int] = None, method: str = "attention"):
        super().__init__()
        self.method = method
        self.input_dim = input_dim
        self.hidden_dim = input_dim if hidden_dim is None else hidden_dim
        if method == "attention":
            self.q = nn.Linear(input_dim, self.hidden_dim)
            self.k = nn.Linear(input_dim, self.hidden_dim)
            self.v = nn.Linear(input_dim, self.hidden_dim)
            self.scale = math.sqrt(max(1, self.hidden_dim))
        elif method == "conv":
            # conv operates on D=input_dim, kernel over time
            # use groups=1 standard conv
            self.conv = nn.Conv1d(input_dim, input_dim, kernel_size=3, padding=1)
        else:
            # mean pooling -> no params
            pass

    def forward(self, x_list: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
          x_list: list of tensors [(B, L1, D), (B, L2, D), ...]
        Returns:
          fused: (B, L_out, D_out)
        """
        if not isinstance(x_list, (list, tuple)):
            raise ValueError("x_list must be a list of tensors")

        if len(x_list) == 0:
            raise ValueError("x_list is empty")

        # if only one patch sequence, return as-is
        if len(x_list) == 1:
            return x_list[0]

        # get B, D
        B = x_list[0].shape[0]
        D = x_list[0].shape[-1]
        Lmax = max([x.shape[1] for x in x_list])

        # pad sequences to Lmax and build mask
        padded = []
        mask = []
        for x in x_list:
            L = x.shape[1]
            if L < Lmax:
                pad = x.new_zeros(B, Lmax - L, D)
                px = torch.cat([x, pad], dim=1)
                m = torch.cat([x.new_ones(B, L), x.new_zeros(B, Lmax - L)], dim=1)
            else:
                px = x
                m = x.new_ones(B, Lmax)
            padded.append(px)
            mask.append(m)

        # shape: P patches
        P = len(padded)
        stacked = torch.stack(padded, dim=1)  # B x P x Lmax x D
        mask = torch.stack(mask, dim=1)  # B x P x Lmax

        # flatten patch and time axes to produce a single sequence (conservative)
        seq = stacked.view(B, P * Lmax, D)   # B x S x D
        seq_mask = mask.view(B, P * Lmax)    # B x S

        if self.method == "attention":
            Q = self.q(seq)  # B x S x H
            K = self.k(seq)
            V = self.v(seq)
            attn_logits = torch.matmul(Q, K.transpose(-2, -1)) / (self.scale + 1e-8)  # BxSxS

            # mask: seq_mask (B, S) -> mask matrix B x S x S
            # masked positions should be -inf before softmax
            seq_mask_2d = seq_mask.unsqueeze(1) * seq_mask.unsqueeze(2)  # B x S x S
            attn_logits = attn_logits.masked_fill(seq_mask_2d == 0, float("-1e9"))
            attn = torch.softmax(attn_logits, dim=-1)  # B x S x S

            out = torch.matmul(attn, V)  # B x S x H

            # reshape back to B x P x Lmax x H and average across patches -> B x Lmax x H
            out = out.view(B, P, Lmax, -1).mean(dim=1)  # B x Lmax x H
            return out

        elif self.method == "conv":
            # treat concatenated sequence as time axis for conv
            conv_in = seq.transpose(1, 2)  # B x D x S
            conv_out = self.conv(conv_in).transpose(1, 2)  # B x S x D
            # reshape to B x P x Lmax x D and average across patches -> B x Lmax x D
            out = conv_out.view(B, P, Lmax, D).mean(dim=1)
            return out

        else:
            # mean pooling across patches -> produce single time step (B x 1 x D)
            pooled = []
            for x in x_list:
                pooled.append(x.mean(dim=1))  # B x D
            stacked_pooled = torch.stack(pooled, dim=1)  # B x P x D
            mean_pooled = stacked_pooled.mean(dim=1)  # B x D
            return mean_pooled.unsqueeze(1)


# Simple test when run as script
if __name__ == "__main__":
    # quick sanity checks
    B, T, D = 2, 16, 8
    z = torch.randn(B, T, D, requires_grad=False)
    curv = compute_curvature(z)
    cfg = AOPSConfig(min_patch_len=3, max_patch_len=6, curvature_threshold=0.2, max_merge_gap=1)
    segs = adaptive_segment(curv, cfg)
    print("curv.shape:", curv.shape)
    print("segs:", segs)

    # fusion test
    pf = PatchFusion(D, method="attention")
    x1 = torch.randn(B, 4, D)
    x2 = torch.randn(B, 6, D)
    out = pf([x1, x2])
    print("fusion out shape:", out.shape)