
"""
COPE (High-performance version)
-----------------------------------
Integration of:
  - AOPS (Adaptive Overlapping Patch Segmentation)
  - DGE-GNN (Dual Graph Enhancement GNN)
with stable GRU encoder and enhanced node projection.

This version automatically accepts inputs of shape:
  - [B, T, D] (standard)
  - [B, P, L, D] (patch mode from collate_fn) -> flattened to [B, P*L, D]
  - [B, 1, T, D] (single patch dim) -> flattened to [B, T, D]
  - [B, D] -> expanded to [B, 1, D]
so it is robust when using patch collate functions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.aops import AOPSConfig, compute_curvature, adaptive_segment, PatchFusion
from model.dge_gnn import DGEGNN


# ===================== Encoder =====================

class SimpleODEEncoder(nn.Module):
    """
    Dual-layer GRU encoder with LayerNorm for temporal feature extraction.
    """
    def __init__(self, input_dim, hidden_dim, num_layers=2, dropout=0.1):
        super().__init__()
        self.gru = nn.GRU(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.fc = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x, mask=None):
        """
        x: (B, T, D_in)
        returns: (B, T, hidden_dim)
        """
        out, _ = self.gru(x)
        z = torch.tanh(self.fc(out))
        return self.norm(z)


# ===================== Main Model =====================

class COPE(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.device = getattr(args, "device", "cpu")

        # dims
        self.input_dim = getattr(args, "input_dim", getattr(args, "ndim", 1))
        self.hidden_dim = getattr(args, "hidden_dim", getattr(args, "hid_dim", 128))
        self.output_dim = getattr(args, "output_dim", 1)

        # module flags
        self.use_aops = getattr(args, "use_aops", False)
        self.use_dge = getattr(args, "use_dge", False)

        # ===================== Encoder =====================
        self.encoder = SimpleODEEncoder(
            self.input_dim,
            self.hidden_dim,
            num_layers=2,
            dropout=0.1
        )

        # ===================== AOPS =====================
        if self.use_aops:
            self.aops_cfg = AOPSConfig(
                min_patch_len=getattr(args, "min_patch_len", 4),
                max_patch_len=getattr(args, "max_patch_len", 64),
                curvature_threshold=getattr(args, "curvature_threshold", 0.01),
                fusion_method=getattr(args, "fusion_method", "attention"),
                device=self.device
            )
            self.fuser = PatchFusion(self.hidden_dim, method=self.aops_cfg.fusion_method)
        else:
            self.aops_cfg = None
            self.fuser = None
            self.patch_size = getattr(args, "patch_size", 24)
            self.stride = getattr(args, "stride", 24)

        # ===================== Node projection =====================
        self.node_proj = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(self.hidden_dim)
        )

        # ===================== DGE-GNN =====================
        if self.use_dge:
            # keep a safe lower-bound for halved dims, but ensure consistency with pred_head
            h_half = max(self.hidden_dim // 2, 16)
            self.dge = DGEGNN(
                in_dim=self.hidden_dim,
                hidden_dims=[self.hidden_dim, h_half, h_half],
                use_enhanced_topo=True,
                topo_k=getattr(args, "topo_k", 8),
                dropout=0.1
            )
        else:
            self.mlp = nn.Sequential(
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.ReLU(),
                nn.Linear(self.hidden_dim, self.hidden_dim)
            )

        # ===================== Prediction head =====================
        pred_in_dim = (max(self.hidden_dim // 2, 16)) if self.use_dge else self.hidden_dim
        self.pred_head = nn.Sequential(
            nn.Linear(pred_in_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.hidden_dim, self.output_dim)
        )

    # ===================== Patching (Fixed / AOPS) =====================

    def _fixed_patching(self, z, patch_size, stride):
        """
        Sliding-window patching with mean pooling.
        z: (B, T, H)
        returns: node_feats (B, N_max, H), node_counts list
        """
        B, T, H = z.shape
        all_nodes, node_counts = [], []
        for b in range(B):
            b_nodes, s = [], 0
            while s < T:
                e = min(T, s + patch_size)
                seg = z[b, s:e, :].mean(dim=0)
                b_nodes.append(seg)
                if e == T:
                    break
                s += int(stride)
            if len(b_nodes) == 0:
                b_nodes = [z[b].mean(dim=0)]
            all_nodes.append(torch.stack(b_nodes, dim=0))  # N_b x H
            node_counts.append(len(b_nodes))

        maxN = max(node_counts)
        node_feats = torch.zeros(B, maxN, H, device=z.device, dtype=z.dtype)
        for b in range(B):
            node_feats[b, : all_nodes[b].shape[0]] = all_nodes[b]
        return node_feats, node_counts

    def _aops_patching(self, z):
        """
        Adaptive patch segmentation via curvature.
        z: (B, T, H)
        returns: node_feats (B, N_max, H), node_counts list
        """
        B, T, H = z.shape
        curv = compute_curvature(z)  # B x T
        segs = adaptive_segment(curv, self.aops_cfg)
        all_nodes, node_counts = [], []

        for b in range(B):
            patches = segs[b]
            nodes = []
            if len(patches) == 0:
                nodes.append(z[b].mean(dim=0))
            else:
                for (s, e) in patches:
                    s, e = int(max(0, s)), int(min(T, e))
                    if e <= s:
                        continue
                    pooled = z[b, s:e, :].mean(dim=0)
                    nodes.append(pooled)
            if len(nodes) == 0:
                nodes = [z[b].mean(dim=0)]
            all_nodes.append(torch.stack(nodes, dim=0))
            node_counts.append(len(nodes))

        maxN = max(node_counts)
        node_feats = torch.zeros(B, maxN, H, device=z.device, dtype=z.dtype)
        for b in range(B):
            node_feats[b, : all_nodes[b].shape[0]] = all_nodes[b]
        return node_feats, node_counts

    # ===================== Forward =====================

    def forward(self, x, mask=None, orig_adj=None):
        """
        Accepts x of shapes:
          - [B, T, D]
          - [B, P, L, D] -> flattened to [B, P*L, D]
          - [B, 1, T, D] -> flattened to [B, T, D]
          - [B, D] -> [B, 1, D]
        Returns:
            dict(pred, node_feats, adj)
        """

        # ----------------- input normalization/reshaping -----------------
        if not torch.is_tensor(x):
            raise ValueError("Input x must be a torch tensor")

        # handle 4D input from patch collate: [B, P, L, D] -> [B, P*L, D]
        if x.dim() == 4:
            B, P, L, D = x.shape
            # if P == 1 we can squeeze
            if P == 1:
                x = x.squeeze(1)  # becomes [B, L, D]
            else:
                # merge patch/time axis
                x = x.reshape(B, P * L, D)

        # handle 2D input [B, D]
        if x.dim() == 2:
            x = x.unsqueeze(1)  # [B, 1, D]

        # now expect 3D
        if x.dim() != 3:
            raise ValueError(f"Unsupported input dimension: {x.dim()}, expected 3 after preprocessing")

        B, T, D = x.shape
        device = x.device

        # ----------------- encode temporal dynamics -----------------
        z = self.encoder(x, mask)  # B x T x H

        # ----------------- patching -----------------
        if self.use_aops:
            node_feats, node_counts = self._aops_patching(z)
        else:
            node_feats, node_counts = self._fixed_patching(z, int(self.patch_size), int(self.stride))

        # ----------------- node projection -----------------
        node_feats = self.node_proj(node_feats)  # B x N x H

        # ----------------- adjacency / orig_adj handling -----------------
        adj_to_pass = None
        if orig_adj is not None:
            # accept orig_adj only when shapes match (B,N,N)
            if orig_adj.dim() == 3 and orig_adj.shape[0] == B and orig_adj.shape[1] == node_feats.shape[1] and orig_adj.shape[2] == node_feats.shape[1]:
                adj_to_pass = orig_adj.to(device)
            else:
                # ignore mismatched orig_adj
                adj_to_pass = None

        # ----------------- GNN / MLP -----------------
        if self.use_dge:
            g_out, adj = self.dge(node_feats, adj_to_pass)
            preds = self.pred_head(g_out)
        else:
            mlp_out = self.mlp(node_feats)
            preds = self.pred_head(mlp_out)
            adj = None

        return {
            "pred": preds,           # B x N x output_dim
            "node_feats": node_feats,
            "adj": adj
        }