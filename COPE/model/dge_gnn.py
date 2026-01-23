# model/dge_gnn.py
"""
Dual-level Graph Enhancement GNN (DGE-GNN)
Final MSE-safe version with error-aware output gating.

Key design:
- Enhanced adjacency from feature similarity
- Gated residual GNN layers
- 🔑 Error-aware OUTPUT gate to suppress extreme-value amplification
"""

from typing import Optional, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------
# Enhanced adjacency construction
# ---------------------------------------------------------------------
def build_enhanced_adj(
    z: torch.Tensor,
    k: int = 8,
    similarity: str = "cosine",
    threshold: Optional[float] = None,
) -> torch.Tensor:
    """
    Args:
        z: (B, N, D)
    Returns:
        adj: (B, N, N)
    """
    B, N, D = z.shape
    device = z.device

    z_norm = F.normalize(z, p=2, dim=-1)
    sim = torch.matmul(z_norm, z_norm.transpose(-2, -1))  # B N N

    eye = torch.eye(N, device=device).unsqueeze(0)
    sim = sim * (1.0 - eye)

    if threshold is not None:
        adj = (sim > threshold).float() * sim
    else:
        k_eff = min(max(0, k), N - 1)
        if k_eff <= 0:
            adj = sim
        else:
            topk_vals, topk_idx = torch.topk(sim, k=k_eff, dim=-1)
            adj = torch.zeros_like(sim)
            b_idx = torch.arange(B, device=device).view(B, 1, 1).expand(-1, N, k_eff)
            n_idx = torch.arange(N, device=device).view(1, N, 1).expand(B, -1, k_eff)
            adj[b_idx, n_idx, topk_idx] = topk_vals

    adj = 0.5 * (adj + adj.transpose(-2, -1))
    adj = torch.sigmoid(adj * 5.0)
    adj = adj * (1.0 - eye)

    return adj


# ---------------------------------------------------------------------
# Basic GNN layer with gated residual
# ---------------------------------------------------------------------
class SimpleGNNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)
        self.update = nn.Linear(in_dim + out_dim, out_dim)
        self.res_proj = nn.Linear(in_dim, out_dim)
        self.gate_layer = nn.Linear(out_dim, out_dim)
        self.act = nn.Tanh()

    def forward(self, x: torch.Tensor, adj: Optional[torch.Tensor]) -> torch.Tensor:
        if adj is None:
            m = x
        else:
            m = torch.matmul(adj, x)

        m_proj = self.fc(m)
        out = self.act(self.update(torch.cat([m_proj, x], dim=-1)))

        x_proj = self.res_proj(x)
        gate = torch.sigmoid(self.gate_layer(m_proj))

        return gate * out + (1.0 - gate) * x_proj


# ---------------------------------------------------------------------
# DGE-GNN with ERROR-AWARE OUTPUT GATE (MSE-critical)
# ---------------------------------------------------------------------
class DGEGNN(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dims: List[int] = [64, 64],
        use_enhanced_topo: bool = True,
        topo_k: int = 8,
        topo_threshold: Optional[float] = None,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.use_enhanced_topo = use_enhanced_topo
        self.topo_k = topo_k
        self.topo_threshold = topo_threshold
        self.dropout = nn.Dropout(dropout)

        dims = [in_dim] + hidden_dims
        self.layers = nn.ModuleList(
            [SimpleGNNLayer(dims[i], dims[i + 1]) for i in range(len(hidden_dims))]
        )

        # blend original vs enhanced adjacency
        self.alpha_param = nn.Parameter(torch.tensor(0.5))

        #  ERROR-AWARE OUTPUT GATE
        # input = [x, |x|]  → suppress large-magnitude unstable corrections
        d = hidden_dims[-1]
        self.out_gate = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.Sigmoid()
        )

        # conservative init: DGE off by default
        nn.init.constant_(self.out_gate[0].bias, -2.0)

    def forward(
        self,
        node_feats: torch.Tensor,
        orig_adj: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:

        enhanced_adj = None
        if self.use_enhanced_topo:
            enhanced_adj = build_enhanced_adj(
                node_feats,
                k=self.topo_k,
                threshold=self.topo_threshold,
            )

        if orig_adj is None and enhanced_adj is None:
            adj = None
        elif orig_adj is None:
            adj = enhanced_adj
        elif enhanced_adj is None:
            adj = orig_adj
        else:
            alpha = torch.sigmoid(self.alpha_param)
            adj = alpha * orig_adj + (1.0 - alpha) * enhanced_adj

        x = node_feats
        for layer in self.layers:
            x = layer(x, adj)
            x = self.dropout(x)

        #  Error-aware output gating
        gate = self.out_gate(torch.cat([x, torch.abs(x)], dim=-1))
        x = gate * x

        return x, adj