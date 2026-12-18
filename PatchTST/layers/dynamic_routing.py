import torch
from torch import nn
import torch.nn.functional as F


class CurvatureGuidedRouter(nn.Module):
    """Eq. (6)-(7): prototype routing with a straight-through hard gate."""
    def __init__(self, d_model, d_k, num_prototypes=8, temperature=1.0, gamma_init=1.0):
        super().__init__()
        self.num_prototypes = int(num_prototypes)
        self.temperature = float(temperature)
        self.raw_proj = nn.Linear(d_model, d_k)
        self.curv_proj = nn.Linear(4, d_k)
        self.route_to_model = nn.Linear(d_k, d_model)
        self.library = nn.Parameter(torch.randn(num_prototypes, d_k) * (d_k ** -0.5))
        self.raw_gamma = nn.Parameter(torch.tensor(float(gamma_init)).log().exp().log())
        self.last_route = None

    def forward(self, var_tokens, var_valid, curvature, training=None):
        # var_tokens [B,P,V,D], curvature [B,T] or [B,T,V]
        b, p, v, d = var_tokens.shape
        valid = var_valid.float()
        denom = valid.sum(dim=1).clamp_min(1.0).unsqueeze(-1)
        h = (var_tokens * valid.unsqueeze(-1)).sum(dim=1) / denom
        if curvature.dim() == 2:
            c = curvature.unsqueeze(-1).expand(-1, -1, v)
        else:
            c = curvature
        c_valid = c * c.new_tensor(1.0)
        stats = torch.stack([c_valid.mean(1), c_valid.std(1, unbiased=False), c_valid.max(1).values,
                             c_valid.diff(dim=1).abs().mean(1) if c_valid.size(1) > 1 else c_valid[:, 0]], dim=-1)
        logits = (self.raw_proj(h) + F.softplus(self.raw_gamma).clamp_max(100.0) * self.curv_proj(stats)) @ self.library.t()
        soft = F.softmax(logits / max(self.temperature, 1e-4), dim=-1)
        if training is None:
            training = self.training
        if training:
            hard = F.gumbel_softmax(logits, tau=max(self.temperature, 1e-4), hard=True, dim=-1)
        else:
            hard = F.one_hot(soft.argmax(-1), self.num_prototypes).to(soft.dtype)
        route = hard + soft - soft.detach()
        self.last_route = soft
        group = route.argmax(-1)
        same = group.unsqueeze(-1).eq(group.unsqueeze(-2))
        return route, same, logits, self.route_to_model(route @ self.library)
