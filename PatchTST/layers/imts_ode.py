import math

import torch
from torch import nn
import torch.nn.functional as F


try:
    from torchdiffeq import odeint as torchdiffeq_odeint
except ImportError:
    torchdiffeq_odeint = None


def _safe_diff(x):
    if x.size(0) <= 1:
        return x.new_zeros((0,) + x.shape[1:])
    return x[1:] - x[:-1]


class ObservationEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim * 2 + 1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, values, mask, delta_t):
        masked_values = values * mask
        features = torch.cat([masked_values, mask, delta_t.unsqueeze(-1)], dim=-1)
        return self.net(features)


class VariableObservationEncoder(nn.Module):
    """Encodes each observed variable independently: [B,T,V] -> [B,T,V,H]."""
    def __init__(self, num_variables, hidden_dim):
        super().__init__()
        self.value = nn.Linear(3, hidden_dim)
        self.variable = nn.Embedding(num_variables, hidden_dim)
        self.out = nn.Sequential(nn.GELU(), nn.Linear(hidden_dim, hidden_dim))

    def forward(self, values, mask, delta_t):
        b, t, v = values.shape
        x = torch.stack([values * mask, mask, delta_t.unsqueeze(-1).expand(-1, -1, v)], dim=-1)
        ids = torch.arange(v, device=values.device)
        return self.out(self.value(x) + self.variable(ids)[None, None])


class ODEFunc(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        first = nn.Linear(hidden_dim, hidden_dim)
        second = nn.Linear(hidden_dim, hidden_dim)
        self.net = nn.Sequential(
            nn.utils.spectral_norm(first),
            nn.Tanh(),
            nn.utils.spectral_norm(second),
        )

    def forward(self, t, state):
        del t
        return self.net(state)


class LatentODEEncoder(nn.Module):
    def __init__(self, hidden_dim, solver="dopri5"):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.solver = solver
        self.odefunc = ODEFunc(hidden_dim)
        self.init_proj = nn.Linear(hidden_dim, hidden_dim)
        self.update_cell = nn.GRUCell(hidden_dim, hidden_dim)
        self.last_stats = {"solve_calls": 0, "nfe": 0}

    def _integrate_state(self, state, t0, t1):
        if float(abs((t1 - t0).item())) < 1e-8:
            return state

        solver = str(self.solver).lower()
        if solver in ["none", "identity", "skip"]:
            return state

        if solver in ["euler", "fast_euler", "direct_euler"]:
            delta = (t1 - t0).clamp_min(1e-6).clamp_max(1.0)
            return state + delta * self.odefunc(t0, state)

        if torchdiffeq_odeint is not None:
            time_grid = torch.stack([t0, t1]).to(state)
            evolved = torchdiffeq_odeint(self.odefunc, state.unsqueeze(0), time_grid, method=self.solver)
            return evolved[-1, 0]

        delta = (t1 - t0).clamp_min(1e-6).clamp_max(1.0)
        return state + delta * self.odefunc(t0, state)

    def forward(self, obs_embed, times, valid_mask, query_times=None, query_valid=None):
        # A single vectorized solve for the whole mini-batch.  Observation
        # updates are applied after integration, while the ODE function is
        # evaluated on B*S states at once (no sample/variable solve loop).
        if obs_embed.dim() == 3:
            obs_embed = obs_embed.unsqueeze(2)
            valid_mask = valid_mask.unsqueeze(-1)
        batch_size, seq_len, variables, hidden_dim = obs_embed.shape
        device = obs_embed.device
        valid_mask = valid_mask.bool()
        safe_valid = valid_mask.any(dim=1)
        weights = valid_mask.float().unsqueeze(-1)
        state0 = (obs_embed * weights).sum(1) / weights.sum(1).clamp_min(1.0)
        state0 = self.init_proj(state0).reshape(batch_size * variables, hidden_dim)
        if query_times is None:
            query_times = times[:, :0]
        union = torch.unique(torch.cat([times.reshape(-1), query_times.reshape(-1)]))
        union = union[torch.isfinite(union)].sort().values
        if union.numel() == 0:
            union = times.new_zeros(1)
        self.last_stats = {"solve_calls": 0, "nfe": 0}
        if str(self.solver).lower() in ("none", "identity", "skip") or union.numel() == 1:
            states = state0.unsqueeze(0).expand(union.numel(), -1, -1)
            self.last_stats = {"solve_calls": 1, "nfe": 0}
        elif torchdiffeq_odeint is not None and str(self.solver).lower() not in ("euler", "fast_euler", "direct_euler"):
            states = torchdiffeq_odeint(self.odefunc, state0, union, method=self.solver)
            self.last_stats = {"solve_calls": 1, "nfe": int(states.shape[0])}
        else:
            states = [state0]
            current = state0
            for i in range(1, union.numel()):
                dt = (union[i] - union[i - 1]).clamp_min(0.0)
                current = current + dt * self.odefunc(union[i - 1], current)
                states.append(current)
            states = torch.stack(states)
            self.last_stats = {"solve_calls": 1, "nfe": int(union.numel())}

        def gather(query):
            idx = torch.searchsorted(union, query.reshape(-1)).clamp_max(union.numel() - 1)
            grid = states.reshape(union.numel(), batch_size, variables, hidden_dim)
            idx = idx.reshape(query.shape[0], query.shape[1])
            batch_idx = torch.arange(batch_size, device=device)[:, None]
            return grid[idx, batch_idx]
        latent = gather(times)
        future = gather(query_times) if query_times.numel() else times.new_zeros(batch_size, 0, variables, hidden_dim)
        latent = latent * safe_valid[:, None, :, None].float()
        return latent, future, union


class CurvatureEstimator(nn.Module):
    def __init__(self, temperature=1.0, clip_value=50.0):
        super().__init__()
        self.temperature = temperature
        self.clip_value = clip_value
        self.smoother = nn.Conv1d(1, 1, kernel_size=3, padding=1, bias=False)
        with torch.no_grad():
            self.smoother.weight.fill_(1.0 / 3.0)
        self.smoother.weight.requires_grad = False

    def forward(self, latent, times, valid_mask):
        if latent.dim() == 4:
            b, t, v, h = latent.shape
            outs = []
            for j in range(v):
                outs.append(self.forward(latent[:, :, j], times, valid_mask[:, :, j]))
            return torch.stack(outs, dim=-1)
        batch_size, seq_len, _ = latent.shape
        latent_float = latent.float()
        times_float = times.float()
        curvature = latent_float.new_zeros(batch_size, seq_len)

        for b in range(batch_size):
            valid_idx = torch.nonzero(valid_mask[b], as_tuple=False).flatten()
            if valid_idx.numel() < 3:
                if valid_idx.numel() > 0:
                    curvature[b, valid_idx] = curvature.new_tensor(1.0 / valid_idx.numel())
                continue

            z = latent_float[b, valid_idx]
            t = times_float[b, valid_idx]
            dt = _safe_diff(t).clamp_min(1e-4).unsqueeze(-1)
            v = _safe_diff(z) / dt
            # Central/one-sided acceleration, and the parameterization
            # invariant numerator from Eq. (2): ||v||^2||a||^2-(v.a)^2.
            a = torch.zeros_like(z)
            if z.size(0) > 2:
                a[1:-1] = (v[1:] - v[:-1]) / ((t[2:] - t[:-2]).clamp_min(1e-4).unsqueeze(-1))
            a[0] = a[1] if a.size(0) > 1 else 0.0
            a[-1] = a[-2] if a.size(0) > 1 else 0.0
            vv = (v.norm(dim=-1) ** 2)
            va = (v[1:] * a[1:-1]).sum(dim=-1)
            aa = a[1:-1].norm(dim=-1) ** 2
            numerator = (vv[1:] * aa - va.square()).clamp_min(0.0).sqrt()
            speed = v[1:].norm(dim=-1)
            kappa = numerator / (speed.pow(3) + 1e-6)
            kappa = kappa.clamp_min(0.0).clamp_max(self.clip_value)

            raw = curvature.new_zeros(valid_idx.numel())
            raw[1:-1] = kappa
            smoothed = self.smoother(raw.view(1, 1, -1)).view(-1)
            masked_logits = smoothed / max(self.temperature, 1e-4)
            weights = torch.softmax(masked_logits, dim=0)
            curvature[b, valid_idx] = weights

        curvature = curvature * valid_mask.float()
        normalizer = curvature.sum(dim=1, keepdim=True).clamp_min(1e-6)
        return curvature / normalizer


def build_delta_t(times, valid_mask):
    delta_t = torch.zeros_like(times)
    delta_t[:, 1:] = (times[:, 1:] - times[:, :-1]).clamp_min(0.0)
    delta_t = delta_t * valid_mask.float()
    return delta_t
