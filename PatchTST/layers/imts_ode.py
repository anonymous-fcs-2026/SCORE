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

    def forward(self, obs_embed, times, valid_mask):
        batch_size, seq_len, hidden_dim = obs_embed.shape
        latent = obs_embed.new_zeros(batch_size, seq_len, hidden_dim)

        for b in range(batch_size):
            valid_idx = torch.nonzero(valid_mask[b], as_tuple=False).flatten()
            if valid_idx.numel() == 0:
                continue

            first_idx = valid_idx[0]
            state = self.init_proj(obs_embed[b, first_idx])
            latent[b, first_idx] = state
            prev_idx = first_idx

            for idx in valid_idx[1:]:
                integrated = self._integrate_state(state, times[b, prev_idx], times[b, idx])
                state = self.update_cell(obs_embed[b, idx], integrated)
                latent[b, idx] = state
                prev_idx = idx

            if prev_idx + 1 < seq_len:
                latent[b, prev_idx + 1 :] = state.unsqueeze(0)

        return latent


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
            dv_t = _safe_diff(t[1:]).clamp_min(1e-4).unsqueeze(-1)
            a = _safe_diff(v) / dv_t

            speed = v[1:].norm(dim=-1).clamp_min(1e-4)
            kappa = a.norm(dim=-1) / (speed.pow(3) + 1e-4)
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
