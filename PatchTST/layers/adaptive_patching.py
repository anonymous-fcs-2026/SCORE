import torch
from torch import nn
import torch.nn.functional as F

from layers.structure_masks import build_patch_scale_ids


def masked_mean(values, mask, dim, keepdim=False):
    weight = mask.float()
    denom = weight.sum(dim=dim, keepdim=keepdim).clamp_min(1e-6)
    return (values * weight).sum(dim=dim, keepdim=keepdim) / denom


def reduce_importance(importance):
    if importance.dim() == 0:
        return importance
    if importance.dim() == 1:
        return importance
    return importance.mean(dim=-1)


def masked_softmax_1d(logits, mask, eps=1e-6):
    mask = mask.bool()
    if mask.sum() == 0:
        return torch.zeros_like(logits)
    masked_logits = logits.masked_fill(~mask, -1e4)
    weights = torch.softmax(masked_logits, dim=0)
    weights = weights * mask.float()
    return weights / weights.sum().clamp_min(eps)


def normalize_valid(values):
    if values.numel() == 0:
        return values
    mean = values.mean()
    std = values.std(unbiased=False).clamp_min(1e-6)
    return (values - mean) / std


def _segment_span(segment, times):
    if len(segment) <= 1:
        return 0.0
    return float(times[segment[-1]] - times[segment[0]])


def _merge_segments(segments, times, min_obs_per_patch, min_patch_span):
    merged = []
    for segment in segments:
        if not segment:
            continue
        if not merged:
            merged.append(segment)
            continue

        seg_span = _segment_span(segment, times)
        if len(segment) < min_obs_per_patch or seg_span < min_patch_span:
            merged[-1] = merged[-1] + segment
        else:
            merged.append(segment)
    return merged


def _best_split_position(segment, boundary_score_map, min_obs_per_patch):
    left_min = min_obs_per_patch
    right_min = min_obs_per_patch
    if len(segment) < left_min + right_min:
        return None

    best_pos = None
    best_score = None
    for pos in range(left_min, len(segment) - right_min + 1):
        if pos >= len(segment):
            break
        right_start_idx = segment[pos]
        score = float(boundary_score_map[right_start_idx])
        if best_score is None or score > best_score:
            best_score = score
            best_pos = pos
    return best_pos


def _split_oversized_segments(segments, times, boundary_score_map, min_obs_per_patch, max_patch_span):
    refined = []
    queue = [list(seg) for seg in segments]

    while queue:
        segment = queue.pop(0)
        seg_span = _segment_span(segment, times)
        if len(segment) < 2 * min_obs_per_patch or seg_span <= max_patch_span:
            refined.append(segment)
            continue

        split_pos = _best_split_position(segment, boundary_score_map, min_obs_per_patch)
        if split_pos is None:
            split_pos = len(segment) // 2

        left = segment[:split_pos]
        right = segment[split_pos:]
        if len(left) == 0 or len(right) == 0:
            refined.append(segment)
            continue

        queue.insert(0, right)
        queue.insert(0, left)

    return refined


def _build_boundary_scores(valid_times, valid_importance, valid_values=None, valid_obs_mask=None):
    point_num = valid_times.numel()
    importance_score = normalize_valid(valid_importance)

    gap_score = valid_times.new_zeros(point_num)
    if point_num > 1:
        gap_score[1:] = (valid_times[1:] - valid_times[:-1]).clamp_min(0.0)
        gap_score = normalize_valid(gap_score)

    novelty_score = valid_times.new_zeros(point_num)
    if valid_values is not None and point_num > 1:
        if valid_obs_mask is None:
            valid_obs_mask = torch.ones_like(valid_values)
        overlap = valid_obs_mask[1:] * valid_obs_mask[:-1]
        delta = (valid_values[1:] - valid_values[:-1]).abs() * overlap
        delta = delta.sum(dim=-1) / overlap.sum(dim=-1).clamp_min(1.0)
        novelty_score[1:] = delta
        novelty_score = normalize_valid(novelty_score)

    return importance_score + 0.85 * gap_score + 0.65 * novelty_score


def segment_from_importance(
    times,
    valid_mask,
    importance,
    min_obs_per_patch,
    min_patch_span,
    max_patch_span,
    values=None,
    obs_mask=None,
):
    importance = reduce_importance(importance)
    valid_idx_tensor = torch.nonzero(valid_mask, as_tuple=False).flatten()
    valid_idx = valid_idx_tensor.tolist()
    if not valid_idx:
        return []

    if len(valid_idx) <= max(1, min_obs_per_patch):
        return [valid_idx]

    valid_times = times[valid_idx_tensor]
    valid_importance = importance[valid_idx_tensor]
    valid_values = values[valid_idx_tensor] if values is not None else None
    valid_obs_mask = obs_mask[valid_idx_tensor] if obs_mask is not None else None

    boundary_score = _build_boundary_scores(valid_times, valid_importance, valid_values, valid_obs_mask)
    candidate_scores = boundary_score[1:] if boundary_score.numel() > 1 else boundary_score.new_zeros(0)
    if candidate_scores.numel() > 0:
        threshold = float(candidate_scores.mean() + 0.15 * candidate_scores.std(unbiased=False))
        high_mark = float(candidate_scores.max() * 0.7)
        gap_mean = float((valid_times[1:] - valid_times[:-1]).mean()) if valid_times.numel() > 1 else 0.0
    else:
        threshold = float('inf')
        high_mark = float('inf')
        gap_mean = 0.0

    segments = []
    current = [valid_idx[0]]
    segment_start_idx = valid_idx[0]

    for pos in range(1, len(valid_idx)):
        idx = valid_idx[pos]
        current.append(idx)
        obs_count = len(current)
        span = float(times[idx] - times[segment_start_idx])
        local_gap = float((times[idx] - times[valid_idx[pos - 1]]).clamp_min(0.0))
        local_score = float(boundary_score[pos])

        force_split = local_gap >= max_patch_span and obs_count >= 2
        score_split = (
            obs_count >= min_obs_per_patch
            and span >= min_patch_span
            and (local_score >= threshold or local_score >= high_mark)
        )
        length_split = (
            obs_count >= 2 * min_obs_per_patch
            and span >= max_patch_span
            and local_gap >= max(gap_mean, min_patch_span * 0.5)
        )

        if force_split or score_split or length_split:
            tail = current.pop()
            if current:
                segments.append(current)
            current = [tail]
            segment_start_idx = tail

    if current:
        segments.append(current)

    boundary_score_map = times.new_zeros(times.shape[0])
    boundary_score_map[valid_idx_tensor] = boundary_score

    segments = _merge_segments(segments, times, min_obs_per_patch, min_patch_span)
    segments = _split_oversized_segments(segments, times, boundary_score_map, min_obs_per_patch, max_patch_span)
    segments = _merge_segments(segments, times, min_obs_per_patch, min_patch_span)

    cleaned = []
    for segment in segments:
        if not segment:
            continue
        if len(segment) < min_obs_per_patch and cleaned:
            cleaned[-1] = cleaned[-1] + segment
        else:
            cleaned.append(segment)
    return cleaned


def differentiable_boundary_weights(curvature, times, tau, density=None, gap_scale=1.0, alpha=1.0, beta=1.0):
    """Equations (3)-(5), evaluated on one variable's event stream.

    Returns boundary probabilities and cumulative curvature from the previous
    event boundary. The discrete segment scanner uses the same probabilities
    at inference; training keeps this tensor differentiable.
    """
    dt = (times[1:] - times[:-1]).clamp_min(1e-6)
    k = curvature.clamp_min(0.0)
    cumulative = torch.cat([k[:1], torch.cumsum(0.5 * (k[1:] + k[:-1]) * dt, 0)])
    if density is None:
        density = torch.ones_like(k)
    density = (density - density.min()) / (density.max() - density.min()).clamp_min(1e-6)
    gap = torch.cat([times.new_zeros(1), (times[1:] - times[:-1]).clamp_min(0.0)])
    gap = gap / gap.max().clamp_min(1e-6)
    threshold = tau * torch.exp(-alpha * density + beta * gap)
    boundary = torch.sigmoid(cumulative / tau.clamp_min(1e-6) - threshold)
    return boundary, cumulative, threshold


class AdaptivePatchTokenizer(nn.Module):
    def __init__(
        self,
        value_dim,
        d_model,
        min_obs_per_patch,
        min_patch_span,
        max_patch_span,
        max_patch_num=32,
        coarse_quantile=0.5,
        fine_quantile=0.7,
        build_var_tokens=True,
        fast_patch_tokens=True,
        fast_var_tokens=True,
        use_adaptive_patching=True,
        tau=0.4,
    ):
        super().__init__()
        self.value_dim = value_dim
        self.d_model = d_model
        self.min_obs_per_patch = min_obs_per_patch
        self.min_patch_span = min_patch_span
        self.max_patch_span = max_patch_span
        self.max_patch_num = max_patch_num
        self.coarse_quantile = coarse_quantile
        self.fine_quantile = fine_quantile
        self.build_var_tokens = bool(build_var_tokens)
        self.fast_patch_tokens = bool(fast_patch_tokens)
        self.fast_var_tokens = bool(fast_var_tokens)
        self.use_adaptive_patching = bool(use_adaptive_patching)
        self.raw_tau = nn.Parameter(torch.log(torch.expm1(torch.tensor(float(tau))).clamp_min(1e-4)))

        point_input_dim = value_dim * 4 + 4
        stat_input_dim = value_dim * 5 + 6

        self.point_proj = nn.Sequential(
            nn.Linear(point_input_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.temporal_mixer = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
        )
        self.point_gate = nn.Linear(d_model, 1)
        self.stat_proj = nn.Sequential(
            nn.Linear(stat_input_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.patch_proj = nn.Sequential(
            nn.Linear(d_model * 4, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.patch_norm = nn.LayerNorm(d_model)

        var_point_input_dim = 8
        var_stat_input_dim = 12

        self.var_point_proj = nn.Sequential(
            nn.Linear(var_point_input_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.var_temporal_mixer = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
        )
        self.var_point_gate = nn.Linear(d_model, 1)
        self.var_stat_proj = nn.Sequential(
            nn.Linear(var_stat_input_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.var_patch_proj = nn.Sequential(
            nn.Linear(d_model * 4, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.var_patch_norm = nn.LayerNorm(d_model)
        self.var_fast_proj = nn.Sequential(
            nn.Linear(8, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def _compute_kinematics(self, values, times, mask):
        velocity_full = torch.zeros_like(values)
        accel_full = torch.zeros_like(values)
        slope = values.new_zeros(values.size(-1))
        accel_mean = values.new_zeros(values.size(-1))
        mean_gap = times.new_tensor(0.0)
        max_gap = times.new_tensor(0.0)

        if values.size(0) > 1:
            dt = (times[1:] - times[:-1]).clamp_min(1e-4).unsqueeze(-1)
            diff_mask = (mask[1:] * mask[:-1]).float()
            velocity = ((values[1:] - values[:-1]) / dt) * diff_mask
            velocity_full[1:] = velocity
            slope = masked_mean(velocity, diff_mask, dim=0)

            gaps = (times[1:] - times[:-1]).clamp_min(0.0)
            mean_gap = gaps.mean()
            max_gap = gaps.max()

            if values.size(0) > 2:
                acc_dt = (times[2:] - times[1:-1]).clamp_min(1e-4).unsqueeze(-1)
                acc_mask = (diff_mask[1:] * diff_mask[:-1]).float()
                accel = ((velocity[1:] - velocity[:-1]) / acc_dt) * acc_mask
                accel_full[2:] = accel
                accel_mean = masked_mean(accel, acc_mask, dim=0)

        return velocity_full, accel_full, slope, accel_mean, mean_gap, max_gap

    def _build_point_features(self, values, times, mask, importance):
        importance = reduce_importance(importance)
        point_valid = mask.any(dim=-1)
        rel_time = torch.zeros_like(times)
        delta_t = torch.zeros_like(times)

        if point_valid.any():
            start_time = times[point_valid][0]
            end_time = times[point_valid][-1]
            span = (end_time - start_time).clamp_min(1e-4)
            rel_time[point_valid] = (times[point_valid] - start_time) / span

        if times.numel() > 1:
            delta_t[1:] = (times[1:] - times[:-1]).clamp_min(0.0)

        velocity, accel, slope, accel_mean, mean_gap, max_gap = self._compute_kinematics(values, times, mask)
        density = mask.float().mean(dim=-1, keepdim=True)

        features = torch.cat(
            [
                values * mask,
                mask.float(),
                velocity,
                accel,
                rel_time.unsqueeze(-1),
                delta_t.unsqueeze(-1),
                importance.unsqueeze(-1),
                density,
            ],
            dim=-1,
        )
        return features, slope, accel_mean, mean_gap, max_gap

    def _summarize_patch(self, values, times, mask, importance):
        importance = reduce_importance(importance)
        point_valid = mask.any(dim=-1)
        patch_values = values * mask

        level = masked_mean(patch_values, mask, dim=0)
        centered = (patch_values - level.unsqueeze(0)) * mask
        variance = masked_mean(centered.pow(2), mask, dim=0)
        std = torch.sqrt(variance + 1e-6)

        point_features, slope, accel_mean, mean_gap, max_gap = self._build_point_features(values, times, mask, importance)
        point_hidden = self.point_proj(point_features)
        mixed_hidden = point_hidden + self.temporal_mixer(point_hidden.transpose(0, 1).unsqueeze(0)).squeeze(0).transpose(0, 1)

        point_logits = self.point_gate(mixed_hidden).squeeze(-1) + importance
        point_weights = masked_softmax_1d(point_logits, point_valid)

        pooled_hidden = (point_hidden * point_weights.unsqueeze(-1)).sum(dim=0)
        dynamic_hidden = (mixed_hidden * point_weights.unsqueeze(-1)).sum(dim=0)

        valid_idx = torch.nonzero(point_valid, as_tuple=False).flatten()
        first_hidden = mixed_hidden[valid_idx[0]] if valid_idx.numel() > 0 else mixed_hidden.new_zeros(self.d_model)
        last_hidden = mixed_hidden[valid_idx[-1]] if valid_idx.numel() > 0 else mixed_hidden.new_zeros(self.d_model)
        trend_hidden = last_hidden - first_hidden

        density = mask.float().mean(dim=0)
        imp_mean = importance[point_valid].mean() if point_valid.any() else importance.new_tensor(0.0)
        imp_max = importance[point_valid].max() if point_valid.any() else importance.new_tensor(0.0)
        span = times[valid_idx[-1]] - times[valid_idx[0]] if valid_idx.numel() > 0 else times.new_tensor(0.0)
        obs_count = point_valid.sum().float()

        stats = torch.cat(
            [
                level,
                std,
                slope,
                accel_mean,
                density,
                torch.stack([imp_mean, imp_max, span, obs_count, mean_gap, max_gap]),
            ],
            dim=0,
        )
        stat_hidden = self.stat_proj(stats)
        token = self.patch_proj(torch.cat([pooled_hidden, dynamic_hidden, trend_hidden, stat_hidden], dim=0))
        token = self.patch_norm(token)

        center = (times * point_weights).sum()
        patch_importance = 0.7 * imp_mean + 0.3 * imp_max
        patch_density = mask.float().mean()
        return token, center, patch_importance, span, patch_density, point_weights

    def _summarize_patch_fast(self, values, times, mask, importance):
        importance = reduce_importance(importance)
        point_valid = mask.any(dim=-1)
        patch_values = values * mask

        level = masked_mean(patch_values, mask, dim=0)
        centered = (patch_values - level.unsqueeze(0)) * mask
        variance = masked_mean(centered.pow(2), mask, dim=0)
        std = torch.sqrt(variance + 1e-6)

        _, _, slope, accel_mean, mean_gap, max_gap = self._compute_kinematics(values, times, mask)

        valid_idx = torch.nonzero(point_valid, as_tuple=False).flatten()
        imp_mean = importance[point_valid].mean() if point_valid.any() else importance.new_tensor(0.0)
        imp_max = importance[point_valid].max() if point_valid.any() else importance.new_tensor(0.0)
        span = times[valid_idx[-1]] - times[valid_idx[0]] if valid_idx.numel() > 0 else times.new_tensor(0.0)
        obs_count = point_valid.sum().float()
        density = mask.float().mean(dim=0)

        stats = torch.cat(
            [
                level,
                std,
                slope,
                accel_mean,
                density,
                torch.stack([imp_mean, imp_max, span, obs_count, mean_gap, max_gap]),
            ],
            dim=0,
        )
        token = self.patch_norm(self.stat_proj(stats))
        point_weights = masked_softmax_1d(importance, point_valid)
        center = (times * point_weights).sum()
        patch_importance = 0.7 * imp_mean + 0.3 * imp_max
        patch_density = mask.float().mean()
        return token, center, patch_importance, span, patch_density, point_weights

    def _summarize_variable_patch(self, values, times, mask, importance, var_id, kinematics=None):
        importance = reduce_importance(importance)
        values_1d = values[:, var_id]
        mask_1d = mask[:, var_id].float()
        point_valid = mask_1d.bool()

        if not point_valid.any():
            zero_token = values.new_zeros(self.d_model)
            zero_scalar = values.new_tensor(0.0)
            return zero_token, zero_scalar, zero_scalar, zero_scalar, False

        rel_time = torch.zeros_like(times)
        delta_t = torch.zeros_like(times)
        valid_idx = torch.nonzero(point_valid, as_tuple=False).flatten()
        start_time = times[valid_idx[0]]
        end_time = times[valid_idx[-1]]
        span = (end_time - start_time).clamp_min(0.0)
        rel_denom = span.clamp_min(1e-4)
        rel_time[point_valid] = (times[point_valid] - start_time) / rel_denom

        if times.numel() > 1:
            delta_t[1:] = (times[1:] - times[:-1]).clamp_min(0.0)

        if kinematics is None:
            kinematics = self._compute_kinematics(values, times, mask)
        velocity, accel, slope, accel_mean, mean_gap, max_gap = kinematics
        velocity_1d = velocity[:, var_id]
        accel_1d = accel[:, var_id]

        channel_density = mask.float().mean(dim=-1)
        point_features = torch.stack(
            [
                values_1d * mask_1d,
                mask_1d,
                velocity_1d,
                accel_1d,
                rel_time,
                delta_t,
                importance,
                channel_density,
            ],
            dim=-1,
        )

        point_hidden = self.var_point_proj(point_features)
        mixed_hidden = point_hidden + self.var_temporal_mixer(
            point_hidden.transpose(0, 1).unsqueeze(0)
        ).squeeze(0).transpose(0, 1)

        point_logits = self.var_point_gate(mixed_hidden).squeeze(-1) + importance
        point_weights = masked_softmax_1d(point_logits, point_valid)

        pooled_hidden = (point_hidden * point_weights.unsqueeze(-1)).sum(dim=0)
        dynamic_hidden = (mixed_hidden * point_weights.unsqueeze(-1)).sum(dim=0)

        first_hidden = mixed_hidden[valid_idx[0]]
        last_hidden = mixed_hidden[valid_idx[-1]]
        trend_hidden = last_hidden - first_hidden

        denom = mask_1d.sum().clamp_min(1e-6)
        level = (values_1d * mask_1d).sum() / denom
        variance = ((values_1d - level).pow(2) * mask_1d).sum() / denom
        std = torch.sqrt(variance + 1e-6)
        density = mask_1d.mean()
        imp_mean = importance[point_valid].mean()
        imp_max = importance[point_valid].max()
        obs_count = point_valid.sum().float()
        value_trend = values_1d[valid_idx[-1]] - values_1d[valid_idx[0]]

        stats = torch.stack(
            [
                level,
                std,
                slope[var_id],
                accel_mean[var_id],
                density,
                imp_mean,
                imp_max,
                span,
                obs_count,
                mean_gap,
                max_gap,
                value_trend,
            ],
            dim=0,
        )
        stat_hidden = self.var_stat_proj(stats)
        token = self.var_patch_proj(torch.cat([pooled_hidden, dynamic_hidden, trend_hidden, stat_hidden], dim=0))
        token = self.var_patch_norm(token)

        center = (times * point_weights).sum()
        var_importance = 0.7 * imp_mean + 0.3 * imp_max
        return token, center, var_importance, density, True

    def _summarize_variable_patches_fast(self, values, times, mask, importance, patch_token, center, span):
        importance = reduce_importance(importance)
        mask_float = mask.float()
        obs_count = mask_float.sum(dim=0)
        valid = obs_count > 0
        denom = obs_count.clamp_min(1e-6)

        masked_values = values * mask_float
        level = masked_values.sum(dim=0) / denom
        variance = ((values - level.unsqueeze(0)).pow(2) * mask_float).sum(dim=0) / denom
        std = torch.sqrt(variance + 1e-6)
        density = mask_float.mean(dim=0)

        importance_expanded = importance.unsqueeze(-1).expand_as(mask_float)
        imp_mean = (importance_expanded * mask_float).sum(dim=0) / denom
        imp_max = importance_expanded.masked_fill(~mask_float.bool(), -1e4).max(dim=0).values
        imp_max = torch.where(valid, imp_max, torch.zeros_like(imp_max))
        var_importance = 0.7 * imp_mean + 0.3 * imp_max

        channel_num = values.size(-1)
        span_vec = span.expand(channel_num)
        count_ratio = obs_count / max(1, values.size(0))
        if times.numel() > 0:
            rel_denom = (times[-1] - times[0]).clamp_min(1e-4)
            rel_center = ((center - times[0]) / rel_denom).expand(channel_num)
        else:
            rel_center = values.new_zeros(channel_num)

        stats = torch.stack(
            [
                level,
                std,
                density,
                imp_mean,
                imp_max,
                span_vec,
                count_ratio,
                rel_center,
            ],
            dim=-1,
        )
        var_tokens = self.var_fast_proj(stats)
        var_tokens = self.var_patch_norm(var_tokens + patch_token.unsqueeze(0))
        var_centers = center.expand(channel_num)
        return var_tokens, var_centers, var_importance, density, valid

    def _segment_to_boundary_pairs(self, segments):
        boundaries = []
        for segment in segments:
            if not segment:
                continue
            start = int(segment[0])
            end = int(segment[-1]) + 1
            if end > start:
                boundaries.append([start, end])
        return boundaries

    def _uniform_segments_from_valid(self, valid_mask):
        valid_idx = torch.nonzero(valid_mask, as_tuple=False).flatten().tolist()
        if not valid_idx:
            return []
        if len(valid_idx) <= max(1, self.min_obs_per_patch):
            return [valid_idx]

        target_patch_num = min(
            self.max_patch_num,
            max(1, (len(valid_idx) + self.min_obs_per_patch - 1) // self.min_obs_per_patch),
        )
        chunk_size = max(self.min_obs_per_patch, (len(valid_idx) + target_patch_num - 1) // target_patch_num)

        segments = []
        start = 0
        while start < len(valid_idx) and len(segments) < self.max_patch_num:
            end = min(len(valid_idx), start + chunk_size)
            if len(valid_idx) - end < self.min_obs_per_patch and segments:
                end = len(valid_idx)
            segments.append(valid_idx[start:end])
            start = end

        if start < len(valid_idx) and segments:
            segments[-1].extend(valid_idx[start:])
        return segments

    def forward(self, values, times, mask, importance, padding_mask):
        # Eq. (5): positive learnable base threshold.  The soft gate is kept
        # in the token statistics so prediction loss has a gradient path to
        # CAP even though inference boundaries are discrete.
        tau = F.softplus(self.raw_tau) + 1e-6
        importance = importance * torch.sigmoid((importance - tau) / tau)
        batch_size, _, channel_num = values.shape
        patch_tokens = values.new_zeros(batch_size, self.max_patch_num, self.d_model)
        patch_padding_mask = torch.ones(batch_size, self.max_patch_num, dtype=torch.bool, device=values.device)
        patch_centers = values.new_zeros(batch_size, self.max_patch_num)
        patch_importance = values.new_zeros(batch_size, self.max_patch_num)
        patch_counts = torch.zeros(batch_size, dtype=torch.long, device=values.device)
        patch_indices = []
        patch_boundaries = torch.zeros(batch_size, self.max_patch_num, 2, dtype=torch.long, device=values.device)
        patch_spans = values.new_zeros(batch_size, self.max_patch_num)
        patch_densities = values.new_zeros(batch_size, self.max_patch_num)

        patch_var_tokens = None
        patch_var_valid_mask = None
        patch_variable_ids = None
        patch_var_centers = None
        patch_var_importance = None
        patch_var_densities = None
        variable_patch_boundaries = []
        variable_boundary_probabilities = []
        if self.build_var_tokens:
            patch_var_tokens = values.new_zeros(batch_size, self.max_patch_num, channel_num, self.d_model)
            patch_var_valid_mask = torch.zeros(batch_size, self.max_patch_num, channel_num, dtype=torch.bool, device=values.device)
            patch_variable_ids = torch.arange(channel_num, device=values.device, dtype=torch.long)
            patch_variable_ids = patch_variable_ids.view(1, 1, channel_num).expand(batch_size, self.max_patch_num, channel_num)
            patch_var_centers = values.new_zeros(batch_size, self.max_patch_num, channel_num)
            patch_var_importance = values.new_zeros(batch_size, self.max_patch_num, channel_num)
            patch_var_densities = values.new_zeros(batch_size, self.max_patch_num, channel_num)

        point_valid_mask = (~padding_mask) & mask.any(dim=-1)

        for b in range(batch_size):
            if self.use_adaptive_patching:
                segments = segment_from_importance(
                    times[b],
                    point_valid_mask[b],
                    importance[b],
                    self.min_obs_per_patch,
                    self.min_patch_span,
                    self.max_patch_span,
                    values=values[b],
                    obs_mask=mask[b],
                )
            else:
                segments = self._uniform_segments_from_valid(point_valid_mask[b])
            segments = segments[: self.max_patch_num]
            patch_counts[b] = len(segments)
            patch_indices.append(segments)
            if importance.dim() == 3:
                sample_bounds, sample_probs = [], []
                tau_local = F.softplus(self.raw_tau) + 1e-6
                for var_id in range(channel_num):
                    idxv = torch.nonzero(point_valid_mask[b] & mask[b, :, var_id].bool(), as_tuple=False).flatten()
                    if idxv.numel() == 0:
                        sample_bounds.append([]); sample_probs.append(values.new_zeros(values.size(1)))
                        continue
                    probs, _, _ = differentiable_boundary_weights(
                        importance[b, idxv, var_id], times[b, idxv], tau_local
                    )
                    var_segments = segment_from_importance(
                        times[b], point_valid_mask[b] & mask[b, :, var_id].bool(),
                        importance[b, :, var_id], self.min_obs_per_patch,
                        self.min_patch_span, self.max_patch_span,
                        values=values[b], obs_mask=mask[b]
                    )
                    sample_bounds.append(var_segments)
                    full_probs = values.new_zeros(values.size(1)); full_probs[idxv] = probs
                    sample_probs.append(full_probs)
                variable_patch_boundaries.append(sample_bounds)
                variable_boundary_probabilities.append(torch.stack(sample_probs))
            boundary_pairs = self._segment_to_boundary_pairs(segments)

            for p, idx_list in enumerate(segments):
                idx = torch.as_tensor(idx_list, device=values.device, dtype=torch.long)
                if self.fast_patch_tokens:
                    token, center, imp, span, density, _ = self._summarize_patch_fast(
                        values[b, idx],
                        times[b, idx],
                        mask[b, idx],
                        importance[b, idx],
                    )
                else:
                    token, center, imp, span, density, _ = self._summarize_patch(
                        values[b, idx],
                        times[b, idx],
                        mask[b, idx],
                        importance[b, idx],
                    )
                patch_tokens[b, p] = token
                patch_padding_mask[b, p] = False
                patch_centers[b, p] = center
                patch_importance[b, p] = imp
                patch_boundaries[b, p, 0] = boundary_pairs[p][0]
                patch_boundaries[b, p, 1] = boundary_pairs[p][1]
                patch_spans[b, p] = span
                patch_densities[b, p] = density

                if not self.build_var_tokens:
                    continue

                patch_var_centers[b, p] = center
                if self.fast_var_tokens:
                    var_tokens, var_centers, var_imp, var_density, var_valid = self._summarize_variable_patches_fast(
                        values[b, idx],
                        times[b, idx],
                        mask[b, idx],
                        importance[b, idx],
                        token,
                        center,
                        span,
                    )
                    patch_var_tokens[b, p] = var_tokens
                    patch_var_valid_mask[b, p] = var_valid
                    patch_var_centers[b, p] = var_centers
                    patch_var_importance[b, p] = var_imp
                    patch_var_densities[b, p] = var_density
                    continue

                kinematics = self._compute_kinematics(values[b, idx], times[b, idx], mask[b, idx])
                for var_id in range(channel_num):
                    var_token, var_center, var_imp, var_density, is_valid = self._summarize_variable_patch(
                        values[b, idx],
                        times[b, idx],
                        mask[b, idx],
                        importance[b, idx],
                        var_id,
                        kinematics=kinematics,
                    )
                    if not is_valid:
                        continue
                    patch_var_tokens[b, p, var_id] = var_token
                    patch_var_valid_mask[b, p, var_id] = True
                    patch_var_centers[b, p, var_id] = var_center
                    patch_var_importance[b, p, var_id] = var_imp
                    patch_var_densities[b, p, var_id] = var_density

        patch_scale_ids = build_patch_scale_ids(
            patch_importance,
            patch_padding_mask=patch_padding_mask,
            patch_spans=patch_spans,
            fine_quantile=self.fine_quantile,
            coarse_quantile=self.coarse_quantile,
        )
        patch_var_scale_ids = None
        if self.build_var_tokens:
            patch_var_scale_ids = patch_scale_ids.unsqueeze(-1).expand(-1, -1, channel_num)

        return {
            "patch_tokens": patch_tokens,
            "patch_var_tokens": patch_var_tokens,
            "patch_padding_mask": patch_padding_mask,
            "patch_var_valid_mask": patch_var_valid_mask,
            "patch_variable_ids": patch_variable_ids,
            "patch_centers": patch_centers,
            "patch_var_centers": patch_var_centers,
            "patch_importance": patch_importance,
            "patch_var_importance": patch_var_importance,
            "patch_counts": patch_counts,
            "patch_boundaries": patch_boundaries,
            "patch_indices": patch_indices,
            "patch_spans": patch_spans,
            "patch_densities": patch_densities,
            "patch_var_densities": patch_var_densities,
            "patch_scale_ids": patch_scale_ids,
            "patch_var_scale_ids": patch_var_scale_ids,
            "point_valid_mask": point_valid_mask,
            "variable_patch_boundaries": variable_patch_boundaries,
            "variable_boundary_probabilities": variable_boundary_probabilities,
        }
