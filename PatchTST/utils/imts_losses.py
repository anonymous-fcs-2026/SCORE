import torch

from layers.adaptive_patching import segment_from_importance


def masked_reduce(tensor, mask):
    if mask is None:
        return tensor.mean()
    weight = mask.float()
    denom = weight.sum().clamp_min(1e-6)
    return (tensor * weight).sum() / denom


def masked_mse(pred, target, mask):
    return masked_reduce((pred - target).pow(2), mask)


def masked_mae(pred, target, mask):
    return masked_reduce((pred - target).abs(), mask)


def masked_huber(pred, target, mask, delta=1.0):
    diff = (pred - target).abs()
    quadratic = torch.minimum(diff, diff.new_tensor(delta))
    linear = diff - quadratic
    loss = 0.5 * quadratic.pow(2) / max(delta, 1e-6) + linear
    return masked_reduce(loss, mask)


def _point_valid(mask, padding_mask):
    return (~padding_mask.bool()) & mask.any(dim=-1)


def _normalize_with_mask(values, valid_mask):
    valid_mask = valid_mask.float()
    denom = valid_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean = (values * valid_mask).sum(dim=1, keepdim=True) / denom
    var = ((values - mean).pow(2) * valid_mask).sum(dim=1, keepdim=True) / denom
    normalized = (values - mean) / torch.sqrt(var + 1e-6)
    return normalized * valid_mask


def _normalize_distribution(values, valid_mask):
    valid_mask = valid_mask.float()
    values = values * valid_mask
    denom = values.sum(dim=1, keepdim=True).clamp_min(1e-6)
    return values / denom


def _build_topk_focus_mask(score, valid_mask, ratio=0.2):
    focus = torch.zeros_like(score, dtype=torch.bool)

    for b in range(score.size(0)):
        idx = torch.nonzero(valid_mask[b], as_tuple=False).flatten()
        if idx.numel() == 0:
            continue
        k = max(1, int(idx.numel() * ratio))
        k = min(k, idx.numel())
        topk_local = torch.topk(score[b, idx], k=k, dim=0).indices
        focus[b, idx[topk_local]] = True
    return focus


def sequence_curvature(values, times, mask, padding_mask):
    batch_size, seq_len, _ = values.shape
    curvature = values.new_zeros(batch_size, seq_len)
    point_valid = _point_valid(mask, padding_mask)

    for b in range(batch_size):
        idx = torch.nonzero(point_valid[b], as_tuple=False).flatten()
        if idx.numel() < 3:
            continue

        v = values[b, idx]
        t = times[b, idx]
        channel_mask = mask[b, idx].float()

        dt = (t[1:] - t[:-1]).clamp_min(1e-4).unsqueeze(-1)
        vel_mask = channel_mask[1:] * channel_mask[:-1]
        velocity = ((v[1:] - v[:-1]) / dt) * vel_mask
        acc_dt = (t[2:] - t[1:-1]).clamp_min(1e-4).unsqueeze(-1)
        acc_mask = vel_mask[1:] * vel_mask[:-1]
        accel = ((velocity[1:] - velocity[:-1]) / acc_dt) * acc_mask
        speed = velocity[1:].norm(dim=-1).clamp_min(1e-4)
        kappa = accel.norm(dim=-1) / (speed.pow(3) + 1e-4)
        curvature[b, idx[1:-1]] = kappa.clamp_min(0.0)

    return curvature


def _teacher_importance(target, times, mask, padding_mask, future_importance=None):
    point_valid = _point_valid(mask, padding_mask)
    true_curv = torch.log1p(sequence_curvature(target, times, mask, padding_mask).clamp_min(0.0))

    gap = torch.zeros_like(true_curv)
    if times.size(1) > 1:
        gap[:, 1:] = (times[:, 1:] - times[:, :-1]).clamp_min(0.0)
    gap = _normalize_with_mask(gap, point_valid)

    novelty = torch.zeros_like(true_curv)
    if target.size(1) > 1:
        diff_mask = (mask[:, 1:] * mask[:, :-1]).float()
        delta = ((target[:, 1:] - target[:, :-1]).abs() * diff_mask).sum(dim=-1)
        delta = delta / diff_mask.sum(dim=-1).clamp_min(1.0)
        novelty[:, 1:] = delta
    novelty = _normalize_with_mask(novelty, point_valid)
    curv_score = _normalize_with_mask(true_curv, point_valid)

    raw = curv_score + 0.45 * gap + 0.35 * novelty
    raw = torch.relu(raw) * point_valid.float()
    teacher = _normalize_distribution(raw + 1e-6 * point_valid.float(), point_valid)

    if future_importance is not None:
        pred_imp = _normalize_distribution(future_importance * point_valid.float(), point_valid)
        teacher = _normalize_distribution(0.7 * teacher + 0.3 * pred_imp, point_valid)

    return teacher, true_curv


def _directional_probs(delta, temperature):
    logits = torch.stack(
        [
            -delta / temperature,
            -delta.abs() / temperature,
            delta / temperature,
        ],
        dim=-1,
    )
    return torch.softmax(logits, dim=-1)


def _extract_segments(times, mask, padding_mask, teacher_importance, min_obs_per_patch, min_patch_span, max_patch_span, values):
    point_valid = _point_valid(mask, padding_mask)
    segments = []
    for b in range(values.size(0)):
        seg = segment_from_importance(
            times[b],
            point_valid[b],
            teacher_importance[b],
            min_obs_per_patch,
            min_patch_span,
            max_patch_span,
            values=values[b],
            obs_mask=mask[b],
        )
        segments.append(seg)
    return segments


def _temporal_kinematics(values, times, mask):
    if values.size(0) <= 1:
        empty = values.new_zeros((0, values.size(-1)))
        empty_mask = values.new_zeros((0, values.size(-1)))
        return empty, empty_mask, empty, empty_mask

    dt = (times[1:] - times[:-1]).clamp_min(1e-4).unsqueeze(-1)
    vel_mask = (mask[1:] * mask[:-1]).float()
    velocity = ((values[1:] - values[:-1]) / dt) * vel_mask

    if values.size(0) <= 2:
        empty = values.new_zeros((0, values.size(-1)))
        empty_mask = values.new_zeros((0, values.size(-1)))
        return velocity, vel_mask, empty, empty_mask

    acc_dt = (times[2:] - times[1:-1]).clamp_min(1e-4).unsqueeze(-1)
    acc_mask = (vel_mask[1:] * vel_mask[:-1]).float()
    accel = ((velocity[1:] - velocity[:-1]) / acc_dt) * acc_mask
    return velocity, vel_mask, accel, acc_mask


def _scalar_std(values):
    if values.numel() <= 1:
        return values.new_tensor(0.0)
    return values.std(unbiased=False)


def _flatten_valid(values, valid_mask):
    valid = valid_mask.bool()
    if valid.sum() == 0:
        return values.new_zeros(0)
    return values[valid]


def point_loss(pred, target, mask, coarse_pred=None, refine_residual=None, huber_delta=1.0):
    mse = masked_mse(pred, target, mask)
    huber = masked_huber(pred, target, mask, delta=huber_delta)
    total = huber + 0.5 * mse

    coarse = pred.new_tensor(0.0)
    if coarse_pred is not None:
        coarse = masked_huber(coarse_pred, target, mask, delta=huber_delta) + 0.5 * masked_mse(coarse_pred, target, mask)
        total = total + 0.25 * coarse

    refine_reg = pred.new_tensor(0.0)
    if refine_residual is not None:
        refine_reg = masked_reduce(refine_residual.abs(), mask)
        total = total + 0.02 * refine_reg

    return total, {
        "point_huber": huber,
        "point_mse": mse,
        "coarse": coarse,
        "refine_reg": refine_reg,
    }


def curvature_loss(pred, target, times, mask, padding_mask, teacher_importance, lambda_obs_curv):
    point_mask = (~padding_mask).unsqueeze(-1) & mask.bool()
    pred_curv = torch.log1p(sequence_curvature(pred, times, mask, padding_mask).clamp_min(0.0))
    true_curv = torch.log1p(sequence_curvature(target, times, mask, padding_mask).clamp_min(0.0))
    curv_mask = _point_valid(mask, padding_mask)
    focus_mask = _build_topk_focus_mask(teacher_importance, curv_mask, ratio=0.2)

    # Keep a light keypoint reconstruction term so curvature supervision does not collapse into a second MSE.
    key_recon = masked_huber(
        pred,
        target,
        point_mask.float() * focus_mask.unsqueeze(-1).float(),
        delta=1.0,
    )

    focal_curv = masked_reduce((pred_curv - true_curv).abs(), focus_mask)
    pred_dist = _normalize_distribution(pred_curv.clamp_min(0.0) + 1e-6, curv_mask)
    true_dist = _normalize_distribution(true_curv.clamp_min(0.0) + 1e-6, curv_mask)
    curv_dist = masked_reduce((pred_dist - true_dist).abs(), curv_mask)

    obs_curv = 0.7 * focal_curv + 0.3 * curv_dist
    total = 0.2 * key_recon + lambda_obs_curv * obs_curv
    return total, {
        "curv_recon": key_recon,
        "obs_curv": obs_curv,
        "curv_dist": curv_dist,
    }


def _patch_dynamics_profile(values, times, mask):
    velocity, vel_mask, accel, acc_mask = _temporal_kinematics(values, times, mask)

    vel_valid = _flatten_valid(velocity, vel_mask)
    acc_valid = _flatten_valid(accel, acc_mask)

    if vel_valid.numel() == 0:
        zero_scalar = values.new_tensor(0.0)
        zero_vec = values.new_zeros((0, values.size(-1)))
        return {
            "vel_shape": zero_vec,
            "vel_mask": zero_vec,
            "acc_shape": zero_vec,
            "acc_mask": zero_vec,
            "tv": zero_scalar,
            "vol": zero_scalar,
            "mono": zero_scalar,
        }

    vel_scale = vel_valid.abs().mean().clamp_min(1e-6)
    vel_shape = velocity / vel_scale
    tv = vel_valid.abs().mean()
    vol = _scalar_std(vel_valid)
    mono = (vel_valid > 0).float().mean()

    if acc_valid.numel() == 0:
        acc_shape = values.new_tensor(0.0)
    else:
        acc_scale = acc_valid.abs().mean().clamp_min(1e-6)
        acc_shape = accel / acc_scale

    return {
        "vel_shape": vel_shape,
        "vel_mask": vel_mask,
        "acc_shape": acc_shape,
        "acc_mask": acc_mask,
        "tv": tv,
        "vol": vol,
        "mono": mono,
    }


def dynamics_loss(pred, target, times, mask, padding_mask, teacher_importance, min_obs_per_patch, min_patch_span, max_patch_span):
    batch_segments = _extract_segments(
        times,
        mask,
        padding_mask,
        teacher_importance,
        min_obs_per_patch,
        min_patch_span,
        max_patch_span,
        target,
    )

    batch_losses = []
    patch_counter = 0
    for b, segments in enumerate(batch_segments):
        if not segments:
            continue

        patch_losses = []
        patch_weights = []
        for seg in segments:
            idx = torch.as_tensor(seg, device=pred.device, dtype=torch.long)
            pred_profile = _patch_dynamics_profile(pred[b, idx], times[b, idx], mask[b, idx].float())
            true_profile = _patch_dynamics_profile(target[b, idx], times[b, idx], mask[b, idx].float())

            vel_loss = pred.new_tensor(0.0)
            if isinstance(pred_profile["vel_shape"], torch.Tensor) and pred_profile["vel_shape"].numel() > 0:
                vel_loss = masked_reduce(
                    (pred_profile["vel_shape"] - true_profile["vel_shape"]).abs(),
                    pred_profile["vel_mask"],
                )

            acc_loss = pred.new_tensor(0.0)
            if isinstance(pred_profile["acc_shape"], torch.Tensor) and pred_profile["acc_shape"].numel() > 0:
                acc_loss = masked_reduce(
                    (pred_profile["acc_shape"] - true_profile["acc_shape"]).abs(),
                    pred_profile["acc_mask"],
                )

            tv_loss = (pred_profile["tv"] - true_profile["tv"]).abs()
            vol_loss = (pred_profile["vol"] - true_profile["vol"]).abs()
            mono_loss = (pred_profile["mono"] - true_profile["mono"]).abs()

            patch_loss = vel_loss + 0.75 * acc_loss + 0.35 * tv_loss + 0.35 * vol_loss + 0.25 * mono_loss
            patch_weight = teacher_importance[b, idx].mean().detach() + 1e-6
            patch_losses.append(patch_loss * patch_weight)
            patch_weights.append(patch_weight)
            patch_counter += 1

        if patch_losses:
            batch_losses.append(torch.stack(patch_losses).sum() / torch.stack(patch_weights).sum().clamp_min(1e-6))

    if not batch_losses:
        return pred.new_tensor(0.0), {"dyn_patch_count": pred.new_tensor(0.0)}
    return torch.stack(batch_losses).mean(), {"dyn_patch_count": pred.new_tensor(float(patch_counter))}


def _patch_summary(values, times, mask):
    point_valid = mask.any(dim=-1)
    if point_valid.sum() == 0:
        zero = values.new_tensor(0.0)
        return torch.stack([zero, zero, zero, zero, zero])

    valid_values = values[point_valid]
    valid_mask = mask[point_valid].float()
    valid_times = times[point_valid]

    level = (valid_values * valid_mask).sum() / valid_mask.sum().clamp_min(1e-6)
    amplitude = torch.sqrt(((valid_values - level).pow(2) * valid_mask).sum() / valid_mask.sum().clamp_min(1e-6) + 1e-6)

    if valid_values.size(0) > 1:
        dt = (valid_times[1:] - valid_times[:-1]).clamp_min(1e-4).unsqueeze(-1)
        diff_mask = valid_mask[1:] * valid_mask[:-1]
        velocity = ((valid_values[1:] - valid_values[:-1]) / dt) * diff_mask
        slope = velocity.sum() / diff_mask.sum().clamp_min(1e-6)
    else:
        slope = values.new_tensor(0.0)

    curv = sequence_curvature(
        values.unsqueeze(0),
        times.unsqueeze(0),
        mask.unsqueeze(0),
        (~point_valid).unsqueeze(0),
    )[0, point_valid]
    curv_mean = curv.mean() if curv.numel() > 0 else values.new_tensor(0.0)

    trend = valid_values[-1].mean() - valid_values[0].mean()
    return torch.stack([level, slope, curv_mean, trend, amplitude])


def relation_loss(pred, target, times, mask, padding_mask, teacher_importance, min_obs_per_patch, min_patch_span, max_patch_span):
    batch_segments = _extract_segments(
        times,
        mask,
        padding_mask,
        teacher_importance,
        min_obs_per_patch,
        min_patch_span,
        max_patch_span,
        target,
    )

    batch_losses = []
    pair_counter = 0
    for b, segments in enumerate(batch_segments):
        if len(segments) < 2:
            continue

        pred_summaries = []
        true_summaries = []
        segment_weights = []
        for seg in segments:
            idx = torch.as_tensor(seg, device=pred.device, dtype=torch.long)
            pred_summaries.append(_patch_summary(pred[b, idx], times[b, idx], mask[b, idx].float()))
            true_summaries.append(_patch_summary(target[b, idx], times[b, idx], mask[b, idx].float()))
            segment_weights.append(teacher_importance[b, idx].mean().detach() + 1e-6)

        pred_summaries = torch.stack(pred_summaries)
        true_summaries = torch.stack(true_summaries)
        segment_weights = torch.stack(segment_weights)

        relation_terms = []
        relation_weights = []
        scale = true_summaries[:, 4].mean().clamp_min(1e-3)
        temp = scale + 1e-3

        for i in range(pred_summaries.size(0)):
            for j in range(i + 1, pred_summaries.size(0)):
                pred_delta = pred_summaries[j] - pred_summaries[i]
                true_delta = true_summaries[j] - true_summaries[i]

                level_term = (torch.tanh(pred_delta[0] / scale) - torch.tanh(true_delta[0] / scale)).abs()
                slope_term = (torch.tanh(pred_delta[1] / scale) - torch.tanh(true_delta[1] / scale)).abs()
                curv_term = (pred_delta[2] - true_delta[2]).abs()
                trend_term = (torch.tanh(pred_delta[3] / scale) - torch.tanh(true_delta[3] / scale)).abs()

                pred_probs = _directional_probs(pred_delta[3], temp)
                true_probs = _directional_probs(true_delta[3], temp)
                dir_term = -(true_probs * torch.log(pred_probs.clamp_min(1e-6))).sum()

                relation_loss_ij = level_term + 0.75 * slope_term + 0.5 * curv_term + 0.75 * trend_term + 0.35 * dir_term
                pair_weight = 0.5 * (segment_weights[i] + segment_weights[j])
                relation_terms.append(relation_loss_ij * pair_weight)
                relation_weights.append(pair_weight)
                pair_counter += 1

        if relation_terms:
            batch_losses.append(torch.stack(relation_terms).sum() / torch.stack(relation_weights).sum().clamp_min(1e-6))

    if not batch_losses:
        return pred.new_tensor(0.0), {"rel_pair_count": pred.new_tensor(0.0)}
    return torch.stack(batch_losses).mean(), {"rel_pair_count": pred.new_tensor(float(pair_counter))}


def importance_loss(future_importance, teacher_importance, mask, padding_mask):
    point_valid = _point_valid(mask, padding_mask)
    return masked_reduce((future_importance - teacher_importance).abs(), point_valid)


def _avg_patch_num(patch_counts, ref_tensor):
    if patch_counts is None:
        return ref_tensor.new_tensor(0.0)
    if torch.is_tensor(patch_counts):
        return patch_counts.float().mean()
    if isinstance(patch_counts, list) and len(patch_counts) > 0:
        values = [float(x.item()) if torch.is_tensor(x) else float(x) for x in patch_counts]
        return ref_tensor.new_tensor(sum(values) / len(values))
    return ref_tensor.new_tensor(0.0)


def compute_losses(model_output, batch, args):
    pred = model_output["pred"]
    target = batch["fut_values"]
    times = batch["fut_times"]
    mask = batch["fut_mask"]
    padding_mask = batch["fut_padding_mask"]
    point_mask = mask * (~padding_mask).unsqueeze(-1).float()

    lambda_curv = getattr(args, "lambda_curv", getattr(args, "curv_lambda", 1.0))
    lambda_dyn = getattr(args, "lambda_dyn", getattr(args, "intra_patch_lambda", 1.0))
    lambda_rel = getattr(args, "lambda_rel", getattr(args, "inter_patch_lambda", 1.0))
    lambda_imp = getattr(args, "lambda_imp", 0.2)
    point_lambda = getattr(args, "point_lambda", 1.0)

    coarse_pred = model_output.get("coarse_pred")
    refine_residual = model_output.get("refine_residual")
    future_importance = model_output.get("future_importance")

    point, point_parts = point_loss(
        pred,
        target,
        point_mask,
        coarse_pred=coarse_pred,
        refine_residual=refine_residual,
        huber_delta=getattr(args, "huber_delta", 1.0),
    )

    zero = pred.new_tensor(0.0)
    curv = zero
    dyn = zero
    rel = zero
    imp = zero
    true_curv = zero
    curv_parts = {"curv_recon": zero, "obs_curv": zero, "curv_dist": zero}
    dyn_parts = {"dyn_patch_count": zero}
    rel_parts = {"rel_pair_count": zero}

    need_teacher = (
        lambda_curv > 0
        or lambda_dyn > 0
        or lambda_rel > 0
        or (lambda_imp > 0 and future_importance is not None)
    )
    teacher_importance = None
    if need_teacher:
        teacher_importance, true_curv = _teacher_importance(target, times, mask, padding_mask, future_importance)

    if lambda_curv > 0 and teacher_importance is not None:
        curv, curv_parts = curvature_loss(
            pred,
            target,
            times,
            mask,
            padding_mask,
            teacher_importance,
            getattr(args, "lambda_obs_curv", 0.5),
        )

    if lambda_dyn > 0 and teacher_importance is not None:
        dyn, dyn_parts = dynamics_loss(
            pred,
            target,
            times,
            mask,
            padding_mask,
            teacher_importance,
            args.min_obs_per_patch,
            args.min_patch_span,
            args.max_patch_span,
        )

    if lambda_rel > 0 and teacher_importance is not None:
        rel, rel_parts = relation_loss(
            pred,
            target,
            times,
            mask,
            padding_mask,
            teacher_importance,
            args.min_obs_per_patch,
            args.min_patch_span,
            args.max_patch_span,
        )

    if lambda_imp > 0 and future_importance is not None and teacher_importance is not None:
        imp = importance_loss(future_importance, teacher_importance, mask, padding_mask)

    total = point_lambda * point + lambda_curv * curv + lambda_dyn * dyn + lambda_rel * rel + lambda_imp * imp

    stats = {
        "point": point.detach(),
        "curv": curv.detach(),
        "dyn": dyn.detach(),
        "rel": rel.detach(),
        "imp": imp.detach(),
        "point_huber": point_parts["point_huber"].detach(),
        "point_mse": point_parts["point_mse"].detach(),
        "coarse": point_parts["coarse"].detach(),
        "refine_reg": point_parts["refine_reg"].detach(),
        "curv_recon": curv_parts["curv_recon"].detach(),
        "obs_curv": curv_parts["obs_curv"].detach(),
        "curv_dist": curv_parts["curv_dist"].detach(),
        "avg_patch_num": _avg_patch_num(model_output.get("patch_counts"), pred).detach(),
        "teacher_curv_mean": true_curv.mean().detach(),
        "dyn_patch_count": dyn_parts["dyn_patch_count"].detach(),
        "rel_pair_count": rel_parts["rel_pair_count"].detach(),
    }
    return total, stats
