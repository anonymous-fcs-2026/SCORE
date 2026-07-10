from typing import Dict, List, Optional, Sequence, Union

import torch


__all__ = [
    "parse_variable_groups",
    "flatten_token_layout",
    "build_variable_isolation_mask",
    "build_refinement_mask",
    "build_patch_scale_ids",
    "combine_attention_masks",
    "to_additive_mask",
]


TensorLikeGroups = Union[torch.Tensor, Sequence[int], Dict[int, int], str, None]


def _as_long_tensor(values, device=None):
    if torch.is_tensor(values):
        return values.to(device=device, dtype=torch.long)
    return torch.as_tensor(values, dtype=torch.long, device=device)


def _split_group_spec(group_spec: str) -> List[List[int]]:
    group_spec = group_spec.strip()
    if group_spec == "":
        return []

    groups = []
    for raw_group in group_spec.replace(";", "|").split("|"):
        raw_group = raw_group.strip()
        if raw_group == "":
            continue
        members = []
        for token in raw_group.replace(",", " ").split():
            members.append(int(token))
        if members:
            groups.append(members)
    return groups


def parse_variable_groups(group_spec: Optional[str], num_variables: Optional[int] = None, device=None) -> torch.Tensor:
    """Parse a variable grouping string into a variable-to-group map.

    The expected string format is "0,1,2|3,4|5". Variables in the same
    segment share one group id and can attend to each other under M_var.
    Variables not mentioned in the spec are assigned their own groups.

    If group_spec is empty, each variable is isolated as its own group.
    """

    groups = _split_group_spec(group_spec or "")
    if num_variables is None:
        if not groups:
            raise ValueError("num_variables is required when group_spec is empty.")
        num_variables = max(max(group) for group in groups) + 1

    if num_variables <= 0:
        raise ValueError("num_variables must be positive.")

    variable_to_group = torch.full((num_variables,), -1, dtype=torch.long, device=device)
    next_group_id = 0
    seen = set()

    for group in groups:
        if len(group) == 0:
            continue
        for var_id in group:
            if var_id < 0 or var_id >= num_variables:
                raise ValueError(f"Variable id {var_id} is outside [0, {num_variables}).")
            if var_id in seen:
                raise ValueError(f"Variable id {var_id} appears in more than one group.")
            seen.add(var_id)
            variable_to_group[var_id] = next_group_id
        next_group_id += 1

    for var_id in range(num_variables):
        if int(variable_to_group[var_id].item()) < 0:
            variable_to_group[var_id] = next_group_id
            next_group_id += 1

    return variable_to_group


def _coerce_group_map(variable_groups: TensorLikeGroups, variable_ids: torch.Tensor) -> torch.Tensor:
    if variable_groups is None:
        return variable_ids

    device = variable_ids.device
    max_var_id = int(variable_ids.max().item()) if variable_ids.numel() > 0 else -1

    if isinstance(variable_groups, str):
        group_map = parse_variable_groups(variable_groups, max_var_id + 1, device=device)
    elif isinstance(variable_groups, dict):
        group_map = torch.arange(max_var_id + 1, dtype=torch.long, device=device)
        for var_id, group_id in variable_groups.items():
            var_id = int(var_id)
            group_id = int(group_id)
            if var_id < 0 or var_id > max_var_id:
                continue
            group_map[var_id] = group_id
    else:
        group_map = _as_long_tensor(variable_groups, device=device)

    if group_map.dim() != 1:
        raise ValueError("variable_groups must be a 1D variable-to-group mapping.")
    if max_var_id >= group_map.numel():
        raise ValueError("variable_groups is shorter than the maximum variable id.")
    if (variable_ids < 0).any():
        raise ValueError("variable_ids must be non-negative.")

    return group_map[variable_ids]


def flatten_token_layout(values: torch.Tensor) -> torch.Tensor:
    """Flatten patch-variable shaped metadata into token metadata.

    Shapes are preserved for [N] and [B, N]. Shapes like [B, P, C] are
    flattened into [B, P*C], matching a token layout created from
    patch_tokens.reshape(B, P*C, D).
    """

    if values.dim() <= 2:
        return values
    return values.reshape(values.size(0), -1)


def _pairwise_valid_mask(query_valid: Optional[torch.Tensor], key_valid: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if query_valid is None and key_valid is None:
        return None
    if query_valid is None:
        query_valid = torch.ones(
            key_valid.shape[:-1] + (1,),
            dtype=torch.bool,
            device=key_valid.device,
        )
    if key_valid is None:
        key_valid = torch.ones(
            query_valid.shape[:-1] + (1,),
            dtype=torch.bool,
            device=query_valid.device,
        )

    query_valid = flatten_token_layout(query_valid).bool()
    key_valid = flatten_token_layout(key_valid).bool()

    if query_valid.dim() == 1 and key_valid.dim() == 1:
        return query_valid.unsqueeze(-1) & key_valid.unsqueeze(-2)
    if query_valid.dim() == 1:
        query_valid = query_valid.unsqueeze(0).expand(key_valid.size(0), -1)
    if key_valid.dim() == 1:
        key_valid = key_valid.unsqueeze(0).expand(query_valid.size(0), -1)
    return query_valid.unsqueeze(-1) & key_valid.unsqueeze(-2)


def build_variable_isolation_mask(
    variable_ids: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    variable_groups: TensorLikeGroups = None,
    allow_self: bool = True,
) -> torch.Tensor:
    """Build M_var as a boolean attention mask.

    Returned mask uses the PyTorch convention: True means "block this
    query-key edge". With variable_groups=None, every variable is isolated
    from all other variables. With groups, variables in the same group can
    communicate.

    Args:
        variable_ids: [N], [B, N], or [B, P, C] variable ids per token.
        valid_mask: Optional valid-token mask with the same token layout.
        variable_groups: Optional variable-to-group mapping, dict, or group
            spec string such as "0,1|2,3|4".
        allow_self: If False, even each token's self edge is blocked.

    Returns:
        Boolean mask shaped [N, N] or [B, N, N].
    """

    variable_ids = flatten_token_layout(variable_ids).long()
    group_ids = _coerce_group_map(variable_groups, variable_ids)

    same_group = group_ids.unsqueeze(-1) == group_ids.unsqueeze(-2)
    if not allow_self:
        eye = torch.eye(same_group.size(-1), dtype=torch.bool, device=same_group.device)
        while eye.dim() < same_group.dim():
            eye = eye.unsqueeze(0)
        same_group = same_group & ~eye

    allowed = same_group
    pair_valid = _pairwise_valid_mask(valid_mask, valid_mask)
    if pair_valid is not None:
        allowed = allowed & pair_valid

    return ~allowed


def build_refinement_mask(
    query_scale_ids: torch.Tensor,
    key_scale_ids: Optional[torch.Tensor] = None,
    query_valid_mask: Optional[torch.Tensor] = None,
    key_valid_mask: Optional[torch.Tensor] = None,
    mode: str = "coarse_to_fine",
    coarse_id: int = 0,
) -> torch.Tensor:
    """Build M_ref as a boolean attention mask.

    Scale ids are assumed to be ordered from coarse to fine, e.g. 0 is
    coarse and larger values are finer. The default "coarse_to_fine" mode
    implements a strict one-way refinement rule:

    - coarse queries can only attend coarse keys;
    - finer queries can only attend strictly coarser keys;
    - coarse queries cannot attend fine keys.

    Other modes:
        "coarse_only": every valid query can only attend coarse keys.
        "lower_or_equal": each query can attend same or coarser scale keys.
        "none": no scale-based blocking, only validity masking.
    """

    if key_scale_ids is None:
        key_scale_ids = query_scale_ids

    q_scale = flatten_token_layout(query_scale_ids).long()
    k_scale = flatten_token_layout(key_scale_ids).long().to(q_scale.device)

    if q_scale.dim() == 1 and k_scale.dim() == 1:
        q = q_scale.unsqueeze(-1)
        k = k_scale.unsqueeze(-2)
    else:
        if q_scale.dim() == 1:
            q_scale = q_scale.unsqueeze(0).expand(k_scale.size(0), -1)
        if k_scale.dim() == 1:
            k_scale = k_scale.unsqueeze(0).expand(q_scale.size(0), -1)
        q = q_scale.unsqueeze(-1)
        k = k_scale.unsqueeze(-2)

    mode = mode.lower()
    if mode == "none":
        allowed = torch.ones_like(q == k, dtype=torch.bool)
    elif mode == "coarse_only":
        allowed = k == int(coarse_id)
    elif mode == "lower_or_equal":
        allowed = k <= q
    elif mode in ("coarse_to_fine", "strict_lower"):
        coarse_self = (q == int(coarse_id)) & (k == int(coarse_id))
        finer_from_coarser = (q > int(coarse_id)) & (k < q)
        allowed = coarse_self | finer_from_coarser
    else:
        raise ValueError(f"Unsupported refinement mask mode: {mode}")

    pair_valid = _pairwise_valid_mask(query_valid_mask, key_valid_mask)
    if pair_valid is not None:
        allowed = allowed & pair_valid.to(allowed.device)

    return ~allowed


def _masked_quantile(values: torch.Tensor, valid_mask: torch.Tensor, q: float) -> torch.Tensor:
    q = float(max(0.0, min(1.0, q)))
    out = values.new_zeros(values.size(0))
    for batch_idx in range(values.size(0)):
        valid_values = values[batch_idx][valid_mask[batch_idx]]
        if valid_values.numel() == 0:
            out[batch_idx] = 0.0
        else:
            out[batch_idx] = torch.quantile(valid_values.float(), q).to(values.dtype)
    return out


def build_patch_scale_ids(
    patch_importance: torch.Tensor,
    patch_padding_mask: Optional[torch.Tensor] = None,
    patch_spans: Optional[torch.Tensor] = None,
    fine_quantile: float = 0.7,
    coarse_quantile: float = 0.5,
) -> torch.Tensor:
    """Assign patch scale ids from curvature importance and optional spans.

    Output convention:
        0: coarse/low-curvature token
        1: middle/default token
        2: fine/high-curvature token

    High-importance patches are treated as fine. If patch_spans is given,
    long low-importance patches are made coarse, which matches the intended
    low-curvature long-patch role.
    """

    if patch_importance.dim() != 2:
        raise ValueError("patch_importance must have shape [B, P].")

    valid = torch.ones_like(patch_importance, dtype=torch.bool)
    if patch_padding_mask is not None:
        valid = ~patch_padding_mask.bool()

    fine_threshold = _masked_quantile(patch_importance, valid, fine_quantile).unsqueeze(-1)
    scale_ids = torch.ones_like(patch_importance, dtype=torch.long)
    scale_ids = torch.where(patch_importance >= fine_threshold, torch.full_like(scale_ids, 2), scale_ids)

    if patch_spans is not None:
        if patch_spans.shape != patch_importance.shape:
            raise ValueError("patch_spans must match patch_importance shape.")
        coarse_threshold = _masked_quantile(patch_importance, valid, coarse_quantile).unsqueeze(-1)
        span_threshold = _masked_quantile(patch_spans, valid, coarse_quantile).unsqueeze(-1)
        coarse = (patch_importance <= coarse_threshold) & (patch_spans >= span_threshold)
        scale_ids = torch.where(coarse, torch.zeros_like(scale_ids), scale_ids)
    else:
        coarse_threshold = _masked_quantile(patch_importance, valid, coarse_quantile).unsqueeze(-1)
        scale_ids = torch.where(patch_importance <= coarse_threshold, torch.zeros_like(scale_ids), scale_ids)

    scale_ids = torch.where(valid, scale_ids, torch.zeros_like(scale_ids))
    return scale_ids


def combine_attention_masks(*masks: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """Combine boolean attention masks with logical OR."""

    combined = None
    for mask in masks:
        if mask is None:
            continue
        mask = mask.bool()
        combined = mask if combined is None else (combined | mask)
    return combined


def to_additive_mask(mask: torch.Tensor, dtype=None, mask_value: Optional[float] = None) -> torch.Tensor:
    """Convert a boolean block mask to an additive attention mask."""

    if dtype is None:
        dtype = torch.float32
    if mask_value is None:
        mask_value = torch.finfo(dtype).min
    additive = torch.zeros(mask.shape, dtype=dtype, device=mask.device)
    return additive.masked_fill(mask.bool(), mask_value)
