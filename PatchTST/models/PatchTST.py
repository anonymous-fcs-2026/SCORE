__all__ = ['PatchTST']

from typing import Optional
import math

import torch
from torch import nn
from torch import Tensor

from layers.PatchTST_backbone import PatchTST_backbone, TSTEncoder
from layers.PatchTST_layers import series_decomp, PositionalEncoding
from layers.imts_ode import ObservationEncoder, VariableObservationEncoder, LatentODEEncoder, CurvatureEstimator, build_delta_t
from layers.adaptive_patching import AdaptivePatchTokenizer
from layers.structure_masks import build_refinement_mask, build_variable_isolation_mask
from layers.structured_attention import HardMaskedCrossAttentionBlock, HardMaskedEncoderLayer
from layers.dynamic_routing import CurvatureGuidedRouter


def masked_softmax(logits, mask, dim=-1, eps=1e-6):
    mask = mask.bool()
    masked_logits = logits.masked_fill(~mask, -1e4)
    probs = torch.softmax(masked_logits, dim=dim)
    probs = probs * mask.float()
    denom = probs.sum(dim=dim, keepdim=True).clamp_min(eps)
    return probs / denom


def masked_weighted_sum(values, weights, mask):
    weights = weights * mask.float()
    denom = weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
    return (values * weights.unsqueeze(-1)).sum(dim=1) / denom


class LegacyPatchTSTModel(nn.Module):
    def __init__(
        self,
        configs,
        max_seq_len: Optional[int] = 1024,
        d_k: Optional[int] = None,
        d_v: Optional[int] = None,
        norm: str = 'BatchNorm',
        attn_dropout: float = 0.,
        act: str = "gelu",
        key_padding_mask: bool = 'auto',
        padding_var: Optional[int] = None,
        attn_mask: Optional[Tensor] = None,
        res_attention: bool = True,
        pre_norm: bool = False,
        store_attn: bool = False,
        pe: str = 'zeros',
        learn_pe: bool = True,
        pretrain_head: bool = False,
        head_type='flatten',
        verbose: bool = False,
        **kwargs,
    ):
        super().__init__()

        c_in = configs.enc_in
        context_window = configs.seq_len
        target_window = configs.pred_len
        n_layers = configs.e_layers
        n_heads = configs.n_heads
        d_model = configs.d_model
        d_ff = configs.d_ff
        dropout = configs.dropout
        fc_dropout = configs.fc_dropout
        head_dropout = configs.head_dropout
        individual = configs.individual
        patch_len = configs.patch_len
        stride = configs.stride
        padding_patch = configs.padding_patch
        revin = configs.revin
        affine = configs.affine
        subtract_last = configs.subtract_last
        decomposition = configs.decomposition
        kernel_size = configs.kernel_size

        self.decomposition = decomposition
        if self.decomposition:
            self.decomp_module = series_decomp(kernel_size)
            self.model_trend = PatchTST_backbone(
                c_in=c_in, context_window=context_window, target_window=target_window, patch_len=patch_len, stride=stride,
                max_seq_len=max_seq_len, n_layers=n_layers, d_model=d_model, n_heads=n_heads, d_k=d_k, d_v=d_v, d_ff=d_ff,
                norm=norm, attn_dropout=attn_dropout, dropout=dropout, act=act, key_padding_mask=key_padding_mask,
                padding_var=padding_var, attn_mask=attn_mask, res_attention=res_attention, pre_norm=pre_norm,
                store_attn=store_attn, pe=pe, learn_pe=learn_pe, fc_dropout=fc_dropout, head_dropout=head_dropout,
                padding_patch=padding_patch, pretrain_head=pretrain_head, head_type=head_type, individual=individual,
                revin=revin, affine=affine, subtract_last=subtract_last, verbose=verbose, **kwargs
            )
            self.model_res = PatchTST_backbone(
                c_in=c_in, context_window=context_window, target_window=target_window, patch_len=patch_len, stride=stride,
                max_seq_len=max_seq_len, n_layers=n_layers, d_model=d_model, n_heads=n_heads, d_k=d_k, d_v=d_v, d_ff=d_ff,
                norm=norm, attn_dropout=attn_dropout, dropout=dropout, act=act, key_padding_mask=key_padding_mask,
                padding_var=padding_var, attn_mask=attn_mask, res_attention=res_attention, pre_norm=pre_norm,
                store_attn=store_attn, pe=pe, learn_pe=learn_pe, fc_dropout=fc_dropout, head_dropout=head_dropout,
                padding_patch=padding_patch, pretrain_head=pretrain_head, head_type=head_type, individual=individual,
                revin=revin, affine=affine, subtract_last=subtract_last, verbose=verbose, **kwargs
            )
        else:
            self.model = PatchTST_backbone(
                c_in=c_in, context_window=context_window, target_window=target_window, patch_len=patch_len, stride=stride,
                max_seq_len=max_seq_len, n_layers=n_layers, d_model=d_model, n_heads=n_heads, d_k=d_k, d_v=d_v, d_ff=d_ff,
                norm=norm, attn_dropout=attn_dropout, dropout=dropout, act=act, key_padding_mask=key_padding_mask,
                padding_var=padding_var, attn_mask=attn_mask, res_attention=res_attention, pre_norm=pre_norm,
                store_attn=store_attn, pe=pe, learn_pe=learn_pe, fc_dropout=fc_dropout, head_dropout=head_dropout,
                padding_patch=padding_patch, pretrain_head=pretrain_head, head_type=head_type, individual=individual,
                revin=revin, affine=affine, subtract_last=subtract_last, verbose=verbose, **kwargs
            )

    def forward(self, x, batch_x_time=None, batch_x_mask=None, fut_times=None, padding_mask=None):
        if self.decomposition:
            res_init, trend_init = self.decomp_module(x)
            res_init, trend_init = res_init.permute(0, 2, 1), trend_init.permute(0, 2, 1)
            res = self.model_res(res_init)
            trend = self.model_trend(trend_init)
            x = res + trend
            x = x.permute(0, 2, 1)
        else:
            x = x.permute(0, 2, 1)
            x = self.model(x)
            x = x.permute(0, 2, 1)
        return x


class PatchStructureEncoder(nn.Module):
    def __init__(
        self,
        d_model,
        n_heads,
        d_ff,
        n_layers,
        dropout,
        use_structure_masks=True,
        var_group_spec=None,
        var_isolation_layers=1,
        dynamic_group_ids=None,
        dynamic_group_gate=None,
    ):
        super().__init__()
        self.use_structure_masks = bool(use_structure_masks)
        self.var_group_spec = var_group_spec
        self.var_isolation_layers = max(0, int(var_isolation_layers))
        self.dropout = nn.Dropout(dropout)
        self.var_encoder_layers = nn.ModuleList(
            [
                HardMaskedEncoderLayer(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                    attn_dropout=dropout,
                    activation='gelu',
                    pre_norm=False,
                )
                for _ in range(self.var_isolation_layers)
            ]
        )
        self.var_patch_fuse = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.var_patch_norm = nn.LayerNorm(d_model)
        self.encoder = TSTEncoder(
            q_len=1,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            norm='LayerNorm',
            attn_dropout=dropout,
            dropout=dropout,
            activation='gelu',
            res_attention=False,
            n_layers=n_layers,
            pre_norm=False,
            store_attn=False,
        )
        self.relation_score = nn.Sequential(
            nn.Linear(5, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.rel_q = nn.Linear(d_model, d_model)
        self.rel_k = nn.Linear(d_model, d_model)
        self.rel_v = nn.Linear(d_model, d_model)
        self.local_mixer = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
        )
        self.fuse = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.dynamic_proj = nn.Sequential(
            nn.Linear(d_model * 3 + 3, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.summary_gate = nn.Linear(d_model, 1)

    def _encode_variable_tokens(
        self,
        patch_tokens,
        patch_var_tokens,
        patch_var_valid_mask,
        patch_variable_ids,
        patch_var_importance,
        dynamic_group_ids=None,
        dynamic_group_gate=None,
    ):
        if (
            not self.use_structure_masks
            or patch_var_tokens is None
            or patch_var_valid_mask is None
            or patch_variable_ids is None
            or len(self.var_encoder_layers) == 0
        ):
            return patch_tokens, None

        batch_size, patch_num, channel_num, d_model = patch_var_tokens.shape
        patch_var_valid_mask = patch_var_valid_mask.bool()

        if dynamic_group_ids is None and self.var_group_spec in [None, ""]:
            patch_pos = PositionalEncoding(patch_num, d_model).to(patch_var_tokens.device)
            var_tokens = patch_var_tokens.permute(0, 2, 1, 3).reshape(batch_size * channel_num, patch_num, d_model)
            var_tokens = self.dropout(var_tokens + patch_pos.unsqueeze(0))
            var_valid = patch_var_valid_mask.permute(0, 2, 1).reshape(batch_size * channel_num, patch_num)
            key_padding_mask = ~var_valid

            var_attn = None
            for layer in self.var_encoder_layers:
                var_tokens, var_attn = layer(
                    var_tokens,
                    attn_mask=None,
                    key_padding_mask=key_padding_mask,
                )
                var_tokens = var_tokens * var_valid.unsqueeze(-1).float()

            var_encoded = var_tokens.reshape(batch_size, channel_num, patch_num, d_model).permute(0, 2, 1, 3)
            return self._fuse_variable_context(
                patch_tokens,
                var_encoded,
                patch_var_valid_mask,
                patch_var_importance,
                var_attn,
            )

        patch_pos = PositionalEncoding(patch_num, d_model).to(patch_var_tokens.device)
        patch_pos = patch_pos.view(1, patch_num, 1, d_model)
        flat_tokens = self.dropout(patch_var_tokens + patch_pos).reshape(batch_size, patch_num * channel_num, d_model)
        flat_valid = patch_var_valid_mask.reshape(batch_size, patch_num * channel_num)
        flat_var_ids = patch_variable_ids.reshape(batch_size, patch_num * channel_num)

        if dynamic_group_gate is not None:
            gate = torch.matmul(dynamic_group_gate, dynamic_group_gate.transpose(-1, -2))
            gate = gate.gather(1, flat_var_ids.unsqueeze(-1).expand(-1, -1, channel_num))
            gate = gate.gather(2, flat_var_ids.unsqueeze(1).expand(-1, flat_var_ids.size(1), -1))
            same = gate.clamp_min(1e-6).log()
            valid_pair = flat_valid.unsqueeze(-1) & flat_valid.unsqueeze(-2)
            var_attn_mask = same.masked_fill(~valid_pair, -1e4)
        elif dynamic_group_ids is None:
            var_attn_mask = build_variable_isolation_mask(flat_var_ids, valid_mask=flat_valid, variable_groups=self.var_group_spec)
        else:
            # Broadcast the per-sample routed group labels to every patch.
            gids = dynamic_group_ids.unsqueeze(1).expand(-1, patch_num, -1).reshape(batch_size, -1)
            same = gids.unsqueeze(-1).eq(gids.unsqueeze(-2))
            valid_pair = flat_valid.unsqueeze(-1) & flat_valid.unsqueeze(-2)
            var_attn_mask = ~(same & valid_pair)
        key_padding_mask = ~flat_valid

        var_attn = None
        for layer in self.var_encoder_layers:
            flat_tokens, var_attn = layer(
                flat_tokens,
                attn_mask=var_attn_mask,
                key_padding_mask=key_padding_mask,
            )
            flat_tokens = flat_tokens * flat_valid.unsqueeze(-1).float()

        var_encoded = flat_tokens.reshape(batch_size, patch_num, channel_num, d_model)
        return self._fuse_variable_context(
            patch_tokens,
            var_encoded,
            patch_var_valid_mask,
            patch_var_importance,
            var_attn,
        )

    def _fuse_variable_context(
        self,
        patch_tokens,
        var_encoded,
        patch_var_valid_mask,
        patch_var_importance,
        var_attn,
    ):
        if patch_var_importance is None:
            var_weight = patch_var_valid_mask.float()
        else:
            var_weight = patch_var_importance.clamp_min(0.0) * patch_var_valid_mask.float()

        valid_weight = patch_var_valid_mask.float()
        fallback_weight = valid_weight / valid_weight.sum(dim=2, keepdim=True).clamp_min(1.0)
        denom = var_weight.sum(dim=2, keepdim=True)
        var_weight = torch.where(denom > 0, var_weight / denom.clamp_min(1e-6), fallback_weight)
        var_patch_context = (var_encoded * var_weight.unsqueeze(-1)).sum(dim=2)

        fused_patch = self.var_patch_fuse(torch.cat([patch_tokens, var_patch_context], dim=-1))
        patch_tokens = self.var_patch_norm(patch_tokens + fused_patch)
        return patch_tokens, var_attn

    def _relation_features(self, patch_centers, patch_importance):
        center_delta = patch_centers.unsqueeze(1) - patch_centers.unsqueeze(2)
        abs_center_delta = center_delta.abs()
        signed_center = torch.tanh(center_delta)
        imp_delta = patch_importance.unsqueeze(1) - patch_importance.unsqueeze(2)
        proximity = torch.exp(-abs_center_delta)
        return torch.stack(
            [center_delta, abs_center_delta, signed_center, imp_delta, proximity],
            dim=-1,
        )

    def forward(
        self,
        patch_tokens,
        patch_padding_mask,
        patch_centers,
        patch_importance,
        patch_var_tokens=None,
        patch_var_valid_mask=None,
        patch_variable_ids=None,
        patch_var_importance=None,
        dynamic_group_ids=None,
        dynamic_group_gate=None,
    ):
        patch_padding_mask = patch_padding_mask.bool()
        patch_valid = ~patch_padding_mask
        patch_num = patch_tokens.size(1)

        patch_tokens, var_attn = self._encode_variable_tokens(
            patch_tokens,
            patch_var_tokens,
            patch_var_valid_mask,
            patch_variable_ids,
            patch_var_importance,
            dynamic_group_ids,
            dynamic_group_gate,
        )

        pos = PositionalEncoding(patch_num, patch_tokens.size(-1)).to(patch_tokens.device)
        base = self.encoder(self.dropout(patch_tokens + pos.unsqueeze(0)), key_padding_mask=patch_padding_mask)

        rel_feat = self._relation_features(patch_centers, patch_importance)
        rel_bias = self.relation_score(rel_feat).squeeze(-1)
        content_score = torch.matmul(self.rel_q(base), self.rel_k(base).transpose(1, 2)) / math.sqrt(base.size(-1))
        pair_mask = patch_valid.unsqueeze(1) & patch_valid.unsqueeze(2)
        relation_attn = masked_softmax(content_score + rel_bias, pair_mask, dim=-1)
        relation_ctx = torch.matmul(relation_attn, self.rel_v(base))

        local_ctx = self.local_mixer(base.transpose(1, 2)).transpose(1, 2)
        fused = self.fuse(torch.cat([base, relation_ctx, local_ctx], dim=-1))
        encoded = self.out_norm(base + fused)
        encoded = encoded * patch_valid.unsqueeze(-1).float()

        prev_encoded = torch.roll(encoded, shifts=1, dims=1)
        next_encoded = torch.roll(encoded, shifts=-1, dims=1)
        prev_encoded[:, 0] = 0.0
        next_encoded[:, -1] = 0.0

        prev_dt = patch_centers - torch.roll(patch_centers, shifts=1, dims=1)
        next_dt = torch.roll(patch_centers, shifts=-1, dims=1) - patch_centers
        prev_dt[:, 0] = 0.0
        next_dt[:, -1] = 0.0

        dynamic_tokens = self.dynamic_proj(
            torch.cat(
                [
                    encoded,
                    encoded - prev_encoded,
                    next_encoded - encoded,
                    prev_dt.unsqueeze(-1),
                    next_dt.unsqueeze(-1),
                    patch_importance.unsqueeze(-1),
                ],
                dim=-1,
            )
        )
        dynamic_tokens = dynamic_tokens * patch_valid.unsqueeze(-1).float()

        summary_logits = self.summary_gate(encoded).squeeze(-1) + patch_importance
        summary_weights = masked_softmax(summary_logits, patch_valid, dim=1)
        summary = masked_weighted_sum(encoded, summary_weights, patch_valid)
        return encoded, dynamic_tokens, summary, relation_attn, var_attn


class QueryTimeDecoder(nn.Module):
    def __init__(self, d_model, c_out, n_heads, d_ff, dropout=0.1, refine_mask_mode='coarse_to_fine'):
        super().__init__()
        self.refine_mask_mode = refine_mask_mode
        self.query_proj = nn.Sequential(
            nn.Linear(6, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.center_proj = nn.Sequential(
            nn.Linear(6, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.struct_key = nn.Linear(d_model, d_model)
        self.struct_value = nn.Linear(d_model, d_model)
        self.dynamic_key = nn.Linear(d_model, d_model)
        self.dynamic_value = nn.Linear(d_model, d_model)
        self.refine_cross = HardMaskedCrossAttentionBlock(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            dropout=dropout,
            attn_dropout=dropout,
            activation='gelu',
            pre_norm=False,
        )
        self.summary_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.fusion = nn.Sequential(
            nn.Linear(d_model * 4, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.coarse_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, c_out),
        )
        self.refine_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, c_out),
        )
        self.residual_scale = nn.Parameter(torch.tensor(0.15))

    def _time_features(self, times, reference):
        rel = times - reference
        rel_abs = rel.abs()
        return torch.stack(
            [
                rel,
                torch.sin(rel),
                torch.cos(rel),
                torch.tanh(rel),
                rel * rel,
                torch.sign(rel) * torch.sqrt(rel_abs + 1e-6),
            ],
            dim=-1,
        )

    def forward(
        self,
        fut_times,
        hist_start_times,
        patch_centers,
        context_tokens,
        dynamic_tokens,
        patch_summary,
        latent_summary,
        patch_padding_mask,
        patch_importance,
        patch_scale_ids=None,
        future_latent=None,
    ):
        patch_padding_mask = patch_padding_mask.bool()
        patch_valid = ~patch_padding_mask
        if patch_scale_ids is None:
            patch_scale_ids = torch.zeros_like(patch_importance, dtype=torch.long)
        else:
            patch_scale_ids = patch_scale_ids.long()

        query_time = self._time_features(fut_times, hist_start_times.unsqueeze(-1))
        center_time = self._time_features(patch_centers, hist_start_times.unsqueeze(-1))
        query = self.query_proj(query_time)

        center_bias = self.center_proj(center_time)
        importance_bias = torch.log1p(patch_importance.clamp_min(0.0)).unsqueeze(1)

        refine_mask = build_refinement_mask(
            patch_scale_ids,
            patch_scale_ids,
            query_valid_mask=patch_valid,
            key_valid_mask=patch_valid,
            mode=self.refine_mask_mode,
        )
        refined_dynamic_tokens, refine_attn = self.refine_cross(
            query=dynamic_tokens,
            key=context_tokens,
            value=context_tokens,
            attn_mask=refine_mask,
            key_padding_mask=patch_padding_mask,
        )
        refined_dynamic_tokens = refined_dynamic_tokens * patch_valid.unsqueeze(-1).float()

        struct_key = self.struct_key(context_tokens) + center_bias
        dynamic_key = self.dynamic_key(refined_dynamic_tokens) + center_bias
        struct_value = self.struct_value(context_tokens)
        dynamic_value = self.dynamic_value(refined_dynamic_tokens)

        coarse_valid = patch_valid & (patch_scale_ids == 0)
        empty_coarse = ~coarse_valid.any(dim=1, keepdim=True)
        coarse_valid = torch.where(empty_coarse, patch_valid, coarse_valid)

        coarse_mask = coarse_valid.unsqueeze(1)
        valid_mask = patch_valid.unsqueeze(1)
        struct_scores = torch.matmul(query, struct_key.transpose(1, 2)) / math.sqrt(query.size(-1))
        struct_scores = struct_scores + importance_bias
        struct_attn = masked_softmax(struct_scores, coarse_mask, dim=-1)
        struct_ctx = torch.matmul(struct_attn, struct_value)

        dynamic_scores = torch.matmul(query, dynamic_key.transpose(1, 2)) / math.sqrt(query.size(-1))
        dynamic_scores = dynamic_scores + 0.5 * importance_bias
        dynamic_attn = masked_softmax(dynamic_scores, valid_mask, dim=-1)
        dynamic_ctx = torch.matmul(dynamic_attn, dynamic_value)

        coarse_dynamic_attn = masked_softmax(dynamic_scores, coarse_mask, dim=-1)
        coarse_dynamic_ctx = torch.matmul(coarse_dynamic_attn, dynamic_value)

        if future_latent is None:
            future_latent = latent_summary.unsqueeze(1).expand(-1, fut_times.size(1), -1)
        global_summary = self.summary_proj(torch.cat([
            patch_summary.unsqueeze(1).expand(-1, fut_times.size(1), -1), future_latent
        ], dim=-1))

        fused = self.fusion(torch.cat([query, struct_ctx, coarse_dynamic_ctx, global_summary], dim=-1))
        coarse = self.coarse_head(fused)
        residual = self.refine_head(torch.cat([fused, struct_ctx - dynamic_ctx], dim=-1))
        pred = coarse + torch.tanh(self.residual_scale) * residual

        merged_attn = 0.5 * (struct_attn + dynamic_attn)
        refine_attn = refine_attn.mean(dim=1) if refine_attn is not None and refine_attn.dim() == 4 else refine_attn
        return pred, merged_attn, coarse, residual, refine_attn


class IMTSPatchTSTModel(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.enc_in = getattr(configs, 'enc_in', 1)
        self.c_out = getattr(configs, 'c_out', self.enc_in)
        self.pred_len = getattr(configs, 'pred_len', 1)
        self.ode_hidden_dim = getattr(configs, 'ode_hidden_dim', 64)
        ode_solver = getattr(configs, 'ode_solver', 'euler')
        curvature_temperature = getattr(configs, 'curvature_temperature', 1.0)
        min_obs_per_patch = getattr(configs, 'min_obs_per_patch', 1)
        min_patch_span = getattr(configs, 'min_patch_span', 1)
        max_patch_span = getattr(configs, 'max_patch_span', max(2, getattr(configs, 'seq_len', 2) // 2))
        max_patch_num = getattr(configs, 'max_patch_num', 32)
        use_structure_masks = getattr(configs, 'use_structure_masks', 1)
        var_group_spec = getattr(configs, 'var_group_spec', None)
        var_isolation_layers = getattr(configs, 'var_isolation_layers', 1)
        refine_mask_mode = getattr(configs, 'refine_mask_mode', 'coarse_to_fine')
        coarse_quantile = getattr(configs, 'coarse_quantile', 0.5)
        fine_quantile = getattr(configs, 'fine_quantile', 0.7)
        fast_patch_tokens = getattr(configs, 'fast_patch_tokens', 1)
        fast_var_tokens = getattr(configs, 'fast_var_tokens', 1)
        self.skip_ode = bool(getattr(configs, 'skip_ode', 0))
        self.skip_adaptive_patching = bool(getattr(configs, 'skip_adaptive_patching', 0))
        self.dynamic_routing = bool(getattr(configs, 'dynamic_routing', 1))

        self.obs_encoder = VariableObservationEncoder(self.enc_in, self.ode_hidden_dim)
        self.ode_encoder = LatentODEEncoder(self.ode_hidden_dim, solver=ode_solver)
        self.curvature = CurvatureEstimator(
            temperature=curvature_temperature,
            clip_value=getattr(configs, 'curvature_clip', 50.0),
        )
        self.tokenizer = AdaptivePatchTokenizer(
            value_dim=self.enc_in,
            d_model=configs.d_model,
            min_obs_per_patch=min_obs_per_patch,
            min_patch_span=min_patch_span,
            max_patch_span=max_patch_span,
            max_patch_num=max_patch_num,
            coarse_quantile=coarse_quantile,
            fine_quantile=fine_quantile,
            build_var_tokens=bool(use_structure_masks),
            fast_patch_tokens=bool(fast_patch_tokens),
            fast_var_tokens=bool(fast_var_tokens),
            use_adaptive_patching=not self.skip_adaptive_patching,
            tau=getattr(configs, 'tau', 0.4),
        )
        self.router = CurvatureGuidedRouter(
            configs.d_model, configs.d_model // configs.n_heads,
            num_prototypes=getattr(configs, 'routing_prototypes', 8),
            temperature=getattr(configs, 'routing_temperature', 1.0),
        )
        self.patch_encoder = PatchStructureEncoder(
            d_model=configs.d_model,
            n_heads=configs.n_heads,
            d_ff=configs.d_ff,
            n_layers=configs.e_layers,
            dropout=configs.dropout,
            use_structure_masks=use_structure_masks,
            var_group_spec=var_group_spec,
            var_isolation_layers=var_isolation_layers,
        )
        self.latent_summary_proj = nn.Sequential(
            nn.Linear(self.ode_hidden_dim, configs.d_model),
            nn.GELU(),
            nn.Linear(configs.d_model, configs.d_model),
        )
        self.decoder = QueryTimeDecoder(
            configs.d_model,
            self.c_out,
            n_heads=configs.n_heads,
            d_ff=configs.d_ff,
            dropout=configs.dropout,
            refine_mask_mode=refine_mask_mode,
        )

    def _build_default_hist_times(self, hist_values):
        batch_size, seq_len, _ = hist_values.shape
        hist_times = torch.arange(
            seq_len,
            device=hist_values.device,
            dtype=hist_values.dtype,
        )
        return hist_times.unsqueeze(0).expand(batch_size, -1)

    def _build_default_future_times(self, hist_times, point_valid):
        diffs = hist_times[:, 1:] - hist_times[:, :-1]
        valid_diffs = point_valid[:, 1:] & point_valid[:, :-1]
        safe_diffs = torch.where(valid_diffs, diffs, torch.zeros_like(diffs))
        denom = valid_diffs.sum(dim=1, keepdim=True).clamp_min(1)
        avg_step = safe_diffs.sum(dim=1, keepdim=True) / denom
        avg_step = avg_step.clamp_min(1e-6)

        last_time = hist_times[:, -1:].clone()
        future_offsets = torch.arange(
            1,
            self.pred_len + 1,
            device=hist_times.device,
            dtype=hist_times.dtype,
        ).unsqueeze(0)
        return last_time + avg_step * future_offsets

    def _stabilize_empty_patches(self, patch_info, hist_times):
        patch_padding_mask = patch_info["patch_padding_mask"]
        empty_samples = patch_padding_mask.all(dim=1)
        if not empty_samples.any():
            return patch_info

        patch_info["patch_padding_mask"] = patch_padding_mask.clone()
        patch_info["patch_importance"] = patch_info["patch_importance"].clone()
        patch_info["patch_centers"] = patch_info["patch_centers"].clone()
        patch_info["patch_counts"] = patch_info["patch_counts"].clone()

        patch_info["patch_padding_mask"][empty_samples, 0] = False
        patch_info["patch_importance"][empty_samples, 0] = 1.0
        patch_info["patch_centers"][empty_samples, 0] = hist_times[empty_samples, -1]
        patch_info["patch_counts"][empty_samples] = 1
        return patch_info

    def forward(self, hist_values, batch_x_time=None, batch_x_mask=None, fut_times=None, padding_mask=None):
        hist_times = batch_x_time
        hist_mask = batch_x_mask
        hist_padding_mask = padding_mask

        if hist_times is None:
            hist_times = self._build_default_hist_times(hist_values)
        if hist_mask is None:
            hist_mask = torch.ones_like(hist_values, dtype=torch.bool)
        else:
            hist_mask = hist_mask.bool()
        if hist_padding_mask is None:
            hist_padding_mask = torch.zeros_like(hist_times, dtype=torch.bool)
        else:
            hist_padding_mask = hist_padding_mask.bool()

        point_valid = (~hist_padding_mask) & hist_mask.any(dim=-1)
        if fut_times is None:
            fut_times = self._build_default_future_times(hist_times, point_valid)
        delta_t = build_delta_t(hist_times, point_valid)
        obs_embed = self.obs_encoder(hist_values, hist_mask.float(), delta_t)
        if self.skip_ode:
            latent, future_latent = obs_embed, obs_embed[:, :0]
        else:
            latent, future_latent, ode_union = self.ode_encoder(
                obs_embed, hist_times, hist_mask.bool(), query_times=fut_times
            )
        curvature = self.curvature(latent, hist_times, hist_mask.bool())
        # CAP uses a shared event stream for the transformer while retaining
        # variable-level curvature for routing and diagnostics.
        patch_info = self.tokenizer(hist_values, hist_times, hist_mask.float(), curvature, hist_padding_mask)
        patch_info = self._stabilize_empty_patches(patch_info, hist_times)

        route_probs, route_same, route_logits, route_features = self.router(
            patch_info["patch_var_tokens"], patch_info["patch_var_valid_mask"], curvature
        ) if self.dynamic_routing and patch_info.get("patch_var_tokens") is not None else (None, None, None, None)
        dynamic_group_ids = route_probs.argmax(-1) if route_probs is not None else None
        if route_features is not None:
            patch_info["patch_var_tokens"] = patch_info["patch_var_tokens"] + route_features[:, None, :, :]

        context_tokens, dynamic_tokens, patch_summary, relation_attn, var_attn = self.patch_encoder(
            patch_info["patch_tokens"],
            patch_info["patch_padding_mask"],
            patch_info["patch_centers"],
            patch_info["patch_importance"],
            patch_var_tokens=patch_info.get("patch_var_tokens"),
            patch_var_valid_mask=patch_info.get("patch_var_valid_mask"),
            patch_variable_ids=patch_info.get("patch_variable_ids"),
            patch_var_importance=patch_info.get("patch_var_importance"),
            dynamic_group_ids=dynamic_group_ids,
            dynamic_group_gate=route_probs,
        )

        latent_weight = curvature * hist_mask.float()
        latent_denom = latent_weight.sum(dim=1).clamp_min(1e-6).unsqueeze(-1)
        latent_summary = (latent * latent_weight.unsqueeze(-1)).sum(dim=1) / latent_denom
        latent_summary = self.latent_summary_proj(latent_summary.mean(dim=1))
        future_macro = self.latent_summary_proj(future_latent.mean(dim=2))

        pred, attn, coarse_pred, refine_residual, refine_attn = self.decoder(
            fut_times=fut_times,
            hist_start_times=hist_times[:, 0],
            patch_centers=patch_info["patch_centers"],
            context_tokens=context_tokens,
            dynamic_tokens=dynamic_tokens,
            patch_summary=patch_summary,
            latent_summary=latent_summary,
            future_latent=future_macro,
            patch_padding_mask=patch_info["patch_padding_mask"],
            patch_importance=patch_info["patch_importance"],
            patch_scale_ids=patch_info.get("patch_scale_ids"),
        )

        future_importance = torch.matmul(attn, patch_info["patch_importance"].unsqueeze(-1)).squeeze(-1)
        future_importance = future_importance / future_importance.sum(dim=1, keepdim=True).clamp_min(1e-6)

        return {
            "pred": pred,
            "coarse_pred": coarse_pred,
            "refine_residual": refine_residual,
            "latent": latent,
            "latent_summary": latent_summary,
            "future_latent": future_latent,
            "curvature": curvature,
            "future_importance": future_importance,
            "patch_counts": patch_info["patch_counts"],
            "patch_centers": patch_info["patch_centers"],
            "patch_padding_mask": patch_info["patch_padding_mask"],
            "patch_boundaries": patch_info.get("patch_boundaries"),
            "patch_importance": patch_info["patch_importance"],
            "patch_scale_ids": patch_info.get("patch_scale_ids"),
            "patch_var_valid_mask": patch_info.get("patch_var_valid_mask"),
            "patch_variable_ids": patch_info.get("patch_variable_ids"),
            "context_tokens": context_tokens,
            "dynamic_tokens": dynamic_tokens,
            "attention": attn,
            "relation_attention": relation_attn,
            "var_attention": var_attn,
            "refine_attention": refine_attn,
            "route_probabilities": route_probs,
            "route_logits": route_logits,
            "ode_stats": dict(self.ode_encoder.last_stats),
            "ode_union": ode_union if not self.skip_ode else hist_times,
        }


class Model(nn.Module):
    def __init__(self, configs, **kwargs):
        super().__init__()
        if getattr(configs, 'use_imts', 0):
            self.impl = IMTSPatchTSTModel(configs)
        else:
            self.impl = LegacyPatchTSTModel(configs, **kwargs)

    def forward(self, *args, **kwargs):
        return self.impl(*args, **kwargs)
