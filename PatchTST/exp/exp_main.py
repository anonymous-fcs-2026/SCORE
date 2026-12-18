from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from models import Informer, Autoformer, Transformer, DLinear, Linear, NLinear, PatchTST, Linear_recons
from types import SimpleNamespace
from utils.tools import EarlyStopping, adjust_learning_rate, visual, test_params_flop
from utils.metrics import metric
from utils.imts_losses import compute_losses as compute_imts_losses

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch import optim

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None

warnings.filterwarnings('ignore')


class Exp_Main(Exp_Basic):
    def __init__(self, args):
        super(Exp_Main, self).__init__(args)

        self.ps_lambda = args.ps_lambda
        self.use_ps_loss = args.use_ps_loss
        self.patch_len_threshold = args.patch_len_threshold
        self.kl_loss = nn.KLDivLoss(reduction='none')

        self.loss_mode = getattr(args, 'loss_mode', 'mse')
        self.point_lambda = getattr(args, 'point_lambda', 1.0)
        self.curv_lambda = getattr(args, 'curv_lambda', 1.0)
        self.intra_patch_lambda = getattr(args, 'intra_patch_lambda', 1.0)
        self.inter_patch_lambda = getattr(args, 'inter_patch_lambda', 1.0)
        self.stage_intra_epoch = getattr(args, 'stage_intra_epoch', 0)
        self.stage_inter_epoch = getattr(args, 'stage_inter_epoch', 0)
        self.adaptive_patch_num = getattr(args, 'adaptive_patch_num', 8)
        self.curvature_topk_ratio = getattr(args, 'curvature_topk_ratio', 0.2)
        self.lambda_imp = getattr(args, 'lambda_imp', 0.2)
        self.huber_delta = getattr(args, 'huber_delta', 1.0)
        self.point_loss = getattr(args, 'point_loss', 'mse')
        self.eval_test_each_epoch = bool(getattr(args, 'eval_test_each_epoch', 0))
        self.val_interval = max(1, int(getattr(args, 'val_interval', 1)))
        self.progress_bar = bool(getattr(args, 'progress_bar', 1)) and tqdm is not None
        self.report_paper_metrics = bool(getattr(args, 'report_paper_metrics', 1))
        self.paper_metric_scale = getattr(args, 'paper_metric_scale', 'minmax')
        self.paper_std = None
        self.paper_range = None

    def _use_progress_bar(self):
        return self.progress_bar

    def _progress_file(self):
        if getattr(self.args, 'log_file', None):
            return sys.__stderr__
        return sys.stderr

    def _build_model(self, recons=False):
        model_dict = {
            'Autoformer': Autoformer,
            'Transformer': Transformer,
            'Informer': Informer,
            'DLinear': DLinear,
            'NLinear': NLinear,
            'Linear': Linear,
            'PatchTST': PatchTST,
            'Linear_recons': Linear_recons,
        }

        if recons:
            model = model_dict['Linear_recons'].Model(self.args).float()
        else:
            model = model_dict[self.args.model].Model(self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        return optim.Adam(self.model.parameters(), lr=self.args.learning_rate)

    def _select_criterion(self):
        return nn.MSELoss()

    def _set_paper_metric_stats(self, data_set):
        if data_set is None:
            return
        if not hasattr(data_set, 'scaler_std'):
            return

        scaler_std = getattr(data_set, 'scaler_std', None)
        paper_min = getattr(data_set, 'paper_min', None)
        paper_max = getattr(data_set, 'paper_max', None)

        if scaler_std is None:
            self.paper_std = None
            self.paper_range = None
            return

        self.paper_std = scaler_std.float().to(self.device)
        if paper_min is not None and paper_max is not None:
            self.paper_range = (paper_max.float() - paper_min.float()).clamp_min(1e-6).to(self.device)
        else:
            self.paper_range = None

    def _unwrap_model(self):
        return self.model.module if hasattr(self.model, 'module') else self.model

    def _is_imts_batch(self, batch):
        return isinstance(batch, dict)

    def _prepare_batch(self, batch):
        if self._is_imts_batch(batch):
            batch_x = batch['x'].float().to(self.device)
            batch_y_full = batch['y'].float().to(self.device)
            batch_x_time = batch['x_time'].float().to(self.device)
            batch_y_time = batch['y_time'].float().to(self.device)
            batch_x_mask = batch['x_mask'].float().to(self.device)
            batch_y_mask = batch['y_mask'].float().to(self.device)
            x_valid_mask = batch.get('x_valid_mask', None)
            y_valid_mask = batch.get('y_valid_mask', None)
            x_padding_mask = batch.get('x_padding_mask', None)
            y_padding_mask = batch.get('y_padding_mask', None)

            if x_valid_mask is not None:
                x_valid_mask = x_valid_mask.float().to(self.device)
            if y_valid_mask is not None:
                y_valid_mask = y_valid_mask.float().to(self.device)
            if x_padding_mask is not None:
                x_padding_mask = x_padding_mask.bool().to(self.device)
            if y_padding_mask is not None:
                y_padding_mask = y_padding_mask.bool().to(self.device)

            if x_valid_mask is None and x_padding_mask is not None:
                x_valid_mask = (~x_padding_mask).float()
            if y_valid_mask is None and y_padding_mask is not None:
                y_valid_mask = (~y_padding_mask).float()

            dec_inp = torch.zeros_like(batch_y_full[:, -self.args.pred_len:, :]).float()
            dec_inp = torch.cat([batch_y_full[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

            target = batch_y_full[:, -self.args.pred_len:, :]
            target_time = batch_y_time[:, -self.args.pred_len:]
            target_mask = batch_y_mask[:, -self.args.pred_len:, :]

            if y_valid_mask is not None:
                target_valid_mask = y_valid_mask[:, -self.args.pred_len:].bool()
                target_padding_mask = ~target_valid_mask
                target_mask = target_mask * target_valid_mask.unsqueeze(-1).float()
            elif y_padding_mask is not None:
                target_padding_mask = y_padding_mask[:, -self.args.pred_len:].bool()
                target_mask = target_mask * (~target_padding_mask).unsqueeze(-1).float()
            else:
                target_padding_mask = None

            return {
                'is_imts': True,
                'batch_x': batch_x,
                'batch_y_full': batch_y_full,
                'batch_x_time': batch_x_time,
                'batch_y_time': batch_y_time,
                'batch_x_mask': batch_x_mask,
                'batch_y_mask': batch_y_mask,
                'x_valid_mask': x_valid_mask,
                'y_valid_mask': y_valid_mask,
                'x_padding_mask': x_padding_mask,
                'y_padding_mask': y_padding_mask,
                'target_padding_mask': target_padding_mask,
                'dec_inp': dec_inp,
                'target': target,
                'target_time': target_time,
                'target_mask': target_mask,
            }

        batch_x, batch_y, batch_x_mark, batch_y_mark = batch
        batch_x = batch_x.float().to(self.device)
        batch_y = batch_y.float().to(self.device)
        batch_x_mark = batch_x_mark.float().to(self.device)
        batch_y_mark = batch_y_mark.float().to(self.device)

        dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
        dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

        f_dim = -1 if self.args.features == 'MS' else 0
        target = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

        return {
            'is_imts': False,
            'batch_x': batch_x,
            'batch_y_full': batch_y,
            'batch_x_mark': batch_x_mark,
            'batch_y_mark': batch_y_mark,
            'dec_inp': dec_inp,
            'target': target,
            'target_mask': None,
            'target_time': None,
        }

    def _forward_model(self, batch_data):
        batch_x = batch_data['batch_x']
        aux = {}

        if batch_data['is_imts']:
            if 'Linear' in self.args.model:
                outputs = self.model(batch_x)
            elif 'TST' in self.args.model:
                outputs = self.model(
                    batch_x,
                    batch_x_time=batch_data['batch_x_time'],
                    batch_x_mask=batch_data['batch_x_mask'],
                    fut_times=batch_data['target_time'],
                    padding_mask=batch_data['x_padding_mask'],
                )
            else:
                if self.args.output_attention:
                    outputs = self.model(
                        batch_x,
                        batch_data['batch_x_time'],
                        batch_data['dec_inp'],
                        batch_data['batch_y_time'],
                    )[0]
                else:
                    outputs = self.model(
                        batch_x,
                        batch_data['batch_x_time'],
                        batch_data['dec_inp'],
                        batch_data['batch_y_time'],
                    )
        else:
            if 'Linear' in self.args.model or 'TST' in self.args.model:
                outputs = self.model(batch_x)
            else:
                if self.args.output_attention:
                    outputs = self.model(
                        batch_x,
                        batch_data['batch_x_mark'],
                        batch_data['dec_inp'],
                        batch_data['batch_y_mark'],
                    )[0]
                else:
                    outputs = self.model(
                        batch_x,
                        batch_data['batch_x_mark'],
                        batch_data['dec_inp'],
                        batch_data['batch_y_mark'],
                    )

        if isinstance(outputs, dict):
            aux = outputs
            outputs = outputs.get('pred', outputs.get('output', outputs.get('outputs')))
        elif isinstance(outputs, tuple):
            aux = {'extra': outputs[1:]}
            outputs = outputs[0]

        if not batch_data['is_imts']:
            f_dim = -1 if self.args.features == 'MS' else 0
            outputs = outputs[:, -self.args.pred_len:, f_dim:]
        else:
            outputs = outputs[:, -self.args.pred_len:, :]

        return outputs, aux

    def create_patches(self, x, patch_len, stride):
        x = x.permute(0, 2, 1)
        bsz, channels, length = x.shape

        num_patches = (length - patch_len) // stride + 1
        patches = x.unfold(2, patch_len, stride)
        patches = patches.reshape(bsz, channels, num_patches, patch_len)
        return patches

    def fouriour_based_adaptive_patching(self, true, pred):
        true_fft = torch.fft.rfft(true, dim=1)
        frequency_list = torch.abs(true_fft).mean(0).mean(-1)
        frequency_list[:1] = 0.0
        top_index = torch.argmax(frequency_list)

        if top_index.item() == 0:
            patch_len = min(max(2, true.shape[1] // 4), self.patch_len_threshold)
        else:
            period = max(2, true.shape[1] // top_index.item())
            patch_len = min(max(2, period // 2), self.patch_len_threshold)

        stride = max(1, patch_len // 2)

        true_patch = self.create_patches(true, patch_len, stride=stride)
        pred_patch = self.create_patches(pred, patch_len, stride=stride)

        return true_patch, pred_patch

    def patch_wise_structural_loss(self, true_patch, pred_patch):
        true_patch_mean = torch.mean(true_patch, dim=-1, keepdim=True)
        pred_patch_mean = torch.mean(pred_patch, dim=-1, keepdim=True)

        true_patch_var = torch.var(true_patch, dim=-1, keepdim=True, unbiased=False)
        pred_patch_var = torch.var(pred_patch, dim=-1, keepdim=True, unbiased=False)
        true_patch_std = torch.sqrt(true_patch_var + 1e-6)
        pred_patch_std = torch.sqrt(pred_patch_var + 1e-6)

        true_pred_patch_cov = torch.mean(
            (true_patch - true_patch_mean) * (pred_patch - pred_patch_mean),
            dim=-1,
            keepdim=True
        )

        patch_linear_corr = (true_pred_patch_cov + 1e-5) / (true_patch_std * pred_patch_std + 1e-5)
        linear_corr_loss = (1.0 - patch_linear_corr).mean()

        true_patch_softmax = torch.softmax(true_patch, dim=-1)
        pred_patch_softmax = torch.log_softmax(pred_patch, dim=-1)
        var_loss = self.kl_loss(pred_patch_softmax, true_patch_softmax).sum(dim=-1).mean()

        mean_loss = torch.abs(true_patch_mean - pred_patch_mean).mean()

        return linear_corr_loss, var_loss, mean_loss

    def _get_anchor_parameters(self):
        model_ref = self._unwrap_model()

        if hasattr(model_ref, 'model') and hasattr(model_ref.model, 'head'):
            params = list(model_ref.model.head.parameters())
            if len(params) > 0:
                return params

        if hasattr(model_ref, 'Linear_Trend'):
            params = list(model_ref.Linear_Trend.parameters())
            if len(params) > 0:
                return params

        params = [p for p in model_ref.parameters() if p.requires_grad]
        return params[-1:] if len(params) > 0 else []

    def _grad_norm(self, loss, params):
        grads = torch.autograd.grad(
            loss,
            params,
            retain_graph=True,
            create_graph=True,
            allow_unused=True
        )
        grads = [g.reshape(-1) for g in grads if g is not None]
        if len(grads) == 0:
            return torch.tensor(1.0, device=self.device)
        return torch.norm(torch.cat(grads), p=2).clamp_min(1e-6)

    def gradient_based_dynamic_weighting(self, true, pred, corr_loss, var_loss, mean_loss):
        true = true.permute(0, 2, 1)
        pred = pred.permute(0, 2, 1)

        true_mean = torch.mean(true, dim=-1, keepdim=True)
        pred_mean = torch.mean(pred, dim=-1, keepdim=True)
        true_var = torch.var(true, dim=-1, keepdim=True, unbiased=False)
        pred_var = torch.var(pred, dim=-1, keepdim=True, unbiased=False)
        true_std = torch.sqrt(true_var + 1e-6)
        pred_std = torch.sqrt(pred_var + 1e-6)
        true_pred_cov = torch.mean((true - true_mean) * (pred - pred_mean), dim=-1, keepdim=True)

        linear_sim = (true_pred_cov + 1e-5) / (true_std * pred_std + 1e-5)
        linear_sim = (1.0 + linear_sim) * 0.5
        var_sim = (2 * true_std * pred_std + 1e-5) / (true_var + pred_var + 1e-5)

        params = self._get_anchor_parameters()
        corr_gradient = self._grad_norm(corr_loss, params)
        var_gradient = self._grad_norm(var_loss, params)
        mean_gradient = self._grad_norm(mean_loss, params)
        gradient_avg = (corr_gradient + var_gradient + mean_gradient) / 3.0

        alpha = gradient_avg.detach() / corr_gradient.detach()
        beta = gradient_avg.detach() / var_gradient.detach()
        gamma = gradient_avg.detach() / mean_gradient.detach()
        gamma = gamma * torch.mean(linear_sim * var_sim).detach()

        return alpha, beta, gamma

    def ps_loss(self, true, pred):
        true_patch, pred_patch = self.fouriour_based_adaptive_patching(true, pred)
        corr_loss, var_loss, mean_loss = self.patch_wise_structural_loss(true_patch, pred_patch)
        alpha, beta, gamma = self.gradient_based_dynamic_weighting(true, pred, corr_loss, var_loss, mean_loss)
        return alpha * corr_loss + beta * var_loss + gamma * mean_loss

    def _masked_reduce(self, value, mask):
        if mask is None:
            return value.mean()
        denom = mask.sum().clamp_min(1e-6)
        return (value * mask).sum() / denom

    def _masked_mse(self, pred, true, mask=None):
        return self._masked_reduce((pred - true) ** 2, mask)

    def _masked_mae(self, pred, true, mask=None):
        return self._masked_reduce(torch.abs(pred - true), mask)

    def _compute_batch_paper_metrics(self, pred, true, mask):
        if not self.report_paper_metrics:
            return {}
        if mask is None:
            return {}

        diff = self._paper_scaled_diff(pred, true)
        paper_mse = self._masked_reduce(diff.pow(2), mask)
        paper_mae = self._masked_reduce(diff.abs(), mask)
        return {
            'paper_mse': float(paper_mse.detach().item()),
            'paper_mae': float(paper_mae.detach().item()),
            'paper_table_mse': float((paper_mse * 1e3).detach().item()),
            'paper_table_mae': float((paper_mae * 1e2).detach().item()),
        }

    def _paper_scaled_diff(self, pred, true):
        diff = pred - true
        view_shape = [1] * (diff.dim() - 1) + [-1]
        if self.paper_metric_scale in ['minmax', 'raw'] and self.paper_std is not None:
            diff = diff * self.paper_std.to(diff.device, diff.dtype).view(*view_shape)
        if self.paper_metric_scale == 'minmax' and self.paper_range is not None:
            diff = diff / self.paper_range.to(diff.device, diff.dtype).view(*view_shape)
        return diff

    def _compute_imts_point_loss(self, pred, true, batch_data):
        point_mask = batch_data['target_mask']
        valid_points = pred.new_tensor(float(pred.numel()))
        if point_mask is not None:
            point_mask = point_mask.float()
            if batch_data.get('target_padding_mask') is not None:
                point_mask = point_mask * (~batch_data['target_padding_mask']).unsqueeze(-1).float()
            valid_points = point_mask.sum()

        mse = self._masked_mse(pred, true, point_mask)
        mae = self._masked_mae(pred, true, point_mask)
        paper_mse = None
        paper_mae = None
        if self.point_loss in ['paper_mse', 'paper_mse_mae']:
            paper_diff = self._paper_scaled_diff(pred, true)
            paper_mse = self._masked_reduce(paper_diff.pow(2), point_mask)
            paper_mae = self._masked_reduce(paper_diff.abs(), point_mask)
            if self.point_loss == 'paper_mse_mae':
                loss = paper_mse + self.args.paper_mae_weight * paper_mae
            else:
                loss = paper_mse
        elif self.point_loss == 'mae':
            loss = mae
        elif self.point_loss == 'mse_mae':
            loss = mse + 0.5 * mae
        else:
            loss = mse
        loss_items = {
            'point_mse': float(mse.detach().item()),
            'point_mae': float(mae.detach().item()),
            'valid_points': float(valid_points.detach().item()),
        }
        if paper_mse is not None and paper_mae is not None:
            loss_items.update({
                'paper_loss_mse': float(paper_mse.detach().item()),
                'paper_loss_mae': float(paper_mae.detach().item()),
            })
        loss_items.update(self._compute_batch_paper_metrics(pred, true, point_mask))
        return loss, loss_items

    def _build_imts_loss_args(self, epoch):
        loss_args = SimpleNamespace(**vars(self.args))
        loss_args.lambda_curv = self.curv_lambda
        loss_args.lambda_dyn = self.intra_patch_lambda if epoch >= self.stage_intra_epoch else 0.0
        loss_args.lambda_rel = self.inter_patch_lambda if epoch >= self.stage_inter_epoch else 0.0
        loss_args.lambda_imp = self.lambda_imp
        loss_args.huber_delta = self.huber_delta
        loss_args.point_lambda = self.point_lambda
        return loss_args

    def _loss_items_to_float(self, loss_items):
        converted = {}
        for key, value in loss_items.items():
            if torch.is_tensor(value):
                converted[key] = float(value.detach().item())
            else:
                converted[key] = float(value)
        return converted

    def _compute_curvature(self, x, time_tensor=None):
        curvature = torch.zeros_like(x)
        if x.size(1) < 3:
            return curvature

        first_diff = x[:, 1:, :] - x[:, :-1, :]
        if time_tensor is not None:
            dt1 = (time_tensor[:, 1:] - time_tensor[:, :-1]).unsqueeze(-1).clamp_min(1e-3)
            first_diff = first_diff / dt1

        second_diff = first_diff[:, 1:, :] - first_diff[:, :-1, :]
        if time_tensor is not None:
            dt2 = (time_tensor[:, 2:] - time_tensor[:, 1:-1]).unsqueeze(-1).clamp_min(1e-3)
            second_diff = second_diff / dt2

        curvature[:, 1:-1, :] = second_diff.abs()
        return curvature

    def _curvature_focus_mask(self, true_curvature, obs_mask):
        if obs_mask is None:
            obs_mask = torch.ones_like(true_curvature)

        score = true_curvature.mean(dim=-1)
        patch_len = score.shape[1]
        k = max(1, int(patch_len * self.curvature_topk_ratio))
        k = min(k, patch_len)

        topk_idx = torch.topk(score, k=k, dim=1).indices
        focus = torch.zeros_like(score)
        focus.scatter_(1, topk_idx, 1.0)
        focus = focus.unsqueeze(-1)

        return focus * obs_mask

    def _curvature_aware_loss(self, pred, true, time_tensor=None, obs_mask=None):
        true_curvature = torch.log1p(self._compute_curvature(true, time_tensor).clamp_min(0.0))
        pred_curvature = torch.log1p(self._compute_curvature(pred, time_tensor).clamp_min(0.0))
        focus_mask = self._curvature_focus_mask(true_curvature, obs_mask)
        return self._masked_reduce(torch.abs(pred_curvature - true_curvature), focus_mask)

    def _uniform_patch_bounds(self, seq_len):
        patch_num = max(1, min(self.adaptive_patch_num, seq_len))
        bounds = []
        base = 0
        for idx in range(patch_num):
            nxt = round((idx + 1) * seq_len / patch_num)
            nxt = max(base + 1, nxt)
            bounds.append((base, min(nxt, seq_len)))
            base = nxt
            if base >= seq_len:
                break
        if len(bounds) == 0:
            bounds = [(0, seq_len)]
        if bounds[-1][1] < seq_len:
            bounds[-1] = (bounds[-1][0], seq_len)
        return bounds

    def _get_patch_bounds(self, seq_len, aux=None, batch_idx=None):
        if aux is not None and isinstance(aux, dict) and 'patch_boundaries' in aux:
            bounds = aux['patch_boundaries']
            counts = aux.get('patch_counts')

            if isinstance(bounds, torch.Tensor):
                if bounds.dim() == 3:
                    if batch_idx is None:
                        return self._uniform_patch_bounds(seq_len)
                    sample_bounds = bounds[batch_idx]
                    if isinstance(counts, torch.Tensor):
                        sample_count = int(counts[batch_idx].item())
                    elif isinstance(counts, list):
                        sample_count = int(counts[batch_idx])
                    else:
                        sample_count = sample_bounds.shape[0]
                    sample_bounds = sample_bounds[:sample_count].detach().cpu().tolist()
                else:
                    sample_bounds = bounds.detach().cpu().tolist()
            elif isinstance(bounds, list) and len(bounds) > 0 and isinstance(bounds[0], (list, tuple)):
                if batch_idx is not None and len(bounds) > 0 and isinstance(bounds[0][0], (list, tuple)):
                    sample_bounds = bounds[batch_idx]
                else:
                    sample_bounds = bounds
            else:
                sample_bounds = []

            normalized = []
            for item in sample_bounds:
                if isinstance(item, (list, tuple)) and len(item) == 2:
                    s, e = int(item[0]), int(item[1])
                    s = max(0, min(seq_len, s))
                    e = max(0, min(seq_len, e))
                    if e > s:
                        normalized.append((s, e))
            if len(normalized) > 0:
                return normalized
        return self._uniform_patch_bounds(seq_len)

    def _intra_patch_dynamics_loss(self, pred, true, obs_mask=None, aux=None):
        losses = []
        batch_size, seq_len, _ = pred.shape

        for batch_idx in range(batch_size):
            sample_bounds = self._get_patch_bounds(seq_len, aux, batch_idx=batch_idx)
            sample_pred = pred[batch_idx:batch_idx + 1]
            sample_true = true[batch_idx:batch_idx + 1]
            sample_mask = None if obs_mask is None else obs_mask[batch_idx:batch_idx + 1]

            for start, end in sample_bounds:
                if end - start < 2:
                    continue

                pred_diff = sample_pred[:, start + 1:end, :] - sample_pred[:, start:end - 1, :]
                true_diff = sample_true[:, start + 1:end, :] - sample_true[:, start:end - 1, :]

                pred_scale = pred_diff.abs().mean(dim=1, keepdim=True).clamp_min(1e-6)
                true_scale = true_diff.abs().mean(dim=1, keepdim=True).clamp_min(1e-6)

                pred_norm = pred_diff / pred_scale
                true_norm = true_diff / true_scale

                if sample_mask is not None:
                    diff_mask = sample_mask[:, start + 1:end, :] * sample_mask[:, start:end - 1, :]
                else:
                    diff_mask = None

                losses.append(self._masked_reduce(torch.abs(pred_norm - true_norm), diff_mask))

        if len(losses) == 0:
            return torch.tensor(0.0, device=self.device)
        return torch.stack(losses).mean()

    def _patch_means(self, x, obs_mask=None, aux=None):
        batch_size, seq_len, channels = x.shape
        max_patch_num = max(1, self.adaptive_patch_num)
        patch_means = x.new_zeros(batch_size, max_patch_num, channels)
        patch_valid = torch.zeros(batch_size, max_patch_num, dtype=torch.bool, device=x.device)

        for batch_idx in range(batch_size):
            sample_bounds = self._get_patch_bounds(seq_len, aux, batch_idx=batch_idx)
            sample_bounds = sample_bounds[:max_patch_num]

            for patch_idx, (start, end) in enumerate(sample_bounds):
                patch_x = x[batch_idx:batch_idx + 1, start:end, :]
                if obs_mask is not None:
                    patch_mask = obs_mask[batch_idx:batch_idx + 1, start:end, :]
                    denom = patch_mask.sum(dim=1).clamp_min(1e-6)
                    patch_mean = (patch_x * patch_mask).sum(dim=1) / denom
                else:
                    patch_mean = patch_x.mean(dim=1)
                patch_means[batch_idx, patch_idx] = patch_mean.squeeze(0)
                patch_valid[batch_idx, patch_idx] = True

        return patch_means, patch_valid

    def _inter_patch_relation_loss(self, pred, true, obs_mask=None, aux=None):
        pred_mu, patch_valid = self._patch_means(pred, obs_mask, aux)
        true_mu, _ = self._patch_means(true, obs_mask, aux)

        pred_rel = torch.tanh(pred_mu.unsqueeze(2) - pred_mu.unsqueeze(1))
        true_rel = torch.tanh(true_mu.unsqueeze(2) - true_mu.unsqueeze(1))
        relation_mask = patch_valid.unsqueeze(2) & patch_valid.unsqueeze(1)
        relation_mask = relation_mask.unsqueeze(-1).float()
        return self._masked_reduce(torch.abs(pred_rel - true_rel), relation_mask)

    def _compute_imts_hier_loss(self, pred, true, batch_data, aux=None, epoch=0):
        model_output = {} if aux is None else dict(aux)
        model_output['pred'] = pred

        loss_batch = {
            'fut_values': true,
            'fut_times': batch_data['target_time'],
            'fut_mask': batch_data['target_mask'],
            'fut_padding_mask': batch_data['target_padding_mask']
            if batch_data['target_padding_mask'] is not None
            else torch.zeros_like(batch_data['target_time'], dtype=torch.bool, device=pred.device),
        }

        loss_args = self._build_imts_loss_args(epoch)
        total_loss, stats = compute_imts_losses(model_output, loss_batch, loss_args)
        return total_loss, self._loss_items_to_float(stats)

    def _compute_total_loss(self, pred, batch_data, criterion, aux=None, epoch=0):
        target = batch_data['target']

        if batch_data['is_imts'] and self.loss_mode in ['imts_point', 'point', 'point_mse']:
            return self._compute_imts_point_loss(pred, target, batch_data)

        if batch_data['is_imts'] and self.loss_mode.startswith('imts'):
            return self._compute_imts_hier_loss(pred, target, batch_data, aux, epoch)

        loss = criterion(pred, target)
        loss_items = {}

        if self.use_ps_loss and not batch_data['is_imts']:
            ps_loss_value = self.ps_loss(target, pred)
            loss = loss + ps_loss_value * self.ps_lambda
            loss_items['ps_loss'] = ps_loss_value.detach().item()

        return loss, loss_items

    def _paper_metric_dict(self, preds, trues, masks, data_set=None):
        if masks is None:
            return None

        metric_preds = preds
        metric_trues = trues
        if data_set is not None and hasattr(data_set, 'paper_transform'):
            metric_preds = data_set.paper_transform(preds, scale=self.paper_metric_scale)
            metric_trues = data_set.paper_transform(trues, scale=self.paper_metric_scale)

        mae, mse, rmse, mape, mspe, rse, corr = self._masked_numpy_metrics(metric_preds, metric_trues, masks)
        return {
            'mse': mse,
            'mae': mae,
            'rmse': rmse,
            'mape': mape,
            'mspe': mspe,
            'rse': rse,
            'corr': corr,
            'table_mse': mse * 1e3,
            'table_mae': mae * 1e2,
        }

    def _paper_metric_text(self, metrics):
        if metrics is None:
            return ''
        return (
            ' | paper[{}] MSE:{:.8f} MAE:{:.8f} '
            'Table(MSE×1e-3/MAE×1e-2): {:.4f}/{:.4f}'
        ).format(
            self.paper_metric_scale,
            metrics['mse'],
            metrics['mae'],
            metrics['table_mse'],
            metrics['table_mae'],
        )

    def vali(self, vali_data, vali_loader, criterion, epoch=0, desc='Val', return_metrics=False):
        total_loss = []
        preds = []
        trues = []
        masks = []

        self.model.eval()
        with torch.no_grad():
            loader_iter = vali_loader
            progress = None
            if self._use_progress_bar():
                progress = tqdm(
                    vali_loader,
                    total=len(vali_loader),
                    desc='{} {}'.format(desc, epoch + 1),
                    dynamic_ncols=True,
                    leave=False,
                    file=self._progress_file(),
                )
                loader_iter = progress

            for batch in loader_iter:
                batch_data = self._prepare_batch(batch)

                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs, aux = self._forward_model(batch_data)
                        loss, _ = self._compute_total_loss(outputs, batch_data, criterion, aux, epoch)
                else:
                    outputs, aux = self._forward_model(batch_data)
                    loss, _ = self._compute_total_loss(outputs, batch_data, criterion, aux, epoch)

                total_loss.append(loss.item())
                if return_metrics and batch_data['is_imts'] and self.report_paper_metrics:
                    preds.append(outputs.detach().cpu().numpy())
                    trues.append(batch_data['target'].detach().cpu().numpy())
                    if batch_data['target_mask'] is not None:
                        masks.append(batch_data['target_mask'].detach().cpu().numpy())

                if progress is not None:
                    progress.set_postfix(loss='{:.4f}'.format(loss.item()))

            if progress is not None:
                progress.close()

        total_loss = np.average(total_loss)
        paper_metrics = None
        if return_metrics and len(preds) > 0 and len(masks) > 0 and self.report_paper_metrics:
            paper_metrics = self._paper_metric_dict(
                np.concatenate(preds, axis=0),
                np.concatenate(trues, axis=0),
                np.concatenate(masks, axis=0),
                vali_data,
            )
        self.model.train()
        if return_metrics:
            return total_loss, paper_metrics
        return total_loss

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        self._set_paper_metric_stats(train_data)
        vali_data, vali_loader = (None, None)
        test_data, test_loader = (None, None)

        if not self.args.train_only:
            vali_data, vali_loader = self._get_data(flag='val')
            if self.eval_test_each_epoch:
                test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()
        train_steps = len(train_loader)
        early_stopping = None if self.args.train_only else EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        best_train_loss = float('inf')

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []
            skipped_empty_batches = 0
            skipped_nonfinite_batches = 0

            self.model.train()
            epoch_time = time.time()

            progress = None
            train_iter = enumerate(train_loader)
            if self._use_progress_bar():
                progress = tqdm(
                    enumerate(train_loader),
                    total=train_steps,
                    desc='Epoch {}/{}'.format(epoch + 1, self.args.train_epochs),
                    dynamic_ncols=True,
                    leave=True,
                    file=self._progress_file(),
                )
                train_iter = progress

            for i, batch in train_iter:
                iter_count += 1
                model_optim.zero_grad()
                batch_data = self._prepare_batch(batch)

                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs, aux = self._forward_model(batch_data)
                        loss, loss_items = self._compute_total_loss(outputs, batch_data, criterion, aux, epoch)
                else:
                    outputs, aux = self._forward_model(batch_data)
                    loss, loss_items = self._compute_total_loss(outputs, batch_data, criterion, aux, epoch)

                if loss_items.get('valid_points', 1.0) <= 0:
                    skipped_empty_batches += 1
                    model_optim.zero_grad(set_to_none=True)
                    if progress is not None:
                        progress.set_postfix(loss='empty-skipped')
                    continue

                if not torch.isfinite(loss):
                    skipped_nonfinite_batches += 1
                    warn_items = ''
                    if len(loss_items) > 0:
                        warn_items = ' | ' + ' '.join([f'{k}:{v}' for k, v in loss_items.items()])
                    print("Warning: non-finite loss skipped at epoch {}, iter {}{}".format(
                        epoch + 1, i + 1, warn_items
                    ))
                    model_optim.zero_grad(set_to_none=True)
                    if progress is not None:
                        progress.set_postfix(loss='nan-skipped')
                    continue

                train_loss.append(loss.item())

                if progress is not None:
                    postfix = {'loss': '{:.4f}'.format(loss.item())}
                    for key in ['point_mse', 'point_mae', 'valid_points', 'point', 'curv', 'dyn', 'rel', 'imp']:
                        if key in loss_items:
                            postfix[key] = '{:.4f}'.format(loss_items[key])
                    if 'paper_table_mse' in loss_items and 'paper_table_mae' in loss_items:
                        postfix['Table(MSEx1e-3/MAEx1e-2)'] = '{:.4f}/{:.4f}'.format(
                            loss_items['paper_table_mse'],
                            loss_items['paper_table_mae'],
                        )
                    progress.set_postfix(postfix)

                if progress is None and (i + 1) % max(1, self.args.log_interval) == 0:
                    extra_log = ''
                    if len(loss_items) > 0:
                        extra_parts = []
                        for k, v in loss_items.items():
                            if k in ['paper_table_mse', 'paper_table_mae']:
                                continue
                            extra_parts.append(f'{k}:{v:.4f}')
                        if 'paper_table_mse' in loss_items and 'paper_table_mae' in loss_items:
                            extra_parts.append(
                                'Table(MSEx1e-3/MAEx1e-2):{:.4f}/{:.4f}'.format(
                                    loss_items['paper_table_mse'],
                                    loss_items['paper_table_mae'],
                                )
                            )
                        extra_log = ' | ' + ' '.join(extra_parts)
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}{3}".format(
                        i + 1, epoch + 1, loss.item(), extra_log
                    ))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    if self.args.grad_clip is not None and self.args.grad_clip > 0:
                        scaler.unscale_(model_optim)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.grad_clip)
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    if self.args.grad_clip is not None and self.args.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.grad_clip)
                    model_optim.step()

            if progress is not None:
                progress.close()

            if skipped_empty_batches > 0 or skipped_nonfinite_batches > 0:
                print("Epoch: {} skipped empty batches: {}, non-finite batches: {}".format(
                    epoch + 1, skipped_empty_batches, skipped_nonfinite_batches
                ))
            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            if len(train_loss) == 0:
                raise RuntimeError(
                    "All training batches were skipped in epoch {}. Check target masks, AMP, or learning rate.".format(
                        epoch + 1
                    )
                )
            train_loss = np.average(train_loss)

            if not self.args.train_only:
                should_validate = ((epoch + 1) % self.val_interval == 0) or (epoch + 1 == self.args.train_epochs)
                if not should_validate:
                    print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: skipped".format(
                        epoch + 1, train_steps, train_loss
                    ))
                    adjust_learning_rate(model_optim, None, epoch + 1, self.args)
                    time_now = time.time()
                    continue

                vali_loss, vali_metrics = self.vali(
                    vali_data, vali_loader, criterion, epoch, desc='Val', return_metrics=True
                )

                if self.eval_test_each_epoch:
                    test_loss, test_metrics = self.vali(
                        test_data, test_loader, criterion, epoch, desc='Test', return_metrics=True
                    )
                    print((
                        "Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f}{4} "
                        "Test Loss: {5:.7f}{6}"
                    ).format(
                        epoch + 1,
                        train_steps,
                        train_loss,
                        vali_loss,
                        self._paper_metric_text(vali_metrics),
                        test_loss,
                        self._paper_metric_text(test_metrics),
                    ))
                else:
                    print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f}{4}".format(
                        epoch + 1, train_steps, train_loss, vali_loss, self._paper_metric_text(vali_metrics)
                    ))

                early_stopping(vali_loss, self.model, path)
                if early_stopping.early_stop:
                    print("Early stopping")
                    break
            else:
                print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f}".format(
                    epoch + 1, train_steps, train_loss
                ))

                if train_loss < best_train_loss:
                    best_train_loss = train_loss
                    torch.save(self.model.state_dict(), os.path.join(path, 'checkpoint.pth'))

            adjust_learning_rate(model_optim, None, epoch + 1, self.args)
            time_now = time.time()

        best_model_path = os.path.join(path, 'checkpoint.pth')
        self.model.load_state_dict(torch.load(best_model_path, map_location=self.device))
        return self.model

    def _masked_numpy_metrics(self, preds, trues, masks):
        valid = masks > 0
        diff = preds - trues
        mae = np.mean(np.abs(diff)[valid])
        mse = np.mean((diff ** 2)[valid])
        rmse = np.sqrt(mse)

        safe_true = np.abs(trues) > 1e-6
        mape_mask = valid & safe_true
        if np.any(mape_mask):
            mape = np.mean(np.abs(diff[mape_mask] / trues[mape_mask]))
            mspe = np.mean((diff[mape_mask] / trues[mape_mask]) ** 2)
        else:
            mape = np.nan
            mspe = np.nan

        return mae, mse, rmse, mape, mspe, np.nan, np.nan

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')
        self._set_paper_metric_stats(test_data)

        if test:
            print('loading model')
            self.model.load_state_dict(
                torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth'), map_location=self.device)
            )

        preds = []
        trues = []
        masks = []
        inputx = []

        folder_path = './test_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()
        with torch.no_grad():
            for i, batch in enumerate(test_loader):
                batch_data = self._prepare_batch(batch)

                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs, _ = self._forward_model(batch_data)
                else:
                    outputs, _ = self._forward_model(batch_data)

                pred = outputs.detach().cpu().numpy()
                true = batch_data['target'].detach().cpu().numpy()

                preds.append(pred)
                trues.append(true)
                inputx.append(batch_data['batch_x'].detach().cpu().numpy())

                if batch_data['target_mask'] is not None:
                    masks.append(batch_data['target_mask'].detach().cpu().numpy())

                if (not batch_data['is_imts']) and i % 20 == 0:
                    input_arr = batch_data['batch_x'].detach().cpu().numpy()
                    gt = np.concatenate((input_arr[0, :, -1], true[0, :, -1]), axis=0)
                    pd_ = np.concatenate((input_arr[0, :, -1], pred[0, :, -1]), axis=0)
                    visual(gt, pd_, os.path.join(folder_path, str(i) + '.pdf'))

        if self.args.test_flop:
            sample_x = inputx[-1]
            test_params_flop((sample_x.shape[1], sample_x.shape[2]))
            exit()

        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        inputx = np.concatenate(inputx, axis=0)

        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        if len(masks) > 0:
            masks = np.concatenate(masks, axis=0)
            mae, mse, rmse, mape, mspe, rse, corr = self._masked_numpy_metrics(preds, trues, masks)
            paper_metrics = None
            if self.report_paper_metrics:
                paper_metrics = self._paper_metric_dict(preds, trues, masks, test_data)

            raw_mae = raw_mse = raw_rmse = None
            if hasattr(test_data, 'inverse_transform') and getattr(test_data, 'scale', False):
                raw_preds = test_data.inverse_transform(preds)
                raw_trues = test_data.inverse_transform(trues)
                raw_mae, raw_mse, raw_rmse, _, _, _, _ = self._masked_numpy_metrics(raw_preds, raw_trues, masks)
                np.save(folder_path + 'raw_pred.npy', raw_preds)
                np.save(folder_path + 'raw_true.npy', raw_trues)

            np.save(folder_path + 'mask.npy', masks)
        else:
            raw_mae = raw_mse = raw_rmse = None
            paper_metrics = None
            mae, mse, rmse, mape, mspe, rse, corr = metric(preds, trues)

        print('std_mse:{}, std_mae:{}'.format(mse, mae))
        if raw_mse is not None:
            print('raw_mse:{}, raw_mae:{}, raw_rmse:{}'.format(raw_mse, raw_mae, raw_rmse))
        if paper_metrics is not None:
            print('paper_scale:{}, paper_mse:{}, paper_mae:{}, paper_table_mse_x1e-3:{}, paper_table_mae_x1e-2:{}'.format(
                self.paper_metric_scale,
                paper_metrics['mse'],
                paper_metrics['mae'],
                paper_metrics['table_mse'],
                paper_metrics['table_mae'],
            ))
        with open("result.txt", 'a') as f:
            f.write(setting + "  \n")
            f.write('std_mse:{}, std_mae:{}, rse:{}, corr:{}'.format(mse, mae, rse, corr))
            if raw_mse is not None:
                f.write(', raw_mse:{}, raw_mae:{}, raw_rmse:{}'.format(raw_mse, raw_mae, raw_rmse))
            if paper_metrics is not None:
                f.write(', paper_scale:{}, paper_mse:{}, paper_mae:{}, paper_table_mse_x1e-3:{}, paper_table_mae_x1e-2:{}'.format(
                    self.paper_metric_scale,
                    paper_metrics['mse'],
                    paper_metrics['mae'],
                    paper_metrics['table_mse'],
                    paper_metrics['table_mae'],
                ))
            f.write('\n\n')

        np.save(folder_path + 'pred.npy', preds)
        np.save(folder_path + 'true.npy', trues)
        return

    def predict(self, setting, load=False):
        if self.args.data == 'physionet':
            raise NotImplementedError('Predict mode is not implemented for PhysioNet IMTS dataset.')

        pred_data, pred_loader = self._get_data(flag='pred')

        if load:
            path = os.path.join(self.args.checkpoints, setting)
            best_model_path = path + '/' + 'checkpoint.pth'
            self.model.load_state_dict(torch.load(best_model_path, map_location=self.device))

        preds = []

        self.model.eval()
        with torch.no_grad():
            for batch_x, batch_y, batch_x_mark, batch_y_mark in pred_loader:
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                dec_inp = torch.zeros([batch_y.shape[0], self.args.pred_len, batch_y.shape[2]]).float().to(batch_y.device)
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if 'Linear' in self.args.model or 'TST' in self.args.model:
                            outputs = self.model(batch_x)
                        else:
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if 'Linear' in self.args.model or 'TST' in self.args.model:
                        outputs = self.model(batch_x)
                    else:
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                pred = outputs.detach().cpu().numpy()
                preds.append(pred)

        preds = np.array(preds)
        preds = np.concatenate(preds, axis=0)

        if pred_data.scale:
            preds = pred_data.inverse_transform(preds)

        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        np.save(folder_path + 'real_prediction.npy', preds)
        pd.DataFrame(
            np.append(np.transpose([pred_data.future_dates]), preds[0], axis=1),
            columns=pred_data.cols
        ).to_csv(folder_path + 'real_prediction.csv', index=False)

        return
