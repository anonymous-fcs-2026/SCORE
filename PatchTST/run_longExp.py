import argparse
import contextlib
import os
import random
import sys
import time

import numpy as np
import torch

from exp.exp_main import Exp_Main


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return any(getattr(stream, 'isatty', lambda: False)() for stream in self.streams)


def safe_log_name(name, max_len=180):
    safe = ''.join(ch if ch.isalnum() or ch in ['-', '_', '.'] else '_' for ch in name)
    return safe[:max_len]


def summarize_group_spec(group_spec):
    if not group_spec:
        return '<per-variable>'
    group_count = len([group for group in group_spec.split('|') if group.strip()])
    return '{} groups'.format(group_count)


def print_args_summary(args):
    print('Config summary:')
    print('  model_id={} data={} seed={} gpu={}'.format(args.model_id, args.data, args.random_seed, args.gpu))
    print('  train: epochs={} batch={} lr={} amp={} val_interval={}'.format(
        args.train_epochs, args.batch_size, args.learning_rate, bool(args.use_amp), args.val_interval
    ))
    print('  model: d_model={} d_ff={} heads={} layers={} ode_hidden={} solver={}'.format(
        args.d_model, args.d_ff, args.n_heads, args.e_layers, args.ode_hidden_dim, args.ode_solver
    ))
    print('  structure: masks={} var_layers={} refine={} var_groups={} coarse_q={} fine_q={}'.format(
        args.use_structure_masks,
        args.var_isolation_layers,
        args.refine_mask_mode,
        summarize_group_spec(args.var_group_spec),
        args.coarse_quantile,
        args.fine_quantile,
    ))
    print('  speed: skip_ode={} skip_patch={} fast_patch={} fast_var={} max_patch_num={}'.format(
        args.skip_ode,
        args.skip_adaptive_patching,
        args.fast_patch_tokens,
        args.fast_var_tokens,
        args.max_patch_num,
    ))
    print('  loss: mode={} point_loss={} curv={} intra={} inter={} imp={}'.format(
        args.loss_mode,
        args.point_loss,
        args.curv_lambda,
        args.intra_patch_lambda,
        args.inter_patch_lambda,
        args.lambda_imp,
    ))
    print('  paper metrics: scale={} report={} monitor={} paper_mae_weight={} table=MSEx1e-3/MAEx1e-2'.format(
        args.paper_metric_scale,
        bool(args.report_paper_metrics),
        args.monitor_metric,
        args.paper_mae_weight,
    ))


@contextlib.contextmanager
def logging_context(args, setting):
    if not bool(getattr(args, 'save_log', 1)):
        yield None
        return

    os.makedirs(args.log_dir, exist_ok=True)
    log_name = '{}_{}.log'.format(safe_log_name(args.model_id), safe_log_name(args.des))
    log_path = os.path.join(args.log_dir, log_name)
    old_stdout, old_stderr = sys.stdout, sys.stderr
    log_file = open(log_path, 'w', buffering=1)
    try:
        sys.stdout = Tee(old_stdout, log_file)
        sys.stderr = Tee(old_stderr, log_file)
        args.log_file = log_path
        print('Log file: {}'.format(log_path))
        yield log_path
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        log_file.close()


def build_parser():
    parser = argparse.ArgumentParser(
        description='IMTS PatchTST with latent ODE adaptive patches'
    )

    parser.add_argument('--random_seed', type=int, default=2021, help='random seed')
    parser.add_argument('--is_training', type=int, required=True, default=1, help='status')
    parser.add_argument('--train_only', type=bool, default=False, help='train without validation and testing')
    parser.add_argument('--model_id', type=str, required=True, default='imts_patchtst', help='model id')
    parser.add_argument('--model', type=str, required=True, default='PatchTST', help='model name')

    parser.add_argument('--data', type=str, default='physionet', help='dataset type')
    parser.add_argument('--root_path', type=str, default='./datasets/physionet', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='processed', help='data folder or file')
    parser.add_argument('--features', type=str, default='M', help='kept for compatibility')
    parser.add_argument('--target', type=str, default='OT', help='kept for compatibility')
    parser.add_argument('--freq', type=str, default='h', help='kept for compatibility')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')

    parser.add_argument('--imts_data_format', type=str, default='pt', help='IMTS file format')
    parser.add_argument('--imts_train_file', type=str, default='set-a_0.0.pt', help='IMTS train split file')
    parser.add_argument('--imts_val_file', type=str, default='set-b_0.0.pt', help='IMTS validation split file')
    parser.add_argument('--imts_test_file', type=str, default='set-c_0.0.pt', help='IMTS test split file')
    parser.add_argument('--imts_time_unit', type=str, default='auto', help='IMTS timestamp unit')
    parser.add_argument('--imts_scale', type=int, default=1, help='standardize IMTS values using train observed mean/std')

    parser.add_argument('--seq_len', type=int, default=96, help='history length')
    parser.add_argument('--label_len', type=int, default=48, help='decoder label length')
    parser.add_argument('--pred_len', type=int, default=96, help='forecast horizon')

    parser.add_argument('--fc_dropout', type=float, default=0.05, help='legacy compatibility only')
    parser.add_argument('--head_dropout', type=float, default=0.0, help='legacy compatibility only')
    parser.add_argument('--patch_len', type=int, default=16, help='legacy compatibility only')
    parser.add_argument('--stride', type=int, default=8, help='legacy compatibility only')
    parser.add_argument('--padding_patch', default='end', help='legacy compatibility only')
    parser.add_argument('--revin', type=int, default=1, help='legacy compatibility only')
    parser.add_argument('--affine', type=int, default=0, help='legacy compatibility only')
    parser.add_argument('--subtract_last', type=int, default=0, help='legacy compatibility only')
    parser.add_argument('--decomposition', type=int, default=0, help='legacy compatibility only')
    parser.add_argument('--kernel_size', type=int, default=25, help='legacy compatibility only')
    parser.add_argument('--individual', type=int, default=0, help='legacy compatibility only')

    parser.add_argument('--embed_type', type=int, default=0, help='legacy compatibility only')
    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
    parser.add_argument('--dec_in', type=int, default=7, help='legacy compatibility only')
    parser.add_argument('--c_out', type=int, default=7, help='output size')
    parser.add_argument('--d_model', type=int, default=256, help='dimension of model')
    parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
    parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--d_layers', type=int, default=1, help='legacy compatibility only')
    parser.add_argument('--d_ff', type=int, default=512, help='dimension of fcn')
    parser.add_argument('--moving_avg', type=int, default=25, help='legacy compatibility only')
    parser.add_argument('--factor', type=int, default=1, help='legacy compatibility only')
    parser.add_argument('--distil', action='store_false', default=True, help='legacy compatibility only')
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
    parser.add_argument('--embed', type=str, default='timeF', help='legacy compatibility only')
    parser.add_argument('--activation', type=str, default='gelu', help='legacy compatibility only')
    parser.add_argument('--output_attention', action='store_true', help='legacy compatibility only')
    parser.add_argument('--do_predict', action='store_true', help='whether to predict unseen future data')

    parser.add_argument('--num_workers', type=int, default=0, help='data loader num workers')
    parser.add_argument('--itr', type=int, default=1, help='experiments times')
    parser.add_argument('--train_epochs', type=int, default=30, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=16, help='batch size')
    parser.add_argument('--patience', type=int, default=10, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='optimizer learning rate')
    parser.add_argument('--des', type=str, default='imts', help='exp description')
    parser.add_argument('--loss', type=str, default='mse', help='base point-wise loss')
    parser.add_argument('--loss_mode', type=str, default='imts_hier', help='loss mode: mse, ps, imts_hier')
    parser.add_argument(
        '--point_loss',
        type=str,
        default='mse',
        choices=['mse', 'mae', 'mse_mae', 'paper_mse', 'paper_mse_mae'],
        help='point-only IMTS training loss used when loss_mode=imts_point',
    )
    parser.add_argument(
        '--paper_mae_weight',
        type=float,
        default=0.3,
        help='MAE weight used by paper_mse_mae point loss and paper_combo monitor',
    )
    parser.add_argument('--lradj', type=str, default='type3', help='adjust learning rate')
    parser.add_argument('--pct_start', type=float, default=0.3, help='pct_start')
    parser.add_argument('--use_amp', action='store_true', default=False, help='use amp')
    parser.add_argument('--grad_clip', type=float, default=1.0, help='gradient clipping norm')
    parser.add_argument('--log_interval', type=int, default=20, help='logging interval')
    parser.add_argument('--eval_test_each_epoch', type=int, default=0, help='run test split during every epoch validation')
    parser.add_argument('--val_interval', type=int, default=1, help='validate every N epochs')
    parser.add_argument('--progress_bar', type=int, default=1, help='show tqdm progress bar for every training epoch')
    parser.add_argument('--save_log', type=int, default=1, help='save stdout/stderr to a timestamped log file')
    parser.add_argument('--log_dir', type=str, default='./logs', help='directory for timestamped training logs')
    parser.add_argument(
        '--report_paper_metrics',
        type=int,
        default=1,
        help='print paper-ready masked IMTS metrics during validation/test',
    )
    parser.add_argument(
        '--paper_metric_scale',
        type=str,
        default='minmax',
        choices=['minmax', 'raw', 'none'],
        help='scale used before paper metric reporting; minmax uses train observed per-variable min/max',
    )
    parser.add_argument(
        '--monitor_metric',
        type=str,
        default='vali_loss',
        choices=['vali_loss', 'paper_mse', 'paper_mae', 'paper_combo'],
        help='metric used for checkpoint selection and early stopping',
    )

    parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--use_multi_gpu', action='store_true', default=False, help='use multiple gpus')
    parser.add_argument('--devices', type=str, default='0', help='device ids')
    parser.add_argument('--test_flop', action='store_true', default=False, help='legacy compatibility only')

    parser.add_argument('--use_imts', type=int, default=1, help='enable IMTS pipeline')
    parser.add_argument('--use_ps_loss', type=int, default=0, help='deprecated compatibility flag')
    parser.add_argument('--ps_lambda', type=float, default=0.0, help='deprecated compatibility flag')
    parser.add_argument('--patch_len_threshold', type=int, default=24, help='deprecated compatibility flag')

    parser.add_argument('--ode_hidden_dim', type=int, default=128, help='latent ODE hidden size')
    parser.add_argument('--ode_solver', type=str, default='dopri5', help='ODE solver name')
    parser.add_argument('--min_obs_per_patch', type=int, default=3, help='minimum valid observations in a patch')
    parser.add_argument('--min_patch_span', type=float, default=0.1, help='minimum patch time span')
    parser.add_argument('--max_patch_span', type=float, default=2.0, help='maximum patch time span')
    parser.add_argument('--max_patch_num', type=int, default=32, help='maximum patch number per sample')
    parser.add_argument('--curvature_temperature', type=float, default=0.5, help='curvature softmax temperature')
    parser.add_argument('--curvature_clip', type=float, default=50.0, help='curvature clipping value')
    parser.add_argument('--curvature_topk_ratio', type=float, default=0.2, help='top-k ratio for curvature focus')
    parser.add_argument('--dynamic_routing', type=int, default=1, help='use curvature-guided learned variable routing')
    parser.add_argument('--routing_prototypes', type=int, default=8, help='number of curvature library prototypes')
    parser.add_argument('--routing_temperature', type=float, default=1.0, help='ST Gumbel-Softmax temperature')
    parser.add_argument('--tau', type=float, default=0.4, help='initial positive CAP curvature threshold')
    parser.add_argument('--skip_ode', type=int, default=0, help='skip latent ODE evolution and use observation embeddings directly')
    parser.add_argument('--skip_adaptive_patching', type=int, default=0, help='use uniform fast patches instead of curvature segmentation')
    parser.add_argument('--fast_patch_tokens', type=int, default=1, help='use fast statistical patch-token summaries')
    parser.add_argument('--fast_var_tokens', type=int, default=1, help='use vectorized variable-token summaries for M_var')

    parser.add_argument('--use_structure_masks', type=int, default=1, help='enable hard structure masks M_var and M_ref')
    parser.add_argument(
        '--var_group_spec',
        type=str,
        default='',
        help='variable groups for M_var, e.g. "0,1,2|3,4"; empty means each variable is isolated',
    )
    parser.add_argument('--var_isolation_layers', type=int, default=1, help='number of early encoder layers using M_var')
    parser.add_argument(
        '--refine_mask_mode',
        type=str,
        default='coarse_to_fine',
        choices=['coarse_to_fine', 'coarse_only', 'lower_or_equal', 'none'],
        help='M_ref rule for coarse-to-refine decoding',
    )
    parser.add_argument('--coarse_quantile', type=float, default=0.5, help='low-importance quantile for coarse patch labels')
    parser.add_argument('--fine_quantile', type=float, default=0.7, help='high-importance quantile for fine patch labels')

    parser.add_argument('--adaptive_patch_num', type=int, default=32, help='adaptive patch number used by losses')
    parser.add_argument('--point_lambda', type=float, default=1.0, help='weight for point reconstruction loss')
    parser.add_argument('--curv_lambda', type=float, default=1.0, help='weight for curvature-aware loss')
    parser.add_argument('--intra_patch_lambda', type=float, default=1.0, help='weight for intra-patch dynamics loss')
    parser.add_argument('--inter_patch_lambda', type=float, default=1.0, help='weight for inter-patch relation loss')
    parser.add_argument('--lambda_imp', type=float, default=0.2, help='weight for teacher importance distillation')
    parser.add_argument('--huber_delta', type=float, default=1.0, help='delta used by point-wise Huber loss')
    parser.add_argument('--stage_intra_epoch', type=int, default=0, help='epoch to enable intra-patch loss')
    parser.add_argument('--stage_inter_epoch', type=int, default=0, help='epoch to enable inter-patch loss')

    # backward-compatible aliases
    parser.add_argument('--lambda_curv', type=float, default=None, help='alias of curv_lambda')
    parser.add_argument('--lambda_dyn', type=float, default=None, help='alias of intra_patch_lambda')
    parser.add_argument('--lambda_rel', type=float, default=None, help='alias of inter_patch_lambda')
    parser.add_argument('--lambda_obs_curv', type=float, default=0.5, help='weight for observation-space curvature alignment')
    return parser


def build_setting(args, ii):
    return (
        '{}_{}_{}_imts{}_sc{}_so{}_sp{}_fp{}_fv{}_oh{}_dm{}_nh{}_el{}_df{}_sm{}_vl{}_rm{}_cm{}_ci{}_ii{}_imp{}_ir{}_{}_{}'
    ).format(
        args.model_id,
        args.model,
        args.data,
        args.use_imts,
        args.imts_scale,
        args.skip_ode,
        args.skip_adaptive_patching,
        args.fast_patch_tokens,
        args.fast_var_tokens,
        args.ode_hidden_dim,
        args.d_model,
        args.n_heads,
        args.e_layers,
        args.d_ff,
        args.use_structure_masks,
        args.var_isolation_layers,
        args.refine_mask_mode,
        args.curv_lambda,
        args.intra_patch_lambda,
        args.inter_patch_lambda,
        args.lambda_imp,
        args.loss_mode,
        args.des,
        ii,
    )


if __name__ == '__main__':
    parser = build_parser()
    args = parser.parse_args()

    if args.lambda_curv is not None:
        args.curv_lambda = args.lambda_curv
    if args.lambda_dyn is not None:
        args.intra_patch_lambda = args.lambda_dyn
    if args.lambda_rel is not None:
        args.inter_patch_lambda = args.lambda_rel
    if args.lambda_obs_curv is None:
        args.lambda_obs_curv = 0.5
    args.imts_scale = int(bool(args.imts_scale))
    args.eval_test_each_epoch = int(bool(args.eval_test_each_epoch))
    args.val_interval = max(1, args.val_interval)
    args.progress_bar = int(bool(args.progress_bar))
    args.save_log = int(bool(args.save_log))
    args.report_paper_metrics = int(bool(args.report_paper_metrics))
    args.skip_ode = int(bool(args.skip_ode))
    args.skip_adaptive_patching = int(bool(args.skip_adaptive_patching))
    args.fast_patch_tokens = int(bool(args.fast_patch_tokens))
    args.fast_var_tokens = int(bool(args.fast_var_tokens))
    args.var_isolation_layers = max(0, args.var_isolation_layers)
    args.coarse_quantile = min(max(args.coarse_quantile, 0.0), 1.0)
    args.fine_quantile = min(max(args.fine_quantile, 0.0), 1.0)

    random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    np.random.seed(args.random_seed)

    args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False
    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        device_ids = args.devices.split(',')
        args.device_ids = [int(device_id) for device_id in device_ids]
        args.gpu = args.device_ids[0]

    Exp = Exp_Main
    if args.is_training:
        for ii in range(args.itr):
            setting = build_setting(args, ii)
            with logging_context(args, setting):
                print_args_summary(args)
                exp = Exp(args)
                print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
                exp.train(setting)

                if not args.train_only:
                    print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
                    exp.test(setting)

                if args.do_predict:
                    print('>>>>>>>predicting : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
                    exp.predict(setting, True)

            torch.cuda.empty_cache()
    else:
        setting = build_setting(args, 0)
        with logging_context(args, setting):
            print_args_summary(args)
            exp = Exp(args)

            if args.do_predict:
                print('>>>>>>>predicting : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
                exp.predict(setting, True)
            else:
                print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
                exp.test(setting, test=1)

        torch.cuda.empty_cache()
