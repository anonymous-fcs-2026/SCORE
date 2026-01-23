import os
import sys
sys.path.append("..")

import time
import datetime
import numpy as np
import random
from random import SystemRandom

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse
import lib.utils as utils
from lib.parse_datasets import parse_datasets
from model.COPE import *


# ----------------------------------------------------------
# Argument definitions
# ----------------------------------------------------------
parser = argparse.ArgumentParser(description='Run t-PatchGNN models')

# Basic settings
parser.add_argument('--dataset', type=str, default='physionet')
parser.add_argument('--epoch', type=int, default=10)
parser.add_argument('--patience', type=int, default=10)
parser.add_argument('--lr', type=float, default=1e-3)
parser.add_argument('--w_decay', type=float, default=0.0)
parser.add_argument('--batch_size', type=int, default=32)
parser.add_argument('--gpu', type=str, default='0')
parser.add_argument('--seed', type=int, default=1)
parser.add_argument('--model', type=str, default='COPE')
parser.add_argument('--state', type=str, default='def')
parser.add_argument('--logmode', type=str, default="a")
parser.add_argument('--n', type=int, default=10000, help='Number of samples to load (for PhysioNet etc.)')

# ----------------------------------------------------------
# AOPS parameters
# ----------------------------------------------------------
parser.add_argument('--use_aops', action='store_true')
parser.add_argument('--min_patch_len', type=int, default=4)
parser.add_argument('--max_patch_len', type=int, default=64)
parser.add_argument('--curvature_threshold', type=float, default=0.02)
parser.add_argument('--fusion_method', type=str, default='attention')
parser.add_argument('--npatch', type=int, default=16, help='Number of time patches per sample (for AOPS/tPatch)')

# ----------------------------------------------------------
# DGE-GNN parameters
# ----------------------------------------------------------
parser.add_argument('--use_dge', action='store_true')
parser.add_argument('--topo_k', type=int, default=8)
parser.add_argument('--enhance_type', type=str, default='similarity')

# ----------------------------------------------------------
# Dataset-related parameters
# ----------------------------------------------------------
parser.add_argument('--quantization', type=float, default=None,
                    help="Time quantization step for PhysioNet/MIMIC/USHCN datasets. "
                         "If None, auto-selected by dataset name.")

# ----------------------------------------------------------
# Model parameters
# ----------------------------------------------------------
parser.add_argument('--hid_dim', type=int, default=64)
parser.add_argument('--tf_layer', type=int, default=1)
parser.add_argument('--nhead', type=int, default=1)
parser.add_argument('--history', type=int, default=24)
parser.add_argument('--patch_size', type=float, default=24)
parser.add_argument('--stride', type=float, default=24)
parser.add_argument('--save', type=str, default='experiments/')
parser.add_argument('--load', type=str, default=None)

args = parser.parse_args()


# ----------------------------------------------------------
# Environment setup
# ----------------------------------------------------------
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True
utils.setup_seed(args.seed)

args.PID = os.getpid()
print(f"PID, device: {args.PID} {args.device}")


# ----------------------------------------------------------
# Auto-set quantization parameter
# ----------------------------------------------------------
if args.quantization is None:
    if "physionet" in args.dataset.lower():
        args.quantization = 0.0167  # approximately 1 minute
    elif "mimic" in args.dataset.lower():
        args.quantization = 0.05    # approximately 1 hour
    elif "ushcn" in args.dataset.lower():
        args.quantization = 1.0     # 1 day
    else:
        args.quantization = 0.1     # default
print(f"[Auto Config] quantization = {args.quantization}")


# ----------------------------------------------------------
# Safe MAPE (prevent explosion / division by zero)
# ----------------------------------------------------------
def safe_mape_torch(y_true, y_pred, eps=1e-6):
    mask = torch.abs(y_true) > eps
    ape = torch.zeros_like(y_true)
    ape[mask] = torch.abs((y_true[mask] - y_pred[mask]) / (y_true[mask] + eps))
    return torch.mean(torch.clamp(ape, 0, 10.0))  # clip to 10x to prevent divergence


# ----------------------------------------------------------
# Automatically align dimensions and compute loss
# ----------------------------------------------------------
def compute_all_losses(model, batch):
    """
    Automatically align preds and y in time and feature dimensions to avoid RuntimeError
    """
    x = batch.get('X') or batch.get('observed_data')
    y = batch.get('Y') or batch.get('data_to_predict')

    if x is None or y is None:
        raise KeyError("Missing 'X' or 'Y' in batch")

    x, y = x.to(args.device), y.to(args.device)
    out = model(x)
    preds = out["pred"] if isinstance(out, dict) else out

    # -------- Auto-align time dimension --------
    min_time = min(preds.shape[1], y.shape[1])
    preds, y = preds[:, :min_time, :], y[:, :min_time, :]
    # -------- Auto-align feature dimension --------
    min_feat = min(preds.shape[-1], y.shape[-1])
    preds, y = preds[..., :min_feat], y[..., :min_feat]

    mse = F.mse_loss(preds, y)
    mae = F.l1_loss(preds, y)
    mape = safe_mape_torch(y, preds)
    # loss = mse + 0.5 * mae
    loss = mse + 0.3 * mae + 0.07 * torch.mean((preds - y) ** 4)
    return {"loss": loss, "mse": mse, "mae": mae, "mape": mape, "pred": preds, "target": y}


# ----------------------------------------------------------
# Validation function
# ----------------------------------------------------------
def evaluation(model, dataloader, n_batches):
    model.eval()
    total_mse, total_mae, total_mape = 0, 0, 0
    with torch.no_grad():
        for _ in range(n_batches):
            batch = utils.get_next_batch(dataloader)
            res = compute_all_losses(model, batch)
            total_mse += res["mse"].item()
            total_mae += res["mae"].item()
            total_mape += res["mape"].item()
    return {
        "mse": total_mse / n_batches,
        "mae": total_mae / n_batches,
        "mape": total_mape / n_batches,
        "rmse": (total_mse / n_batches) ** 0.5
    }


# ----------------------------------------------------------
# Main program
# ----------------------------------------------------------
if __name__ == '__main__':
    experimentID = args.load or int(SystemRandom().random() * 100000)

    # Data loading
    data_obj = parse_datasets(args, patch_ts=True)
    args.input_dim = data_obj["input_dim"]
    args.output_dim = args.input_dim
    args.hidden_dim = getattr(args, "hid_dim", 64)

    # Model definition
    model = COPE(args).to(args.device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.w_decay)

    utils.makedirs("logs/")
    logger = utils.get_logger(
        logpath=f"logs/{args.dataset}_{args.model}_{args.state}.log",
        filepath=os.path.abspath(__file__), mode=args.logmode
    )

    logger.info(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    logger.info(args)

    num_batches = data_obj["n_train_batches"]
    best_val = float('inf')
    best_iter = 0
    test_res = None

    # ------------------------------------------------------
    # Training loop
    # ------------------------------------------------------
    for itr in range(args.epoch):
        model.train()
        st = time.time()
        for _ in range(num_batches):
            batch = utils.get_next_batch(data_obj["train_dataloader"])
            optimizer.zero_grad()
            res = compute_all_losses(model, batch)
            res["loss"].backward()
            optimizer.step()

        val_res = evaluation(model, data_obj["val_dataloader"], data_obj["n_val_batches"])

        # Update best model
        if val_res["mse"] < best_val * 0.995:
            best_val = val_res["mse"]
            best_iter = itr
            test_res = evaluation(model, data_obj["test_dataloader"], data_obj["n_test_batches"])

        logger.info(f"\nEpoch {itr:03d} | ExpID {experimentID}")
        logger.info(f"Train Loss: {res['loss']:.6f}")
        logger.info(f"Val   → MSE {val_res['mse']:.6f} | RMSE {val_res['rmse']:.6f} | MAE {val_res['mae']:.6f} | MAPE {val_res['mape']*100:.2f}%")
        if test_res:
            logger.info(f"Test* → (Best@{best_iter}) MSE {test_res['mse']:.6f} | RMSE {test_res['rmse']:.6f} | MAE {test_res['mae']:.6f} | MAPE {test_res['mape']*100:.2f}%")
        logger.info(f"Time per epoch: {time.time() - st:.2f}s\n")

        # Early stopping
        if itr - best_iter >= args.patience:
            print(f"Early stopped at epoch {itr} (best {best_iter})")
            break