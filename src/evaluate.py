from __future__ import annotations
import argparse
import numpy as np
import torch
from tqdm import tqdm

from utils.seed import set_seed
from utils.common import Device, ensure_dirs
from utils.plots import plot_coverage_vs_target, plot_hist
from data.loaders import cifar10_loaders, calhousing_loaders
from data.graphs import molhiv_loaders
from models.cnn import SmallCIFAR
from models.mlp import MLP
from models.quantile import QuantileHead
from models.gnn import GIN
from cp.classification import (
    softmax_probs,
    aps_calibrate,
    aps_predict_set,
    raps_calibrate,
    raps_predict_set,
)
from cp.regression import (
    split_cp_calibrate,
    split_cp_intervals,
    cqr_calibrate,
    cqr_intervals,
)


def eval_cls(args):
    device = Device.pick().device
    loaders = cifar10_loaders(args.batch_size, args.seed)
    model = SmallCIFAR(num_classes=10).to(device)
    ckpt = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    # Calibration
    probs_cal, y_cal = [], []
    with torch.no_grad():
        for x, y in tqdm(loaders["cal"], desc="Calib"):
            x = x.to(device)
            logits = model(x)
            probs_cal.append(softmax_probs(logits).cpu())
            y_cal.append(y)
    probs_cal = torch.cat(probs_cal, dim=0)
    y_cal = torch.cat(y_cal, dim=0)

    if args.cp == "aps":
        q = aps_calibrate(probs_cal, y_cal, args.alpha)
        predict_set = lambda p: aps_predict_set(p, q)
        method_name = f"APS_a{args.alpha}"
    elif args.cp == "raps":
        q = raps_calibrate(probs_cal, y_cal, args.alpha, args.lambda_raps)
        predict_set = lambda p: raps_predict_set(p, q, args.lambda_raps)
        method_name = f"RAPS_a{args.alpha}_lam{args.lambda_raps}"
    else:
        raise SystemExit("Unknown CP method for classification")

    # Test
    cover_cnt, total, set_sizes = 0, 0, []
    with torch.no_grad():
        for x, y in tqdm(loaders["test"], desc="Test"):
            x = x.to(device)
            probs = softmax_probs(model(x)).cpu()
            mask = predict_set(probs)
            chosen = mask[torch.arange(mask.size(0)), y]
            cover_cnt += chosen.sum().item()
            total += y.numel()
            set_sizes.extend(mask.sum(dim=1).tolist())
    coverage = cover_cnt / total
    avg_size = float(np.mean(set_sizes))
    print(f"Coverage: {coverage:.4f}  Avg set size: {avg_size:.2f}")

    ensure_dirs("../reports")
    plot_coverage_vs_target(args.alpha, coverage, f"../reports/cls_{method_name}_coverage.png")
    plot_hist(set_sizes, f"Set sizes — {method_name}", f"../reports/cls_{method_name}_setsize.png", "Set size")


def eval_reg(args):
    device = Device.pick().device
    loaders = calhousing_loaders(args.batch_size, args.seed)
    in_dim = next(iter(loaders["train"]))[0].shape[1]

    model = MLP(in_dim).to(device)
    ckpt = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    qhead = QuantileHead(in_dim).to(device)
    if "qhead" in ckpt:
        qhead.load_state_dict(ckpt["qhead"])
    qhead.eval()

    # Calibration
    if args.cp == "split":
        res = []
        with torch.no_grad():
            for x, y in tqdm(loaders["cal"], desc="Calib"):
                x, y = x.to(device), y.to(device)
                y_hat = model(x)
                res.append(torch.abs(y - y_hat).cpu())
        res = torch.cat(res, dim=0)
        q = split_cp_calibrate(res, args.alpha)
        method_name = f"SPLIT_a{args.alpha}"
    elif args.cp == "cqr":
        y_true, ql_list, qh_list = [], [], []
        with torch.no_grad():
            for x, y in tqdm(loaders["cal"], desc="Calib"):
                x = x.to(device)
                ql, qh = qhead(x)
                y_true.append(y)
                ql_list.append(ql.cpu())
                qh_list.append(qh.cpu())
        y_true = torch.cat(y_true, dim=0)
        ql = torch.cat(ql_list, dim=0)
        qh = torch.cat(qh_list, dim=0)
        q = cqr_calibrate(y_true, ql, qh, args.alpha)
        method_name = f"CQR_a{args.alpha}"
    else:
        raise SystemExit("Unknown CP method for regression")

    # Test
    cover_cnt, total, widths = 0, 0, []
    with torch.no_grad():
        for x, y in tqdm(loaders["test"], desc="Test"):
            x, y = x.to(device), y.to(device)
            if args.cp == "split":
                y_hat = model(x)
                lo, hi = split_cp_intervals(y_hat, q)
            else:
                ql, qh = qhead(x)
                lo, hi = cqr_intervals(ql, qh, q)
            covers = (y >= lo) & (y <= hi)
            cover_cnt += covers.sum().item()
            total += y.numel()
            widths.extend((hi - lo).cpu().numpy().flatten().tolist())
    coverage = cover_cnt / total
    avg_width = float(np.mean(widths))
    print(f"Coverage: {coverage:.4f}  Avg width: {avg_width:.3f}")

    ensure_dirs("../reports")
    plot_coverage_vs_target(args.alpha, coverage, f"../reports/reg_{method_name}_coverage.png")
    plot_hist(widths, f"Interval widths — {method_name}", f"../reports/reg_{method_name}_width.png", "Width")


def eval_gcls(args):
    device = Device.pick().device
    loaders, dataset = molhiv_loaders(args.batch_size, args.seed)
    model = GIN(in_dim=dataset.num_node_features, hidden=128, num_layers=5, num_classes=2).to(device)

    ckpt = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    # Calibration
    probs_cal, y_cal = [], []
    with torch.no_grad():
        for batch in tqdm(loaders["cal"], desc="Calib"):
            batch = batch.to(device)
            logits = model(batch.x, batch.edge_index, batch.batch)
            probs_cal.append(softmax_probs(logits).cpu())
            y_cal.append(batch.y.view(-1).long().cpu())
    probs_cal = torch.cat(probs_cal, dim=0)
    y_cal = torch.cat(y_cal, dim=0)

    if args.cp == "aps":
        q = aps_calibrate(probs_cal, y_cal, args.alpha)
        predict_set = lambda p: aps_predict_set(p, q)
        method_name = f"APS_a{args.alpha}"
    elif args.cp == "raps":
        q = raps_calibrate(probs_cal, y_cal, args.alpha, args.lambda_raps)
        predict_set = lambda p: raps_predict_set(p, q, args.lambda_raps)
        method_name = f"RAPS_a{args.alpha}_lam{args.lambda_raps}"
    else:
        raise SystemExit("Unknown CP method for GNN classification")

    cover_cnt, total, set_sizes = 0, 0, []
    with torch.no_grad():
        for batch in tqdm(loaders["test"], desc="Test"):
            batch = batch.to(device)
            probs = softmax_probs(model(batch.x, batch.edge_index, batch.batch)).cpu()
            mask = predict_set(probs)
            y = batch.y.view(-1).long().cpu()
            chosen = mask[torch.arange(mask.size(0)), y]
            cover_cnt += chosen.sum().item()
            total += y.numel()
            set_sizes.extend(mask.sum(dim=1).tolist())
    coverage = cover_cnt / total
    avg_size = float(np.mean(set_sizes))
    print(f"Coverage: {coverage:.4f}  Avg set size: {avg_size:.2f}")

    ensure_dirs("../reports")
    plot_coverage_vs_target(args.alpha, coverage, f"../reports/gnn_{method_name}_coverage.png")
    plot_hist(set_sizes, f"Set sizes — {method_name}", f"../reports/gnn_{method_name}_setsize.png", "Set size")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["cls", "reg", "gcls"], required=True)
    parser.add_argument("--dataset", choices=["cifar10", "calhousing", "ogbg-molhiv"], required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--cp", choices=["aps", "raps", "split", "cqr"], required=True)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--lambda-raps", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    set_seed(args.seed)

    if args.task == "cls":
        if args.dataset != "cifar10":
            raise SystemExit("Classification example uses --dataset cifar10")
        eval_cls(args)
    elif args.task == "reg":
        if args.dataset != "calhousing":
            raise SystemExit("Regression example uses --dataset calhousing")
        eval_reg(args)
    else:
        if args.dataset != "ogbg-molhiv":
            raise SystemExit("GNN classification example uses --dataset ogbg-molhiv")
        if args.cp not in ["aps", "raps"]:
            raise SystemExit("For GNN classification, use aps or raps")
        eval_gcls(args)


if __name__ == "__main__":
    main()
