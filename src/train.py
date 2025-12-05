from __future__ import annotations
import argparse
import os

import torch
import torch.nn as nn
from tqdm import tqdm

from utils.seed import set_seed
from utils.common import Device, ensure_dirs
from data.loaders import cifar10_loaders, calhousing_loaders
from data.graphs import molhiv_loaders
from models.cnn import SmallCIFAR
from models.mlp import MLP
from models.quantile import QuantileHead, pinball_loss
from models.gnn import GIN


def train_cls(args):
    device = Device.pick().device
    loaders = cifar10_loaders(args.batch_size, args.seed)
    model = SmallCIFAR(num_classes=10).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    best_val = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        pbar = tqdm(loaders["train"], desc=f"[CLS] Epoch {epoch}")
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            pbar.set_postfix(loss=float(loss))

        # Validation accuracy
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in loaders["val"]:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                pred = logits.argmax(dim=1)
                correct += (pred == y).sum().item()
                total += y.numel()
        acc = correct / total if total > 0 else 0.0
        print(f"Val acc: {acc:.4f}")

        if best_val is None or acc > best_val:
            best_val = acc
            ensure_dirs(os.path.dirname(args.save))
            torch.save({"model": model.state_dict()}, args.save)
            print(f"Saved best to {args.save}")


def train_reg(args):
    device = Device.pick().device
    loaders = calhousing_loaders(args.batch_size, args.seed)
    in_dim = next(iter(loaders["train"]))[0].shape[1]

    model = MLP(in_dim).to(device)
    qhead = QuantileHead(in_dim).to(device)

    opt = torch.optim.AdamW(list(model.parameters()) + list(qhead.parameters()), lr=args.lr)
    mse = nn.MSELoss()

    best_val = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        qhead.train()
        pbar = tqdm(loaders["train"], desc=f"[REG] Epoch {epoch}")
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            y_hat = model(x)
            ql, qh = qhead(x)
            penalty = 0.1 * torch.relu(ql - qh).mean()
            loss = mse(y_hat, y) + pinball_loss(ql, y, 0.1) + pinball_loss(qh, y, 0.9) + penalty
            loss.backward()
            opt.step()
            pbar.set_postfix(loss=float(loss))

        # Val RMSE
        model.eval()
        qhead.eval()
        se_sum, n = 0.0, 0
        with torch.no_grad():
            for x, y in loaders["val"]:
                x, y = x.to(device), y.to(device)
                y_hat = model(x)
                se_sum += ((y_hat - y) ** 2).sum().item()
                n += y.numel()
        rmse = (se_sum / n) ** 0.5 if n > 0 else 0.0
        print(f"Val RMSE: {rmse:.4f}")

        if best_val is None or rmse < best_val:
            best_val = rmse
            ensure_dirs(os.path.dirname(args.save))
            torch.save({"model": model.state_dict(), "qhead": qhead.state_dict()}, args.save)
            print(f"Saved best to {args.save}")


def train_gcls(args):
    device = Device.pick().device
    loaders, dataset = molhiv_loaders(args.batch_size, args.seed)
    in_dim = dataset.num_node_features
    model = GIN(in_dim=in_dim, hidden=128, num_layers=5, num_classes=2).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    best_val = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        pbar = tqdm(loaders["train"], desc=f"[GCLS] Epoch {epoch}")
        for batch in pbar:
            batch = batch.to(device)
            opt.zero_grad()
            logits = model(batch.x, batch.edge_index, batch.batch)
            y = batch.y.view(-1).long()
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            pbar.set_postfix(loss=float(loss))

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for batch in loaders["val"]:
                batch = batch.to(device)
                logits = model(batch.x, batch.edge_index, batch.batch)
                pred = logits.argmax(dim=1)
                y = batch.y.view(-1).long()
                correct += (pred == y).sum().item()
                total += y.numel()
        acc = correct / total if total > 0 else 0.0
        print(f"Val acc: {acc:.4f}")

        if best_val is None or acc > best_val:
            best_val = acc
            ensure_dirs(os.path.dirname(args.save))
            torch.save({"model": model.state_dict()}, args.save)
            print(f"Saved best to {args.save}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["cls", "reg", "gcls"], required=True)
    parser.add_argument("--dataset", choices=["cifar10", "calhousing", "ogbg-molhiv"], required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--save", type=str, default="../ckpt/model.pt")
    args = parser.parse_args()

    set_seed(args.seed)
    ensure_dirs("../ckpt", "../reports", "../data")

    if args.task == "cls":
        if args.dataset != "cifar10":
            raise SystemExit("Classification example uses --dataset cifar10")
        train_cls(args)
    elif args.task == "reg":
        if args.dataset != "calhousing":
            raise SystemExit("Regression example uses --dataset calhousing")
        train_reg(args)
    else:
        if args.dataset != "ogbg-molhiv":
            raise SystemExit("GNN classification example uses --dataset ogbg-molhiv")
        train_gcls(args)


if __name__ == "__main__":
    main()
