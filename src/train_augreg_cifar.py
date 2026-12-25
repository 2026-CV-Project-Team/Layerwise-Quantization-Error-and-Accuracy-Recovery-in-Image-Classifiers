"""Fine-tune the same AugReg ViT-Tiny on CIFAR-10 or CIFAR-100.

Train, calibration, and validation images are disjoint subsets of CIFAR train;
the official CIFAR test split is untouched until the channel experiment.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import timm
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


MODEL = "vit_tiny_patch16_224.augreg_in21k_ft_in1k"


def data_splits(dataset: str, seed: int):
    cls = datasets.CIFAR10 if dataset == "cifar10" else datasets.CIFAR100
    root = Path("data") / dataset
    common = [transforms.Resize((224, 224)), transforms.ToTensor(),
              transforms.Normalize((0.5,) * 3, (0.5,) * 3)]
    train_aug = transforms.Compose([transforms.RandomHorizontalFlip(), *common])
    eval_aug = transforms.Compose(common)
    train_full = cls(root=root, train=True, download=False, transform=train_aug)
    eval_full = cls(root=root, train=True, download=False, transform=eval_aug)
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(train_full))
    calib, valid, fitting = indices[:2048], indices[2048:4096], indices[4096:]
    return (Subset(train_full, fitting.tolist()), Subset(eval_full, valid.tolist()),
            {"calibration": calib.tolist(), "validation": valid.tolist(),
             "training": fitting.tolist()})


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    right = total = 0
    for x, y in loader:
        pred = model(x.to(device, non_blocking=True)).argmax(1)
        right += int(pred.eq(y.to(device, non_blocking=True)).sum())
        total += len(y)
    return 100 * right / total


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["cifar10", "cifar100"], required=True)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--seed", type=int, default=20261216)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--lr-backbone", type=float, default=2e-5)
    p.add_argument("--lr-head", type=float, default=5e-4)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train, valid, split = data_splits(a.dataset, a.seed)
    split_path = a.out / "split.json"
    if split_path.exists():
        if json.loads(split_path.read_text()) != split:
            raise ValueError("Existing split differs from current seed")
    else:
        split_path.write_text(json.dumps(split), encoding="utf-8")
    train_loader = DataLoader(train, batch_size=a.batch, shuffle=True,
                              num_workers=a.workers, pin_memory=True)
    valid_loader = DataLoader(valid, batch_size=a.batch * 2, shuffle=False,
                              num_workers=a.workers, pin_memory=True)
    classes = 10 if a.dataset == "cifar10" else 100
    model = timm.create_model(a.model, pretrained=True, num_classes=classes).to(device)
    head_params = list(model.head.parameters())
    head_ids = {id(v) for v in head_params}
    optimizer = torch.optim.AdamW([
        {"params": [v for v in model.parameters() if id(v) not in head_ids], "lr": a.lr_backbone},
        {"params": head_params, "lr": a.lr_head},
    ], weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history = []
    best = -1.0
    for epoch in range(a.epochs):
        started = time.time()
        model.train()
        loss_sum = total = 0
        right = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=device.type == "cuda"):
                logits = model(x)
                loss = torch.nn.functional.cross_entropy(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.detach().item() * len(y)
            right += int(logits.argmax(1).eq(y).sum())
            total += len(y)
        val_acc = evaluate(model, valid_loader, device)
        row = {"epoch": epoch + 1, "train_loss": loss_sum / total,
               "train_top1_pct": 100 * right / total, "val_top1_pct": val_acc,
               "seconds": round(time.time() - started, 1)}
        history.append(row)
        (a.out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        torch.save({"state_dict": model.state_dict(), "model": a.model,
                    "dataset": a.dataset, "classes": classes, "seed": a.seed,
                    "epoch": epoch + 1, "val_top1_pct": val_acc}, a.out / "last.pt")
        if val_acc > best:
            best = val_acc
            torch.save({"state_dict": model.state_dict(), "model": a.model,
                        "dataset": a.dataset, "classes": classes, "seed": a.seed,
                        "epoch": epoch + 1, "val_top1_pct": val_acc}, a.out / "best.pt")
        print(json.dumps(row), flush=True)
    print(f"BEST validation top1={best:.2f}%", flush=True)


if __name__ == "__main__":
    main()
