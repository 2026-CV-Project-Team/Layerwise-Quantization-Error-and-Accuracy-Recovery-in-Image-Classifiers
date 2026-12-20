"""과업 비교 실험: ImageNet 사전학습 ResNet-18을 CIFAR-10 / CIFAR-100 / Flowers102에 미세조정한다.

왜 학습이 필요한가
- 코멘트 5는 "같은 모델을 다른 문제에 적용하면 민감한 층이 달라지는가"를 묻는다.
- 분류기만 바꾸면(linear probe) 앞쪽 단위의 가중치가 세 과업에서 똑같아서 단위별 차이를 보기 어렵다.
  그래서 모든 층을 미세조정한다(잠정, 팀 확인 필요).
- 여기서 만든 FP32 모델이 양자화할 원본이다. 양자화 뒤에는 재학습하지 않는다(PTQ, 기존 실험과 동일).

학습 설정 (잠정. 세 과업에 같은 규칙을 쓰고, 과업별로 따로 맞추지 않았다)
- 출발점: torchvision ResNet-18 IMAGENET1K_V1. 분류기(fc)만 클래스 수에 맞춰 새로 만든다
- SGD(momentum 0.9, weight decay 1e-4), lr 0.01에서 cosine으로 0까지, batch 64
  (batch 128은 224 입력에서 메모리를 7GB 넘게 써서 16GB 노트북에 부담이 됐다)
- epoch: CIFAR 3, Flowers102 30. Flowers102는 학습 이미지가 2,040장뿐이라 한 epoch이 32 step이다
  (224 입력 학습이 M4 MPS에서 초당 약 120장이라 노트북 발열을 생각해 짧게 잡았다. 정확도를 끝까지 올리는 게 목적이 아님)
- 증강: 좌우 반전 + 가장자리를 0으로 덧댄 뒤 무작위로 잘라내기(크기의 1/8, CIFAR의 흔한 pad 4와 같은 비율)
- 입력은 224x224 (task_data.to_input 참고)
- 하이퍼파라미터를 고르지 않으므로 val은 따로 두지 않았다. 학습이 끝난 뒤 rank 정확도만 한 번 잰다

출력
- results/tasks/{과업}/fp32_seed{n}.pt    미세조정한 가중치 (BN을 합치기 전 상태, git에는 올리지 않음)
- results/tasks/summary/finetune.csv      epoch별 loss·학습 정확도와 최종 rank 정확도

실행 예 (M4 MPS 기준 CIFAR 하나에 25분, Flowers102 10분 정도)
    python -m src.train_tasks --tasks cifar10 cifar100 flowers102
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from .exp_imagenet import ROOT, pick_device
from .imagenet_models import fold_resnet, resnet18_units
from .quant.units import Unit
from .task_data import TASKS, load_task, to_input

OUT = ROOT / "results" / "tasks"
EPOCHS = {"cifar10": 3, "cifar100": 3, "flowers102": 30}
BATCH, LR, MOMENTUM, WEIGHT_DECAY = 64, 0.01, 0.9, 1e-4


def new_model(n_classes: int, pretrained: bool = True) -> nn.Module:
    """ImageNet 사전학습 ResNet-18에서 분류기만 새 클래스 수로 바꾼 모델."""
    from torchvision.models import ResNet18_Weights, resnet18

    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, n_classes)  # 새 분류기는 무작위 초기값에서 시작
    return model


def weight_path(task: str, seed: int = 0) -> Path:
    return OUT / task / f"fp32_seed{seed}.pt"


def load_task_model(task: str, seed: int = 0) -> tuple[nn.Module, list[Unit]]:
    """미세조정한 모델을 읽어 ImageNet 실험과 같은 상태(BN folding, 단위 10개)로 만든다."""
    model = new_model(TASKS[task], pretrained=False)
    model.load_state_dict(torch.load(weight_path(task, seed), map_location="cpu"))
    model = fold_resnet(model)
    for p in model.parameters():
        p.requires_grad_(False)  # 양자화 뒤에는 학습하지 않는다
    return model, resnet18_units(model)


def augment(batch: torch.Tensor) -> torch.Tensor:
    """uint8 (B, 3, S, S) 배치에 좌우 반전과 무작위 잘라내기를 이미지마다 따로 적용한다."""
    b, _, s, _ = batch.shape
    pad = s // 8
    padded = F.pad(batch, (pad, pad, pad, pad))  # 가장자리 0
    dx, dy = torch.randint(0, 2 * pad + 1, (2, b)).tolist()
    out = torch.stack([padded[i, :, dy[i] : dy[i] + s, dx[i] : dx[i] + s] for i in range(b)])
    flip = torch.rand(b) < 0.5
    out[flip] = out[flip].flip(-1)
    return out


@torch.no_grad()
def accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor, device) -> float:
    model.eval()
    correct = 0
    for i in range(0, len(x), 250):
        correct += (model(to_input(x[i : i + 250], device)).argmax(1).cpu() == y[i : i + 250]).sum().item()
    return correct / len(x) * 100


def finetune(task: str, seed: int, epochs: int, device, rest: float) -> list[dict]:
    torch.manual_seed(seed)  # 새 분류기의 초기값, 학습 순서, 증강이 seed로 정해진다
    x, y = load_task(task, "train", mmap=False)
    model = new_model(TASKS[task]).to(device)
    optim = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    steps = (len(x) + BATCH - 1) // BATCH
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, epochs * steps)
    rows = []
    for epoch in range(epochs):
        model.train()  # BN 통계도 새 데이터에 맞춰 갱신된다
        t0 = time.time()
        order = torch.randperm(len(x))
        loss_sum, correct = 0.0, 0
        for i in range(0, len(x), BATCH):
            idx = order[i : i + BATCH]
            target = y[idx].to(device)
            out = model(to_input(augment(x[idx]), device))
            loss = F.cross_entropy(out, target)
            optim.zero_grad()
            loss.backward()
            optim.step()
            sched.step()
            loss_sum += loss.item() * len(idx)
            correct += (out.argmax(1) == target).sum().item()
        rows.append({"task": task, "seed": seed, "epoch": epoch, "loss": loss_sum / len(x),
                     "train_acc": correct / len(x) * 100, "seconds": time.time() - t0})
        print(task, f"epoch {epoch} loss {rows[-1]['loss']:.4f} train {rows[-1]['train_acc']:.2f}% "
              f"{rows[-1]['seconds']:.0f}s", flush=True)
        if rest:
            time.sleep(rest)  # 발열 관리용 쉬는 시간
    rank_x, rank_y = load_task(task, "rank")
    acc = accuracy(model, rank_x, rank_y, device)
    print(task, f"rank 정확도 {acc:.2f}%", flush=True)
    for r in rows:
        r["rank_acc_final"] = acc
    path = weight_path(task, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, path)
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=0, help="0이면 과업별 기본값(EPOCHS)")
    p.add_argument("--rest", type=float, default=0, help="epoch 사이에 쉬는 시간(초). 노트북 발열 관리용")
    args = p.parse_args()
    device = pick_device()
    log = OUT / "summary" / "finetune.csv"
    log.parent.mkdir(parents=True, exist_ok=True)
    for task in args.tasks:
        rows = pd.DataFrame(finetune(task, args.seed, args.epochs or EPOCHS[task], device, args.rest))
        if log.exists():  # 과업을 나눠 실행해도 이전 기록이 남도록 합친다
            old = pd.read_csv(log)
            rows = pd.concat([old[~((old.task == task) & (old.seed == args.seed))], rows], ignore_index=True)
        rows.to_csv(log, index=False)


if __name__ == "__main__":
    main()
