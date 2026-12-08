"""과업 비교 실험용 데이터: CIFAR-10, CIFAR-100, Flowers102 받기 · 분할 · 전처리 배열.

배경 (1차 발표 코멘트 5)
- "같은 모델을 서로 다른 문제에 적용하면 층별 민감도가 달라지는가"를 보려고 ResNet-18 하나를
  세 데이터셋에 각각 미세조정한다. 이 파일은 그 실험의 데이터 준비만 맡는다.

분할 (ImageNet 실험과 같은 역할로 나눈다. 모두 seed 0으로 한 번만 정하고 data/splits/에 번호를 남김)
- train: 미세조정용. CIFAR는 공식 train 50,000장 전부, Flowers102는 공식 train+val 2,040장
- calib: 활성값 범위 보정용. train에서 뽑은 2,048장 (ImageNet도 보정 이미지는 train에서 뽑았음)
         Flowers102는 train이 2,040장뿐이라 전부 쓴다
- rank:  층 순위·분석용.   CIFAR 공식 test 10,000장 중 5,000장, Flowers102 공식 test 6,149장 중 2,000장
- test:  최종 정확도 보고용. CIFAR는 공식 test의 나머지 5,000장, Flowers102는 rank와 겹치지 않는 2,000장
         (Flowers102의 나머지 2,149장은 쓰지 않는다. 224 배열이 커서 노트북 디스크에 맞춘 것)
rank와 test는 학습에 쓰지 않는다.

잠정 가정 (팀 확인 필요)
- 입력 크기는 ImageNet 실험과 같은 224x224로 맞춘다. ResNet-18 구조와 단위별 feature map 크기를
  그대로 두고 과업만 바꾸려는 것이다.
  - CIFAR(32x32)는 원본 크기로 저장하고, 모델에 넣기 직전에 224로 키운다(bilinear). 디스크 절약용
  - Flowers102는 ImageNet과 같은 전처리(짧은 변 256 -> 가운데 224)로 미리 변환해 저장한다
- 정규화는 ImageNet 평균·표준편차를 쓴다(사전학습 가중치에서 출발하므로).
- Flowers102는 하이퍼파라미터를 고르지 않으므로 val을 train에 합쳤다.

받는 곳 (torchvision이 공식 주소에서 받고 MD5를 확인한다)
- CIFAR-10/100: https://www.cs.toronto.edu/~kriz/cifar.html (각 약 170MB)
- Flowers102:   https://www.robots.ox.ac.uk/~vgg/data/flowers/102/ (약 350MB)
받은 원본은 전처리 배열을 만든 뒤 지운다(--keep-raw로 남길 수 있음). 배열은 data/tasks/cache/에 둔다.

실행 예 (이 파일은 다른 src 모듈을 쓰지 않아서 파일 경로로 바로 실행한다)
    python src/task_data.py                      # 세 데이터셋 모두
    python src/task_data.py --tasks flowers102   # 하나만
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "tasks" / "raw"
CACHE = ROOT / "data" / "tasks" / "cache"
SPLITS = ROOT / "data" / "splits"

# 과업 이름 -> 클래스 수
TASKS = {"cifar10": 10, "cifar100": 100, "flowers102": 102}
N_CALIB = 2048
N_RANK = {"cifar10": 5000, "cifar100": 5000, "flowers102": 2000}
N_TEST = {"cifar10": 5000, "cifar100": 5000, "flowers102": 2000}
SIZE = 224
# imagenet_data.py와 같은 값 (ImageNet 표준 정규화)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def open_cifar(task: str, raw: Path):
    """(train 장수, test 장수, 읽기 함수). 읽기 함수는 (N, 3, 32, 32) uint8과 정답 배열을 돌려준다."""
    from torchvision import datasets

    cls = datasets.CIFAR10 if task == "cifar10" else datasets.CIFAR100
    data = {}
    for part, train in (("train", True), ("test", False)):
        ds = cls(str(raw), train=train, download=True)
        # ds.data는 (N, 32, 32, 3). 모델 입력 순서 (N, 3, 32, 32)로 바꿔 둔다
        data[part] = (np.ascontiguousarray(ds.data.transpose(0, 3, 1, 2)), np.array(ds.targets, dtype=np.int64))

    def load(part: str, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return data[part][0][idx], data[part][1][idx]

    return len(data["train"][0]), len(data["test"][0]), load


def open_flowers(raw: Path):
    """공식 train+val을 train으로, test를 test로. 이미지는 ImageNet ResNet 전처리(256 -> 가운데 224)로 변환.

    224 배열은 한 장이 150KB라서, 고른 번호의 이미지만 그때그때 변환한다(test 6,149장을 다 만들면 0.9GB).
    """
    from torchvision import datasets, transforms

    prep = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(SIZE)])  # 보간은 기본값 bilinear
    parts = {"train": ("train", "val"), "test": ("test",)}
    sets = {k: [datasets.Flowers102(str(raw), split=p, download=True, transform=prep) for p in v]
            for k, v in parts.items()}
    # 압축을 푼 뒤에는 압축 파일이 필요 없다(torchvision도 푼 폴더와 라벨 파일만 확인함). 디스크 절약용으로 지운다
    for f in raw.rglob("102flowers.tgz"):
        f.unlink()

    def load(part: str, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # 번호는 그 묶음의 split을 순서대로 이어 붙인 것 기준 (train은 공식 train 1,020장 뒤에 val 1,020장)
        items = [(s, i) for s in sets[part] for i in range(len(s))]
        x, y = np.empty((len(idx), 3, SIZE, SIZE), dtype=np.uint8), np.empty(len(idx), dtype=np.int64)
        for k, j in enumerate(idx):
            s, i = items[j]
            img, label = s[i]
            x[k], y[k] = np.asarray(img.convert("RGB")).transpose(2, 0, 1), label
        return x, y

    return sum(len(s) for s in sets["train"]), sum(len(s) for s in sets["test"]), load


def build(task: str, keep_raw: bool) -> None:
    raw = RAW / task
    raw.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    SPLITS.mkdir(parents=True, exist_ok=True)
    n_train, n_test, load = open_flowers(raw) if task == "flowers102" else open_cifar(task, raw)

    # 분할은 seed 0으로 한 번만 정한다. 다시 만들어도 같은 번호가 나온다
    rng = np.random.default_rng(0)
    calib = np.sort(rng.choice(n_train, min(N_CALIB, n_train), replace=False))
    order = rng.permutation(n_test)
    n_rank, n_eval = N_RANK[task], N_TEST[task]
    rank, test = np.sort(order[:n_rank]), np.sort(order[n_rank : n_rank + n_eval])
    (SPLITS / f"tasks_{task}.json").write_text(json.dumps(
        {"note": "calib은 train 안의 번호, rank와 test는 공식 test 안의 번호 (서로 겹치지 않음)",
         "calib": calib.tolist(), "rank": rank.tolist(), "test": test.tolist()}))

    def save(name: str, x: np.ndarray, y: np.ndarray) -> None:
        np.save(CACHE / f"{task}_{name}_x.npy", x)
        np.save(CACHE / f"{task}_{name}_y.npy", y)
        print(task, name, x.shape, "클래스 수", len(np.unique(y)), flush=True)

    train_x, train_y = load("train", np.arange(n_train))
    assert train_y.min() == 0 and train_y.max() == TASKS[task] - 1, "정답 번호가 0부터 시작하지 않음"
    save("train", train_x, train_y)
    save("calib", train_x[calib], train_y[calib])
    del train_x
    for name, idx in (("rank", rank), ("test", test)):
        save(name, *load("test", idx))
    if not keep_raw:
        shutil.rmtree(raw, ignore_errors=True)  # 원본은 다시 받을 수 있으므로 지운다


def load_task(task: str, split: str, mmap: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """(uint8 이미지 텐서, 정답). mmap=True면 파일에 매핑해서 메모리를 거의 쓰지 않는다(평가용).

    학습처럼 무작위 순서로 계속 읽을 때는 mmap=False로 통째로 올리는 편이 빠르다.
    """
    x = np.load(CACHE / f"{task}_{split}_x.npy", mmap_mode="r" if mmap else None)
    y = np.load(CACHE / f"{task}_{split}_y.npy")
    return torch.from_numpy(x), torch.from_numpy(y)


def to_input(batch: torch.Tensor, device) -> torch.Tensor:
    """uint8 [0, 255] -> 224x224, ImageNet 표준 정규화 실수.

    CIFAR처럼 작은 이미지는 여기서 224로 키운다. 이미 224인 배열(Flowers102)은 크기를 건드리지 않는다.
    """
    x = batch.to(device).float() / 255.0
    if x.shape[-1] != SIZE:
        x = F.interpolate(x, size=(SIZE, SIZE), mode="bilinear", align_corners=False)
    return (x - MEAN.to(device)) / STD.to(device)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    p.add_argument("--keep-raw", action="store_true", help="받은 원본을 지우지 않고 남김")
    args = p.parse_args()
    for task in args.tasks:
        build(task, args.keep_raw)


if __name__ == "__main__":
    main()
