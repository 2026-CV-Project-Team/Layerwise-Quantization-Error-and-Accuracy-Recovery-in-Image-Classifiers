"""과업 비교 실험: 미세조정한 ResNet-18에 ImageNet 때와 같은 층별 분석을 돌린다 (1차 발표 코멘트 5).

질문
- 같은 구조(ResNet-18, 단위 10개, 입력 224x224)를 다른 문제에 쓰면 민감한 단위가 달라지는가?
- ImageNet에서는 앞쪽 단위(stem)의 오차가 출력까지 크게 전달됐고 뒤쪽 단위의 오차는 묻혔다.
  이 양상이 과업(클래스 수, 이미지 종류)이 바뀌어도 유지되는지 본다.

재는 것 (양자화 규칙·단위 정의·보정 방법은 ImageNet 실험과 완전히 같다. 달라지는 것은 가중치와 데이터뿐)
1. 조건별 정확도: FP32, W8A8, W6A6, W5A5, W4A4, W4A32, W32A4 (rank 전체, test 전체)
2. 전달 행렬: 단위 i만 양자화했을 때 모든 단위 출력과 최종 출력의 오차 (W4A4, W5A5)
3. 복원: 전부 양자화한 상태에서 단위 i만 FP32로 되돌렸을 때 정확도와 최종 출력 오차
4. W/A 분리: 단위 i의 W만, A만 4비트로 했을 때의 최종 출력 오차
측정 코드는 exp_imagenet_propagation.Runner를 그대로 쓴다(모델·데이터를 읽는 부분만 바꿈).
가산성(무작위 조합)과 분위수 보정은 과업 비교에 필요하지 않아서 뺐다.

잠정 가정 (팀 확인 필요)
- 2~4는 rank 앞쪽 2,000장으로 잰다(ImageNet 오차 전달 분석과 같은 장수).
- 미세조정 seed는 0 하나. 과업 간 차이가 seed 차이보다 큰지는 아직 확인하지 않았다.
- 과업마다 클래스 수가 달라서 정확도 %p를 과업끼리 그대로 비교하면 안 된다.
  과업 간 비교는 최종 출력 오차(NMSE)와 "회복 비율 = 복원 이득 / (FP32 − 전부 양자화)"로 한다.

출력: results/tasks/{과업}/ 아래 conditions.csv, evals.csv, matrix.csv, units.csv, ranges.json
집계: python -m src.tasks_summary

실행 예 (먼저 python src/task_data.py, python -m src.train_tasks 필요)
    python -m src.exp_tasks --tasks cifar10 cifar100 flowers102
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch

from .exp_imagenet import ROOT, parse_condition, pick_device
from .exp_imagenet_propagation import N_SUB, Runner
from .imagenet_models import unit_param_counts
from .quant.quantizer import BITS
from .quant.units import UnitQuantizer
from .task_data import TASKS, load_task, to_input
from .train_tasks import load_task_model

CONDITIONS = ["W8A8", "W6A6", "W5A5", "W4A4", "W4A32", "W32A4"]
MATRIX_BITS = [4, 5]  # ImageNet ResNet-18과 같은 비트
SPLIT_BIT = 4


class TaskRunner(Runner):
    """Runner에서 모델과 데이터만 과업용으로 바꾼 것. 측정 함수(propagate, evaluate 등)는 물려받는다."""

    def __init__(self, task: str, device, n_images: int = N_SUB, seed: int = 0) -> None:
        # Runner.__init__은 ImageNet 모델과 분할을 읽으므로 부르지 않고, 같은 속성을 직접 채운다
        self.name, self.task, self.device = "resnet18", task, device
        self.model, self.units = load_task_model(task, seed)
        self.model.to(device)
        self.q = UnitQuantizer(self.model, self.units)
        self.n = len(self.units)
        self.off = [None] * self.n
        x, y = load_task(task, "rank")
        self.x, self.y = x[:n_images], y[:n_images]
        self.calib_x, _ = load_task(task, "calib")
        self.ref: torch.Tensor | None = None
        self.calib = "minmax"
        self.evals: list[dict] = []
        self.matrix: list[dict] = []

    def prep(self, batch: torch.Tensor) -> torch.Tensor:
        return to_input(batch, self.device)  # CIFAR는 여기서 224로 키운다

    @torch.no_grad()
    def conditions(self) -> pd.DataFrame:
        """rank·test 전체에서 조건별 정확도. ImageNet의 conditions.csv와 같은 형식."""
        rows = []
        for split in ("rank", "test"):
            x, y = load_task(self.task, split)

            def acc(w, a) -> float:
                self.q.apply([w] * self.n, [a] * self.n)
                pred = torch.cat([self.model(self.prep(x[i : i + 250])).argmax(1).cpu() for i in range(0, len(x), 250)])
                return float((pred == y).float().mean() * 100)

            rows.append({"task": self.task, "set": split, "n": len(x), "condition": "FP32", "acc": acc(None, None)})
            for cond in CONDITIONS:
                rows.append({"task": self.task, "set": split, "n": len(x), "condition": cond,
                             "acc": acc(*parse_condition(cond))})
        self.q.apply(self.off, self.off)
        return pd.DataFrame(rows)

    def run(self, out_dir: Path, rest: float) -> None:
        n, units = self.n, self.units
        out_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"task": self.task, "unit_idx": range(n), "unit": [u.name for u in units],
                      "params": unit_param_counts(units)}).to_csv(out_dir / "units.csv", index=False)
        t0 = time.time()

        def pause(label: str) -> None:
            print(self.task, label, f"{time.time() - t0:.0f}s", flush=True)
            self.save(out_dir)  # 단계가 끝날 때마다 저장해서 중간에 멈춰도 그때까지 결과가 남게 한다
            if rest:
                time.sleep(rest)  # 발열 관리용 쉬는 시간

        ranges = self.q.calibrate(self.calib_batches())
        (out_dir / "ranges.json").write_text(
            json.dumps({u.name: [float(r[0]), float(r[1])] for u, r in zip(units, ranges)}, indent=1))
        cond = self.conditions()
        cond.to_csv(out_dir / "conditions.csv", index=False)
        print(cond.pivot_table(index="condition", columns="set", values="acc", sort=False).round(2), flush=True)
        pause("conditions")

        self.ref = self.logits(self.off, self.off)  # FP32 기준 logit (rank 앞쪽 n_images장)
        self.record("fp32", self.off, self.off, self.ref)
        for b in BITS:
            self.evaluate("uniform", [b] * n, [b] * n, bit=b)
        pause("uniform")
        for b in MATRIX_BITS:
            self.propagate(b)
            pause(f"matrix W{b}A{b}")
            for i, u in enumerate(units):  # 전부 양자화한 상태에서 단위 i만 FP32로 복원
                w, a = [b] * n, [b] * n
                w[i], a[i] = None, None
                self.evaluate("restore", w, a, bit=b, unit_idx=i, unit=u.name)
            pause(f"restore W{b}A{b}")
        for kind in ("single_w", "single_a"):  # W만, A만
            for i, u in enumerate(units):
                w, a = list(self.off), list(self.off)
                if kind == "single_w":
                    w[i] = SPLIT_BIT
                else:
                    a[i] = SPLIT_BIT
                self.evaluate(kind, w, a, bit=SPLIT_BIT, unit_idx=i, unit=u.name)
        pause(f"split {SPLIT_BIT}")
        self.q.remove()

    def save(self, out_dir: Path) -> None:
        # Runner가 만드는 행에는 model 열만 있어서, 어느 과업인지 task 열을 앞에 붙여 저장한다
        if self.evals:
            pd.DataFrame(self.evals).assign(task=self.task).to_csv(out_dir / "evals.csv", index=False)
        if self.matrix:
            pd.DataFrame(self.matrix).assign(task=self.task).to_csv(out_dir / "matrix.csv", index=False)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    p.add_argument("--seed", type=int, default=0, help="미세조정 seed (train_tasks와 같은 값)")
    p.add_argument("--out", default="results/tasks")
    p.add_argument("--rest", type=float, default=0, help="단계 사이에 쉬는 시간(초). 노트북 발열 관리용")
    p.add_argument("--n", type=int, default=N_SUB, help="rank 앞쪽에서 쓰는 장수 (동작 확인용으로 줄일 때)")
    args = p.parse_args()
    device = pick_device()
    for task in args.tasks:
        TaskRunner(task, device, args.n, args.seed).run(ROOT / args.out / task, args.rest)


if __name__ == "__main__":
    main()
