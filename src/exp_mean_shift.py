"""양자화 오차의 "채널별 평균 이동" 성분을 없애면 정확도가 얼마나 돌아오는지 잰다 (ResNet-18).

배경
- exp_error_direction에서 ResNet-18의 양자화 오차가 무작위 방향보다 더 크게 증폭되는 이유를 나눠 봤더니,
  가중치 오차 에너지의 9~64%가 "채널마다 공간 전체가 같은 값만큼 밀리는" 성분이었고(무작위 방향이면 0.03~2%),
  이 성분은 나머지보다 2~46배 더 크게 증폭됐다.
- 그게 원인이 맞다면, 이 성분만 없애도 정확도가 돌아와야 한다. 1차 근사로 한 설명을 실제 정확도로 확인하는 실험이다.
- 채널 평균의 이동을 미리 재서 빼 주는 것은 bias 보정(Nagel 등, ICCV 2019)과 같은 계열의 알려진 방법이다.
  여기서는 새 방법을 제안하는 것이 아니라, 원인 분석의 확인용으로 쓴다.

방법
- 전 단위를 같은 비트로 양자화한 상태에서, 앞 단위부터 차례로
    보정값_i[채널] = (FP32 단위 출력의 채널 평균) − (양자화 모델 단위 출력의 채널 평균)     ← 보정 세트 2,048장으로 계산
  을 구해 단위 i의 출력에 더한다. 앞 단위의 보정을 적용한 상태에서 다음 단위의 보정값을 구한다(순차).
- 분류기(logit)도 같은 방식으로 클래스별 평균 이동을 뺀다.
- 평균은 채널마다 값 하나라서 보정 세트로 추정하기 쉽다. 이미지마다 다른 오차(나머지 성분)는 그대로 남는다.

잠정 가정 (팀 확인 필요)
- 보정값을 단위 출력(활성값 양자화기 뒤)에 직접 더한다. 실제 구현에서는 다음 층의 bias에 합쳐 넣는 방식이 되는데
  (Conv의 zero padding 가장자리에서는 정확히 같지 않음), 여기서는 모의 실험이라 출력에 바로 더했다.
- 보정값을 구한 이미지(보정 세트)와 정확도를 재는 이미지(test)는 겹치지 않는다.

출력: results/mean_shift/summary/evals.csv, results/mean_shift/correct_s{seed}.npz
실행 예
    python -m src.exp_mean_shift --seeds 0 1
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch

from .exp_imagenet import ROOT, pick_device
from .exp_imagenet_propagation import Runner
from .imagenet_data import load_split, set_calib_seed
from .stats_ci import paired_diff

MODEL = "resnet18"
BITS = (4, 5, 6, 8)
OUT = ROOT / "results" / "mean_shift"


class Shift:
    """단위 출력에 채널별 상수를 더한다. UnitQuantizer의 hook 뒤에 붙으므로 양자화된 출력에 더해진다."""

    def __init__(self, units) -> None:
        self.add: list[torch.Tensor | None] = [None] * len(units)
        self.mean: list[torch.Tensor | None] | None = None  # 값을 모으는 중이면 단위별 채널 합
        self.count = 0
        self.hooks = [u.out.register_forward_hook(self._hook(i)) for i, u in enumerate(units)]

    def _hook(self, i: int):
        def fn(_module, _inputs, output):
            if self.mean is not None:
                dims = (0,) + tuple(range(2, output.ndim))
                s = output.sum(dims) / (output[0, 0].numel() if output.ndim > 2 else 1)
                self.mean[i] = s if self.mean[i] is None else self.mean[i] + s
            if self.add[i] is not None:
                return output + self.add[i].view(1, -1, *([1] * (output.ndim - 2)))
            return None

        return fn

    @torch.no_grad()
    def channel_means(self, r: Runner, w: list, a: list) -> list[torch.Tensor]:
        """보정 세트에서 단위별 출력의 채널 평균(지금 걸려 있는 보정은 반영된 입력으로, 해당 단위의 보정 전 값)."""
        r.q.apply(w, a)
        self.mean, n = [None] * len(self.add), 0
        for x in r.calib_batches():
            r.model(x)
            n += len(x)
        out, self.mean = [m / n for m in self.mean], None
        return out

    def remove(self) -> None:
        for h in self.hooks:
            h.remove()


@torch.no_grad()
def fit(r: Runner, shift: Shift, bit: int, fp_mean: list[torch.Tensor]) -> list[float]:
    """앞 단위부터 차례로 보정값을 구한다. 돌려주는 값은 단위별 보정값의 크기(FP32 채널 평균의 크기 대비)."""
    n = r.n
    shift.add = [None] * n
    size = []
    for i in range(n):
        # 단위 i의 hook은 보정 전 값을 모으므로, 단위 0..i-1의 보정만 반영된 상태의 평균이 나온다
        q_mean = shift.channel_means(r, [bit] * n, [bit] * n)[i]
        shift.add[i] = fp_mean[i] - q_mean
        size.append(float(shift.add[i].norm() / fp_mean[i].norm().clamp(min=1e-12)))
    return size


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--bits", nargs="+", type=int, default=list(BITS))
    p.add_argument("--n-test", type=int, default=10_000)
    args = p.parse_args()
    device = pick_device()
    (OUT / "summary").mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.time()
    for seed in args.seeds:
        set_calib_seed(seed)
        r = Runner(MODEL, device, 8)
        r.q.calibrate(r.calib_batches())
        shift = Shift(r.units)
        fp_mean = shift.channel_means(r, r.off, r.off)
        x, y = load_split(MODEL, "test")
        r.x, r.y = x[: args.n_test], y[: args.n_test]
        saved = {"fp32": (r.logits(r.off, r.off).argmax(1) == r.y).numpy()}
        for b in args.bits:
            shift.add = [None] * r.n
            base = (r.logits([b] * r.n, [b] * r.n).argmax(1) == r.y).numpy()
            size = fit(r, shift, b, fp_mean)
            fixed = (r.logits([b] * r.n, [b] * r.n).argmax(1) == r.y).numpy()
            shift.add = [None] * r.n
            saved[f"base|{b}"], saved[f"shift|{b}"] = base, fixed
            d, lo, hi = paired_diff(fixed, base)
            rows.append({"model": MODEL, "calib_seed": seed, "bit": b, "acc_fp32": saved["fp32"].mean() * 100,
                         "acc_base": base.mean() * 100, "acc_shift": fixed.mean() * 100, "diff": d, "ci_lo": lo, "ci_hi": hi,
                         "shift_size": " ".join(f"{s:.3f}" for s in size)})
            pd.DataFrame(rows).to_csv(OUT / "summary" / "evals.csv", index=False)
            print(f"seed {seed} W{b}A{b}: {base.mean() * 100:.2f} -> {fixed.mean() * 100:.2f} "
                  f"({d:+.2f}%p, 95% {lo:+.2f} ~ {hi:+.2f})  {time.time() - t0:.0f}s", flush=True)
        np.savez_compressed(OUT / f"correct_s{seed}.npz", **saved)
        shift.remove()
        r.q.remove()


if __name__ == "__main__":
    main()
