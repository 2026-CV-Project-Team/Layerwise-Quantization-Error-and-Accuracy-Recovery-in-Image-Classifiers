"""두 번째 CNN(MobileNetV3-Small)에서 ResNet-18의 결론이 다시 나오는지 확인한다.

배경 (최종 보고서 점검에서 나온 약점)
- CNN 쪽 결론("앞쪽 단위가 민감하다", "누적 오차가 큰 단위와 복원 효과가 큰 단위는 다르다",
  "Jacobian 이득이 깊이에 따라 줄어든다")은 ResNet-18 한 모델에서만 확인했는데, 결론 문장은 "CNN은 ~"이라고 썼다.
- 구조가 많이 다른 CNN 하나로 같은 측정을 해 본다. MobileNetV3-Small은 depthwise Conv, SE, Hardswish를 쓰고
  블록 출력에 활성 함수가 없다(linear bottleneck). 같은 결과가 나오면 일반화 근거가 되고, 다르게 나오면 적용 범위를 적는다.

재는 것 (ResNet-18 분석과 같은 정의. 단위 14개: stem, 블록 11개, 마지막 1x1 Conv, 분류기)
1. 전 단위 같은 비트의 정확도 (rank, test)
2. 비트별로: 자체 오차, 누적 오차, 증폭률, 복원 효과 (Runner.propagate + 단위 하나만 FP32로 복원)
3. Jacobian: 무작위 방향 이득, 1차 근사가 실측 증폭률을 재현하는 정도 (exp_jacobian.measure 그대로)

잠정 가정 (팀 확인 필요)
- 가중치는 torchvision IMAGENET1K_V1(공개 정확도 67.67%). 전처리는 ResNet-18과 같아서 전처리해 둔 배열을 같이 쓴다.
- rank 앞쪽 2,000장(증폭률 · 복원 효과), 500장(Jacobian). ResNet-18의 과업 비교 실험과 같은 장수다.
- 분석 비트는 정확도가 0%도 FP32도 아닌 구간을 골라야 복원 효과가 보인다. 먼저 전 비트 정확도를 찍고 --bits로 정한다.

활성값 범위 방식 (--act)
- tensor:  기본 규칙. 단위 출력 전체에 범위 1개
- channel: 단위 출력의 채널마다 범위 1개 (보정 세트의 채널별 min-max)
  tensor로 돌려 보니 W8A8에서도 정확도가 1.6%였고 stem 하나만 FP32로 되돌리면 66.7%가 됐다.
  stem 출력의 채널 간 범위 차이 때문인지 확인하려고 추가했다(ViT에서 본 "범위를 같이 쓰는 문제"와 같은 종류인지).
  stem 출력의 채널별 범위 폭도 같이 저장한다(stem_channels.csv).

출력: results/cnn_second/summary/{uniform, units, jacobian}.csv (channel 방식은 파일 이름 뒤에 _channel), stem_channels.csv
실행 예
    python -m src.exp_cnn_second --bits 6 8
    python -m src.exp_cnn_second --bits 4 5 6 --act channel
"""
from __future__ import annotations

import argparse
import time

import pandas as pd
import torch
from scipy.stats import spearmanr

from .exp_imagenet import ROOT, pick_device
from .exp_imagenet_propagation import Runner
from .exp_jacobian import N_RANDOM, Injector, gains, measure
from .imagenet_data import load_split
from .quant.quantizer import BITS

MODEL = "mobilenet_v3_small"
N_RANK = 2000
N_JAC = 500


@torch.no_grad()
def channel_ranges(r: Runner) -> list[torch.Tensor]:
    """단위별 채널 min-max. 4차원 출력은 (2, 1, C, 1, 1)로 만들어 (배치, C, H, W)에 broadcast되게 한다."""
    r.q.apply(r.off, r.off)
    stat: list = [None] * r.n

    def hook(i):
        def fn(_module, _inputs, out):
            if out.ndim != 4:
                return
            new = torch.stack([out.amin(dim=(0, 2, 3)), out.amax(dim=(0, 2, 3))])
            stat[i] = new if stat[i] is None else torch.stack([torch.minimum(stat[i][0], new[0]), torch.maximum(stat[i][1], new[1])])

        return fn

    hooks = [u.out.register_forward_hook(hook(i)) for i, u in enumerate(r.units)]
    for x in r.calib_batches():
        r.model(x)
    for h in hooks:
        h.remove()
    return [base if s is None else s.view(2, 1, -1, 1, 1) for s, base in zip(stat, r.q.ranges)]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=MODEL)
    p.add_argument("--bits", nargs="+", type=int, default=[6, 8], help="증폭률 · 복원 효과를 재는 비트")
    p.add_argument("--n-test", type=int, default=10_000)
    p.add_argument("--act", choices=("tensor", "channel"), default="tensor", help="활성값 범위 방식")
    p.add_argument("--out", default="results/cnn_second")
    args = p.parse_args()
    tag = "" if args.act == "tensor" else f"_{args.act}"
    summary = ROOT / args.out / "summary"
    summary.mkdir(parents=True, exist_ok=True)
    r = Runner(args.model, pick_device(), N_RANK)
    n, q = r.n, r.q
    r.calib = "minmax"
    q.calibrate(r.calib_batches())
    per_channel = channel_ranges(r)
    stem = per_channel[0].flatten(1)  # (2, C)
    width = stem[1].clamp(min=0) - stem[0].clamp(max=0)
    pd.DataFrame({"channel": range(len(width)), "min": stem[0].cpu(), "max": stem[1].cpu(), "width": width.cpu(),
                  "levels_8bit": (width / width.max() * 255).cpu()}).to_csv(summary / "stem_channels.csv", index=False)
    print("stem 출력 채널별 범위 폭: 최대 %.1f, 중앙값 %.1f, 최소 %.2f (범위 1개를 같이 쓰면 8비트 255칸 중 중앙값 채널은 %.0f칸, 최소 채널은 %.1f칸)" % (
        width.max(), width.median(), width.min(), width.median() / width.max() * 255, width.min() / width.max() * 255), flush=True)
    if args.act == "channel":
        q.set_ranges(per_channel)
    t0 = time.time()

    # 1. 전 단위 같은 비트의 정확도
    rows = []
    rank_x, rank_y = r.x, r.y
    for set_name, (x, y) in (("rank2000", (rank_x, rank_y)), ("test", tuple(t[: args.n_test] for t in load_split(args.model, "test")))):
        r.x, r.y = x, y
        r.ref = r.logits(r.off, r.off)
        rows.append({"set": set_name, "bit": 32, "acc": float((r.ref.argmax(1) == r.y).float().mean() * 100)})
        for b in BITS:
            out = r.logits([b] * n, [b] * n)
            rows.append({"set": set_name, "bit": b, "acc": float((out.argmax(1) == r.y).float().mean() * 100)})
    uniform = pd.DataFrame(rows).assign(model=args.model)
    uniform.to_csv(summary / f"uniform{tag}.csv", index=False)
    print(uniform.pivot(index="set", columns="bit", values="acc").round(2).to_string(), f"\n{time.time() - t0:.0f}s", flush=True)

    # 2. 증폭률 · 복원 효과
    r.x, r.y = rank_x, rank_y
    r.ref = r.logits(r.off, r.off)
    units = []
    for b in args.bits:
        r.evals, r.matrix = [], []
        r.propagate(b)
        m, e = pd.DataFrame(r.matrix), pd.DataFrame(r.evals)
        base = float(e[e.kind == "uniform_m"].acc.iloc[0])
        for i, u in enumerate(r.units):
            w, a = [b] * n, [b] * n
            w[i], a[i] = None, None
            restore = r.evaluate("restore", w, a, bit=b, unit_idx=i)["acc"]
            own = float(m[(m.src_idx == i) & (m.unit_idx == i)].nmse.iloc[0])
            cum = float(m[(m.src_idx == -1) & (m.unit_idx == i)].nmse.iloc[0])
            single = e[(e.kind == "single_wa") & (e.unit_idx == i)].iloc[0]
            units.append({"model": args.model, "bit": b, "unit_idx": i, "unit": u.name, "own_nmse": own, "cum_nmse": cum,
                          "out_nmse_single": float(single.out_nmse), "acc_single": float(single.acc),
                          "amp": float(single.out_nmse) / own if u.quant_act else float("nan"),
                          "acc_uniform": base, "acc_restore": restore, "gain_pp": restore - base})
        print(f"W{b}A{b} 전달 · 복원 {time.time() - t0:.0f}s", flush=True)
    units = pd.DataFrame(units)
    units.to_csv(summary / f"units{tag}.csv", index=False)

    # 3. Jacobian (rank 앞쪽 500장)
    r.x, r.y = rank_x[:N_JAC], rank_y[:N_JAC]
    inj = Injector(r.model, r.units)
    gain = gains(r, inj, N_RANDOM)
    jac = []
    for b in args.bits:
        jac += [{"model": args.model, "bit": b, **row} for row in measure(r, inj, b, gain)]
    inj.remove()
    jac = pd.DataFrame(jac)
    jac.to_csv(summary / f"jacobian{tag}.csv", index=False)

    pd.set_option("display.width", 240, "display.max_columns", 30)
    for b in args.bits:
        u = units[units.bit == b]
        j = jac[jac.bit == b]
        print(f"\n[W{b}A{b}] 전 단위 양자화 정확도 {u.acc_uniform.iloc[0]:.2f}%")
        print(u[["unit", "own_nmse", "cum_nmse", "amp", "gain_pp"]].round(3).to_string(index=False))
        body = u[u.unit != "classifier"]
        print("누적 오차 순위 대 복원 효과 순위 Spearman: %.2f" % spearmanr(body.cum_nmse, body.gain_pp).statistic)
        print("위치 대 증폭률 Spearman: %.2f, 위치 대 복원 효과: %.2f" % (
            spearmanr(body.unit_idx, body.amp).statistic, spearmanr(body.unit_idx, body.gain_pp).statistic))
        print(j[["unit", "amp_actual", "amp_linear", "amp_random", "lin_ratio", "align"]].round(3).to_string(index=False))
    print(f"\n{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
