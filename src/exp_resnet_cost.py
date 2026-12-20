"""ResNet-18 비트 배분을 연산량까지 넣어서 다시 비교한다 + 정확도 차이의 신뢰구간.

배경 (최종 보고서 점검에서 나온 약점)
- 같은 "저장 용량" 비교에서 혼합 비트가 균등 비트보다 높았는데(+9.3%p), 저장 용량은 가중치 수로 정해지고
  ResNet-18은 뒤쪽 3개 단위(layer4.0, layer4.1, fc)가 가중치의 76%를 차지한다.
  그래서 앞쪽 단위에 8비트를 주는 것은 저장 용량으로는 거의 공짜다. "앞쪽에 높은 비트"가 이기는 게 당연한 조건이었다.
- 연산량은 반대다. 앞쪽 단위는 feature map이 커서 곱셈 횟수(MAC)가 많다.
  그래서 저장 용량과 연산량을 둘 다 균등 비트 이하로 묶으면 앞쪽 8비트가 더 이상 공짜가 아니다.
  이 조건에서도 혼합 비트가 이기는지 본다.

비용 정의
- 저장 용량: 기존과 같음(exp_imagenet_mixed48.storage_bytes)
- 연산량 대용 지표 BOPs = Σ_i MAC_i · b_i²
    MAC_i는 단위 i 안의 Conv/Linear 곱셈 횟수(이미지 1장), b_i는 그 단위의 비트(W와 A를 같은 비트로 묶었으므로 b_i · b_i).
    잠정 가정: 단위의 비트가 그 단위 안의 모든 연산에 적용된다고 본다. 우리 모의 양자화는 단위 출력만 양자화하므로
    단위 내부 Conv의 입력 비트는 실제로는 정해져 있지 않다. 그래서 "대용 지표"라고 적는다.

조합을 고르는 방법
- 4^10개 전부에 대해 (저장 바이트, BOPs, 예측 오차)를 덧셈으로 계산한다.
  예측 오차는 기존 민감도 표(단위 하나만 낮춘 30회 측정, resnet18_bits4568_single.csv)의 KL 증가를 더한 것이다.
- 한도(전 단위 5비트, 6비트)마다 "저장 ≤ 균등, BOPs ≤ 균등"을 둘 다 만족하는 조합 중 예측 오차가 작은 것 N_TOP개를 뽑아
  rank 5,000장으로 평가하고, rank 1위 조합만 test 10,000장으로 잰다(test로 고르지 않는다).
- 비교용으로 BOPs 한도만 건 경우도 같은 방식으로 고른다.

신뢰구간
- test에서 조합별 이미지 단위 정답 여부를 저장해 두고, 균등 비트와의 차이를 짝지은 부트스트랩으로 구한다(stats_ci).
  보고서 표 7의 기존 조합(저장 용량만 맞춘 것)도 같이 잰다.

출력: results/resnet_cost/summary/{units.csv, picks.csv, compare.csv}, results/resnet_cost/correct_s{seed}.npz
실행 예
    python -m src.exp_resnet_cost
    python -m src.exp_resnet_cost --calib-seed 1
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

from .bit_search import Chain
from .exp_imagenet import ROOT, pick_device
from .exp_imagenet_mixed48 import text
from .imagenet_data import load_split, to_input
from .stats_ci import paired_diff

MODEL = "resnet18"
LEVELS = (4, 5, 6, 8)
N_TOP = 30
OUT = ROOT / "results" / "resnet_cost"
SINGLE = ROOT / "results" / "imagenet_quantization" / "summary" / "resnet18_bits4568_single.csv"
# 보고서 표 7의 조합(저장 용량만 맞춘 것). 이름은 (한도, 구분)
TABLE7 = {
    ("W5A5", "storage_b48"): (8, 8, 8, 8, 8, 8, 8, 4, 4, 4),
    ("W5A5", "storage_b4568"): (8, 8, 8, 8, 6, 6, 6, 5, 4, 5),
    ("W5A5", "storage_add_kl"): (8, 8, 8, 8, 6, 5, 6, 5, 4, 6),
    ("W6A6", "storage_b48"): (8, 8, 8, 8, 8, 8, 8, 4, 4, 8),
    ("W6A6", "storage_b4568"): (8, 8, 8, 8, 8, 8, 6, 6, 5, 6),
}


@torch.no_grad()
def unit_macs(chain: Chain) -> list[int]:
    """단위별 곱셈 횟수(이미지 1장). Conv는 출력 원소 수 x (출력 채널 하나의 가중치 수), Linear는 가중치 수."""
    macs = [0] * chain.n
    hooks = []
    for i, u in enumerate(chain.units):
        for m in u.weights:
            def fn(_m, _inp, out, i=i, m=m):
                macs[i] += out[0].numel() // m.weight.shape[0] * m.weight.numel()
            hooks.append(m.register_forward_hook(fn))
    chain.q.apply(chain.off, chain.off)
    chain.model(torch.zeros(1, 3, 224, 224, device=chain.device))
    for h in hooks:
        h.remove()
    return macs


def grids(chain: Chain, macs: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """4^10개 전부의 (저장 바이트, BOPs, 예측 KL). 단위마다 축 하나를 두고 broadcast로 더한다."""
    n, k = chain.n, len(LEVELS)
    single = pd.read_csv(SINGLE)
    all8 = (8,) * n
    size, cost, pred = np.zeros((k,) * n), np.zeros((k,) * n), np.zeros((k,) * n)
    for i in range(n):
        shape = [1] * n
        shape[i] = k
        d_size, d_cost, d_pred = np.zeros(k), np.zeros(k), np.zeros(k)
        for j, b in enumerate(LEVELS):
            bits = all8[:i] + (b,) + all8[i + 1:]
            d_size[j] = chain.bytes_of(bits) - chain.bytes_of(all8)
            d_cost[j] = macs[i] * b * b
            if b != 8:
                d_pred[j] = float(single[(single.unit_idx == i) & (single.bit == b)].d_kl.iloc[0])
        size, cost, pred = size + d_size.reshape(shape), cost + d_cost.reshape(shape), pred + d_pred.reshape(shape)
    return size.ravel() + chain.bytes_of(all8), cost.ravel(), pred.ravel()


def to_bits(flat: int, n: int) -> tuple:
    return tuple(LEVELS[j] for j in np.unravel_index(flat, (len(LEVELS),) * n))


def bops(bits, macs) -> float:
    return float(sum(m * b * b for m, b in zip(macs, bits)))


@torch.no_grad()
def correct_of(chain: Chain, x, y, bits) -> np.ndarray:
    return (chain.plain_logits(x, bits).argmax(1) == y).numpy()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--calib-seed", type=int, default=0)
    p.add_argument("--n-rank", type=int, default=5000)
    p.add_argument("--n-test", type=int, default=10_000)
    args = p.parse_args()
    summary = OUT / "summary"
    summary.mkdir(parents=True, exist_ok=True)
    tag = "" if args.calib_seed == 0 else f"_s{args.calib_seed}"
    chain = Chain(MODEL, pick_device(), args.calib_seed)
    n = chain.n
    macs = unit_macs(chain)
    param = [sum(m.weight.numel() for m in u.weights) for u in chain.units]
    units = pd.DataFrame({"unit": [u.name for u in chain.units], "macs": macs, "mac_share": np.array(macs) / sum(macs),
                          "params": param, "param_share": np.array(param) / sum(param)})
    units.to_csv(summary / "units.csv", index=False)
    print(units.round(4).to_string(index=False), flush=True)

    size, cost, pred = grids(chain, macs)
    x_rank, y_rank = load_split(MODEL, "rank")
    x_rank, y_rank = x_rank[: args.n_rank], y_rank[: args.n_rank]
    picks = []
    for budget, b in (("W5A5", 5), ("W6A6", 6)):
        uni = (b,) * n
        for rule, ok in (("joint", (size <= chain.bytes_of(uni)) & (cost <= bops(uni, macs))),
                         ("bops", cost <= bops(uni, macs))):
            idx = np.flatnonzero(ok)
            top = idx[np.argsort(pred[idx])[:N_TOP]]
            cands = [to_bits(f, n) for f in top]
            res = chain.evaluate(cands, x_rank, y_rank, tag=f"{budget} {rule}")
            for f, c in zip(top, cands):
                picks.append({"budget": budget, "rule": rule, "bits": text(c), "bytes": size[f], "bops": cost[f],
                              "bops_ratio": cost[f] / bops(uni, macs), "pred_kl": pred[f], "n_ok": len(idx),
                              "acc_rank": res[c][0], "out_kl": res[c][2]})
    picks = pd.DataFrame(picks)
    picks.to_csv(summary / f"picks{tag}.csv", index=False)

    x, y = load_split(MODEL, "test")
    x, y = x[: args.n_test], y[: args.n_test]
    configs = {("W4A4", "uniform"): (4,) * n, ("W5A5", "uniform"): (5,) * n, ("W6A6", "uniform"): (6,) * n,
               ("W8A8", "uniform"): (8,) * n, **TABLE7}
    for (budget, rule), g in picks.groupby(["budget", "rule"]):
        best = g.sort_values("acc_rank", ascending=False).iloc[0]
        configs[(budget, f"{rule}_best")] = tuple(int(b) for b in best.bits.split())
        first = g.sort_values("pred_kl").iloc[0]  # 예측 1위(rank 평가 없이 덧셈만으로 고른 것)
        configs[(budget, f"{rule}_pred1")] = tuple(int(b) for b in first.bits.split())
    correct = {key: correct_of(chain, x, y, bits) for key, bits in configs.items()}
    fp32 = correct_of(chain, x, y, None)
    np.savez_compressed(OUT / f"correct_s{args.calib_seed}.npz", fp32=fp32,
                        **{f"{b}|{r}|{text(configs[(b, r)])}": c for (b, r), c in correct.items()})
    rows = []
    for (budget, rule), c in correct.items():
        bits = configs[(budget, rule)]
        row = {"budget": budget, "rule": rule, "bits": text(bits), "mb": chain.bytes_of(bits) / 1e6,
               "bops_ratio_to_8": bops(bits, macs) / bops((8,) * n, macs), "acc_test": c.mean() * 100,
               "fp32": fp32.mean() * 100}
        if (budget, "uniform") in correct and rule != "uniform":
            d, lo, hi = paired_diff(c, correct[(budget, "uniform")])
            uni = (int(budget[1]),) * n
            row.update({"diff_vs_uniform": d, "ci_lo": lo, "ci_hi": hi,
                        "bytes_ok": chain.bytes_of(bits) <= chain.bytes_of(uni), "bops_ok": bops(bits, macs) <= bops(uni, macs)})
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(summary / f"compare{tag}.csv", index=False)
    pd.set_option("display.width", 240, "display.max_columns", 30)
    print(table.round(3).to_string(index=False))
    # 보고서에서 "동등"이라고 쓴 두 조합(가산성 예측으로 고른 것 대 직접 평가로 고른 것)의 차이
    a, b = correct.get(("W5A5", "storage_add_kl")), correct.get(("W5A5", "storage_b4568"))
    if a is not None and b is not None:
        print("W5A5 한도: 예측으로 고른 조합 − 직접 평가로 고른 조합 = %.2f%%p (95%% 구간 %.2f ~ %.2f)" % paired_diff(a, b))
    d8 = paired_diff(correct[("W5A5", "storage_b4568")], correct[("W8A8", "uniform")])
    print("7.20MB 조합 − 전 단위 8비트 = %.2f%%p (95%% 구간 %.2f ~ %.2f)" % d8)


if __name__ == "__main__":
    main()
