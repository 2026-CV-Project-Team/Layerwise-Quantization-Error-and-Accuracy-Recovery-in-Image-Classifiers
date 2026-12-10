"""DeiT-Tiny: cls 토큰을 따로 다루는 양자화가 하나의 방법으로 성립하는지 확인한다.

배경
- 오차 전달 분석에서 DeiT의 증폭률이 앞쪽과 뒤쪽 블록에서 높은 U자였고, 뒤쪽이 높은 원인으로 cls 토큰을 의심했다
  (뒤쪽 블록에서만 cls 토큰의 오차가 patch 토큰의 3배 이상).
- exp_deit_tokens에서 cls 토큰에 범위를 따로 주면 W5A5 정확도가 6.75% -> 58.10%로 올랐다.
- 여기서는 세 가지를 더 확인한다.
  1. 원인 확인: cls 토큰을 따로 다루면 뒤쪽 블록의 증폭률이 실제로 내려가는가 (U자의 오른쪽이 사라지는가)
  2. cls 토큰에만 비트를 더 주기: cls 토큰은 197개 중 1개라 8비트로 올려도 활성값 평균 비트는 거의 그대로다
     (5비트 기준 (196·5 + 8) / 197 = 5.02비트)
  3. 보정 세트를 바꿔도 같은 결과인가 (보정 seed 0, 1)

범위 방식 (exp_deit_tokens와 같은 이름. W는 그대로 채널별 대칭 min-max)
- tensor_minmax:  블록 출력 전체에 범위 하나 (기본 규칙)
- cls_minmax:     cls 토큰 범위 1개 + patch 토큰 범위 1개
- cls_mixed:      cls 토큰은 min-max, patch 토큰은 99.99 백분위수
- channel_minmax: 채널마다 범위 1개
- clsch2_minmax:  cls 토큰도 채널별, patch 토큰도 채널별
이름 뒤에 +c8이 붙으면 cls 토큰만 8비트로 양자화한 것이다(patch 토큰과 가중치는 표의 비트 그대로).
tensor_minmax+c8은 범위는 그대로 두고 cls 토큰의 눈금만 촘촘하게 한 것이라,
"범위가 안 맞는 문제"와 "눈금이 거친 문제"를 나눠 보는 용도다.

잠정 가정 (팀 확인 필요)
- 평가는 rank 앞쪽 2,000장. 방식은 rank만 보고 정하고, test는 --test로 미리 정한 방식만 평가한다.
- 증폭률과 복원 이득은 W5A5, 보정 seed 0에서만 잰다(exp_imagenet_propagation.Runner의 측정을 그대로 씀).
- 토큰마다 scale이나 비트가 다르면 실제 정수 연산에서는 뒤 연산 앞에서 scale을 맞추는 단계가 필요하다.
  여기서는 모의 양자화라 그 비용은 재지 않는다.

출력: results/deit_cls/summary/
- evals.csv: 방식·비트별 정확도와 최종 출력 오차 (set, calib_seed 열로 구분)
- units.csv: 방식별 단위 지표 (propagation_summary.unit_table과 같은 열. calib 열에 방식 이름이 들어간다)

실행 예
    python -m src.exp_deit_cls --seeds 0 1                      # rank 2,000장
    python -m src.exp_deit_cls --test --variants tensor_minmax cls_mixed cls_mixed+c8
"""
from __future__ import annotations

import argparse
import time

import pandas as pd
import torch

from .exp_deit_tokens import PCT, collect, ranges
from .exp_imagenet import ROOT, pick_device
from .exp_imagenet_propagation import N_SUB, Runner
from .imagenet_data import load_split, set_calib_seed
from .propagation_summary import unit_table
from .quant.quantizer import BITS, act_qparams

MODEL = "deit_tiny"
VARIANTS = ("tensor_minmax", "tensor_minmax+c8", "cls_minmax", "cls_minmax+c8", "cls_mixed", "cls_mixed+c8",
            "channel_minmax", "clsch2_minmax", "clsch2_minmax+c8")
PROP_VARIANTS = ("tensor_minmax", "tensor_minmax+c8", "cls_mixed", "cls_mixed+c8", "clsch2_minmax")  # 증폭률을 재는 방식
PROP_BIT = 5
N_TOKENS = 197


def parse(variant: str) -> tuple[str, int | None]:
    """'cls_mixed+c8' -> ('cls_mixed', 8). 뒤가 없으면 cls 토큰도 다른 토큰과 같은 비트."""
    base, _, extra = variant.partition("+c")
    return base, (int(extra) if extra else None)


def give_cls_bits(q, unit_ranges: list, cls_bit: int) -> None:
    """블록 출력에서 0번 토큰(cls)만 cls_bit로 양자화하도록 활성값 양자화 파라미터를 바꾼다.

    scale, zero-point, q_max를 (1, 토큰 197, ...) 모양으로 만들어 0번 자리만 cls_bit 값으로 채운다.
    범위는 건드리지 않는다(같은 범위를 더 촘촘한 눈금으로 나누는 것).
    """
    for b in q.bits:
        for i, (r, u) in enumerate(zip(unit_ranges, q.units)):
            if not u.quant_act or not u.name.startswith("block"):
                continue  # patch_embed 출력에는 cls 토큰이 없고, 분류기 출력은 양자화하지 않는다
            if r.ndim == 1:  # 범위 하나(텐서 전체)인 방식은 토큰 축을 만들어 준다
                r = r.view(2, 1, 1, 1).expand(2, 1, N_TOKENS, 1)
            elif r.shape[2] == 1:  # 채널별 범위처럼 토큰 축이 1칸인 방식도 197칸으로 늘려야 0번만 바꿀 수 있다
                r = r.expand(2, 1, N_TOKENS, r.shape[3])
            scale, zero, q_max = act_qparams(r[0], r[1], b)
            scale_c, zero_c, q_max_c = act_qparams(r[0], r[1], cls_bit)
            scale, zero = scale.clone(), zero.clone()
            scale[:, 0], zero[:, 0] = scale_c[:, 0], zero_c[:, 0]
            limit = torch.full((1, N_TOKENS, 1), float(q_max), device=scale.device)
            limit[:, 0] = q_max_c
            q.a_table[b][i] = (scale, zero, limit)


def act_bits(variant: str, bit: int) -> float:
    """블록 출력 활성값의 토큰 평균 비트."""
    cls_bit = parse(variant)[1]
    return bit if cls_bit is None else (bit * (N_TOKENS - 1) + cls_bit) / N_TOKENS


def run(seed: int, variants: list[str], test: bool, n_images: int, rest: float, device) -> tuple[pd.DataFrame, pd.DataFrame]:
    set_calib_seed(seed)
    r = Runner(MODEL, device, n_images)
    q, n = r.q, r.n
    tensor_ranges = {"p99.99": q.calibrate_percentile(r.calib_batches(), PCT), "minmax": q.calibrate(r.calib_batches())}
    stats = collect(r.model, r.units, r.calib_batches())
    set_name = f"rank{n_images}"
    if test:
        r.x, r.y = load_split(MODEL, "test")
        set_name = "test"
    r.ref = r.logits(r.off, r.off)
    r.record("fp32", r.off, r.off, r.ref)
    print(f"seed {seed} {set_name} FP32 {r.evals[-1]['acc']:.2f}", flush=True)
    t0 = time.time()
    for variant in variants:
        base, cls_bit = parse(variant)
        unit_ranges = ranges(base, stats, tensor_ranges)
        q.set_ranges(unit_ranges)
        if cls_bit:
            give_cls_bits(q, unit_ranges, cls_bit)
        r.calib = variant  # Runner가 기록하는 calib 열에 방식 이름을 넣는다
        line = []
        for b in BITS:
            row = r.evaluate("uniform", [b] * n, [b] * n, bit=b)
            line.append(f"W{b}A{b} {row['acc']:.2f}")
        print(f"seed {seed} {variant}: " + ", ".join(line) + f"  {time.time() - t0:.0f}s", flush=True)
        if seed == 0 and not test and variant in PROP_VARIANTS:
            r.propagate(PROP_BIT)  # 단위 하나만 양자화했을 때의 단위별 오차와 최종 출력 오차
            for i, u in enumerate(r.units):  # 전부 양자화한 상태에서 단위 i만 FP32로 복원
                w, a = [PROP_BIT] * n, [PROP_BIT] * n
                w[i], a[i] = None, None
                r.evaluate("restore", w, a, bit=PROP_BIT, unit_idx=i, unit=u.name)
            print(f"seed {seed} {variant}: 전달 행렬·복원 {time.time() - t0:.0f}s", flush=True)
        if rest:
            time.sleep(rest)  # 발열 관리용 쉬는 시간
    q.remove()
    evals = pd.DataFrame(r.evals).assign(set=set_name, calib_seed=seed)
    return evals, pd.DataFrame(r.matrix)


def merge(path, new: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """나눠 실행해도 이전 행이 남도록, 같은 키의 옛 행만 새 행으로 바꿔서 저장한다."""
    if path.exists():
        old = pd.read_csv(path)
        done = set(map(tuple, new[keys].drop_duplicates().to_numpy().tolist()))
        old = old[[tuple(k) not in done for k in old[keys].to_numpy().tolist()]]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)
    return new


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--variants", nargs="+", default=list(VARIANTS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0], help="보정 세트 번호 (받아 둔 것만: 0, 1)")
    p.add_argument("--test", action="store_true", help="rank 대신 test 1만 장으로 평가 (미리 정한 방식의 최종 확인용)")
    p.add_argument("--n", type=int, default=N_SUB, help="rank 앞쪽에서 쓰는 장수 (동작 확인용으로 줄일 때)")
    p.add_argument("--rest", type=float, default=0, help="방식 사이에 쉬는 시간(초). 노트북 발열 관리용")
    p.add_argument("--out", default="results/deit_cls")
    args = p.parse_args()
    device = pick_device()
    summary = ROOT / args.out / "summary"
    summary.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    for seed in args.seeds:
        evals, matrix = run(seed, args.variants, args.test, args.n, args.rest, device)
        uniform = evals[evals.kind == "uniform"].rename(columns={"calib": "variant"})
        uniform = uniform.assign(act_bits=[act_bits(v, b) for v, b in zip(uniform.variant, uniform.bit)],
                                 acc_fp32=float(evals[evals.kind == "fp32"].acc.iloc[0]))
        cols = ["set", "calib_seed", "variant", "bit", "act_bits", "acc_fp32", "acc", "out_nmse", "out_kl"]
        table = merge(summary / "evals.csv", uniform[cols], ["set", "calib_seed", "variant"])
        if not matrix.empty:
            units = unit_table(matrix, evals).rename(columns={"calib": "variant"})
            merge(summary / "units.csv", units, ["variant"])
            print("\n[방식별 증폭률 (끝 오차 ÷ 그 자리 오차), W5A5]")
            print(units.pivot(index="unit_idx", columns="variant", values="amp").round(2).to_string())
        now = table[(table.set == uniform.set.iloc[0]) & (table.calib_seed == seed)]
        print(f"\n[정확도 (%), {uniform.set.iloc[0]}, 보정 seed {seed}]")
        print(now.pivot(index="variant", columns="bit", values="acc").reindex(args.variants).round(2).to_string())


if __name__ == "__main__":
    main()
