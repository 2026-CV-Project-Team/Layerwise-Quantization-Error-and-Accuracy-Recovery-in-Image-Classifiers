"""cls 토큰 제거 실험을 다른 ViT 체크포인트로 넓힌다.

배경
- DeiT-Tiny에서 "블록 출력 전체에 범위 하나"를 쓰면 W5A5 정확도가 6%대로 무너지고,
  cls 토큰에 범위를 따로 주면 50%대로 돌아오는 것을 봤다(exp_deit_cls, 2차 발표 피드백 3-3 표).
- 이게 DeiT-Tiny 하나의 성질인지, 다른 크기·다른 학습법의 ViT에서도 나오는지 확인한다.
- 방식은 DeiT-Tiny의 rank 결과로 이미 정했으므로 여기서는 rank로 다시 고르지 않고 정해 둔 방식을 test에서만 잰다.

모델 (imagenet_models.VITS. 전부 patch 16, 블록 12개, cls 토큰 1개)
- deit_tiny, deit_small:             같은 학습법, 폭 192 / 384
- vit_tiny_augreg, vit_small_augreg: ImageNet-21k 사전학습 후 1k 미세조정
- deit3_small:                       DeiT III 학습법

재는 것
1. 정확도 (evals.csv): 범위 방식 x cls 토큰 비트 조합을 전 단위 같은 비트로 평가
   - tensor_minmax(Baseline), +c8(A), cls_minmax(B), +c8(C), channel_minmax(D), clsch_minmax(E), clsch2_minmax(E'),
     각각의 +c8(F, F'), 그리고 token_minmax(토큰 위치마다 범위 1개. 기존 연구의 토큰별 scale에 해당하는 비교 대상)
2. 범위 (ranges.csv): 블록별 cls 토큰과 patch 토큰의 min-max 범위, 값 크기(RMS)
   - levels_cls: 범위를 하나만 쓸 때 cls 토큰이 실제로 쓰는 눈금 수 = (2^b − 1) x (cls 범위 / 전체 범위), b = 5 기준
3. 그 자리 오차 (local.csv): FP32 블록 출력에 활성값 양자화만 적용했을 때 cls 토큰 / patch 토큰의 NMSE
   - 앞에서 넘어온 오차가 섞이지 않은, 범위 방식만의 효과다. 순전파를 다시 하지 않고 FP32 출력에 양자화 함수만 적용한다.

잠정 가정 (팀 확인 필요)
- AugReg 체크포인트는 입력 정규화가 달라서(평균·표준편차 0.5) 모델 입구에서 바꿔 준다(imagenet_models.match_norm).
- 범위와 그 자리 오차는 rank 앞쪽 500장으로 잰다(정확도와 달리 이미지별 평균이라 장수에 덜 민감함).
- 토큰별·채널별 scale을 실제 정수 연산에서 쓰는 비용은 재지 않는다(모의 양자화).

출력: results/vit_models/summary/{evals,ranges,local}.csv
실행 예
    python -m src.exp_vit_models --models deit_tiny deit_small vit_tiny_augreg vit_small_augreg deit3_small --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import time

import pandas as pd
import torch

from .exp_deit_cls import act_bits, give_cls_bits, merge, parse
from .exp_deit_tokens import PCT, collect, ranges
from .exp_imagenet import ROOT, pick_device
from .exp_imagenet_propagation import Runner
from .imagenet_data import load_split, set_calib_seed
from .imagenet_models import VITS
from .quant.quantizer import fake_quant_act

VARIANTS = ("tensor_minmax", "tensor_minmax+c8", "cls_minmax", "cls_minmax+c8", "channel_minmax", "channel_minmax+c8",
            "clsch_minmax", "clsch_minmax+c8", "clsch2_minmax", "clsch2_minmax+c8", "token_minmax")
BITS = (4, 5, 6, 8)
LOCAL_BITS = (4, 5, 6)
N_STAT = 500
LEVEL_BIT = 5


def build_tables(r: Runner, variants: list[str]) -> tuple[dict, list[dict]]:
    """방식별 활성값 양자화 파라미터를 한 번에 만들어 둔다. (방식 -> a_table, FP32 통계)

    보정 순전파(min-max, 토큰·채널별 통계)는 방식과 무관하게 한 번씩만 한다.
    """
    q = r.q
    tensor_ranges = {"minmax": q.calibrate(r.calib_batches())}
    if any("p99" in v or "mixed" in v for v in variants):
        tensor_ranges["p99.99"] = q.calibrate_percentile(r.calib_batches(), PCT)
    stats = collect(r.model, r.units, r.calib_batches())
    tables = {}
    for variant in variants:
        base, cls_bit = parse(variant)
        unit_ranges = ranges(base, stats, tensor_ranges)
        q.set_ranges(unit_ranges)  # set_ranges가 매번 새 dict를 만들기 때문에 방식별로 따로 남는다
        if cls_bit:
            give_cls_bits(q, unit_ranges, cls_bit)
        tables[variant] = q.a_table
    return tables, stats


def range_rows(r: Runner, stats: list[dict], rms: dict[int, tuple[float, float]]) -> list[dict]:
    """블록별 cls / patch 토큰의 보정 범위와 값 크기."""
    rows = []
    for i, (u, s) in enumerate(zip(r.units, stats)):
        token = s["token"]
        if token is None or token.shape[2] != 197:
            continue  # patch_embed(cls 없음)와 분류기는 뺀다
        cls_lo, cls_hi = float(token[0, 0, 0, 0]), float(token[1, 0, 0, 0])
        patch_lo, patch_hi = float(token[0, :, 1:].min()), float(token[1, :, 1:].max())
        # 범위에 0을 넣는 규칙(act_qparams)까지 반영한 폭
        cls_w = max(cls_hi, 0.0) - min(cls_lo, 0.0)
        all_w = max(cls_hi, patch_hi, 0.0) - min(cls_lo, patch_lo, 0.0)
        rows.append({"unit_idx": i, "unit": u.name, "cls_min": cls_lo, "cls_max": cls_hi, "patch_min": patch_lo,
                     "patch_max": patch_hi, "patch_q_lo": float(s["patch_q"][0]), "patch_q_hi": float(s["patch_q"][1]),
                     "range_ratio": all_w / cls_w, "levels_cls": (2**LEVEL_BIT - 1) * cls_w / all_w,
                     "rms_cls": rms[i][0], "rms_patch": rms[i][1]})
    return rows


@torch.no_grad()
def local_error(r: Runner, tables: dict, bits) -> tuple[list[dict], dict[int, tuple[float, float]]]:
    """FP32 블록 출력에 활성값 양자화만 적용했을 때의 cls / patch 토큰 오차와, FP32 값의 크기(RMS).

    r.x(rank 앞쪽)에 대해 FP32 순전파를 한 번 하고, 방식·비트마다 양자화 함수만 다시 적용한다.
    """
    q, n = r.q, r.n
    q.apply(r.off, r.off)
    blocks = [i for i, u in enumerate(r.units) if u.name.startswith("block")]
    total = {(v, b, i): [0.0, 0.0] for v in tables for b in bits for i in blocks}
    size = {i: [0.0, 0.0] for i in blocks}

    def nmse(ref: torch.Tensor, out: torch.Tensor) -> float:
        ref, out = ref.flatten(1), out.flatten(1)
        return float(((ref - out).pow(2).sum(1) / ref.pow(2).sum(1).clamp(min=1e-12)).sum())

    for s in range(0, len(r.x), 100):
        q.capture = []
        r.model(r.prep(r.x[s : s + 100]))
        ref, q.capture = q.capture, None
        for i in blocks:
            h = ref[i]
            size[i][0] += float(h[:, 0].pow(2).mean(1).sqrt().sum())
            size[i][1] += float(h[:, 1:].pow(2).mean((1, 2)).sqrt().sum())
            for v, table in tables.items():
                for b in bits:
                    out = fake_quant_act(h, *table[b][i])
                    total[(v, b, i)][0] += nmse(h[:, 0], out[:, 0])
                    total[(v, b, i)][1] += nmse(h[:, 1:], out[:, 1:])
    m = len(r.x)
    rows = [{"variant": v, "bit": b, "unit_idx": i, "unit": r.units[i].name, "nmse_cls": t[0] / m, "nmse_patch": t[1] / m}
            for (v, b, i), t in total.items()]
    return rows, {i: (a / m, p / m) for i, (a, p) in size.items()}


def run(model: str, seed: int, variants: list[str], bits, n_test: int, rest: float, device):
    set_calib_seed(seed)
    r = Runner(model, device, N_STAT)
    q, n = r.q, r.n
    tables, stats = build_tables(r, variants)
    local, rms = local_error(r, tables, LOCAL_BITS)
    span = range_rows(r, stats, rms)

    x, y = load_split(model, "test")
    r.x, r.y = x[:n_test], y[:n_test]
    set_name = "test" if n_test >= len(x) else f"test{n_test}"
    r.ref = r.logits(r.off, r.off)
    fp32 = r.record("fp32", r.off, r.off, r.ref)["acc"]
    print(f"{model} seed {seed} {set_name} FP32 {fp32:.2f}", flush=True)
    t0 = time.time()
    for variant in variants:
        q.a_table, r.calib = tables[variant], variant
        line = []
        for b in bits:
            row = r.evaluate("uniform", [b] * n, [b] * n, bit=b)
            line.append(f"W{b}A{b} {row['acc']:.2f}")
        print(f"{model} seed {seed} {variant}: " + ", ".join(line) + f"  {time.time() - t0:.0f}s", flush=True)
        if rest:
            time.sleep(rest)  # 발열 관리용 쉬는 시간
    q.remove()
    evals = pd.DataFrame(r.evals)
    evals = evals[evals.kind == "uniform"].rename(columns={"calib": "variant"})
    evals = evals.assign(set=set_name, calib_seed=seed, acc_fp32=fp32,
                         act_bits=[act_bits(v, b) for v, b in zip(evals.variant, evals.bit)])
    tag = {"model": model, "calib_seed": seed}
    cols = ["model", "set", "calib_seed", "variant", "bit", "act_bits", "acc_fp32", "acc", "out_nmse", "out_kl"]
    return evals[cols], pd.DataFrame(span).assign(**tag), pd.DataFrame(local).assign(**tag)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=list(VITS))
    p.add_argument("--variants", nargs="+", default=list(VARIANTS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0], help="보정 세트 번호 (받아 둔 것만: 0, 1, 2)")
    p.add_argument("--bits", nargs="+", type=int, default=list(BITS))
    p.add_argument("--n-test", type=int, default=10_000, help="test 앞쪽에서 쓰는 장수 (동작 확인용으로 줄일 때)")
    p.add_argument("--rest", type=float, default=0, help="방식 사이에 쉬는 시간(초). 노트북 발열 관리용")
    p.add_argument("--out", default="results/vit_models")
    args = p.parse_args()
    device = pick_device()
    summary = ROOT / args.out / "summary"
    summary.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    for seed in args.seeds:  # seed를 바깥에 둬서 모든 모델의 seed 0 결과가 먼저 나오게 한다
        for model in args.models:
            evals, span, local = run(model, seed, args.variants, args.bits, args.n_test, args.rest, device)
            merge(summary / "evals.csv", evals, ["model", "set", "calib_seed", "variant"])
            merge(summary / "ranges.csv", span, ["model", "calib_seed"])
            merge(summary / "local.csv", local, ["model", "calib_seed", "variant"])
            print(f"\n[정확도 (%), {model}, {evals.set.iloc[0]}, 보정 seed {seed}]")
            print(evals.pivot(index="variant", columns="bit", values="acc").reindex(args.variants).round(2).to_string())
            print(span[["unit", "cls_min", "cls_max", "patch_min", "patch_max", "levels_cls", "rms_cls", "rms_patch"]]
                  .round(2).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
