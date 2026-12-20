"""양자화 오차가 무작위 방향보다 더 크게 증폭되는 이유를 나눠서 잰다 (ResNet-18).

배경
- exp_jacobian에서 ResNet-18의 양자화 오차는 같은 크기의 무작위 방향보다 1.4~6.0배 더 커졌다(align).
  최종 보고서에는 "원인은 확인하지 않음"으로 남아 있었다.
- 무작위 방향은 원소마다 독립이라 위치마다 부호가 다르다. 뒤쪽의 Conv, 평균 풀링은 이런 성분을 서로 지운다.
  반면 양자화 오차는 (1) 가중치가 바뀌어서 생긴 오차(입력 신호를 따라 움직임)와
  (2) 활성값을 반올림해서 생긴 오차(위치마다 거의 독립)로 이루어져 있다.
  (1)은 공간적으로 매끄러울 것이고 (2)는 무작위에 가까울 것이라고 예상했다.

재는 것 (단위 하나만 양자화, 분류기 단위 제외. 전부 1차 근사 = Jacobian-벡터 곱)
- 경우 3가지: W만 양자화(w), A만 양자화(a), 둘 다(wa)
    gain  = ||J δ||² / ||δ||²          실제 오차 방향의 이득
    align = gain / gain_rand            무작위 방향 이득 대비 몇 배인지
- 오차의 생김새
    dc_share:  오차 에너지 중 "채널별 공간 평균" 성분의 비중. 무작위 방향이면 1 / (H·W)다
    sig_share: 오차 에너지 중 FP32 출력 h와 같은 방향인 성분의 비중(출력 전체가 일정 비율로 커지거나 작아지는 오차)
- 생김새별 이득 (FP32 모델만의 성질이라 비트와 무관, 무작위로 뽑아서 잼)
    gain_dc:  채널마다 값 하나를 공간 전체에 똑같이 더한 방향
    gain_ac:  채널별 공간 평균을 뺀 무작위 방향
    gain_sig: h 방향
- 설명력 확인
    pred_dc = dc_share · gain_dc + (1 − dc_share) · gain_ac   (오차를 평균 성분과 나머지로만 나눴을 때의 예측 이득)
    pred_dc / gain_rand 가 align과 비슷하면 "공간 평균 성분이 많아서"로 설명되는 것이다.
    실제 오차를 평균 성분과 나머지로 나눠 각각 J를 곱한 값(lin_dc, lin_ac)도 같이 남긴다.

잠정 가정 (팀 확인 필요)
- rank 앞쪽 500장, 무작위 방향은 이미지마다 2번(exp_jacobian과 같음).
- 교차항(평균 성분과 나머지의 내적)은 예측에 넣지 않는다. lin_cross로 크기만 적는다.

출력: results/error_direction/summary/units.csv
실행 예
    python -m src.exp_error_direction --seeds 0 1
"""
from __future__ import annotations

import argparse
import time

import pandas as pd
import torch

from .exp_imagenet import ROOT, pick_device
from .exp_imagenet_propagation import Runner
from .exp_jacobian import BATCH, Injector, sq
from .imagenet_data import set_calib_seed

MODEL = "resnet18"
N_IMAGES = 500
N_RANDOM = 2
BITS = (4, 5, 6, 8)
CASES = ("w", "a", "wa")


def split_dc(v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(채널별 공간 평균 성분, 나머지). 단위 출력은 (배치, 채널, H, W)다."""
    dc = v.mean(dim=(2, 3), keepdim=True).expand_as(v)
    return dc, v - dc


@torch.no_grad()
def shape_gains(r: Runner, inj: Injector, n_random: int, seed: int = 0) -> list[dict]:
    """생김새별 이득. 단위마다 {rand, dc, ac, sig} 각 (장수,) 텐서."""
    n, q = r.n, r.q
    q.apply(r.off, r.off)
    gen = torch.Generator().manual_seed(seed)
    out = [{"rand": [], "dc": [], "ac": [], "sig": []} for _ in range(n - 1)]
    for s in range(0, len(r.x), BATCH):
        x = r.prep(r.x[s : s + BATCH])
        q.capture = []
        r.model(x)
        ref, q.capture = q.capture, None
        for i in range(n - 1):
            h = ref[i]
            acc = {"rand": 0.0, "dc": 0.0, "ac": 0.0}
            for _ in range(n_random):
                v = torch.randn(h.shape, generator=gen).to(h.device)
                acc["rand"] = acc["rand"] + sq(inj.jvp(x, i, v)) / sq(v)
                # 채널마다 값 하나: 공간 전체에 같은 값을 더하는 방향
                c = torch.randn(h.shape[:2] + (1, 1), generator=gen).to(h.device).expand_as(h).contiguous()
                acc["dc"] = acc["dc"] + sq(inj.jvp(x, i, c)) / sq(c)
                _, ac = split_dc(v)
                acc["ac"] = acc["ac"] + sq(inj.jvp(x, i, ac)) / sq(ac)
            for key, value in acc.items():
                out[i][key].append((value / n_random).cpu())
            out[i]["sig"].append((sq(inj.jvp(x, i, h)) / sq(h).clamp(min=1e-12)).cpu())
    return [{k: torch.cat(v) for k, v in unit.items()} for unit in out]


@torch.no_grad()
def measure(r: Runner, inj: Injector, bit: int, gain: list[dict]) -> list[dict]:
    n, q = r.n, r.q
    keys = ("err", "lin", "lin_dc", "lin_ac", "dc_share", "sig_share", "pred_dc", "rand", "actual")
    total = {(i, c): {k: 0.0 for k in keys} for i in range(n - 1) for c in CASES}
    for s in range(0, len(r.x), BATCH):
        x = r.prep(r.x[s : s + BATCH])
        q.apply(r.off, r.off)
        q.capture = []
        z = r.model(x)
        ref, q.capture = q.capture, None
        for i in range(n - 1):
            h = ref[i]
            g = {k: v[s : s + len(x)].to(x.device) for k, v in gain[i].items()}
            for case in CASES:
                w, a = list(r.off), list(r.off)
                if "w" in case:
                    w[i] = bit
                if "a" in case:
                    a[i] = bit
                q.apply(w, a)
                q.capture = []
                z_q = r.model(x)
                delta, q.capture = q.capture[i] - h, None
                q.apply(r.off, r.off)
                d_norm = sq(delta).clamp(min=1e-20)
                dc, ac = split_dc(delta)
                dc_share = sq(dc) / d_norm
                sig_share = (delta * h).flatten(1).sum(1).pow(2) / (d_norm * sq(h).clamp(min=1e-12))
                t = total[(i, case)]
                # 이미지마다 오차 크기가 달라서, 이득은 "에너지 합의 비"로 구한다(큰 오차가 큰 몫을 갖는 exp_jacobian과 같은 방식)
                t["err"] += float(d_norm.sum())
                t["lin"] += float(sq(inj.jvp(x, i, delta)).sum())
                t["lin_dc"] += float(sq(inj.jvp(x, i, dc.contiguous())).sum())
                t["lin_ac"] += float(sq(inj.jvp(x, i, ac)).sum())
                t["actual"] += float(sq(z_q - z).sum())
                t["rand"] += float((g["rand"] * d_norm).sum())
                t["pred_dc"] += float(((dc_share * g["dc"] + (1 - dc_share) * g["ac"]) * d_norm).sum())
                t["dc_share"] += float(sq(dc).sum())
                t["sig_share"] += float((sig_share * d_norm).sum())
    rows = []
    for (i, case), t in total.items():
        e = max(t["err"], 1e-20)
        rows.append({"unit_idx": i, "unit": r.units[i].name, "case": case, "err_energy": e / len(r.x),
                     "gain": t["lin"] / e, "gain_actual": t["actual"] / e, "gain_rand": t["rand"] / e,
                     "align": t["lin"] / max(t["rand"], 1e-20),
                     "dc_share": t["dc_share"] / e, "sig_share": t["sig_share"] / e,
                     "pred_dc_align": t["pred_dc"] / max(t["rand"], 1e-20),
                     "lin_dc_share": t["lin_dc"] / max(t["lin"], 1e-20), "lin_ac_share": t["lin_ac"] / max(t["lin"], 1e-20),
                     "lin_cross_share": (t["lin"] - t["lin_dc"] - t["lin_ac"]) / max(t["lin"], 1e-20),
                     "gain_dc": float(gain[i]["dc"].mean()), "gain_ac": float(gain[i]["ac"].mean()),
                     "gain_sig": float(gain[i]["sig"].mean()), "gain_rand_mean": float(gain[i]["rand"].mean())})
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=[0], help="보정 세트 번호 (받아 둔 것만: 0, 1, 2)")
    p.add_argument("--bits", nargs="+", type=int, default=list(BITS))
    p.add_argument("--n", type=int, default=N_IMAGES, help="rank 앞쪽에서 쓰는 장수")
    p.add_argument("--out", default="results/error_direction")
    args = p.parse_args()
    device = pick_device()
    summary = ROOT / args.out / "summary"
    summary.mkdir(parents=True, exist_ok=True)
    rows, gain, t0 = [], None, time.time()
    for seed in args.seeds:
        set_calib_seed(seed)
        r = Runner(MODEL, device, args.n)
        r.q.calibrate(r.calib_batches())
        inj = Injector(r.model, r.units)
        if gain is None:  # 생김새별 이득은 FP32 모델만의 성질이라 보정 seed와 무관하다
            gain = shape_gains(r, inj, N_RANDOM)
            print(f"생김새별 이득 {time.time() - t0:.0f}s", flush=True)
        for bit in args.bits:
            tag = {"model": MODEL, "calib_seed": seed, "bit": bit, "n_images": len(r.x)}
            rows += [{**tag, **row} for row in measure(r, inj, bit, gain)]
            pd.DataFrame(rows).to_csv(summary / "units.csv", index=False)
            print(f"seed {seed} {bit}비트  {time.time() - t0:.0f}s", flush=True)
        inj.remove()
        r.q.remove()
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 240, "display.max_columns", 30)
    show = ["calib_seed", "bit", "unit", "case", "align", "pred_dc_align", "dc_share", "sig_share", "lin_dc_share", "gain_dc", "gain_ac", "gain_rand_mean"]
    print(table[show].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
