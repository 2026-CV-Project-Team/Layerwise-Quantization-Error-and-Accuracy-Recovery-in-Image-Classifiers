"""채널별 범위를 써도 cls 토큰의 오차가 patch 토큰보다 큰 이유를 채널 단위로 뜯어본다.

배경 (exp_vit_models 결과)
- 블록 출력에 채널마다 범위를 줘도 뒤쪽 블록에서는 cls 토큰의 반올림 오차가 patch 토큰의 1.5~58배였다.
- 채널별 범위는 cls 1개와 patch 196개가 같이 쓴다. 그 범위가 cls 값의 폭보다 넓으면 cls만 눈금이 거칠어진다.
- 넓어지는 이유로 생각할 수 있는 것
  (가) 꼬리: 일부 patch 토큰의 극단값이 채널의 min, max를 잡아 늘림
  (나) 몸통: 극단값을 빼도 patch 196개의 값이 cls 1개의 값보다 넓게 퍼져 있거나 cls와 다른 자리에 있음
- 둘 중 어느 쪽인지, 그리고 cls 오차가 채널 몇 개에 몰려 있는지 전체에 퍼져 있는지를 잰다.

재는 것 (전부 FP32 블록 출력에 활성값 양자화만 그 자리에서 적용. 순전파를 다시 하지 않음)
1. 범위를 바꿔 가며 cls / patch 토큰 오차 (channels.csv)
   - NMSE = (값 하나당 오차 제곱 평균 mse) / (값 하나당 제곱 평균 power). cls와 patch의 NMSE 차이가
     오차가 달라서인지(mse) 값의 크기가 달라서인지(power) 나눠 본다
   - channel:   채널마다 범위 1개 (cls + patch 전체의 min-max). exp_vit_models의 channel_minmax와 같음
   - clip99.99, clip99.9, clip99: patch 쪽을 채널별 분위수로 자르고 cls의 min-max와 합친 범위 (꼬리를 뺀 것)
   - own:       cls는 cls만의 채널별 min-max, patch는 patch만의 채널별 min-max. clsch2_minmax와 같음
   꼬리가 원인이면 clip에서 cls 오차가 own 근처까지 내려가고, 몸통이 원인이면 clip을 해도 남는다.
2. 채널 범위의 폭을 cls 폭으로 나눈 배수를 꼬리 몫과 몸통 몫으로 나누기 (channel_stats.csv)
   - 전체 = (채널 범위 폭) / (cls만의 범위 폭), 꼬리 = (채널 범위 폭) / (clip99.9 범위 폭), 몸통 = (clip99.9 범위 폭) / (cls만의 범위 폭)
   - 전체 = 꼬리 x 몸통. 채널별 값의 중앙값을 적는다
3. cls 오차가 채널 몇 개에 몰려 있는지 (channel_stats.csv): 오차가 큰 채널부터 더해서 50%, 90%가 되는 채널 수
4. 극단값을 만드는 토큰 (channel_stats.csv): L2 크기가 중앙값의 3배를 넘는 patch 토큰의 비율과,
   채널의 min, max가 그런 토큰에서 나온 비율. 값 제곱합이 가장 큰 채널 하나의 몫(cls_top1, patch_top1)
5. 채널별 원자료 (channel_detail.csv, 보정 seed 0만). 4MB라 summary 밖에 두고 저장소에는 올리지 않는다
6. 정확도 확인 (channel_acc.csv, --acc를 줄 때만): 채널별 범위를 그대로 두고, cls 오차가 큰 채널 k개에서만
   cls 토큰에 범위를 따로 줬을 때의 test 정확도. k = 0은 channel_minmax와 같고 k = 전부는 cls를 채널마다 따로 준 것이다.
   오차가 채널 한두 개에 몰린 모델이면 k = 1에서 정확도가 거의 다 돌아와야 한다.
   채널은 rank 500장의 4비트 오차로 고른다(test를 보고 고르지 않음).

잠정 가정 (팀 확인 필요)
- patch 분위수는 보정 세트 앞쪽 256장(토큰 약 5만 개)으로 구한다. min-max는 보정 2,048장 전체다.
- 오차는 rank 앞쪽 500장. cls 오차의 채널 분해는 이미지를 전부 합친 값(오차 제곱합 ÷ 값 제곱합)으로 한다.
  channels.csv의 nmse_cls, nmse_patch는 local.csv와 같은 정의(이미지별 NMSE의 평균)다.
- 범위에는 0을 넣는다(act_qparams 규칙). 폭도 0을 넣은 폭으로 잰다.

출력: results/vit_models/summary/{channels,channel_stats,channel_acc}.csv, results/vit_models/channel_detail.csv
실행 예
    python -m src.exp_vit_channels --seeds 0 1 2     # 모델 5종, seed 하나에 5분 정도
    python -m src.exp_vit_channels --seeds 0 --acc   # 정확도 확인까지. test 1만 장, 80분 정도
"""
from __future__ import annotations

import argparse
import time

import pandas as pd
import torch

from .exp_deit_cls import merge
from .exp_deit_tokens import collect, ranges
from .exp_imagenet import ROOT, pick_device
from .exp_imagenet_propagation import Runner
from .imagenet_data import load_split, set_calib_seed
from .imagenet_models import VITS
from .quant.quantizer import act_qparams, fake_quant_act

BITS = (4, 6)
CLIPS = (99.99, 99.9, 99.0)
MAIN_CLIP = 99.9   # 꼬리 / 몸통을 나누는 기준 분위수
N_STAT = 500       # 오차를 재는 rank 앞쪽 장수 (exp_vit_models와 같음)
N_SAMPLE = 256     # 분위수를 구하는 보정 세트 앞쪽 장수
BIG = 3.0          # 토큰의 L2 크기가 중앙값의 몇 배를 넘으면 "큰 토큰"으로 볼지
TOP_K = (0, 1, 4, 16, -1)  # 정확도 확인에서 cls 범위를 따로 주는 채널 수. -1은 전부
ACC_BITS = (4, 5)


def width(lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """0을 넣은 범위의 폭. act_qparams가 쓰는 폭과 같다."""
    return hi.clamp(min=0) - lo.clamp(max=0)


@torch.no_grad()
def patch_sample(r: Runner, blocks: list[int]) -> dict[int, dict]:
    """보정 세트 앞쪽 N_SAMPLE장의 patch 토큰에서 채널별 분위수와 큰 토큰 통계를 구한다."""
    q = r.q
    q.apply(r.off, r.off)
    kept = {i: [] for i in blocks}
    for s in range(0, N_SAMPLE, 64):
        q.capture = []
        r.model(r.prep(r.calib_x[s : min(s + 64, N_SAMPLE)]))
        ref, q.capture = q.capture, None
        for i in blocks:
            kept[i].append(ref[i][:, 1:].reshape(-1, ref[i].shape[-1]).float().cpu())
    out = {}
    for i in blocks:
        x = torch.cat(kept.pop(i))            # (토큰 수, 채널)
        n = len(x)
        norm = x.norm(dim=1)
        big = norm > BIG * norm.median()
        top, bottom = x.argmax(0), x.argmin(0)  # 채널별로 최댓값, 최솟값이 나온 토큰
        ordered = x.sort(dim=0).values
        clip = {}
        for pct in CLIPS:
            k = round(n * (1 - pct / 100))
            clip[pct] = (ordered[k], ordered[n - 1 - k])
        channel_energy = x.pow(2).sum(0)
        out[i] = {"clip": clip, "big_frac": float(big.float().mean()),
                  "patch_top1": float(channel_energy.max() / channel_energy.sum()),
                  "patch_top_ch": int(channel_energy.argmax()),
                  "big_energy": float(x[big].pow(2).sum() / x.pow(2).sum()),
                  "extreme_big": float((big[top].float().mean() + big[bottom].float().mean()) / 2)}
    return out


def setting_ranges(stat: dict, sample: dict, device) -> dict[str, tuple]:
    """범위 방식 -> ((cls 최솟값, cls 최댓값), (patch 최솟값, patch 최댓값)). 전부 채널별 벡터 (C,)."""
    both = stat["channel"][:, 0, 0, :]
    cls = stat["channel_cls"][:, 0, 0, :]
    patch = stat["channel_patch"][:, 0, 0, :]
    out = {"channel": ((both[0], both[1]), (both[0], both[1]))}
    for pct, (lo, hi) in sample["clip"].items():
        lo, hi = torch.minimum(cls[0], lo.to(device)), torch.maximum(cls[1], hi.to(device))
        out[f"clip{pct:g}"] = ((lo, hi), (lo, hi))
    out["own"] = ((cls[0], cls[1]), (patch[0], patch[1]))
    return out


@torch.no_grad()
def measure(r: Runner, stats: list[dict], samples: dict[int, dict], bits):
    """(범위별 오차 행, 블록별 요약 행, 채널별 원자료 행, 블록별 cls 오차가 큰 순서의 채널 번호)."""
    q = r.q
    q.apply(r.off, r.off)
    blocks = sorted(samples)
    ranges = {i: setting_ranges(stats[i], samples[i], r.device) for i in blocks}
    names = list(ranges[blocks[0]])
    zero = lambda: {"cls_img": 0.0, "patch_img": 0.0, "cls_err": 0.0, "patch_err": 0.0}  # noqa: E731
    total = {(i, b, s): zero() for i in blocks for b in bits for s in names}
    energy = {i: [0.0, 0.0, 0.0] for i in blocks}  # cls 값 제곱합(채널별), patch 값 제곱합, cls 값 합(채널별)

    for start in range(0, len(r.x), 100):
        q.capture = []
        r.model(r.prep(r.x[start : start + 100]))
        ref, q.capture = q.capture, None
        for i in blocks:
            h = ref[i].float()
            cls, patch = h[:, 0], h[:, 1:]            # (B, C), (B, 196, C)
            energy[i][0] = energy[i][0] + cls.pow(2).sum(0)
            energy[i][1] += float(patch.pow(2).sum())
            energy[i][2] = energy[i][2] + cls.sum(0)
            for b in bits:
                for s in names:
                    (c_lo, c_hi), (p_lo, p_hi) = ranges[i][s]
                    c_err = (fake_quant_act(cls, *act_qparams(c_lo, c_hi, b)) - cls).pow(2)
                    p_err = (fake_quant_act(patch, *act_qparams(p_lo, p_hi, b)) - patch).pow(2)
                    t = total[(i, b, s)]
                    t["cls_img"] += float((c_err.sum(1) / cls.pow(2).sum(1).clamp(min=1e-12)).sum())
                    t["patch_img"] += float((p_err.sum((1, 2)) / patch.pow(2).sum((1, 2)).clamp(min=1e-12)).sum())
                    t["cls_err"] = t["cls_err"] + c_err.sum(0)   # 채널별 (C,)
                    t["patch_err"] += float(p_err.sum())

    m = len(r.x)
    rows, stat_rows, detail, worst = [], [], [], {}
    for i in blocks:
        name = r.units[i].name
        cls_energy = energy[i][0]
        cls_mean = energy[i][2] / m
        cls_std = (cls_energy / m - cls_mean.pow(2)).clamp(min=0).sqrt()
        for b in bits:
            for s in names:
                t = total[(i, b, s)]
                c = len(cls_energy)
                rows.append({"unit_idx": i, "unit": name, "bit": b, "setting": s, "nmse_cls": t["cls_img"] / m,
                             "nmse_patch": t["patch_img"] / m, "pooled_cls": float(t["cls_err"].sum() / cls_energy.sum()),
                             "pooled_patch": t["patch_err"] / energy[i][1],
                             # 값 하나당 오차 제곱 평균과 값 하나당 제곱 평균. pooled = mse / power
                             "mse_cls": float(t["cls_err"].sum()) / (m * c), "mse_patch": t["patch_err"] / (m * 196 * c),
                             "power_cls": float(cls_energy.sum()) / (m * c), "power_patch": energy[i][1] / (m * 196 * c)})
        # 폭의 배수: 전체 = 꼬리 x 몸통
        (lo, hi), _ = ranges[i]["channel"]
        (u_lo, u_hi), _ = ranges[i][f"clip{MAIN_CLIP:g}"]
        (c_lo, c_hi), (p_lo, p_hi) = ranges[i]["own"]
        full, clipped, own = width(lo, hi), width(u_lo, u_hi), width(c_lo, c_hi)
        p_tail = samples[i]["clip"][MAIN_CLIP]
        for b in bits:
            err = total[(i, b, "channel")]["cls_err"]
            order = err.sort(descending=True).values.cumsum(0) / err.sum()
            c = len(err)
            top = int(err.argmax())  # cls 오차가 가장 큰 채널
            if b == bits[0]:
                worst[i] = err.argsort(descending=True)
            stat_rows.append({
                "unit_idx": i, "unit": name, "bit": b, "channels": c,
                "ratio_all": float((full / own).median()), "ratio_tail": float((full / clipped).median()),
                "ratio_body": float((clipped / own).median()),
                # cls의 원래 폭(0을 안 넣은 폭)이 각 범위의 눈금 몇 칸인지. 채널별 값의 중앙값
                "levels_channel": float(((c_hi - c_lo) / (full / (2**b - 1))).median()),
                "levels_clip": float(((c_hi - c_lo) / (clipped / (2**b - 1))).median()),
                "levels_own": float(((c_hi - c_lo) / (own / (2**b - 1))).median()),
                "n50": int((order < 0.5).sum()) + 1, "n90": int((order < 0.9).sum()) + 1,
                # 오차가 가장 큰 채널 하나: 오차 몫, 채널 번호, 범위 폭 배수, cls 값이 차지하는 눈금 칸 수, cls 평균이 눈금 몇 칸인지
                "top_share": float(order[0]), "top_ch": top, "top_ratio": float(full[top] / own[top]),
                "top_levels": float((c_hi - c_lo)[top] / (full[top] / (2**b - 1))),
                "top_mean_steps": float(cls_mean[top].abs() / (full[top] / (2**b - 1))),
                # 그 채널의 범위 폭과 전체 채널의 중앙값, 그 채널에서 cls 값의 평균과 표준편차(이미지 간)
                "top_width": float(full[top]), "median_width": float(full.median()),
                "top_cls_mean": float(cls_mean[top]), "top_cls_std": float(cls_std[top]),
                "cls_top_ch": int(cls_energy.argmax()), "patch_top_ch": samples[i]["patch_top_ch"],
                "top5pct_share": float(order[max(round(c * 0.05), 1) - 1]),
                # cls 값이 patch 몸통(분위수 구간) 밖으로 나가 있는 채널의 비율
                "cls_outside": float(((c_lo < p_tail[0].to(c_lo.device)) | (c_hi > p_tail[1].to(c_hi.device))).float().mean()),
                "cls_top1": float(cls_energy.max() / cls_energy.sum()), "patch_top1": samples[i]["patch_top1"],
                "big_frac": samples[i]["big_frac"], "big_energy": samples[i]["big_energy"],
                "extreme_big": samples[i]["extreme_big"],
            })
        err4, own4 = total[(i, bits[0], "channel")]["cls_err"], total[(i, bits[0], "own")]["cls_err"]
        for ch in range(len(full)):
            detail.append({"unit_idx": i, "unit": name, "channel": ch, "bit": bits[0],
                           "width_channel": float(full[ch]), "width_clip": float(clipped[ch]), "width_cls": float(own[ch]),
                           "width_patch": float(width(p_lo, p_hi)[ch]), "cls_span": float((c_hi - c_lo)[ch]),
                           "cls_mean": float(cls_mean[ch]), "cls_std": float(cls_std[ch]),
                           "cls_energy": float(cls_energy[ch]), "cls_err_channel": float(err4[ch]),
                           "cls_err_own": float(own4[ch])})
    return rows, stat_rows, detail, worst


def accuracy(r: Runner, stats: list[dict], tensor_ranges: dict, worst: dict, bits, n_test: int) -> list[dict]:
    """채널별 범위는 그대로 두고, cls 오차가 큰 채널 k개에서만 cls 토큰 범위를 따로 줬을 때의 test 정확도."""
    base = ranges("channel_minmax", stats, tensor_ranges)
    x, y = load_split(r.name, "test")
    r.x, r.y = x[:n_test], y[:n_test]
    set_name = "test" if n_test >= len(x) else f"test{n_test}"
    r.ref = r.logits(r.off, r.off)
    fp32 = r.record("fp32", r.off, r.off, r.ref)["acc"]
    rows = []
    for k in TOP_K:
        unit_ranges = []
        for i, (s, whole) in enumerate(zip(stats, base)):
            if i not in worst or k == 0:
                unit_ranges.append(whole)  # k = 0은 channel_minmax 그대로
                continue
            # (2, 1, 197, C): 모든 토큰이 채널별 범위를 같이 쓰고, 0번(cls)의 고른 채널만 cls 자기 범위로 바꾼다
            rng = s["channel"].expand(2, 1, 197, -1).clone()
            idx = worst[i] if k < 0 else worst[i][:k]
            rng[:, :, 0, idx] = s["channel_cls"][:, :, 0, idx]
            unit_ranges.append(rng)
        r.q.set_ranges(unit_ranges)
        r.calib = "all" if k < 0 else str(k)
        for b in bits:
            row = r.evaluate("uniform", [b] * r.n, [b] * r.n, bit=b)
            rows.append({"set": set_name, "k": r.calib, "bit": b, "acc_fp32": fp32, "acc": row["acc"],
                         "out_nmse": row["out_nmse"]})
        print(f"{r.name} k={r.calib}: " + ", ".join(f"W{d['bit']}A{d['bit']} {d['acc']:.2f}" for d in rows[-len(bits):]),
              flush=True)
    return rows


def run(model: str, seed: int, bits, device, acc: bool, n_test: int):
    set_calib_seed(seed)
    r = Runner(model, device, N_STAT)
    tensor_ranges = {"minmax": r.q.calibrate(r.calib_batches())}
    stats = collect(r.model, r.units, r.calib_batches())
    blocks = [i for i, u in enumerate(r.units) if u.name.startswith("block")]
    samples = patch_sample(r, blocks)
    rows, stat_rows, detail, worst = measure(r, stats, samples, bits)
    acc_rows = accuracy(r, stats, tensor_ranges, worst, ACC_BITS, n_test) if acc else []
    r.q.remove()
    tag = {"model": model, "calib_seed": seed}
    return tuple(pd.DataFrame(t).assign(**tag) for t in (rows, stat_rows, detail, acc_rows))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=list(VITS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0], help="보정 세트 번호 (받아 둔 것만: 0, 1, 2)")
    p.add_argument("--bits", nargs="+", type=int, default=list(BITS))
    p.add_argument("--acc", action="store_true", help="오차가 큰 채널 k개만 cls 범위를 따로 준 정확도도 잰다 (test)")
    p.add_argument("--n-test", type=int, default=10_000, help="--acc에서 쓰는 test 앞쪽 장수")
    p.add_argument("--out", default="results/vit_models")
    args = p.parse_args()
    device = pick_device()
    summary = ROOT / args.out / "summary"
    summary.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    for seed in args.seeds:
        for model in args.models:
            t0 = time.time()
            rows, stat_rows, detail, acc_rows = run(model, seed, args.bits, device, args.acc, args.n_test)
            if args.acc:
                merge(summary / "channel_acc.csv", acc_rows, ["model", "set", "calib_seed"])
            merge(summary / "channels.csv", rows, ["model", "calib_seed"])
            merge(summary / "channel_stats.csv", stat_rows, ["model", "calib_seed"])
            if seed == 0:  # 채널별 원자료는 커서 seed 0만 남긴다
                merge(summary.parent / "channel_detail.csv", detail, ["model", "calib_seed"])
            bit = args.bits[0]
            print(f"\n[{model}, 보정 seed {seed}, {bit}비트, cls 토큰 NMSE]  {time.time() - t0:.0f}s")
            print(rows[rows.bit == bit].pivot(index="unit", columns="setting", values="nmse_cls")
                  .reindex([u for u in rows.unit.unique()]).round(4).to_string())
            ch = rows[(rows.bit == bit) & (rows.setting == "channel")]
            print(ch.assign(mse_ratio=ch.mse_cls / ch.mse_patch, power_ratio=ch.power_patch / ch.power_cls)
                  [["unit", "pooled_cls", "pooled_patch", "mse_ratio", "power_ratio"]].round(4).to_string(index=False))
            show = ["unit", "ratio_all", "ratio_tail", "ratio_body", "n50", "n90", "top_share", "top_ch", "cls_top_ch",
                    "patch_top_ch", "top_ratio", "top_mean_steps", "cls_top1", "patch_top1", "big_frac", "big_energy"]
            print(stat_rows[stat_rows.bit == bit][show].round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
