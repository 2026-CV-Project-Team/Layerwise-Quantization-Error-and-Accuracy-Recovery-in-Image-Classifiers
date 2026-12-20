"""ViT 5종 결론이 실험 조건에 얼마나 기대고 있는지 확인한다 (기준선 · 양자화 범위 · 신뢰구간).

배경 (최종 보고서 점검에서 나온 약점 세 가지)
1. 범위를 min-max로만 정했다. 극단값을 잘라내는 분위수 범위를 쓰면 "범위 1개 공유"도 덜 무너질 수 있고,
   그러면 cls 토큰 범위 분리의 효과가 작아질 수 있다. 기준선이 너무 약했던 것은 아닌지 본다.
2. 활성값은 블록 출력만 양자화했다. 블록 안쪽 Linear의 입력까지 양자화해도 같은 결론이 나오는지 본다.
3. test 10,000장 정확도 하나의 표본 오차가 ±0.9%p쯤인데 +0.6~+1.6%p 차이로 결론을 냈다.
   이미지별 정답 여부를 저장해서 짝지은 신뢰구간을 구한다(stats_ci).

범위 방식 (블록 출력)
- 기존 (exp_vit_models와 같은 계산. 숫자가 그대로 다시 나와야 한다 = 검산)
    tensor_minmax, cls_minmax, channel_minmax, clsch2_minmax
- 분위수 범위 (새로 추가)
    tensor_p99.99:   범위 1개, 99.99 백분위수 (exp_deit_tokens와 같은 규칙)
    cls_mixed:       cls 토큰은 자기 min-max, patch 토큰은 99.99 백분위수 범위 1개 → 블록당 scale 2개
    channel_clip99.9: 채널별 범위인데 patch 토큰의 채널별 99.9 백분위수로 자름. cls 토큰 값은 자르지 않도록 범위에 넣는다
                      (exp_vit_channels의 "극단값 절단"과 같은 정의. 그때는 오차만 쟀고 정확도는 안 쟀다)
    clsch2_clip99.9: cls 토큰은 채널별 자기 min-max, patch 토큰은 채널별 99.9 백분위수
  patch_embed 출력에는 cls 토큰이 없어서 clip 방식에서도 채널별 min-max를 그대로 쓴다.

블록 안쪽까지 양자화 (--inner)
- 블록 안의 Linear 4개(qkv, attn.proj, fc1, fc2)와 분류기(head)의 "입력"을 블록 출력과 같은 비트로 양자화한다.
- 안쪽 범위는 블록 출력에 쓰는 방식을 따라간다.
    tensor_minmax → 입력 전체에 범위 1개 / channel_minmax → 채널별 / clsch2_minmax → 채널별 + cls 토큰은 자기 범위
- 여전히 양자화하지 않는 것: Softmax 입력, attention 행렬곱의 입력(q, k, v), LayerNorm 내부. 그래서 선행 연구의
  "전부 양자화"와 같아지는 것은 아니고, "블록 출력만"에서 "Linear 입력 전부 + 블록 출력"으로 넓힌 것이다.
- 방식 이름 뒤에 "@in"을 붙여 기록한다.

잠정 가정 (팀 확인 필요)
- 분위수는 exp_vit_channels와 같이 보정 세트 앞쪽 256장의 patch 토큰으로 구한다.
- 안쪽 범위도 블록 출력과 같이 FP32 순전파에서 한 번에 구한다(앞 단위를 양자화한 상태로 다시 구하지 않는다).

출력
- results/vit_robust/summary/evals.csv        모델 · seed · 방식 · 비트별 정확도
- results/vit_robust/correct/{모델}_s{seed}.npz  이미지별 정답 여부 (키: "방식|비트", fp32)
- results/vit_robust/summary/diffs.csv         python -m src.exp_vit_robust --summarize 로 만든다
실행 예
    python -m src.exp_vit_robust --seeds 0
    python -m src.exp_vit_robust --seeds 0 --inner --variants tensor_minmax channel_minmax clsch2_minmax
    python -m src.exp_vit_robust --summarize
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch

from .exp_deit_cls import merge
from .exp_deit_tokens import PCT, collect, ranges
from .exp_imagenet import ROOT, pick_device
from .exp_imagenet_propagation import Runner
from .exp_vit_channels import patch_sample
from .imagenet_data import load_split, set_calib_seed
from .imagenet_models import VITS
from .quant.quantizer import act_qparams, fake_quant_act
from .stats_ci import paired_diff

VARIANTS = ("tensor_minmax", "tensor_p99.99", "cls_minmax", "cls_mixed", "channel_minmax", "channel_clip99.9",
            "clsch2_minmax", "clsch2_clip99.9")
INNER_VARIANTS = ("tensor_minmax", "channel_minmax", "clsch2_minmax")
BITS = (4, 5, 6, 8)
CLIP = 99.9
OUT = ROOT / "results" / "vit_robust"
# 신뢰구간을 구할 비교 (a − b). 보고서의 결론 문장에 대응한다
PAIRS = (("clsch2_minmax", "channel_minmax"), ("clsch2_clip99.9", "channel_clip99.9"), ("cls_mixed", "tensor_p99.99"),
         ("cls_minmax", "tensor_minmax"), ("channel_clip99.9", "channel_minmax"), ("clsch2_clip99.9", "clsch2_minmax"),
         ("channel_minmax", "tensor_p99.99"), ("clsch2_minmax@in", "channel_minmax@in"),
         ("channel_minmax@in", "tensor_minmax@in"), ("channel_minmax@in", "channel_minmax"),
         ("clsch2_minmax@in", "clsch2_minmax"))


def clip_ranges(kind: str, stats: list[dict], samples: dict[int, dict], base: list) -> list:
    """채널별 범위에서 patch 토큰 쪽만 CLIP 백분위수로 자른 범위. kind는 channel(cls와 공유) 또는 clsch2(cls는 자기 범위)."""
    out = []
    for i, (s, whole) in enumerate(zip(stats, base)):
        if i not in samples:  # patch_embed, 분류기: 채널별 min-max(base)를 그대로
            out.append(whole)
            continue
        lo, hi = (t.to(s["channel"].device) for t in samples[i]["clip"][CLIP])
        cls = s["channel_cls"][:, 0, 0, :]  # (2, C)
        if kind == "channel":
            # cls 토큰 값이 잘리지 않도록 cls 범위를 포함시킨다(모든 토큰이 이 범위를 같이 쓴다)
            out.append(torch.stack([torch.minimum(lo, cls[0]), torch.maximum(hi, cls[1])]).view(2, 1, 1, -1))
        else:
            r = torch.stack([lo, hi]).view(2, 1, 1, -1).expand(2, 1, 197, -1).clone()
            r[:, :, 0, :] = s["channel_cls"][:, :, 0, :]
            out.append(r)
    return out


def build_ranges(r: Runner, variants: list[str]) -> dict[str, list]:
    """방식 -> 단위별 범위. 보정 순전파는 방식과 무관하게 한 번씩만 한다."""
    q = r.q
    tensor_ranges = {"minmax": q.calibrate(r.calib_batches())}
    if any("p99" in v or "mixed" in v for v in variants):
        tensor_ranges["p99.99"] = q.calibrate_percentile(r.calib_batches(), PCT)
    stats = collect(r.model, r.units, r.calib_batches())
    samples = {}
    if any("clip" in v for v in variants):
        samples = patch_sample(r, [i for i, u in enumerate(r.units) if u.name.startswith("block")])
    out = {}
    for v in variants:
        if "clip" in v:
            out[v] = clip_ranges(v.split("_")[0], stats, samples, ranges("channel_minmax", stats, tensor_ranges))
        else:
            out[v] = ranges(v, stats, tensor_ranges)
    return out


class InnerQuant:
    """블록 안쪽 Linear와 분류기의 입력을 양자화한다. 범위는 FP32 순전파에서 모은다.

    입력 모양은 블록 안에서는 (배치, 197, C), 분류기에서는 (배치, C)다.
    """

    def __init__(self, model) -> None:
        self.mods = []
        for block in model.blocks:
            self.mods += [block.attn.qkv, block.attn.proj, block.mlp.fc1, block.mlp.fc2]
        self.mods.append(model.head)
        self.stat: list[dict | None] = [None] * len(self.mods)
        self.observe, self.params = False, None  # params: 모듈별 (scale, zero, q_max) 또는 None(끔)
        self.hooks = [m.register_forward_pre_hook(self._hook(i)) for i, m in enumerate(self.mods)]

    def _hook(self, i: int):
        def fn(_module, args):
            x = args[0]
            if self.observe:
                self._update(i, x)
            if self.params is not None:
                return (fake_quant_act(x, *self.params[i]),) + tuple(args[1:])
            return None

        return fn

    def _update(self, i: int, x: torch.Tensor) -> None:
        dims = tuple(range(x.ndim - 1))
        new = {"all": torch.stack([x.amin(dims), x.amax(dims)])}  # (2, C) 채널별
        if x.ndim == 3 and x.shape[1] == 197:
            new["cls"] = torch.stack([x[:, 0].amin(0), x[:, 0].amax(0)])
            new["patch"] = torch.stack([x[:, 1:].amin((0, 1)), x[:, 1:].amax((0, 1))])
        old = self.stat[i]
        if old is not None:
            new = {k: torch.stack([torch.minimum(old[k][0], v[0]), torch.maximum(old[k][1], v[1])]) for k, v in new.items()}
        self.stat[i] = new

    @torch.no_grad()
    def calibrate(self, r: Runner) -> None:
        r.q.apply(r.off, r.off)
        self.observe = True
        for x in r.calib_batches():
            r.model(x)
        self.observe = False

    def set(self, variant: str | None, bit: int | None) -> None:
        """안쪽 양자화를 켠다. variant는 블록 출력 방식 이름(tensor_/channel_/clsch2_), None이면 끈다."""
        if variant is None:
            self.params = None
            return
        kind = variant.split("_")[0]
        params = []
        for s in self.stat:
            a = s["all"]
            if kind == "tensor":
                lo, hi = a[0].min(), a[1].max()
            elif kind == "clsch2" and "cls" in s:
                # (197, C): 0번(cls)은 자기 범위, patch 196개는 patch의 채널별 범위
                lo = s["patch"][0].expand(197, -1).clone()
                hi = s["patch"][1].expand(197, -1).clone()
                lo[0], hi[0] = s["cls"][0], s["cls"][1]
            else:  # channel, 그리고 cls 토큰만 들어오는 분류기 입력
                lo, hi = a[0], a[1]
            params.append(act_qparams(lo, hi, bit))
        self.params = params

    def remove(self) -> None:
        for h in self.hooks:
            h.remove()


def run(model: str, seed: int, variants: list[str], bits, n_test: int, inner: bool, device) -> pd.DataFrame:
    set_calib_seed(seed)
    r = Runner(model, device, 8)  # rank 이미지는 쓰지 않는다(patch_sample은 보정 세트를 쓴다)
    table = build_ranges(r, variants)
    iq = None
    if inner:
        iq = InnerQuant(r.model)
        iq.calibrate(r)
    x, y = load_split(model, "test")
    r.x, r.y = x[:n_test], y[:n_test]
    set_name = "test" if n_test >= len(x) else f"test{n_test}"
    r.ref = r.logits(r.off, r.off)
    fp32 = (r.ref.argmax(1) == r.y).numpy()
    path = OUT / "correct" / f"{model}_s{seed}{'' if set_name == 'test' else '_' + set_name}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = dict(np.load(path)) if path.exists() else {}
    saved["fp32"] = fp32
    print(f"{model} seed {seed} {set_name} FP32 {fp32.mean() * 100:.2f}", flush=True)
    rows, t0 = [], time.time()
    for v in variants:
        r.q.set_ranges(table[v])
        name = v + ("@in" if inner else "")
        line = []
        for b in bits:
            key = f"{name}|{b}"
            if key in saved and len(saved[key]) == len(fp32):
                # 중간에 끊긴 실행을 이어서 돌릴 때: 이미 저장된 조건은 다시 계산하지 않는다
                correct = saved[key]
            else:
                if iq is not None:
                    iq.set(v, b)
                out = r.logits([b] * r.n, [b] * r.n)
                if iq is not None:
                    iq.set(None, None)
                correct = (out.argmax(1) == r.y).numpy()
            saved[key] = correct
            rows.append({"model": model, "set": set_name, "calib_seed": seed, "variant": name, "bit": b,
                         "acc_fp32": fp32.mean() * 100, "acc": correct.mean() * 100})
            line.append(f"W{b}A{b} {correct.mean() * 100:.2f}")
        np.savez_compressed(path, **saved)
        print(f"{model} seed {seed} {name}: " + ", ".join(line) + f"  {time.time() - t0:.0f}s", flush=True)
    if iq is not None:
        iq.remove()
    r.q.remove()
    return pd.DataFrame(rows)


def summarize() -> None:
    """저장해 둔 이미지별 정답 여부로 방식 간 차이의 95% 구간을 만든다. seed가 여러 개면 seed 평균의 차이다."""
    rows = []
    for model in VITS:
        files = sorted((OUT / "correct").glob(f"{model}_s[0-9].npz"))
        data = [dict(np.load(f)) for f in files]
        if not data:
            continue
        for a, b in PAIRS:
            for bit in BITS:
                ka, kb = f"{a}|{bit}", f"{b}|{bit}"
                have = [d for d in data if ka in d and kb in d]
                if not have:
                    continue
                ma = np.mean([d[ka] for d in have], axis=0)
                mb = np.mean([d[kb] for d in have], axis=0)
                diff, lo, hi = paired_diff(ma, mb)
                per_seed = [(d[ka].mean() - d[kb].mean()) * 100 for d in have]
                rows.append({"model": model, "a": a, "b": b, "bit": bit, "n_seeds": len(have), "acc_a": ma.mean() * 100,
                             "acc_b": mb.mean() * 100, "diff": diff, "ci_lo": lo, "ci_hi": hi,
                             "seed_min": min(per_seed), "seed_max": max(per_seed)})
    table = pd.DataFrame(rows)
    (OUT / "summary").mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "summary" / "diffs.csv", index=False)
    pd.set_option("display.width", 240, "display.max_columns", 30, "display.max_rows", 500)
    print(table.round(2).to_string(index=False))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=list(VITS))
    p.add_argument("--variants", nargs="+")
    p.add_argument("--seeds", nargs="+", type=int, default=[0], help="보정 세트 번호 (받아 둔 것만: 0, 1, 2)")
    p.add_argument("--bits", nargs="+", type=int, default=list(BITS))
    p.add_argument("--n-test", type=int, default=10_000)
    p.add_argument("--inner", action="store_true", help="블록 안쪽 Linear 입력까지 양자화")
    p.add_argument("--summarize", action="store_true", help="저장된 결과로 차이의 신뢰구간만 계산")
    args = p.parse_args()
    if args.summarize:
        summarize()
        return
    device = pick_device()
    variants = args.variants or list(INNER_VARIANTS if args.inner else VARIANTS)
    summary = OUT / "summary"
    summary.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        for model in args.models:
            evals = run(model, seed, variants, args.bits, args.n_test, args.inner, device)
            merge(summary / "evals.csv", evals, ["model", "set", "calib_seed", "variant"])


if __name__ == "__main__":
    main()
