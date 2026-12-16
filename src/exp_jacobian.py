"""증폭률을 Jacobian으로 설명할 수 있는지 잰다.

배경 (2차 발표 피드백 3-2)
- 오차 전달 분석에서 증폭률 = (최종 출력 오차) / (그 단위 출력 오차)를 재서 CNN과 ViT의 차이를 봤다.
  피드백은 이걸 Jacobian으로 설명해 보라는 것이다.
- 단위 i의 출력을 h, 그 뒤의 FP32 계산을 g라고 하면 logit은 z = g(h)다. 단위 i의 양자화 오차가 δ일 때
      g(h + δ) − g(h) ≈ J δ        (J = ∂g/∂h, 오차가 작을 때의 1차 근사)
  라서 증폭률은 "Jacobian이 오차 방향 δ를 얼마나 키우는가"로 쓸 수 있다.
- J 전체(예: 37,824 x 1,000)를 만들지는 않고, J에 벡터 하나를 곱한 값(JVP)만 forward-mode 자동미분으로 구한다.

재는 것 (단위 하나만 양자화. 분류기 단위는 출력이 곧 logit이라 뺀다)
- out_actual: 실제 최종 출력 오차 ||g(h + δ) − g(h)||² / ||z||²
- out_linear: 1차 근사가 예측한 오차 ||J δ||² / ||z||²
    lin_ratio = out_actual / out_linear 가 1에 가까우면 Jacobian만으로 설명되는 구간이다
- out_random: 크기가 δ와 같은 무작위 방향 v를 넣었을 때의 ||J v||² / ||z||²  (모든 방향의 평균 이득)
    align = out_linear / out_random 이 1보다 크면 양자화 오차가 잘 커지는 방향에 몰려 있다는 뜻이다
- DeiT 블록 출력은 오차를 cls 토큰 몫과 patch 토큰 몫으로 나눠서 각각 J를 곱한다(lin_cls, lin_patch).
  무작위 방향도 cls 토큰에만, patch 토큰에만 넣어서 토큰 종류별 이득(gain_cls_tok, gain_patch_tok)을 잰다.
  분류기는 cls 토큰만 읽으니까 마지막 블록에서는 patch 쪽 이득이 0이 되어야 한다(검산용).
- 증폭률은 기존 정의와 같이 (최종 출력 상대 오차) / (단위 출력 상대 오차)로 적는다(amp_actual, amp_linear, amp_random).

잠정 가정 (팀 확인 필요)
- rank 앞쪽 500장. NMSE 계열 값은 이미지별 평균이라 500장으로도 안정적이라고 보고 줄였다(JVP가 순전파보다 2~3배 느림).
- 무작위 방향은 원소마다 독립인 정규분포이고 이미지마다 2번 뽑아 평균한다. 이득은 선형이라 크기와 무관하다.
- ResNet-18은 W4A4~W8A8, DeiT-Tiny는 W5A5~W8A8. DeiT는 기본 규칙(tensor_minmax)과 cls 분리(cls_mixed+c8).
- timm의 attention은 합쳐진 연산(scaled_dot_product_attention)을 쓰는데 forward-mode 미분을 위해 풀어서 계산하게 바꾼다.
  식은 같고 logit 차이는 부동소수점 오차 수준이다(--check로 확인).

검산: python -m src.exp_jacobian --check
- MPS float32 JVP가 CPU float64 JVP와 같은지 본다(유한차분은 오차 크기에 따라 달라져서 기준으로 쓰지 않는다).

출력: results/jacobian/summary/units.csv
실행 예
    python -m src.exp_jacobian --models resnet18 deit_tiny --seeds 0 1
"""
from __future__ import annotations

import argparse
import time

import pandas as pd
import torch
from torch.func import jvp

from .exp_cross_terms import set_variant
from .exp_imagenet import ROOT, pick_device
from .exp_imagenet_propagation import Runner
from .imagenet_data import load_split, set_calib_seed, to_input
from .imagenet_models import load_model

N_IMAGES = 500
N_RANDOM = 2
BATCH = 50
BITS = {"resnet18": [4, 5, 6, 8], "deit_tiny": [5, 6, 8]}
VARIANTS = {"resnet18": ["tensor_minmax"], "deit_tiny": ["tensor_minmax", "cls_mixed+c8"]}
# 다른 ViT 체크포인트(imagenet_models.VITS)는 --bits, --variants로 직접 정한다. 안 주면 DeiT-Tiny와 같은 값을 쓴다


def unfuse(model) -> None:
    """DeiT attention을 풀어서 계산하게 한다(forward-mode 미분용). ResNet에는 해당 없음."""
    for block in getattr(model, "blocks", []):
        block.attn.fused_attn = False


class Injector:
    """단위 i의 출력에 벡터 d를 더한 채로 나머지를 FP32로 계산한다. g(h + d)를 d의 함수로 쓰기 위한 것."""

    def __init__(self, model, units) -> None:
        self.model, self.add = model, [None] * len(units)
        # UnitQuantizer의 hook 뒤에 붙으므로 양자화가 꺼져 있으면 FP32 출력에 그대로 더해진다
        self.hooks = [u.out.register_forward_hook(self._hook(i)) for i, u in enumerate(units)]

    def _hook(self, i: int):
        def fn(_module, _inputs, output):
            return output if self.add[i] is None else output + self.add[i]

        return fn

    def logits(self, x, i: int, d):
        self.add[i] = d
        try:
            return self.model(x)
        finally:
            self.add[i] = None

    def jvp(self, x, i: int, v: torch.Tensor) -> torch.Tensor:
        """J v. 단위 i 출력에서의 방향 v가 logit을 얼마나 바꾸는지(1차)."""
        _, out = jvp(lambda d: self.logits(x, i, d), (torch.zeros_like(v),), (v,))
        return out

    def remove(self) -> None:
        for h in self.hooks:
            h.remove()


def sq(t: torch.Tensor) -> torch.Tensor:
    return t.flatten(1).float().pow(2).sum(1)


def token_mask(h: torch.Tensor) -> torch.Tensor | None:
    """DeiT 블록 출력이면 cls 토큰 자리만 1인 mask."""
    if h.ndim == 3 and h.shape[1] == 197:
        m = torch.zeros(1, 197, 1, device=h.device)
        m[:, 0] = 1
        return m
    return None


@torch.no_grad()
def gains(r: Runner, inj: Injector, n_random: int, seed: int = 0) -> list[dict[str, torch.Tensor]]:
    """무작위 방향의 이득 ||J v||² / ||v||². 양자화와 무관해서 모델마다 한 번만 잰다.

    단위별 dict를 돌려준다. rand, cls, patch는 (장수,) 텐서이고 has_cls는 그 단위 출력에 cls 토큰이 있는지다.
    """
    n, q = r.n, r.q
    q.apply(r.off, r.off)
    gen = torch.Generator().manual_seed(seed)
    out = [{"rand": [], "cls": [], "patch": []} for _ in range(n - 1)]
    for s in range(0, len(r.x), BATCH):
        x = r.prep(r.x[s : s + BATCH])
        q.capture = []
        r.model(x)
        ref, q.capture = q.capture, None
        for i in range(n - 1):
            h = ref[i]
            mask = token_mask(h)
            acc = {"rand": 0.0, "cls": 0.0, "patch": 0.0}
            for _ in range(n_random):
                v = torch.randn(h.shape, generator=gen).to(h.device)
                acc["rand"] = acc["rand"] + sq(inj.jvp(x, i, v)) / sq(v)
                if mask is not None:
                    for key, part in (("cls", v * mask), ("patch", v * (1 - mask))):
                        acc[key] = acc[key] + sq(inj.jvp(x, i, part)) / sq(part)
            for key in acc:
                value = acc[key] / n_random if torch.is_tensor(acc[key]) else torch.full((len(x),), float("nan"))
                out[i][key].append(value.cpu())
    result = [{k: torch.cat(v) for k, v in unit.items()} for unit in out]
    for i, unit in enumerate(result):
        unit["has_cls"] = token_mask(ref[i]) is not None
    return result


@torch.no_grad()
def measure(r: Runner, inj: Injector, bit: int, gain: list[dict]) -> list[dict]:
    """단위 하나만 양자화했을 때의 실제 오차와 Jacobian이 예측한 오차."""
    n, q = r.n, r.q
    keys = ("local", "actual", "linear", "random", "cos", "err_cls", "lin_cls", "lin_patch")
    total = [{k: 0.0 for k in keys} for _ in range(n - 1)]
    for s in range(0, len(r.x), BATCH):
        x = r.prep(r.x[s : s + BATCH])
        q.apply(r.off, r.off)
        q.capture = []
        z = r.model(x)
        ref, q.capture = q.capture, None
        z_norm = sq(z).clamp(min=1e-12)
        for i in range(n - 1):
            w, a = list(r.off), list(r.off)
            w[i], a[i] = bit, bit
            q.apply(w, a)
            q.capture = []
            z_q = r.model(x)
            delta, q.capture = q.capture[i] - ref[i], None
            q.apply(r.off, r.off)
            actual = z_q - z
            linear = inj.jvp(x, i, delta)
            t = total[i]
            d_norm = sq(delta)
            t["local"] += float((d_norm / sq(ref[i]).clamp(min=1e-12)).sum())
            t["actual"] += float((sq(actual) / z_norm).sum())
            t["linear"] += float((sq(linear) / z_norm).sum())
            g = gain[i]["rand"][s : s + len(x)].to(x.device)
            t["random"] += float((g * d_norm / z_norm).sum())
            t["cos"] += float(((actual * linear).sum(1) / (actual.norm(dim=1) * linear.norm(dim=1)).clamp(min=1e-12)).sum())
            mask = token_mask(delta)
            if mask is not None:
                t["err_cls"] += float((sq(delta * mask) / d_norm.clamp(min=1e-12)).sum())
                t["lin_cls"] += float((sq(inj.jvp(x, i, delta * mask)) / z_norm).sum())
                t["lin_patch"] += float((sq(inj.jvp(x, i, delta * (1 - mask))) / z_norm).sum())
    m = len(r.x)
    rows = []
    for i in range(n - 1):
        t = {k: v / m for k, v in total[i].items()}
        row = {"unit_idx": i, "unit": r.units[i].name, "nmse_local": t["local"], "out_actual": t["actual"],
               "out_linear": t["linear"], "out_random": t["random"],
               "amp_actual": t["actual"] / t["local"], "amp_linear": t["linear"] / t["local"],
               "amp_random": t["random"] / t["local"], "lin_ratio": t["actual"] / t["linear"],
               "align": t["linear"] / t["random"], "cos_actual_linear": t["cos"],
               "gain_rand": float(gain[i]["rand"].mean())}
        if gain[i]["has_cls"]:
            row.update({"err_cls_share": t["err_cls"], "lin_cls": t["lin_cls"], "lin_patch": t["lin_patch"],
                        "lin_cross": t["linear"] - t["lin_cls"] - t["lin_patch"],
                        "gain_cls_tok": float(gain[i]["cls"].mean()), "gain_patch_tok": float(gain[i]["patch"].mean())})
        rows.append(row)
    return rows


def check() -> None:
    """MPS float32 JVP와 CPU float64 JVP 비교, attention을 풀어도 logit이 같은지 확인."""
    for name in ("resnet18", "deit_tiny"):
        x8, _ = load_split(name, "rank")
        results, v64 = {}, {}
        for device, dtype in ((torch.device("cpu"), torch.float64), (pick_device(), torch.float32)):
            model, units = load_model(name)
            model.to(device, dtype).eval()
            x = to_input(x8[:8], device).to(dtype)
            with torch.no_grad():
                fused = model(x)
                unfuse(model)
                plain = model(x)
            inj = Injector(model, units)
            for i in (0, len(units) // 2, len(units) - 2):
                shape = {}
                hook = units[i].out.register_forward_hook(lambda _m, _i, o: shape.update(s=o.shape))
                with torch.no_grad():
                    model(x)
                hook.remove()
                if i not in v64:
                    v64[i] = torch.randn(shape["s"], dtype=torch.float64, generator=torch.Generator().manual_seed(i))
                with torch.no_grad():
                    results[(str(device.type), i)] = inj.jvp(x, i, v64[i].to(device, dtype)).cpu().double()
            inj.remove()
            print(f"{name} {device.type}: attention을 풀기 전후 logit 최대 차이 {float((fused - plain).abs().max()):.1e}")
        for (dev, i), value in results.items():
            if dev != "cpu":
                base = results[("cpu", i)]
                print(f"{name} 단위 {i}: {dev} float32 JVP와 CPU float64 JVP의 상대 차이 {float((value - base).norm() / base.norm()):.1e}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["resnet18", "deit_tiny"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0], help="보정 세트 번호 (받아 둔 것만: 0, 1)")
    p.add_argument("--n", type=int, default=N_IMAGES, help="rank 앞쪽에서 쓰는 장수")
    p.add_argument("--bits", nargs="+", type=int, help="모델별 기본 비트 대신 쓸 비트")
    p.add_argument("--variants", nargs="+", help="모델별 기본 범위 방식 대신 쓸 방식 (exp_deit_cls의 이름)")
    p.add_argument("--check", action="store_true", help="JVP 계산이 맞는지만 확인")
    p.add_argument("--rest", type=float, default=0, help="비트 사이에 쉬는 시간(초). 노트북 발열 관리용")
    p.add_argument("--out", default="results/jacobian")
    args = p.parse_args()
    if args.check:
        check()
        return
    device = pick_device()
    summary = ROOT / args.out / "summary"
    summary.mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.time()
    for name in args.models:
        gain = None
        for seed in args.seeds:
            set_calib_seed(seed)
            r = Runner(name, device, args.n)
            unfuse(r.model)
            inj = Injector(r.model, r.units)
            if gain is None:  # 무작위 방향의 이득은 FP32 모델만의 성질이라 보정 seed와 무관하다
                gain = gains(r, inj, N_RANDOM)
                print(f"{name}: 무작위 방향 이득 {time.time() - t0:.0f}s", flush=True)
            for variant in args.variants or VARIANTS.get(name, VARIANTS["deit_tiny"]):
                set_variant(r, variant)
                for bit in args.bits or BITS.get(name, BITS["deit_tiny"]):
                    tag = {"model": name, "variant": variant, "calib_seed": seed, "bit": bit, "n_images": len(r.x)}
                    rows += [{**tag, **row} for row in measure(r, inj, bit, gain)]
                    pd.DataFrame(rows).to_csv(summary / "units.csv", index=False)  # 중간에 멈춰도 남도록
                    print(f"{name} seed {seed} {variant} W{bit}A{bit}  {time.time() - t0:.0f}s", flush=True)
                    if args.rest:
                        time.sleep(args.rest)
            inj.remove()
            r.q.remove()
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    show = ["model", "variant", "calib_seed", "bit", "unit", "nmse_local", "amp_actual", "amp_linear", "amp_random", "lin_ratio", "align"]
    print(table[show].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
