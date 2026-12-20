"""누적 오차를 '자체 오차'와 '넘어온 오차'로 나눌 때 교차항이 얼마나 되는지 잰다.

배경 (2차 발표 피드백 3-1)
- 발표에서 "layer4.1의 누적 오차 1.50 중 자체 오차가 0.20이라 13%가 자체, 87%가 넘어온 것"이라고 했다.
- 그런데 오차 에너지(제곱합)는 그렇게 나뉘지 않는다. 두 오차 벡터를 더하면
      ||a + b||² = ||a||² + ||b||² + 2<a, b>
  라서 교차항 2<a, b>가 있고, 신경망이 비선형이라 "입력이 깨끗할 때의 자체 오차"와
  "입력이 이미 양자화된 상태에서 이 단위가 더한 오차"도 서로 다르다.
- 그래서 13%라는 숫자가 어느 정도까지 맞는 말인지 직접 잰다.

재는 것 (단위 i의 출력 위치에서. y는 FP32 출력)
- d_all  = (단위 0..i를 전부 양자화한 출력) − y          누적 오차. T = ||d_all||²
- d_self = (단위 i만 양자화한 출력) − y                   입력이 깨끗할 때의 자체 오차. S = ||d_self||²
- d_prev = (단위 0..i−1만 양자화하고 i는 FP32인 출력) − y  넘어온 오차. P = ||d_prev||²
- d_new  = d_all − d_prev                                 입력이 이미 양자화된 상태에서 단위 i가 더한 오차. N = ||d_new||²
  이렇게 두면 T = P + N + C (C = 2<d_prev, d_new>)가 근사 없이 성립한다. C가 교차항이다.
- 자체 몫을 세 가지로 계산해서 차이를 본다
    share_alone = S / T          (발표에서 쓴 값. 단위 i만 양자화했을 때의 오차를 누적 오차로 나눔)
    share_new   = N / T          (앞 단위가 양자화된 상태에서 새로 더한 오차)
    share_last  = (T − P) / T    (단위 i를 FP32로 되돌리면 줄어드는 오차 = N + C)
  셋이 같으면 "몇 %가 자체 오차"라고 말해도 되고, 다르면 그 범위로만 말할 수 있다.
- DeiT 블록 출력은 cls 토큰만 따로도 계산한다(분류기가 cls 토큰만 읽기 때문).

최종 출력(logit)에서도 같은 걸 본다
- 단위 하나만 양자화했을 때의 logit 오차 d_i를 전부 더한 것과 실제 오차를 비교한다
      실제 = Σ||d_i||² + Σ_{i≠j}<d_i, d_j> + (나머지: 2차 이상의 상호작용)
- 단위를 입력 쪽부터 하나씩 양자화하며 늘어난 오차(forward)와 출력 쪽부터 하나씩 양자화하며 늘어난 오차(backward)도 잰다.
  이 둘은 합이 실제 오차와 정확히 같다. 같은 단위의 몫이 순서에 따라 얼마나 달라지는지 보려는 것이다.

잠정 가정 (팀 확인 필요)
- rank 앞쪽 2,000장. 값은 이미지별로 계산해서 평균한다(기존 NMSE와 같은 정의, 분모는 ||y||²).
- ResNet-18은 W4A4·W5A5·W6A6, DeiT-Tiny는 W5A5·W6A6. DeiT는 기본 규칙(tensor_minmax)과 cls 분리(cls_mixed+c8) 둘 다.
- 보정 seed 0, 1.

출력: results/error_terms/summary/
- unit_terms.csv: 단위별 T, S, P, N, C와 세 가지 자체 몫, 최종 출력에서의 몫(alone, forward, backward)
- out_terms.csv:  최종 출력 오차를 단위별 항의 합, 교차항의 합, 나머지로 나눈 것

실행 예
    python -m src.exp_cross_terms --models resnet18 deit_tiny --seeds 0 1
"""
from __future__ import annotations

import argparse
import time

import pandas as pd
import torch

from .exp_deit_cls import give_cls_bits, parse
from .exp_deit_tokens import PCT, collect, ranges
from .exp_imagenet import ROOT, pick_device
from .exp_imagenet_propagation import N_SUB, Runner
from .imagenet_data import set_calib_seed

BITS = {"resnet18": [4, 5, 6], "deit_tiny": [5, 6]}
VARIANTS = {"resnet18": ["tensor_minmax"], "deit_tiny": ["tensor_minmax", "cls_mixed+c8"]}
KEYS = ("T", "S", "P", "N", "C", "X", "cos_prev_new", "cos_self_new")


def terms(y, y_all, y_self, y_prev) -> dict[str, torch.Tensor]:
    """한 단위 출력에서의 항들. 이미지별 값을 더한 합을 돌려준다(나중에 장수로 나눈다)."""
    y, y_all, y_self, y_prev = (t.flatten(1).float() for t in (y, y_all, y_self, y_prev))
    norm = y.pow(2).sum(1).clamp(min=1e-12)
    d_all, d_self, d_prev = y_all - y, y_self - y, y_prev - y
    d_new = d_all - d_prev

    def cos(a, b):
        return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp(min=1e-12)

    out = {
        "T": d_all.pow(2).sum(1) / norm,
        "S": d_self.pow(2).sum(1) / norm,
        "P": d_prev.pow(2).sum(1) / norm,
        "N": d_new.pow(2).sum(1) / norm,
        "C": 2 * (d_prev * d_new).sum(1) / norm,  # T = P + N + C
        "X": 2 * (d_self * d_prev).sum(1) / norm,  # 따로 잰 두 오차를 그냥 더한다고 봤을 때의 교차항
        "cos_prev_new": cos(d_prev, d_new),
        "cos_self_new": cos(d_self, d_new),  # 입력이 깨끗할 때와 양자화됐을 때 이 단위가 만드는 오차가 같은 방향인가
    }
    return {k: v.sum().cpu() for k, v in out.items()}


@torch.no_grad()
def measure(r: Runner, bit: int) -> tuple[list[dict], dict, torch.Tensor]:
    """상태 = FP32, 전부 양자화, 단위 i만(n개), 앞쪽 i개만(n−1개), 뒤쪽 n−i개만(n−1개). 배치마다 바로 비교한다."""
    n, q = r.n, r.q
    on, off = [bit] * n, [None] * n

    def state(idx) -> tuple[list, list]:
        w = [bit if k in idx else None for k in range(n)]
        return w, list(w)

    def run(batch, idx) -> list[torch.Tensor]:
        q.apply(*state(idx))
        q.capture = []
        r.model(batch)
        return q.capture

    full = {k: torch.zeros(n) for k in KEYS}
    cls = {k: torch.full((n,), float("nan")) for k in KEYS}
    logit = {"ref": [], "all": [], "single": [[] for _ in range(n)], "prefix": [[] for _ in range(n + 1)],
             "suffix": [[] for _ in range(n + 1)]}
    for s in range(0, len(r.x), 100):
        batch = r.prep(r.x[s : s + 100])
        ref = run(batch, set())
        every = run(batch, set(range(n)))
        logit["ref"].append(ref[-1].float().cpu())
        logit["all"].append(every[-1].float().cpu())
        for i in range(n):
            single = run(batch, {i})
            logit["single"][i].append(single[-1].float().cpu())
            if i == 0:
                prev = ref  # 첫 단위 앞에는 양자화한 단위가 없다
                logit["prefix"][0].append(ref[-1].float().cpu())
            else:
                prev = run(batch, set(range(i)))
                logit["prefix"][i].append(prev[-1].float().cpu())
            part = terms(ref[i], every[i], single[i], prev[i])
            for k in KEYS:
                full[k][i] += part[k]
            if ref[i].ndim == 3 and ref[i].shape[1] == 197:  # DeiT 블록 출력: 0번이 cls 토큰
                part = terms(ref[i][:, :1], every[i][:, :1], single[i][:, :1], prev[i][:, :1])
                for k in KEYS:
                    cls[k][i] = torch.nan_to_num(cls[k][i]) + part[k]
            # 뒤쪽 n−i개만 양자화한 상태는 logit만 쓴다 (suffix[0] = 전부, suffix[n] = FP32)
            logit["suffix"][i].append(every[-1].float().cpu() if i == 0 else run(batch, set(range(i, n)))[-1].float().cpu())
        logit["prefix"][n].append(every[-1].float().cpu())
        logit["suffix"][n].append(ref[-1].float().cpu())
    q.capture = None
    q.apply(off, off)

    m = len(r.x)
    z = torch.cat(logit["ref"])
    norm = z.pow(2).sum(1).clamp(min=1e-12)

    def gram(vectors: list[torch.Tensor]) -> torch.Tensor:
        """G[i, j] = 평균(<v_i, v_j> / ||z||²)."""
        v = torch.stack(vectors)  # (n, 장수, 클래스)
        return torch.einsum("imc,jmc->ijm", v, v).div(norm).mean(2)

    single = [torch.cat(logit["single"][i]) - z for i in range(n)]
    prefix = [torch.cat(logit["prefix"][i]) for i in range(n + 1)]
    suffix = [torch.cat(logit["suffix"][i]) for i in range(n + 1)]
    forward = [prefix[i + 1] - prefix[i] for i in range(n)]  # 앞 단위들이 이미 양자화된 상태에서 단위 i를 양자화하며 늘어난 오차
    backward = [suffix[i] - suffix[i + 1] for i in range(n)]  # 뒤 단위들이 이미 양자화된 상태에서 단위 i를 양자화하며 늘어난 오차
    total = float(((torch.cat(logit["all"]) - z).pow(2).sum(1) / norm).mean())
    g_single, g_fwd, g_bwd = gram(single), gram(forward), gram(backward)

    def split(g: torch.Tensor) -> tuple[float, float]:
        diag = float(g.diagonal().sum())
        return diag, float(g.sum()) - diag

    out = {"out_total": total}
    for name, g in (("single", g_single), ("forward", g_fwd), ("backward", g_bwd)):
        diag, cross = split(g)
        out[f"{name}_sum"], out[f"{name}_cross"], out[f"{name}_rest"] = diag, cross, total - diag - cross
    rows = []
    for i, u in enumerate(r.units):
        row = {"unit_idx": i, "unit": u.name}
        row.update({k: float(full[k][i]) / m for k in KEYS})
        row.update({f"{k}_cls": float(cls[k][i]) / m for k in KEYS})
        t = row["T"]
        row["share_alone"], row["share_new"], row["share_last"] = row["S"] / t, row["N"] / t, (t - row["P"]) / t
        row["out_alone"], row["out_forward"], row["out_backward"] = (float(g[i, i]) for g in (g_single, g_fwd, g_bwd))
        rows.append(row)
    return rows, out, g_single


def set_variant(r: Runner, variant: str) -> None:
    """활성값 범위 방식을 정한다. tensor_minmax는 기본 규칙, 나머지는 exp_deit_cls와 같은 방식이다."""
    q = r.q
    minmax = q.calibrate(r.calib_batches())
    if variant == "tensor_minmax":
        return
    base, cls_bit = parse(variant)
    tensor_ranges = {"minmax": minmax, "p99.99": q.calibrate_percentile(r.calib_batches(), PCT)}
    unit_ranges = ranges(base, collect(r.model, r.units, r.calib_batches()), tensor_ranges)
    q.set_ranges(unit_ranges)
    if cls_bit:
        give_cls_bits(q, unit_ranges, cls_bit)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["resnet18", "deit_tiny"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0], help="보정 세트 번호 (받아 둔 것만: 0, 1)")
    p.add_argument("--n", type=int, default=N_SUB, help="rank 앞쪽에서 쓰는 장수")
    p.add_argument("--rest", type=float, default=0, help="비트 사이에 쉬는 시간(초). 노트북 발열 관리용")
    p.add_argument("--out", default="results/error_terms")
    args = p.parse_args()
    device = pick_device()
    summary = ROOT / args.out / "summary"
    summary.mkdir(parents=True, exist_ok=True)
    unit_rows, out_rows, gram_rows = [], [], []
    t0 = time.time()
    for name in args.models:
        for seed in args.seeds:
            set_calib_seed(seed)
            r = Runner(name, device, args.n)
            for variant in VARIANTS[name]:
                set_variant(r, variant)
                for bit in BITS[name]:
                    tag = {"model": name, "variant": variant, "calib_seed": seed, "bit": bit, "n_images": len(r.x)}
                    rows, out, g = measure(r, bit)
                    unit_rows += [{**tag, **row} for row in rows]
                    out_rows.append({**tag, **out})
                    gram_rows += [{**tag, "i": i, "j": j, "value": float(g[i, j])} for i in range(r.n) for j in range(r.n)]
                    print(f"{name} seed {seed} {variant} W{bit}A{bit}: 최종 출력 오차 {out['out_total']:.3f} = "
                          f"단위별 합 {out['single_sum']:.3f} + 교차항 {out['single_cross']:+.3f} + 나머지 {out['single_rest']:+.3f}"
                          f"  {time.time() - t0:.0f}s", flush=True)
                    # 비트 하나가 끝날 때마다 저장해서 중간에 멈춰도 그때까지 결과가 남게 한다
                    pd.DataFrame(unit_rows).to_csv(summary / "unit_terms.csv", index=False)
                    pd.DataFrame(out_rows).to_csv(summary / "out_terms.csv", index=False)
                    pd.DataFrame(gram_rows).to_csv(summary / "out_gram.csv", index=False)
                    if args.rest:
                        time.sleep(args.rest)
            r.q.remove()
    units = pd.DataFrame(unit_rows)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    show = ["model", "variant", "calib_seed", "bit", "unit", "T", "S", "P", "N", "C", "share_alone", "share_new", "share_last"]
    print(units[show].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
