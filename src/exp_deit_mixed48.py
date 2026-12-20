"""DeiT-Tiny 단위별 4·8비트 비교: cls 토큰을 따로 처리한 뒤 어느 블록에 비트를 줘야 하는가.

배경 (2차 중간발표의 남은 과제)
- ResNet-18은 4·8비트 1,024조합 전수 비교에서 "앞쪽 단위부터 8비트"가 같은 용량의 Uniform보다 좋았다(exp_imagenet_mixed48).
- DeiT-Tiny는 기본 규칙에서 뒤쪽 블록도 민감했는데, 원인이 cls 토큰이었다(exp_deit_cls). cls 토큰을 따로 처리하면
  뒤쪽 블록의 증폭률이 사라졌으므로, 그 상태에서는 DeiT-Tiny도 앞쪽 높은 비트·뒤쪽 낮은 비트가 맞는지 확인한다.

질문
1. cls 토큰을 따로 처리한 DeiT-Tiny에서, 같은 저장 용량의 Uniform과 4·8비트 Mixed 중 어느 쪽 정확도가 높은가?
2. 8비트를 줘야 하는 블록은 어디인가? cls 토큰 처리 전(기본 규칙)과 후에 그 위치가 달라지는가?
3. 저장 용량은 가중치 비트로만 정해진다. 활성값을 8비트로 두고 가중치만 4·8비트로 고르면 어떻게 되는가? (--mode weight)

하는 일
- 단위 14개(patch_embed, block0~11, head) 각각에 4비트 또는 8비트를 배정한 조합을 rank 앞쪽 2,000장으로 평가한다.
  - --scope full:    2^14 = 16,384개 전부 (M4 MPS 2시간 정도. 계획서는 172시간으로 봤는데 앞쪽 계산을 같이 써서 줄었다)
  - --scope reduced: 계획서 2.2절의 축소 범위. 8비트 단위 수 n8 ≤ 2 또는 n8 ≥ 12인 212개 + 탐욕 경로(최대 105개)
- 탐욕 경로: 전체 4비트에서 시작해 "rank 정확도 증가 / 저장 바이트 증가"가 가장 큰 단위를 하나씩 8비트로 올린다.
- --test: rank에서 정한 Pareto 후보·탐욕 경로·동일 비트 조건만 test 1만 장으로 평가한다(test를 보고 고르지 않음).

잠정 가정 (팀 확인 필요)
- 기본 방식은 cls_mixed+c8(cls 토큰 범위 분리, patch는 99.99 백분위수, cls 토큰만 8비트)이다. 2차 발표의 조치와 같다.
  이 방식에서 "블록이 4비트"라는 것은 그 블록의 가중치와 patch 토큰 출력이 4비트라는 뜻이고 cls 토큰 출력은 계속 8비트다.
- rank는 앞쪽 2,000장(exp_deit_cls와 같음). ResNet-18 전수는 5,000장이었으므로 두 모델의 rank 숫자는 장수가 다르다.
- 조합 ID는 비트 벡터를 이진수로 읽은 값(단위 0이 맨 윗자리, 8비트가 1)이다. exp_imagenet_mixed48과 같다.

출력: results/imagenet_quantization/summary/  (이름 앞부분 = deit_tiny_<방식>_<mode>[_s<보정 seed>])
- ..._mixed_4_8.csv     평가한 조합 전부: 비트, 저장 바이트, rank 정확도, 최종 출력 NMSE·KL
- ..._greedy_rank.csv   탐욕 경로 (rank만)
- ..._pareto.csv, ..._greedy.csv, ..._same_storage.csv   --test가 만드는 표 (test 정확도 포함)
- ..._unit_effect.csv   단위별 주효과: 그 단위가 8비트인 조합들의 평균 정확도 − 4비트인 조합들의 평균 (전수일 때만)

실행 예
    python -m src.exp_deit_mixed48 --check
    python -m src.exp_deit_mixed48 --batch 125 --rest 45                      # 전수, 기본 방식
    python -m src.exp_deit_mixed48 --variant tensor_minmax --scope reduced    # cls 처리 전(기본 규칙), 축소 범위
    python -m src.exp_deit_mixed48 --mode weight --scope reduced              # 가중치만 4·8비트, 활성값 8비트
    python -m src.exp_deit_mixed48 --test
"""
from __future__ import annotations

import argparse
import itertools

import numpy as np
import pandas as pd

from .bit_search import Chain
from .exp_imagenet import ROOT, pick_device
from .exp_imagenet_mixed48 import best_within, bits_of, greedy, pareto, text
from .imagenet_data import load_split

MODEL = "deit_tiny"
UNIFORM = (4, 5, 6, 8)
N_RANK = 2000
OUT = ROOT / "results" / "imagenet_quantization"


def combo_of(bits) -> int:
    """단위별 비트 -> 조합 ID (bits_of의 반대)."""
    combo = 0
    for b in bits:
        combo = combo * 2 + (1 if b == 8 else 0)
    return combo


def reduced_combos(n: int) -> list[int]:
    """계획서의 축소 범위: 8비트 단위 수가 2개 이하이거나 n − 2개 이상인 조합."""
    out = []
    for k in (0, 1, 2):
        for idx in itertools.combinations(range(n), k):
            few = sum(1 << (n - 1 - i) for i in idx)  # idx 자리만 8비트
            out += [few, (2 ** n - 1) ^ few]  # 반대로 idx 자리만 4비트인 조합도 같이
    return sorted(set(out))


def rows_of(chain: Chain, results: dict, seed: int, n_rank: int) -> pd.DataFrame:
    rows = []
    for bits, (acc, nmse, kl) in results.items():
        rows.append({"model": MODEL, "variant": chain.variant, "mode": chain.mode, "calib_seed": seed,
                     "combo": combo_of(bits), "bits": text(bits), "n8": sum(b == 8 for b in bits),
                     "bytes": chain.bytes_of(bits), "n_rank": n_rank, "acc_rank": acc, "out_nmse": nmse, "out_kl": kl})
    return pd.DataFrame(rows).sort_values("combo").reset_index(drop=True)


def greedy_online(chain: Chain, x, y, known: dict, rest: float) -> list[dict]:
    """전수 표가 없을 때의 탐욕 경로. 단계마다 후보(아직 4비트인 단위를 하나 올린 조합)만 평가한다.

    known은 이미 평가한 {비트 튜플: (정확도, NMSE, KL)}이고 새로 평가한 조합이 여기에 추가된다.
    """
    n = chain.n
    now = (4,) * n
    path = [{"step": 0, "combo": 0, "promoted": ""}]
    for step in range(1, n + 1):
        cands = [(i, now[:i] + (8,) + now[i + 1:]) for i in range(n) if now[i] == 4]
        need = [c for _, c in cands if c not in known]
        if need:
            known.update(chain.evaluate(need, x, y, rest=rest, tag=f"탐욕 {step}단계"))
        best, best_score = None, None
        for i, c in cands:
            # 가중치가 없는 단위는 없으므로 바이트 증가는 항상 양수다
            score = (known[c][0] - known[now][0]) / (chain.bytes_of(c) - chain.bytes_of(now))
            if best_score is None or score > best_score:
                best, best_score = (i, c), score
        now = best[1]
        path.append({"step": step, "combo": combo_of(now), "promoted": chain.units[best[0]].name})
        print(f"탐욕 {step}단계: {chain.units[best[0]].name} -> rank {known[now][0]:.2f}%", flush=True)
    return path


def unit_effect(table: pd.DataFrame, names: list[str], front: pd.DataFrame) -> pd.DataFrame:
    """단위별 주효과. 전수 표에서 그 단위가 8비트인 조합 절반과 4비트인 조합 절반의 평균 정확도 차이.

    다른 단위의 비트가 무엇이든 평균을 낸 값이라, 복원 실험(나머지가 전부 양자화된 상태 하나에서만 잰 것)보다
    "이 단위에 비트를 주는 것이 평균적으로 얼마나 도움이 되는가"에 가깝다.
    """
    bits = np.array([[int(b) for b in s.split()] for s in table.bits])
    front_bits = np.array([[int(b) for b in s.split()] for s in front.bits])
    rows = []
    for i, name in enumerate(names):
        hi, lo = table.acc_rank[bits[:, i] == 8], table.acc_rank[bits[:, i] == 4]
        rows.append({"unit_idx": i, "unit": name, "acc_when_8": hi.mean(), "acc_when_4": lo.mean(),
                     "effect_pp": hi.mean() - lo.mean(), "pareto_share_8": float((front_bits[:, i] == 8).mean())})
    return pd.DataFrame(rows)


def run(chain: Chain, args, tag: str, summary) -> None:
    x, y = load_split(MODEL, "rank")
    x, y = x[: args.n], y[: args.n]
    n = chain.n
    combos = list(range(2 ** n)) if args.scope == "full" else reduced_combos(n)
    state = OUT / MODEL / f"{tag}_{args.scope}_state_n{args.n}.npz"
    results = chain.evaluate([tuple(bits_of(c, n)) for c in combos], x, y, state_path=state, rest=args.rest, tag=tag,
                             batch_size=args.batch)
    if args.scope == "full":
        table = rows_of(chain, results, args.calib_seed, len(x))
        path = greedy(table, n)[["step", "combo", "promoted"]]
        path["promoted"] = [chain.units[int(i)].name if i != "" else "" for i in path.promoted]
    else:
        path = pd.DataFrame(greedy_online(chain, x, y, results, args.rest))
        table = rows_of(chain, results, args.calib_seed, len(x))
    table["scope"] = args.scope
    table.to_csv(summary / f"{tag}_mixed_4_8.csv", index=False)
    path = path.merge(table, on="combo")
    path.to_csv(summary / f"{tag}_greedy_rank.csv", index=False)
    front = pareto(table)
    print(f"\n조합 {len(table)}개 완료. rank Pareto 후보 {len(front)}개 (잠정, test 평가 전)")
    print(front[["combo", "bits", "n8", "bytes", "acc_rank"]].round(2).to_string(index=False))
    print("\n[탐욕 경로 (rank)]")
    print(path[["step", "promoted", "bits", "bytes", "acc_rank"]].round(2).to_string(index=False))


def test_stage(chain: Chain, tag: str, summary, rest: float, select_tag: str | None = None, calib_seed: int = 0) -> None:
    """rank에서 정한 후보만 test로 평가하고 표를 만든다.

    select_tag를 주면 후보는 그 설정의 rank 표에서 고르고, 평가만 지금 chain(다른 보정 seed)으로 한다.
    보정 이미지를 바꿨을 때 같은 조합의 test 값이 얼마나 달라지는지 보려는 용도다.
    이때 표의 acc_rank는 후보를 고를 때 쓴 값(select_tag 쪽)이고 acc_test만 지금 seed의 값이다.
    헷갈리지 않게 표에는 후보를 고른 seed를 select_seed, test를 잰 seed를 calib_seed로 따로 적는다.
    """
    select_tag = select_tag or tag
    repeat = select_tag != tag  # 다른 seed에서 고른 후보를 다시 재는 경우
    table = pd.read_csv(summary / f"{select_tag}_mixed_4_8.csv")
    path = pd.read_csv(summary / f"{select_tag}_greedy_rank.csv", keep_default_na=False)
    n, names = chain.n, [u.name for u in chain.units]
    front = pareto(table)
    rank_x, rank_y = load_split(MODEL, "rank")
    rank_x, rank_y = rank_x[: int(table.n_rank.iloc[0])], rank_y[: int(table.n_rank.iloc[0])]
    test_x, test_y = load_split(MODEL, "test")

    def acc(logits, label) -> float:
        return float((logits.argmax(1) == label).float().mean() * 100)

    fp32_rank = acc(chain.plain_logits(rank_x, None), rank_y)
    fp32_test = acc(chain.plain_logits(test_x, None), test_y)
    fp32_bytes = chain.fp32_bytes()
    uni_bits = [(b,) * n for b in UNIFORM]
    uni_rank = chain.evaluate(uni_bits, rank_x, rank_y, tag="uniform rank")
    # 비교 대상: 전 단위 5·6비트와 같은 용량 이하에서 rank가 가장 높은 4·8비트 조합
    picks = {b: best_within(front, chain.bytes_of((b,) * n)) for b in (5, 6)}
    need = sorted(set(front.combo) | set(path.combo) | {int(p.combo) for p in picks.values() if p is not None})
    state = OUT / MODEL / f"{tag}_test_state.npz"
    got = chain.evaluate(uni_bits + [tuple(bits_of(c, n)) for c in need], test_x, test_y, state_path=state, rest=rest,
                         tag=f"{tag} test")
    test_acc = {c: got[tuple(bits_of(c, n))][0] for c in need}

    def finish(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if repeat:
            df = df.rename(columns={"calib_seed": "select_seed"})
            df["calib_seed"] = calib_seed
        df["acc_test"] = df.combo.map(test_acc)
        df["drop_test"] = fp32_test - df.acc_test
        df["mb"] = df.bytes / 1e6
        df["size_ratio"] = df.bytes / fp32_bytes
        df["units_8bit"] = [" ".join(nm for nm, b in zip(names, bits.split()) if b == "8") for bits in df.bits]
        return df

    front = finish(front)
    front.to_csv(summary / f"{tag}_pareto.csv", index=False)
    path = finish(path)
    path.to_csv(summary / f"{tag}_greedy.csv", index=False)

    rows = [{"kind": "fp32", "label": "FP32", "bits": "", "bytes": fp32_bytes, "acc_rank": fp32_rank, "acc_test": fp32_test}]
    for b, bits in zip(UNIFORM, uni_bits):
        label = f"W{b}A{b}" if chain.mode == "tied" else f"W{b}A{chain.fixed}"
        rows.append({"kind": "uniform", "label": label, "bits": text(bits), "bytes": chain.bytes_of(bits),
                     "acc_rank": uni_rank[bits][0], "acc_test": got[bits][0]})
        pick = picks.get(b)
        if pick is not None:
            rows.append({"kind": "mixed", "label": f"4·8비트 조합 ({label} 용량 이하)", "bits": pick.bits,
                         "bytes": int(pick.bytes), "acc_rank": pick.acc_rank, "acc_test": test_acc[int(pick.combo)]})
    same = pd.DataFrame(rows)
    same["mb"] = same.bytes / 1e6
    same["size_ratio"] = same.bytes / fp32_bytes
    same.to_csv(summary / f"{tag}_same_storage.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print("\n[같은 저장 용량 비교]")
    print(same[["label", "bits", "mb", "size_ratio", "acc_rank", "acc_test"]].round(3).to_string(index=False))
    print(f"\n[rank Pareto 후보 {len(front)}개]")
    print(front[["combo", "bits", "n8", "mb", "acc_rank", "acc_test"]].round(2).to_string(index=False))
    print("\n[탐욕 경로]")
    print(path[["step", "promoted", "bits", "mb", "acc_rank", "acc_test"]].round(2).to_string(index=False))
    # 주효과는 rank 표로만 계산하니까, 후보를 다른 seed에서 가져온 경우에는 같은 표가 또 나올 뿐이라 건너뛴다
    if len(table) == 2 ** n and not repeat:
        effect = unit_effect(table, names, front)
        effect.to_csv(summary / f"{tag}_unit_effect.csv", index=False)
        print("\n[단위별 주효과 (8비트일 때 평균 − 4비트일 때 평균, rank)]")
        print(effect.round(2).to_string(index=False))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--variant", default="cls_mixed+c8", help="활성값 범위 방식 (exp_deit_cls의 이름. 기본 규칙은 tensor_minmax)")
    p.add_argument("--mode", default="tied", choices=["tied", "weight"], help="tied: W와 A 같은 비트, weight: W만 고르고 A는 --fixed")
    p.add_argument("--fixed", type=int, default=8, help="--mode weight에서 활성값 비트")
    p.add_argument("--scope", default="full", choices=["full", "reduced"])
    p.add_argument("--calib-seed", type=int, default=0)
    p.add_argument("--select-seed", type=int, default=None,
                   help="--test에서 후보를 고를 rank 표의 보정 seed. 안 주면 --calib-seed와 같다")
    p.add_argument("--check", action="store_true", help="빠른 방식과 보통 방식의 결과가 같은지만 확인")
    p.add_argument("--test", action="store_true", help="rank 결과로 후보를 정하고 test로 평가")
    p.add_argument("--n", type=int, default=N_RANK, help="rank 앞쪽에서 쓰는 장수")
    p.add_argument("--rest", type=float, default=0, help="배치 사이에 쉬는 시간(초). 노트북 발열 관리용")
    p.add_argument("--batch", type=int, default=250, help="rank 평가 배치 크기. 전수는 125로 줄여서 자주 저장하고 쉬게 한다")
    args = p.parse_args()
    chain = Chain(MODEL, pick_device(), args.calib_seed, args.variant, args.mode, args.fixed)
    summary = OUT / "summary"
    summary.mkdir(parents=True, exist_ok=True)
    tag = f"{MODEL}_{args.variant}_{args.mode}" + (f"_s{args.calib_seed}" if args.calib_seed else "")
    if args.check:
        n = chain.n
        chain.check([tuple(bits_of(c, n)) for c in (0, 1, 2, 5461, 8192, 10922, 16000, 16382, 16383)])
    elif args.test:
        select_tag = None
        if args.select_seed is not None and args.select_seed != args.calib_seed:
            select_tag = f"{MODEL}_{args.variant}_{args.mode}" + (f"_s{args.select_seed}" if args.select_seed else "")
        test_stage(chain, tag, summary, args.rest, select_tag, args.calib_seed)
    else:
        run(chain, args, tag, summary)
    chain.q.remove()


if __name__ == "__main__":
    main()
