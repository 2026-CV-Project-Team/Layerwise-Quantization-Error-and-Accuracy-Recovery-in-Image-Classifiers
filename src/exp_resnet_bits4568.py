"""ResNet-18에서 5·6비트까지 섞은 조합 비교: 같은 저장 용량에서 4·8비트 조합보다 더 나아지는가.

배경 (2차 중간발표의 한계 "같은 용량 비교는 4비트와 8비트를 섞은 경우만 다룸")
- exp_imagenet_mixed48은 단위마다 4비트 또는 8비트만 골랐다. 전 단위 6비트 용량에서는 Uniform과 차이가 없었는데,
  5·6비트를 고를 수 없어서 그런 것인지 확인이 필요하다.
- 단위 10개에 {4, 5, 6, 8} 중 하나씩이면 4^10 = 1,048,576개라 전수는 못 한다. 그래서 조합을 고르는 방법(묶음)을
  여러 개 두고, 묶음마다 rank 5,000장으로 평가해 저장 용량 대 정확도를 비교한다.

조합 묶음 (families 열에 적힌다. 한 조합이 여러 묶음에 들어갈 수 있다)
- uniform: 전 단위 같은 비트 4개
- front:   앞 단위일수록 비트가 같거나 높은 조합 전부 286개 (4·8비트 전수에서 Pareto 후보가 전부 이 모양이었음)
- back:    반대로 뒤 단위일수록 비트가 같거나 높은 조합 전부 286개 (대조군)
- gain:    복원 효과(W4A4, results/imagenet/summary/units.csv)가 큰 단위일수록 비트가 같거나 높은 조합 전부 286개
- single:  한 단위만 4·5·6비트이고 나머지는 8비트인 조합 30개 (단위별 민감도 표를 만드는 용도)
- add_nmse, add_kl: single에서 잰 단위별 최종 출력 오차 증가를 더해서 조합의 오차를 예측하고(가산성, 계획서 2.4절),
           용량 한도마다 예측 오차가 가장 작은 조합을 고른 것. 예측은 4^10개 전부에 대해 계산한다(평가가 아니라 덧셈이라 금방 됨).
           민감도 표 30번 측정만으로 좋은 조합을 고를 수 있는지 보는 용도다(코멘트 3: 분석 결과를 비트 배분에 활용).
- random:  단위마다 {4, 5, 6, 8}에서 무작위로 고른 조합 500개 (대조군, seed 0)
- greedy:  전체 4비트에서 시작해, 단위 하나를 한 칸(4→5→6→8) 올렸을 때 "rank 정확도 증가 / 저장 바이트 증가"가
           가장 큰 것을 매번 고르는 경로 (최대 30단계, 단계마다 후보만 평가)
- b48:     exp_imagenet_mixed48의 4·8비트 전수 1,024개 (새로 돌리지 않고 그 결과표를 합친다. 겹치는 조합으로 숫자가 같은지 확인)

잠정 가정 (팀 확인 필요)
- 단위의 W와 A는 같은 비트(tied). 저장 바이트는 exp_imagenet_mixed48과 같은 규칙.
- add_*의 민감도는 "나머지 8비트" 기준으로 잰다(계획서 2.4절의 가산성 확인은 나머지 FP32 기준이었음).
  전 단위 8비트의 오차가 작아서(정확도 하락 0.02%p) 차이는 작을 것으로 본다.
- 묶음을 사람이 정했으므로 "전수 Pareto"가 아니다. 평가한 조합들 안에서의 비교라고 적는다.
- test 1만 장은 rank에서 정한 후보(전체 Pareto 후보, 묶음별 용량 한도 내 최고 조합)에만 쓴다.

출력: results/imagenet_quantization/summary/
- resnet18_bits4568.csv               평가한 조합 전부 (bits, families, bytes, acc_rank, out_nmse, out_kl, 예측값)
- resnet18_bits4568_single.csv        단위별·비트별 민감도 표
- resnet18_bits4568_greedy.csv        탐욕 경로
- resnet18_bits4568_pareto.csv        rank Pareto 후보와 test 정확도 (--test)
- resnet18_bits4568_same_storage.csv  용량 한도별·묶음별 최고 조합의 rank·test 정확도 (--test)

실행 예 (M4 MPS 기준 rank 1시간 반 정도, test 40분 정도)
    python -m src.exp_resnet_bits4568 --check
    python -m src.exp_resnet_bits4568 --rest 5
    python -m src.exp_resnet_bits4568 --test
"""
from __future__ import annotations

import argparse
import itertools

import numpy as np
import pandas as pd

from .bit_search import Chain
from .exp_imagenet import ROOT, pick_device
from .exp_imagenet_mixed48 import text
from .imagenet_data import load_split

MODEL = "resnet18"
LEVELS = (4, 5, 6, 8)
N_RANDOM = 500
N_BUDGET = 60  # add_* 묶음에서 용량 한도를 몇 칸으로 나눌지
OUT = ROOT / "results" / "imagenet_quantization"
SUMMARY = OUT / "summary"
FAMILIES = ("uniform", "front", "back", "gain", "single", "add_nmse", "add_kl", "random", "greedy", "b48")


def monotone(n: int, order: list[int]) -> list[tuple]:
    """order의 앞에 오는 단위일수록 비트가 같거나 높은 조합 전부. n = 10이면 C(13, 3) = 286개.

    order[k]는 k번째로 비트를 많이 받을 단위의 번호다. 위치 순서면 range(n), 뒤에서부터면 그 반대.
    """
    out = []
    for seq in itertools.combinations_with_replacement(sorted(LEVELS, reverse=True), n):  # 내림차순 수열 전부
        bits = [0] * n
        for unit, b in zip(order, seq):
            bits[unit] = b
        out.append(tuple(bits))
    return out


def gain_order(names: list[str]) -> list[int]:
    """복원 효과(W4A4, rank 5,000장)가 큰 단위부터의 번호 목록."""
    units = pd.read_csv(ROOT / "results" / "imagenet" / "summary" / "units.csv")
    g = units[(units.model == MODEL) & (units.condition == "W4A4")].set_index("unit").gain_pp
    return sorted(range(len(names)), key=lambda i: -g[names[i]])


def single_configs(n: int) -> list[tuple]:
    return [(8,) * i + (b,) + (8,) * (n - 1 - i) for i in range(n) for b in LEVELS[:-1]]


def additive_picks(chain: Chain, single: pd.DataFrame, base: dict, key: str) -> tuple[list[tuple], dict]:
    """가산성 예측으로 고른 조합. 4^10개 전부의 (저장 바이트, 예측 오차)를 계산하고 용량 한도마다 예측이 가장 작은 것을 고른다.

    예측 오차 = 전 단위 8비트의 오차 + Σ (단위 i를 b_i비트로 내렸을 때의 오차 증가)
    돌려주는 값: (고른 조합 목록, 다른 조합의 예측값을 계산할 때 쓰는 증가량 표와 기준값)
    """
    n = chain.n
    inc = np.zeros((n, len(LEVELS)))  # 단위 i를 LEVELS[j]로 내렸을 때의 오차 증가 (8비트는 0)
    size = np.zeros((n, len(LEVELS)))  # 단위 i를 LEVELS[j]로 했을 때 전 단위 8비트 대비 바이트 변화
    all8 = (8,) * n
    for i in range(n):
        for j, b in enumerate(LEVELS):
            bits = all8[:i] + (b,) + all8[i + 1:]
            size[i, j] = chain.bytes_of(bits) - chain.bytes_of(all8)
            if b != 8:
                inc[i, j] = float(single[(single.unit_idx == i) & (single.bit == b)][f"d_{key}"].iloc[0])
    # 4^10개를 한 번에: 단위마다 축 하나를 두고 broadcast로 더한다 (실수 100만 개 x 2라 메모리 문제 없음)
    pred = np.zeros((len(LEVELS),) * n)
    total = np.zeros((len(LEVELS),) * n)
    for i in range(n):
        shape = [1] * n
        shape[i] = len(LEVELS)
        pred = pred + inc[i].reshape(shape)
        total = total + size[i].reshape(shape)
    pred, total = pred.ravel(), total.ravel() + chain.bytes_of(all8)
    picks = set()
    for limit in np.linspace(chain.bytes_of((4,) * n), chain.bytes_of(all8), N_BUDGET):
        ok = np.flatnonzero(total <= limit)
        best = ok[np.argmin(pred[ok])]
        idx = np.unravel_index(best, (len(LEVELS),) * n)
        picks.add(tuple(LEVELS[j] for j in idx))
    return sorted(picks), {"inc": inc, "base": base[key]}


def predict(bits_list, inc: np.ndarray, base: float) -> list[float]:
    return [base + sum(inc[i, LEVELS.index(b)] for i, b in enumerate(bits)) for bits in bits_list]


def greedy_online(chain: Chain, x, y, known: dict, rest: float) -> pd.DataFrame:
    """전체 4비트에서 시작해 단위 하나를 한 칸씩 올리는 탐욕 경로. known에 새로 평가한 조합이 추가된다."""
    n = chain.n
    now = (4,) * n
    rows = [{"step": 0, "promoted": "", "to_bit": "", "bits": text(now)}]
    for step in range(1, n * (len(LEVELS) - 1) + 1):
        cands = []
        for i in range(n):
            if now[i] != LEVELS[-1]:
                up = LEVELS[LEVELS.index(now[i]) + 1]
                cands.append((i, up, now[:i] + (up,) + now[i + 1:]))
        need = [c for _, _, c in cands if c not in known]
        if need:
            known.update(chain.evaluate(need, x, y, rest=rest, tag=f"탐욕 {step}단계"))
        best, best_score = None, None
        for i, up, c in cands:
            score = (known[c][0] - known[now][0]) / (chain.bytes_of(c) - chain.bytes_of(now))
            if best_score is None or score > best_score:
                best, best_score = (i, up, c), score
        now = best[2]
        rows.append({"step": step, "promoted": chain.units[best[0]].name, "to_bit": best[1], "bits": text(now)})
        print(f"탐욕 {step}단계: {chain.units[best[0]].name} -> {best[1]}비트, rank {known[now][0]:.2f}%", flush=True)
    return pd.DataFrame(rows)


def front_of(df: pd.DataFrame) -> pd.DataFrame:
    """rank 기준 비지배 조합. 저장 바이트는 낮을수록, 정확도는 높을수록 좋다. 같은 값이면 먼저 나온 조합을 대표로."""
    df = df.sort_values(["bytes", "acc_rank"], ascending=[True, False], kind="stable")
    keep, best = [], -1.0
    for row in df.itertuples():
        if row.acc_rank > best:
            keep.append(row.Index)
            best = row.acc_rank
    return df.loc[keep]


def in_family(df: pd.DataFrame, family: str) -> pd.Series:
    return df.families.str.split("|").apply(lambda fs: family in fs)


def run(chain: Chain, n_images: int, rest: float) -> None:
    x, y = load_split(MODEL, "rank")
    x, y = x[:n_images], y[:n_images]
    sfx = "" if n_images == 5000 else f"_n{n_images}"  # 동작 확인용으로 장수를 줄였을 때 본 결과를 덮어쓰지 않게
    n, names = chain.n, [u.name for u in chain.units]
    member: dict[tuple, set] = {}

    def add(family: str, configs) -> list[tuple]:
        for c in configs:
            member.setdefault(tuple(c), set()).add(family)
        return list(configs)

    # 1단계: 민감도 표에 필요한 조합부터
    first = add("uniform", [(b,) * n for b in LEVELS]) + add("single", single_configs(n))
    known = chain.evaluate(first, x, y, state_path=OUT / MODEL / f"bits4568_single_n{n_images}.npz", rest=rest, tag="민감도")
    all8 = (8,) * n
    base = {"nmse": known[all8][1], "kl": known[all8][2]}
    rows = []
    for i in range(n):
        for b in LEVELS[:-1]:
            c = all8[:i] + (b,) + all8[i + 1:]
            rows.append({"unit_idx": i, "unit": names[i], "bit": b, "bits": text(c), "bytes": chain.bytes_of(c),
                         "acc_rank": known[c][0], "drop_pp": known[all8][0] - known[c][0],
                         "out_nmse": known[c][1], "out_kl": known[c][2],
                         "d_nmse": known[c][1] - base["nmse"], "d_kl": known[c][2] - base["kl"]})
    single = pd.DataFrame(rows)
    single.to_csv(SUMMARY / f"{MODEL}_bits4568_single{sfx}.csv", index=False)
    print("\n[단위별 민감도: 그 단위만 내렸을 때 최종 출력 NMSE 증가]")
    print(single.pivot(index="unit", columns="bit", values="d_nmse").reindex(names).round(4).to_string())

    # 2단계: 나머지 묶음
    rng = np.random.default_rng(0)
    pred_info = {}
    configs = add("front", monotone(n, list(range(n)))) + add("back", monotone(n, list(range(n))[::-1]))
    configs += add("gain", monotone(n, gain_order(names)))
    for key in ("nmse", "kl"):
        picks, pred_info[key] = additive_picks(chain, single, base, key)
        configs += add(f"add_{key}", picks)
        print(f"add_{key}: 용량 한도 {N_BUDGET}칸에서 서로 다른 조합 {len(picks)}개", flush=True)
    configs += add("random", [tuple(int(b) for b in rng.choice(LEVELS, n)) for _ in range(N_RANDOM)])
    known.update(chain.evaluate([c for c in configs if c not in known], x, y,
                                state_path=OUT / MODEL / f"bits4568_main_n{n_images}.npz", rest=rest, tag="묶음"))
    path = greedy_online(chain, x, y, known, rest)
    for bits in path.bits:
        member.setdefault(tuple(int(b) for b in bits.split()), set()).add("greedy")

    rows = [{"model": MODEL, "bits": text(c), "bytes": chain.bytes_of(c), "n_rank": len(x), "acc_rank": known[c][0],
             "out_nmse": known[c][1], "out_kl": known[c][2]} for c in sorted(member)]
    table = pd.DataFrame(rows)
    keys = [tuple(int(b) for b in s.split()) for s in table.bits]
    table["pred_nmse"] = predict(keys, pred_info["nmse"]["inc"], pred_info["nmse"]["base"])
    table["pred_kl"] = predict(keys, pred_info["kl"]["inc"], pred_info["kl"]["base"])
    fam = {text(c): fs for c, fs in member.items()}

    # 4·8비트 전수 결과를 합친다. 같은 조합이 양쪽에 있으면 숫자가 같아야 한다(같은 이미지, 같은 보정)
    old_path = SUMMARY / f"{MODEL}_mixed_4_8.csv"
    if old_path.exists() and n_images == 5000:
        old = pd.read_csv(old_path)
        both = table.merge(old[["bits", "acc_rank"]], on="bits", suffixes=("", "_old"))
        print(f"\n4·8비트 전수 표와 겹치는 조합 {len(both)}개, rank 정확도 최대 차이 {(both.acc_rank - both.acc_rank_old).abs().max():.4f}%p")
        for s in old.bits:
            fam.setdefault(s, set()).add("b48")
        new = old[~old.bits.isin(table.bits)][["model", "bits", "bytes", "n_rank", "acc_rank", "out_nmse", "out_kl"]]
        table = pd.concat([table, new], ignore_index=True)
    table["families"] = ["|".join(f for f in FAMILIES if f in fam[s]) for s in table.bits]
    table["avg_bits"] = [np.mean([int(b) for b in s.split()]) for s in table.bits]
    table = table.sort_values(["bytes", "bits"]).reset_index(drop=True)
    table.to_csv(SUMMARY / f"{MODEL}_bits4568{sfx}.csv", index=False)
    path = path.merge(table, on="bits")
    path.to_csv(SUMMARY / f"{MODEL}_bits4568_greedy{sfx}.csv", index=False)
    print(f"\n조합 {len(table)}개 완료 (잠정, test 평가 전)")
    report(chain, table)


def budgets(chain: Chain) -> dict[str, int]:
    """같은 용량 비교에 쓰는 한도: 전 단위 5비트, 6비트의 저장 바이트."""
    return {f"W{b}A{b}": chain.bytes_of((b,) * chain.n) for b in (5, 6)}


def best_rows(chain: Chain, table: pd.DataFrame) -> pd.DataFrame:
    """용량 한도별·묶음별로 rank 정확도가 가장 높은 조합."""
    rows = []
    for label, limit in budgets(chain).items():
        ok = table[table.bytes <= limit]
        for family in ("all", *FAMILIES):
            sub = ok if family == "all" else ok[in_family(ok, family)]
            if sub.empty:
                continue
            top = sub.loc[sub.acc_rank.idxmax()]
            rows.append({"budget": label, "limit_bytes": limit, "family": family, "n_in_budget": len(sub),
                         "bits": top.bits, "bytes": int(top.bytes), "acc_rank": top.acc_rank})
    return pd.DataFrame(rows)


def report(chain: Chain, table: pd.DataFrame) -> None:
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print("\n[용량 한도별·묶음별 rank 최고 조합]")
    print(best_rows(chain, table).round(2).to_string(index=False))
    front = front_of(table)
    print(f"\n[전체 rank Pareto 후보 {len(front)}개]")
    print(front[["bits", "families", "bytes", "acc_rank"]].round(2).to_string(index=False))


def test_stage(chain: Chain, rest: float, seed: int = 0) -> None:
    """rank에서 정한 후보만 test로 평가한다.

    seed가 0이 아니면 후보는 그대로 두고(seed 0의 rank 표에서 고른 것) 보정 이미지만 바꿔서 다시 잰다.
    결과 파일 이름 끝에 _s<seed>가 붙고, acc_rank 열은 seed 0의 값이다.
    """
    suffix = f"_s{seed}" if seed else ""
    table = pd.read_csv(SUMMARY / f"{MODEL}_bits4568.csv")
    path = pd.read_csv(SUMMARY / f"{MODEL}_bits4568_greedy.csv", keep_default_na=False)
    n = chain.n
    test_x, test_y = load_split(MODEL, "test")
    best = best_rows(chain, table)
    front = front_of(table)
    uniform = table[in_family(table, "uniform")]
    need = sorted(set(front.bits) | set(best.bits) | set(uniform.bits) | set(path.bits))
    key = lambda s: tuple(int(b) for b in s.split())  # noqa: E731
    got = chain.evaluate([key(s) for s in need], test_x, test_y, state_path=OUT / MODEL / f"bits4568_test{suffix}.npz",
                         rest=rest, tag=f"test{suffix}")
    test_acc = {s: got[key(s)][0] for s in need}
    fp32 = float((chain.plain_logits(test_x, None).argmax(1) == test_y).float().mean() * 100)
    fp32_bytes = chain.fp32_bytes()
    for df, name in ((front, "pareto"), (best, "same_storage"), (path, "greedy")):
        df = df.copy()
        df["acc_test"] = df.bits.map(test_acc)
        df["drop_test"] = fp32 - df.acc_test
        df["mb"] = df.bytes / 1e6
        df["size_ratio"] = df.bytes / fp32_bytes
        df.to_csv(SUMMARY / f"{MODEL}_bits4568_{name}{suffix}.csv", index=False)
        print(f"\n[{name}]  FP32 test {fp32:.2f}%")
        cols = [c for c in ("budget", "family", "step", "promoted", "to_bit", "bits", "families", "mb", "acc_rank", "acc_test") if c in df]
        print(df[cols].round(2).to_string(index=False))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true", help="빠른 방식과 보통 방식의 결과가 같은지만 확인")
    p.add_argument("--test", action="store_true", help="rank 결과로 후보를 정하고 test로 평가")
    p.add_argument("--n", type=int, default=5000, help="rank에서 쓰는 장수 (동작 확인용으로 줄일 때)")
    p.add_argument("--rest", type=float, default=0, help="배치 사이에 쉬는 시간(초). 노트북 발열 관리용")
    p.add_argument("--calib-seed", type=int, default=0, help="보정 이미지 묶음 번호. --test에서만 0이 아닌 값을 쓴다")
    args = p.parse_args()
    if args.calib_seed and not args.test:
        p.error("--calib-seed는 --test와 같이 쓴다 (후보는 seed 0의 rank 표에서 고른다)")
    chain = Chain(MODEL, pick_device(), args.calib_seed)
    SUMMARY.mkdir(parents=True, exist_ok=True)
    if args.check:
        chain.check([(4,) * 10, (5,) * 10, (8, 8, 6, 6, 5, 5, 4, 4, 4, 4), (4, 5, 6, 8, 4, 5, 6, 8, 4, 5), (8,) * 10])
    elif args.test:
        test_stage(chain, args.rest, args.calib_seed)
    else:
        run(chain, args.n, args.rest)
    chain.q.remove()


if __name__ == "__main__":
    main()
