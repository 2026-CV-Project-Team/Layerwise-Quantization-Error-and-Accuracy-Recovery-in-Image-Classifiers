"""ResNet-18 단위별 4·8비트 전수 비교와 저장 용량 대 정확도 Pareto (docs/prd.md 2.2, 2.3절).

질문 (1차 발표 코멘트 2)
- 같은 저장 용량에서 전 단위 동일 비트(Uniform)와 단위마다 다른 비트(Mixed-Precision) 중 어느 쪽 정확도가 높은가?

하는 일
1. 단위 10개 각각에 W4A4 또는 W8A8을 배정한 2^10 = 1,024개 조합을 rank 5,000장으로 전부 평가한다.
2. 조합마다 추정 모델 저장 바이트를 계산하고(prd 4절 규칙), rank 기준 Pareto 후보를 고른다.
3. 탐욕 경로(전체 4비트에서 시작해 바이트 증가 대비 정확도 증가가 가장 큰 단위를 하나씩 8비트로)가
   전수 Pareto를 얼마나 따라가는지 본다. 탐욕 경로는 전수 결과표에서 읽어 오므로 추가 실행이 없다.
4. rank에서 정한 Pareto 후보·탐욕 경로·동일 비트 조건만 test 1만 장으로 평가한다(test를 보고 고르지 않음).
5. 전 단위 5비트·6비트와 저장 바이트가 같거나 작은 4·8비트 조합 중 rank 정확도가 가장 높은 것을 골라 비교한다.

빠르게 돌리는 방법 (결과는 그냥 돌린 것과 같음)
- ResNet-18은 stem -> 블록 8개 -> fc가 한 줄로 이어져 있어서, 앞쪽 단위의 비트가 같은 조합들은 앞쪽 계산 결과를 같이 쓸 수 있다.
- 그래서 단위 0부터 깊이 우선으로 내려가며 단위마다 4비트·8비트 두 갈래로 나눈다. 조합 1,024개를 따로 돌리면
  단위 계산이 10,240번인데, 이렇게 하면 2,046번이다. 계산이 큰 앞쪽 단위일수록 적게 돌아서 전체가 9배쯤 빨라진다.
- 처음에 조합 몇 개를 보통 방식(모델 전체 순전파)으로 돌려 logit이 같은지 확인한다(--check).

잠정 가정 (팀 확인 필요)
- 저장 바이트의 A 메타데이터는 출력을 양자화하는 단위만 센다(fc는 logit을 양자화하지 않아서 제외).
- 조합 ID는 비트 벡터를 이진수로 읽은 값이다(단위 0이 맨 윗자리, 8비트가 1). 0 = 전부 4비트, 1023 = 전부 8비트.
- 같은 저장 바이트·같은 정확도인 조합은 ID가 가장 작은 것을 대표로 하고 나머지는 ties 열에 적는다.

출력
- results/imagenet_quantization/resnet18/mixed_4_8/n8=<8비트 단위 수>/combos.csv   (prd 5절 구조, git에는 올리지 않음)
- results/imagenet_quantization/summary/
    resnet18_mixed_4_8.csv      조합 1,024개: 비트, 저장 바이트, rank 정확도, 최종 출력 NMSE·KL
    resnet18_pareto.csv         rank Pareto 후보와 test 정확도
    resnet18_greedy.csv         탐욕 경로의 단계별 조합과 같은 용량의 전수 Pareto 정확도
    resnet18_same_storage.csv   전 단위 동일 비트 대 같은 용량 이하의 4·8비트 조합

실행 예 (M4 MPS 기준 전수 25분 정도, test 평가 15분 정도)
    python -m src.exp_imagenet_mixed48 --check      # 빠른 방식과 보통 방식의 결과가 같은지 확인
    python -m src.exp_imagenet_mixed48              # 전수 (중간에 멈추면 이어서 실행)
    python -m src.exp_imagenet_mixed48 --test       # Pareto 후보 등을 test로 평가하고 표 만들기
"""
from __future__ import annotations

import argparse
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .exp_imagenet import ROOT, pick_device
from .imagenet_data import load_split, to_input
from .imagenet_models import load_model
from .quant.units import UnitQuantizer

MODEL = "resnet18"
BITS = (4, 8)  # 단위마다 고르는 두 비트. 조합 ID의 0, 1에 대응
UNIFORM = (4, 5, 6, 8)  # 비교용 전 단위 동일 비트
OUT = ROOT / "results" / "imagenet_quantization"
BATCH = 250


def stage_fns(model) -> list:
    """단위 하나를 계산하는 함수 10개. 차례로 부르면 model(x)와 같다.

    각 함수 안에서 단위의 출력 모듈(maxpool, 블록, fc)을 호출하므로 UnitQuantizer의 hook이 그대로 걸린다.
    """
    def stem(x):
        return model.maxpool(model.relu(model.bn1(model.conv1(x))))

    def head(x):
        return model.fc(torch.flatten(model.avgpool(x), 1))

    blocks = [block for layer in (model.layer1, model.layer2, model.layer3, model.layer4) for block in layer]
    return [stem, *blocks, head]


def set_unit(q: UnitQuantizer, i: int, bit: int) -> None:
    """단위 i 하나만 주어진 비트로 바꾼다(q.apply는 전체를 다시 복사해서 느림)."""
    for module, w in zip(q.units[i].weights, q.w_table[bit][i]):
        module.weight.copy_(w)
    q.a_q[i] = q.a_table[bit][i]


def bits_of(combo: int, n: int) -> list[int]:
    """조합 ID -> 단위별 비트. 단위 0이 맨 윗자리."""
    return [BITS[(combo >> (n - 1 - i)) & 1] for i in range(n)]


def text(bits) -> str:
    return " ".join(str(b) for b in bits)


def storage_bytes(units, w_bits: list) -> tuple[int, int]:
    """(파라미터 바이트, 메타데이터 바이트). prd 4절 '모델 저장 용량 추정' 규칙. w_bits의 None은 FP32.

    - 파라미터: 텐서마다 원소 수 x 비트를 바이트로 올림. 양자화하는 가중치는 배정 비트, bias는 32비트
    - 메타데이터: W는 출력 채널마다 scale 4바이트, A는 단위마다 scale + zero-point 8바이트, 비트 설정은 단위마다 2바이트
    """
    param, meta = 0, 0
    for u, b in zip(units, w_bits):
        for m in u.weights:
            param += math.ceil(m.weight.numel() * (32 if b is None else b) / 8)
            if m.bias is not None:
                param += m.bias.numel() * 4
            if b is not None:
                meta += m.weight.shape[0] * 4
        if b is not None:
            meta += 2 + (8 if u.quant_act else 0)
    return param, meta


class Sweep:
    def __init__(self, device) -> None:
        self.device = device
        self.model, self.units = load_model(MODEL)
        self.model.to(device)
        self.q = UnitQuantizer(self.model, self.units)
        self.n = len(self.units)
        self.off = [None] * self.n
        self.stages = stage_fns(self.model)
        calib_x, _ = load_split(MODEL, "calib")
        self.q.calibrate(to_input(calib_x[i : i + 256], device) for i in range(0, len(calib_x), 256))
        # 모든 파라미터가 단위에 들어 있는지 확인(빠진 텐서가 있으면 저장 바이트가 틀림)
        counted = sum(m.weight.numel() + (m.bias.numel() if m.bias is not None else 0) for u in self.units for m in u.weights)
        assert counted == sum(p.numel() for p in self.model.parameters()), "단위에 포함되지 않은 파라미터가 있음"

    @torch.no_grad()
    def reference(self, batch: torch.Tensor) -> torch.Tensor:
        self.q.apply(self.off, self.off)
        return self.model(batch)

    @torch.no_grad()
    def tree(self, batch: torch.Tensor, ref: torch.Tensor, label: torch.Tensor, keep_logits: bool = False):
        """배치 하나에서 조합 2^n개를 깊이 우선으로 전부 평가. (정답 수, NMSE 합, KL 합) 각 (2^n,) 텐서."""
        n, total = self.n, 2 ** self.n
        correct = torch.zeros(total, device=self.device)
        nmse = torch.zeros(total, device=self.device)
        kl = torch.zeros(total, device=self.device)
        logits = {} if keep_logits else None
        ref_norm = ref.pow(2).sum(1).clamp(min=1e-12)
        log_p = F.log_softmax(ref, 1)
        p = log_p.exp()

        def go(depth: int, h: torch.Tensor, combo: int) -> None:
            if depth == n:  # 잎: 조합 하나의 logit
                correct[combo] = (h.argmax(1) == label).sum()
                nmse[combo] = ((ref - h).pow(2).sum(1) / ref_norm).sum()
                kl[combo] = (p * (log_p - F.log_softmax(h, 1))).sum()
                if keep_logits:
                    logits[combo] = h.float().cpu()
                return
            for j, bit in enumerate(BITS):
                set_unit(self.q, depth, bit)  # 더 깊은 단위는 내려가면서 다시 설정되므로 여기서는 이 단위만 바꾼다
                go(depth + 1, self.stages[depth](h), combo * 2 + j)

        go(0, batch, 0)
        return correct.cpu(), nmse.cpu(), kl.cpu(), logits

    @torch.no_grad()
    def plain_logits(self, x: torch.Tensor, w_bits: list, a_bits: list) -> torch.Tensor:
        """보통 방식: 모델 전체를 한 번에 순전파."""
        self.q.apply(w_bits, a_bits)
        return torch.cat([self.model(to_input(x[i : i + BATCH], self.device)).float().cpu() for i in range(0, len(x), BATCH)])

    def check(self) -> None:
        """빠른 방식(tree)과 보통 방식의 logit이 같은지 조합 몇 개로 확인."""
        x, y = load_split(MODEL, "rank")
        x, y = x[:100], y[:100]
        batch = to_input(x, self.device)
        ref = self.reference(batch)
        _, _, _, logits = self.tree(batch, ref, y.to(self.device), keep_logits=True)
        worst = 0.0
        for combo in (0, 1, 2, 341, 512, 682, 1000, 1022, 1023):
            bits = bits_of(combo, self.n)
            plain = self.plain_logits(x, bits, bits)
            worst = max(worst, float((plain - logits[combo]).abs().max()))
            same = float((plain.argmax(1) == logits[combo].argmax(1)).float().mean() * 100)
            print(f"조합 {combo:4d} [{text(bits)}] logit 최대 차이 {float((plain - logits[combo]).abs().max()):.2e}, 예측 일치 {same:.0f}%")
        print("전체 최대 차이", f"{worst:.2e}", "(logit 크기는 10 안팎)")

    def run(self, n_images: int, rest: float) -> pd.DataFrame:
        x, y = load_split(MODEL, "rank")
        x, y = x[:n_images], y[:n_images]
        total = 2 ** self.n
        state_path = OUT / MODEL / "mixed_4_8" / f"state_n{n_images}.npz"
        state_path.parent.mkdir(parents=True, exist_ok=True)
        done, sums = 0, np.zeros((3, total))
        if state_path.exists():  # 중간에 멈췄으면 끝낸 배치 다음부터 이어서
            saved = np.load(state_path)
            done, sums = int(saved["done"]), saved["sums"]
            print(f"이어서 실행: {done}/{len(x)}장까지 끝남", flush=True)
        t0 = time.time()
        for start in range(done, len(x), BATCH):
            batch = to_input(x[start : start + BATCH], self.device)
            ref = self.reference(batch)
            correct, nmse, kl, _ = self.tree(batch, ref, y[start : start + BATCH].to(self.device))
            sums += np.stack([correct.numpy(), nmse.numpy(), kl.numpy()])
            done = min(start + BATCH, len(x))
            np.savez(state_path, done=done, sums=sums)
            print(f"{done}/{len(x)}장  {time.time() - t0:.0f}s  전부 4비트 {sums[0, 0] / done * 100:.2f}%  "
                  f"전부 8비트 {sums[0, -1] / done * 100:.2f}%", flush=True)
            if rest:
                time.sleep(rest)  # 발열 관리용 쉬는 시간
        self.q.apply(self.off, self.off)
        rows = []
        for combo in range(total):
            bits = bits_of(combo, self.n)
            param, meta = storage_bytes(self.units, bits)
            rows.append({"model": MODEL, "combo": combo, "bits": text(bits), "n8": sum(b == 8 for b in bits),
                         "param_bytes": param, "meta_bytes": meta, "bytes": param + meta, "n_rank": len(x),
                         "acc_rank": sums[0, combo] / len(x) * 100, "out_nmse": sums[1, combo] / len(x),
                         "out_kl": sums[2, combo] / len(x)})
        table = pd.DataFrame(rows)
        for n8, g in table.groupby("n8"):  # prd 5절: 8비트 단위 수로 묶어서 저장
            folder = OUT / MODEL / "mixed_4_8" / f"n8={n8:02d}"
            folder.mkdir(parents=True, exist_ok=True)
            g.to_csv(folder / "combos.csv", index=False)
        return table


def pareto(table: pd.DataFrame) -> pd.DataFrame:
    """rank 기준 비지배 조합. 저장 바이트는 낮을수록, 정확도는 높을수록 좋다."""
    # 같은 (바이트, 정확도)는 ID가 가장 작은 조합을 대표로 삼고 나머지를 ties에 적는다
    groups = table.groupby(["bytes", "acc_rank"], sort=False).combo.agg(lambda s: sorted(s))
    reps = table.loc[table.groupby(["bytes", "acc_rank"], sort=False).combo.idxmin()].copy()
    reps["ties"] = [" ".join(str(c) for c in groups[(b, a)][1:]) for b, a in zip(reps.bytes, reps.acc_rank)]
    reps = reps.sort_values(["bytes", "acc_rank"], ascending=[True, False])
    keep, best = [], -1.0
    for row in reps.itertuples():  # 바이트 오름차순으로 보면서 지금까지의 최고 정확도를 넘는 것만 남긴다
        if row.acc_rank > best:
            keep.append(row.Index)
            best = row.acc_rank
    return reps.loc[keep].reset_index(drop=True)


def greedy(table: pd.DataFrame, n: int) -> pd.DataFrame:
    """탐욕 경로: 매 단계 (rank 정확도 증가) / (바이트 증가)가 가장 큰 단위 하나를 8비트로 올린다."""
    by_combo = table.set_index("combo")
    combo, rows = 0, []
    rows.append({"step": 0, "combo": 0, "promoted": ""})
    for step in range(1, n + 1):
        best, best_score = None, None
        for i in range(n):
            mask = 1 << (n - 1 - i)
            if combo & mask:
                continue
            cand = combo | mask
            score = (by_combo.acc_rank[cand] - by_combo.acc_rank[combo]) / (by_combo.bytes[cand] - by_combo.bytes[combo])
            if best_score is None or score > best_score:
                best, best_score = (cand, i), score
        combo = best[0]
        rows.append({"step": step, "combo": combo, "promoted": best[1]})
    return pd.DataFrame(rows).merge(table, on="combo")


def best_within(front: pd.DataFrame, limit: int) -> pd.Series | None:
    """저장 바이트가 limit 이하인 Pareto 후보 중 rank 정확도가 가장 높은 것."""
    ok = front[front.bytes <= limit]
    return None if ok.empty else ok.loc[ok.acc_rank.idxmax()]


def test_stage(sweep: Sweep, table: pd.DataFrame, rest: float) -> None:
    """rank에서 정한 후보만 test로 평가하고 표 세 개를 만든다."""
    n, units, summary = sweep.n, sweep.units, OUT / "summary"
    names = [u.name for u in units]
    front = pareto(table)
    path = greedy(table, n)
    fp32_bytes = sum(storage_bytes(units, sweep.off))

    # 전 단위 동일 비트의 저장 바이트와 rank 정확도 (4, 8비트는 전수 결과에 있고 5, 6비트는 여기서 잰다)
    rank_x, rank_y = load_split(MODEL, "rank")
    rank_x, rank_y = rank_x[: int(table.n_rank.iloc[0])], rank_y[: int(table.n_rank.iloc[0])]
    test_x, test_y = load_split(MODEL, "test")
    acc = lambda logits, y: float((logits.argmax(1) == y).float().mean() * 100)  # noqa: E731
    fp32_rank = acc(sweep.plain_logits(rank_x, sweep.off, sweep.off), rank_y)
    fp32_test = acc(sweep.plain_logits(test_x, sweep.off, sweep.off), test_y)
    uniform = []
    for b in UNIFORM:
        bits = [b] * n
        uniform.append({"bit": b, "bytes": sum(storage_bytes(units, bits)),
                        "acc_rank": acc(sweep.plain_logits(rank_x, bits, bits), rank_y),
                        "acc_test": acc(sweep.plain_logits(test_x, bits, bits), test_y)})
        print("uniform", b, uniform[-1], flush=True)
    uniform = pd.DataFrame(uniform)

    # 비교 대상: 전 단위 5·6비트와 같은 용량 이하에서 rank가 가장 높은 4·8비트 조합
    picks = {b: best_within(front, int(uniform.bytes[uniform.bit == b].iloc[0])) for b in (5, 6)}
    need = sorted(set(front.combo) | set(path.combo) | {int(p.combo) for p in picks.values() if p is not None})
    test_acc = {}
    t0 = time.time()
    for k, combo in enumerate(need):
        bits = bits_of(combo, n)
        test_acc[combo] = acc(sweep.plain_logits(test_x, bits, bits), test_y)
        print(f"test {k + 1}/{len(need)} 조합 {combo} [{text(bits)}] {test_acc[combo]:.2f}%  {time.time() - t0:.0f}s", flush=True)
        if rest and (k + 1) % 10 == 0:
            time.sleep(rest)
    sweep.q.apply(sweep.off, sweep.off)

    def finish(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["acc_test"] = df.combo.map(test_acc)
        df["drop_test"] = fp32_test - df.acc_test  # FP32 대비 정확도 변화
        df["mb"] = df.bytes / 1e6
        df["size_ratio"] = df.bytes / fp32_bytes
        df["units_8bit"] = [" ".join(nm for nm, b in zip(names, bits.split()) if b == "8") for bits in df.bits]
        return df

    front = finish(front)
    front.to_csv(summary / f"{MODEL}_pareto.csv", index=False)
    path = finish(path)
    # 탐욕 경로의 각 단계와, 같은 용량 이하에서 전수 Pareto가 낸 가장 높은 rank 정확도의 차이
    path["pareto_acc_rank"] = [best_within(front, b).acc_rank for b in path.bytes]
    path["gap_rank"] = path.pareto_acc_rank - path.acc_rank
    path["promoted"] = [names[int(i)] if i != "" else "" for i in path.promoted]
    path.to_csv(summary / f"{MODEL}_greedy.csv", index=False)

    rows = [{"kind": "fp32", "label": "FP32", "bits": "", "bytes": fp32_bytes, "acc_rank": fp32_rank, "acc_test": fp32_test}]
    for u in uniform.itertuples():
        rows.append({"kind": "uniform", "label": f"W{u.bit}A{u.bit}", "bits": text([u.bit] * n), "bytes": u.bytes,
                     "acc_rank": u.acc_rank, "acc_test": u.acc_test})
        pick = picks.get(u.bit)
        if pick is not None:
            rows.append({"kind": "mixed", "label": f"4·8비트 조합 (W{u.bit}A{u.bit} 용량 이하)", "bits": pick.bits,
                         "bytes": int(pick.bytes), "acc_rank": pick.acc_rank, "acc_test": test_acc[int(pick.combo)]})
    same = pd.DataFrame(rows)
    same["mb"] = same.bytes / 1e6
    same["size_ratio"] = same.bytes / fp32_bytes
    same.to_csv(summary / f"{MODEL}_same_storage.csv", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print("\n[같은 저장 용량 비교]")
    print(same[["label", "bits", "mb", "size_ratio", "acc_rank", "acc_test"]].round(3).to_string(index=False))
    print(f"\n[rank Pareto 후보 {len(front)}개]")
    print(front[["combo", "bits", "n8", "mb", "acc_rank", "acc_test", "units_8bit"]].round(2).to_string(index=False))
    print("\n[탐욕 경로]")
    print(path[["step", "promoted", "bits", "mb", "acc_rank", "pareto_acc_rank", "gap_rank", "acc_test"]].round(2).to_string(index=False))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true", help="빠른 방식과 보통 방식의 결과가 같은지만 확인")
    p.add_argument("--test", action="store_true", help="전수 결과로 Pareto 후보를 정하고 test로 평가")
    p.add_argument("--n", type=int, default=5000, help="rank에서 쓰는 장수 (동작 확인용으로 줄일 때)")
    p.add_argument("--rest", type=float, default=0, help="배치 사이에 쉬는 시간(초). 노트북 발열 관리용")
    args = p.parse_args()
    sweep = Sweep(pick_device())
    summary = OUT / "summary"
    summary.mkdir(parents=True, exist_ok=True)
    table_path = summary / f"{MODEL}_mixed_4_8.csv"
    if args.check:
        sweep.check()
    elif args.test:
        test_stage(sweep, pd.read_csv(table_path), args.rest)
    else:
        table = sweep.run(args.n, args.rest)
        table.to_csv(table_path, index=False)
        front = pareto(table)
        print(f"\n조합 {len(table)}개 완료. rank Pareto 후보 {len(front)}개 (잠정, test 평가 전)")
        print(front[["combo", "bits", "n8", "bytes", "acc_rank"]].round(2).to_string(index=False))
    sweep.q.remove()


if __name__ == "__main__":
    main()
