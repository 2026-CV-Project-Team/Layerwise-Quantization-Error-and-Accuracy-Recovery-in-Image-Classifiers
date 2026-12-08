"""단위별 비트 조합을 여러 개 한꺼번에 평가하는 공용 도구 (ResNet-18, DeiT-Tiny).

왜 만들었나
- exp_imagenet_mixed48은 ResNet-18에서 4·8비트 조합 1,024개를 전부 돌렸다. 기말 실험에서는
  (1) DeiT-Tiny에서도 같은 전수 비교를 하고 (2) ResNet-18에서 5·6비트까지 섞은 조합을 비교해야 한다.
- 둘 다 "조합 목록을 주면 조합마다 정확도와 최종 출력 오차를 돌려주는" 같은 계산이 필요해서 여기에 모았다.

빠르게 돌리는 방법 (exp_imagenet_mixed48과 같은 생각을 조합 목록으로 넓힌 것)
- 두 모델 모두 단위가 한 줄로 이어져 있다(앞 단위의 출력이 다음 단위의 입력). 그래서 앞쪽 단위의 비트가 같은
  조합들은 앞쪽 계산 결과를 같이 쓸 수 있다.
- 조합 목록을 사전순으로 정렬하면 앞부분이 같은 조합끼리 붙어 있게 된다. 단위 0부터 깊이 우선으로 내려가면서
  "지금 단위의 비트가 같은 묶음"마다 그 단위를 한 번만 계산한다.
- 결과는 조합을 하나씩 따로 돌린 것과 같아야 한다. 실험 스크립트의 --check에서 logit을 직접 비교한다.

W와 A를 따로 고르는 방식 (mode)
- "tied":   단위의 W와 A를 같은 비트로 (ResNet-18 전수 비교와 같은 정의)
- "weight": W만 조합의 비트로 바꾸고 A는 전 단위 fixed 비트로 고정
- "act":    A만 조합의 비트로 바꾸고 W는 전 단위 fixed 비트로 고정
  DeiT-Tiny는 가중치보다 활성값 쪽이 훨씬 약해서(W4A32 67.1%, W32A4 0.1%) 둘을 나눠 봐야 한다.
  저장 용량(모델 파일)은 가중치 비트로만 정해지므로 "weight" 방식이 같은 용량 비교에 맞는다.

잠정 가정 (팀 확인 필요)
- 저장 바이트는 exp_imagenet_mixed48.storage_bytes(계획서 4절 규칙)를 그대로 쓴다.
  DeiT-Tiny는 단위에 들어 있지 않은 파라미터(cls 토큰, 위치 임베딩, LayerNorm)가 있어서 이것들은 FP32(4바이트)로 더한다.
  cls 토큰 범위를 따로 두면 scale·zero-point가 블록마다 한 쌍 더 생기는데(8바이트) 이것도 메타데이터에 더한다.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .exp_imagenet_mixed48 import storage_bytes
from .imagenet_data import load_split, set_calib_seed, to_input
from .imagenet_models import load_model
from .quant.units import UnitQuantizer

BATCH = 250
MODES = ("tied", "weight", "act")


def stage_fns(name: str, model) -> list:
    """단위 하나를 계산하는 함수 목록. 차례로 부르면 model(x)와 같다.

    각 함수 안에서 단위의 출력 모듈을 호출하므로 UnitQuantizer가 걸어 둔 hook이 그대로 동작한다.
    """
    if name == "resnet18":
        def stem(x):
            return model.maxpool(model.relu(model.bn1(model.conv1(x))))

        def fc(x):
            return model.fc(torch.flatten(model.avgpool(x), 1))

        blocks = [block for layer in (model.layer1, model.layer2, model.layer3, model.layer4) for block in layer]
        return [stem, *blocks, fc]
    if name == "deit_tiny":
        # timm VisionTransformer.forward_features / forward_head를 단위 경계에서 자른 것
        def embed(x):
            # patch_embed 출력(hook 위치)에 cls 토큰과 위치 임베딩을 붙이는 것까지가 첫 단위 뒤의 계산
            return model.norm_pre(model.patch_drop(model._pos_embed(model.patch_embed(x))))

        def head(x):
            return model.forward_head(model.norm(x))

        return [embed, *model.blocks, head]
    raise ValueError(f"모르는 모델: {name}")


def tree_eval(q: UnitQuantizer, stages: list, configs: list[tuple], batch, ref, label, set_unit, keep_logits=False):
    """배치 하나에서 조합 목록을 깊이 우선으로 평가한다.

    configs는 사전순으로 정렬되어 있고 중복이 없어야 한다(Chain.evaluate가 맞춰서 넘긴다).
    돌려주는 값: (정답 수, 최종 출력 NMSE 합, KL 합) 각 (조합 수,) 텐서와, keep_logits면 조합별 logit.
    """
    n, device = len(stages), ref.device
    correct = torch.zeros(len(configs), device=device)
    nmse = torch.zeros(len(configs), device=device)
    kl = torch.zeros(len(configs), device=device)
    logits = {} if keep_logits else None
    ref_norm = ref.pow(2).sum(1).clamp(min=1e-12)
    log_p = F.log_softmax(ref, 1)
    p = log_p.exp()

    def go(depth: int, h, lo: int, hi: int) -> None:
        if depth == n:  # 잎: 조합 하나의 logit (중복이 없으므로 lo 하나뿐)
            correct[lo] = (h.argmax(1) == label).sum()
            nmse[lo] = ((ref - h).pow(2).sum(1) / ref_norm).sum()
            kl[lo] = (p * (log_p - F.log_softmax(h, 1))).sum()
            if keep_logits:
                logits[lo] = h.float().cpu()
            return
        i = lo
        while i < hi:  # 이 단위의 비트가 같은 조합들을 한 묶음으로
            bit, j = configs[i][depth], i
            while j < hi and configs[j][depth] == bit:
                j += 1
            set_unit(depth, bit)  # 더 깊은 단위는 내려가면서 다시 설정되므로 여기서는 이 단위만 바꾼다
            go(depth + 1, stages[depth](h), i, j)
            i = j

    go(0, batch, 0, len(configs))
    return correct.cpu(), nmse.cpu(), kl.cpu(), logits


class Chain:
    """모델 하나를 보정해 두고 조합 목록을 평가한다.

    variant는 활성값 범위 방식이다. "tensor_minmax"가 기본 규칙(단위 출력 전체에 범위 하나)이고,
    DeiT-Tiny는 exp_deit_cls의 방식 이름(cls_mixed, cls_mixed+c8 등)을 그대로 쓸 수 있다.
    """

    def __init__(self, name: str, device, calib_seed: int = 0, variant: str = "tensor_minmax",
                 mode: str = "tied", fixed: int = 8) -> None:
        assert mode in MODES, mode
        self.name, self.device, self.variant, self.mode, self.fixed = name, device, variant, mode, fixed
        set_calib_seed(calib_seed)
        self.model, self.units = load_model(name)
        self.model.to(device)
        self.q = UnitQuantizer(self.model, self.units)
        self.n = len(self.units)
        self.off = [None] * self.n
        self.stages = stage_fns(name, self.model)
        calib_x, _ = load_split(name, "calib")

        def batches():
            return (to_input(calib_x[i : i + 256], device) for i in range(0, len(calib_x), 256))

        self.extra_ranges = 0  # 블록마다 추가로 저장해야 하는 범위 수(cls 토큰 범위를 따로 두면 1)
        if variant == "tensor_minmax":
            self.q.calibrate(batches())
        else:
            # exp_deit_cls.run과 같은 순서로 범위를 만든다(같은 순서라야 그쪽 결과와 숫자가 맞는다)
            from .exp_deit_cls import give_cls_bits, parse
            from .exp_deit_tokens import PCT, collect, ranges

            assert name == "deit_tiny", "토큰별 범위 방식은 DeiT-Tiny에서만 쓴다"
            base, cls_bit = parse(variant)
            tensor_ranges = {"p99.99": self.q.calibrate_percentile(batches(), PCT), "minmax": self.q.calibrate(batches())}
            unit_ranges = ranges(base, collect(self.model, self.units, batches()), tensor_ranges)
            self.q.set_ranges(unit_ranges)
            if cls_bit:
                give_cls_bits(self.q, unit_ranges, cls_bit)
            self.extra_ranges = 1 if base.startswith("cls_") else 0
        # 단위에 들어 있지 않은 파라미터(DeiT의 cls 토큰, 위치 임베딩, LayerNorm)는 FP32로 저장한다고 본다
        counted = sum(m.weight.numel() + (m.bias.numel() if m.bias is not None else 0) for u in self.units for m in u.weights)
        self.rest_bytes = (sum(p.numel() for p in self.model.parameters()) - counted) * 4
        assert self.rest_bytes >= 0

    # ---- 비트 설정 ----
    def set_unit(self, i: int, bit: int) -> None:
        """단위 i 하나만 바꾼다. mode에 따라 W, A 중 조합이 정하는 쪽만 bit가 되고 다른 쪽은 fixed."""
        w_bit = self.fixed if self.mode == "act" else bit
        a_bit = self.fixed if self.mode == "weight" else bit
        for module, w in zip(self.units[i].weights, self.q.w_table[w_bit][i]):
            module.weight.copy_(w)
        self.q.a_q[i] = self.q.a_table[a_bit][i]

    def wa_bits(self, bits) -> tuple[list, list]:
        """조합 하나를 (단위별 W 비트, 단위별 A 비트)로 풀어 쓴다."""
        bits = list(bits)
        w = [self.fixed] * self.n if self.mode == "act" else bits
        a = [self.fixed] * self.n if self.mode == "weight" else bits
        return w, a

    def bytes_of(self, bits) -> int:
        """추정 모델 저장 바이트. 가중치 비트로 정해지고 활성값 비트는 저장 용량에 들어가지 않는다."""
        w, _ = self.wa_bits(bits)
        param, meta = storage_bytes(self.units, w)
        extra = 8 * self.extra_ranges * sum(u.name.startswith("block") for u in self.units)
        return param + meta + self.rest_bytes + extra

    def fp32_bytes(self) -> int:
        return sum(storage_bytes(self.units, self.off)) + self.rest_bytes

    # ---- 평가 ----
    @torch.no_grad()
    def reference(self, batch):
        self.q.apply(self.off, self.off)
        return self.model(batch)

    @torch.no_grad()
    def plain_logits(self, x, bits) -> torch.Tensor:
        """보통 방식: 조합 하나를 모델 전체 순전파로 평가. bits가 None이면 FP32."""
        if bits is None:
            self.q.apply(self.off, self.off)
        else:
            self.q.apply(*self.wa_bits(bits))
        return torch.cat([self.model(to_input(x[i : i + BATCH], self.device)).float().cpu() for i in range(0, len(x), BATCH)])

    @torch.no_grad()
    def evaluate(self, configs: list, x, y, state_path: Path | None = None, rest: float = 0, tag: str = "",
                 batch_size: int = BATCH) -> dict:
        """조합 목록을 x, y로 평가. {조합(튜플): (정확도 %, 최종 출력 NMSE, KL)}.

        state_path를 주면 배치가 끝날 때마다 합계를 저장하고, 다시 실행하면 끝낸 배치 다음부터 이어서 한다.
        조합이 많으면 배치 하나가 10분 넘게 걸리므로, batch_size를 줄이면 저장과 쉬는 시간이 더 자주 들어간다.
        """
        order = sorted(set(tuple(int(b) for b in c) for c in configs))
        done, sums = 0, np.zeros((3, len(order)))
        if state_path is not None and state_path.exists():
            saved = np.load(state_path)
            # 조합 목록이나 장수가 바뀌었으면 처음부터 (개수만 같고 내용이 다른 경우도 걸러내려고 목록 자체를 비교)
            if "configs" in saved.files and int(saved["n"]) == len(x) and np.array_equal(saved["configs"], np.array(order)):
                done, sums = int(saved["done"]), saved["sums"]
                print(f"{tag} 이어서 실행: {done}/{len(x)}장까지 끝남", flush=True)
        t0 = time.time()
        for start in range(done, len(x), batch_size):
            batch = to_input(x[start : start + batch_size], self.device)
            ref = self.reference(batch)
            label = y[start : start + batch_size].to(self.device)
            correct, nmse, kl, _ = tree_eval(self.q, self.stages, order, batch, ref, label, self.set_unit)
            sums += np.stack([correct.numpy(), nmse.numpy(), kl.numpy()])
            done = min(start + batch_size, len(x))
            if state_path is not None:
                state_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(state_path, done=done, sums=sums, n=len(x), configs=np.array(order))
            print(f"{tag} {done}/{len(x)}장  조합 {len(order)}개  {time.time() - t0:.0f}s  "
                  f"정확도 범위 {sums[0].min() / done * 100:.2f}~{sums[0].max() / done * 100:.2f}%", flush=True)
            if rest:
                time.sleep(rest)  # 발열 관리용 쉬는 시간
        self.q.apply(self.off, self.off)
        return {c: (sums[0, k] / len(x) * 100, sums[1, k] / len(x), sums[2, k] / len(x)) for k, c in enumerate(order)}

    @torch.no_grad()
    def check(self, configs: list, n_images: int = 100) -> float:
        """빠른 방식과 보통 방식의 logit이 같은지 조합 몇 개로 확인. 가장 큰 차이를 돌려준다."""
        x, y = load_split(self.name, "rank")
        x, y = x[:n_images], y[:n_images]
        order = sorted(set(tuple(c) for c in configs))
        batch = to_input(x, self.device)
        _, _, _, logits = tree_eval(self.q, self.stages, order, batch, self.reference(batch), y.to(self.device),
                                    self.set_unit, keep_logits=True)
        worst = 0.0
        for k, c in enumerate(order):
            plain = self.plain_logits(x, c)
            diff = float((plain - logits[k]).abs().max())
            same = float((plain.argmax(1) == logits[k].argmax(1)).float().mean() * 100)
            worst = max(worst, diff)
            print(f"[{' '.join(map(str, c))}] logit 최대 차이 {diff:.2e}, 예측 일치 {same:.0f}%", flush=True)
        print(f"전체 최대 차이 {worst:.2e} (logit 크기는 10 안팎)", flush=True)
        self.q.apply(self.off, self.off)
        return worst
