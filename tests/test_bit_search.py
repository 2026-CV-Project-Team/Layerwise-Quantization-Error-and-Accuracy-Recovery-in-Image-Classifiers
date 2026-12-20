import itertools
import unittest

import torch

from src.bit_search import tree_eval
from src.exp_deit_mixed48 import combo_of, reduced_combos
from src.exp_imagenet_mixed48 import bits_of
from src.exp_resnet_bits4568 import LEVELS, monotone


class ToyChain:
    """단위 3개짜리 장난감 모델. 단위 i는 입력에 (비트에 따라 다른 값)을 곱하고 i를 더한다."""

    def __init__(self):
        self.bits = [None, None, None]
        self.calls = 0  # 단위 계산 횟수(앞쪽 계산을 같이 쓰는지 확인용)
        self.stages = [self.stage(i) for i in range(3)]

    def stage(self, i):
        def fn(h):
            self.calls += 1
            return h * (1 + self.bits[i] / 10) + i

        return fn

    def set_unit(self, i, bit):
        self.bits[i] = bit

    def plain(self, x, bits):
        for i, b in enumerate(bits):
            x = x * (1 + b / 10) + i
        return x


class TreeEvalTest(unittest.TestCase):
    def test_same_as_plain(self):
        # 조합을 한꺼번에 평가한 logit이 하나씩 따로 계산한 것과 같아야 한다
        torch.manual_seed(0)
        x, label = torch.randn(6, 5), torch.randint(0, 5, (6,))
        configs = sorted(itertools.product((4, 8), repeat=3))
        toy = ToyChain()
        correct, _, _, logits = tree_eval(None, toy.stages, configs, x, x.clone(), label, toy.set_unit, keep_logits=True)
        for k, c in enumerate(configs):
            want = toy.plain(x, c)
            self.assertTrue(torch.allclose(logits[k], want))
            self.assertEqual(int(correct[k]), int((want.argmax(1) == label).sum()))
        # 전수 8개를 따로 돌리면 단위 계산이 24번인데 앞쪽을 같이 쓰면 2 + 4 + 8 = 14번
        self.assertEqual(toy.calls, 14)

    def test_partial_list(self):
        # 전수가 아닌 목록(앞부분이 같은 조합이 섞여 있음)에서도 조합마다 맞는 값이 나와야 한다
        x, label = torch.ones(2, 3), torch.zeros(2, dtype=torch.long)
        configs = sorted([(4, 5, 6), (4, 5, 8), (8, 5, 6), (6, 6, 6)])
        toy = ToyChain()
        _, _, _, logits = tree_eval(None, toy.stages, configs, x, x.clone(), label, toy.set_unit, keep_logits=True)
        for k, c in enumerate(configs):
            self.assertTrue(torch.allclose(logits[k], toy.plain(x, c)))


class ComboTest(unittest.TestCase):
    def test_monotone(self):
        front = monotone(10, list(range(10)))
        self.assertEqual(len(front), 286)  # C(13, 3)
        self.assertEqual(len(set(front)), 286)
        for bits in front:
            self.assertTrue(all(a >= b for a, b in zip(bits, bits[1:])))
            self.assertTrue(set(bits) <= set(LEVELS))
        back = monotone(10, list(range(10))[::-1])
        self.assertTrue(all(a <= b for bits in back for a, b in zip(bits, bits[1:])))

    def test_reduced(self):
        combos = reduced_combos(14)
        self.assertEqual(len(combos), 212)  # 계획서 2.2절: n8 ≤ 2 또는 n8 ≥ 12
        for c in combos:
            n8 = sum(b == 8 for b in bits_of(c, 14))
            self.assertTrue(n8 <= 2 or n8 >= 12)
            self.assertEqual(combo_of(bits_of(c, 14)), c)


if __name__ == "__main__":
    unittest.main()
