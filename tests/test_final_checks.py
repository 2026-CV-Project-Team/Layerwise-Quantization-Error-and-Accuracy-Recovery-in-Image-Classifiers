"""최종 보고서 보강 실험(12-18)에서 새로 만든 도구의 테스트. 가중치를 내려받지 않고 무작위 초기화 모델로 확인한다."""
import unittest

import numpy as np
import torch

from src.exp_error_direction import split_dc
from src.exp_vit_robust import InnerQuant
from src.imagenet_models import load_model
from src.quant.units import UnitQuantizer
from src.stats_ci import acc_interval, paired_diff


class TestPairedDiff(unittest.TestCase):
    def test_same_arrays_give_zero(self):
        a = np.random.default_rng(0).random(2000) < 0.7
        d, lo, hi = paired_diff(a, a, n_boot=500)
        self.assertEqual((d, lo, hi), (0.0, 0.0, 0.0))

    def test_paired_is_tighter_than_single(self):
        # b는 a에서 50장만 틀리게 바꾼 것: 차이는 작고, 짝지은 구간은 정확도 하나의 구간보다 훨씬 좁아야 한다
        rng = np.random.default_rng(0)
        a = rng.random(10_000) < 0.7
        b = a.copy()
        b[np.flatnonzero(a)[:50]] = False
        d, lo, hi = paired_diff(a, b, n_boot=2000)
        self.assertAlmostEqual(d, 0.5, places=6)
        self.assertTrue(lo > 0 and hi - lo < 0.4)
        _, lo1, hi1 = acc_interval(a, n_boot=2000)
        self.assertGreater(hi1 - lo1, 1.5)  # 10,000장 정확도 하나는 ±0.9%p쯤


class TestMobileNetUnits(unittest.TestCase):
    def test_all_params_covered_and_same_output(self):
        from torchvision.models import mobilenet_v3_small

        torch.manual_seed(0)
        plain = mobilenet_v3_small().eval()
        for m in plain.modules():  # BN 통계가 기본값(평균 0, 분산 1)이면 folding 검사가 약해서 흔들어 둔다
            if isinstance(m, torch.nn.BatchNorm2d):
                m.running_mean.normal_(0, 0.1)
                m.running_var.uniform_(0.5, 1.5)
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            want = plain(x)
        from src.imagenet_models import fold_mobilenet, mobilenet_units

        folded = fold_mobilenet(plain)
        units = mobilenet_units(folded)
        self.assertEqual(len(units), 14)
        counted = sum(m.weight.numel() + (m.bias.numel() if m.bias is not None else 0) for u in units for m in u.weights)
        self.assertEqual(counted, sum(p.numel() for p in folded.parameters()))
        with torch.no_grad():
            self.assertTrue(torch.allclose(folded(x), want, atol=1e-4))

    def test_quantizer_off_keeps_output(self):
        model, units = load_model("mobilenet_v3_small", pretrained=False)
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            want = model(x)
            q = UnitQuantizer(model, units)
            q.calibrate([x])
            off = [None] * len(units)
            q.apply(off, off)
            self.assertTrue(torch.equal(model(x), want))
            q.apply([8] * len(units), [8] * len(units))
            self.assertFalse(torch.equal(model(x), want))
            q.remove()


class TestInnerQuant(unittest.TestCase):
    def test_off_is_identity_and_on_changes(self):
        torch.manual_seed(0)
        model, _ = load_model("deit_tiny", pretrained=False)
        x = torch.randn(2, 3, 224, 224)
        iq = InnerQuant(model)
        self.assertEqual(len(iq.mods), 12 * 4 + 1)
        with torch.no_grad():
            want = model(x)
            iq.observe = True
            model(x)
            iq.observe = False
            self.assertTrue(torch.equal(model(x), want))  # 범위만 모으고 끈 상태
            outs = {}
            for variant in ("tensor_minmax", "channel_minmax", "clsch2_minmax"):
                iq.set(variant, 8)
                outs[variant] = model(x)
                self.assertFalse(torch.equal(outs[variant], want))
                # 8비트면 FP32와 크게 다르지 않아야 한다(범위가 엉뚱하면 여기서 걸린다)
                self.assertLess(float((outs[variant] - want).norm() / want.norm()), 0.5)
            iq.set(None, None)
            self.assertTrue(torch.equal(model(x), want))
        iq.remove()

    def test_cls_gets_its_own_range(self):
        model, _ = load_model("deit_tiny", pretrained=False)
        iq = InnerQuant(model)
        x = torch.randn(3, 197, 192)
        x[:, 0] *= 0.01  # cls 토큰만 값이 작다
        iq._update(0, x)
        for i in range(1, len(iq.mods)):
            iq.stat[i] = iq.stat[0] if i < len(iq.mods) - 1 else {"all": iq.stat[0]["all"]}
        iq.set("clsch2_minmax", 4)
        scale = iq.params[0][0]
        self.assertEqual(tuple(scale.shape), (197, 192))
        self.assertLess(float(scale[0].mean()), float(scale[1].mean()) * 0.1)
        iq.remove()


class TestSplitDc(unittest.TestCase):
    def test_parts_add_up_and_are_orthogonal(self):
        v = torch.randn(4, 8, 5, 5)
        dc, ac = split_dc(v)
        self.assertTrue(torch.allclose(dc + ac, v, atol=1e-6))
        self.assertLess(float((dc * ac).sum().abs()), 1e-3)
        self.assertLess(float(ac.mean(dim=(2, 3)).abs().max()), 1e-6)


if __name__ == "__main__":
    unittest.main()
