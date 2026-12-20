"""ImageNet-1K 사전학습 모델 로드 + 양자화 단위 정의.

모델(이하형 문서 11-10 확정)
- ResNet-18: torchvision, IMAGENET1K_V1 가중치
- DeiT-Tiny: timm `deit_tiny_patch16_224`
- 재학습 없이 사전학습 가중치를 그대로 사용한다.

단위(복원·교체 실험의 단위, 문서 확정)
- ResNet-18: Stem, BasicBlock 8개, FC  -> 10개
- DeiT-Tiny: Patch Embed, Block 12개, Head -> 14개
- 첫·마지막 단위도 다른 단위와 같은 비트 조건을 적용한다(8비트 고정 없음).

잠정 가정(문서에 규정 없음, 팀 확인 필요)
- Stem의 출력은 MaxPool 뒤로 본다(6-Conv의 "MaxPool이 있으면 MaxPool 뒤" 규칙을 따름).
- FC/Head는 가중치만 양자화하고 출력(logit)은 양자화하지 않는다.
  logit을 4비트(16단계)로 자르면 여러 클래스가 같은 값이 되어 순위가 무너지는데,
  이는 층의 민감도라기보다 출력 표현의 문제라서 기본값에서 뺐다. quant_logits=True로 켤 수 있다.
- DeiT의 Patch Embed 출력은 projection 직후(cls token, 위치 임베딩을 더하기 전)로 본다.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

from .quant.units import Unit

MODELS = ("resnet18", "deit_tiny")

# 두 모델 모두 ImageNet 표준 정규화를 쓴다. 입력 이미지는 양자화 대상이 아니다.
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

# cls 토큰 실험을 다른 ViT로 넓힐 때 쓰는 체크포인트 (12-09 추가, timm 이름).
# 전부 patch 16, 입력 224, 블록 12개, cls 토큰 1개라서 단위 정의(Patch Embed, Block 12개, Head)를 DeiT-Tiny와 똑같이 쓴다.
# 전처리(짧은 변 248 bicubic -> 가운데 224)도 DeiT-Tiny와 같아서 전처리해 둔 이미지 배열을 같이 쓴다.
# - deit_small:       DeiT-Tiny와 같은 학습법, 폭만 192 -> 384
# - vit_tiny_augreg:  DeiT-Tiny와 같은 크기, 학습법이 다름(ImageNet-21k 사전학습 후 1k 미세조정)
# - vit_small_augreg: 위와 같은 학습법, 폭 384
# - deit3_small:      DeiT III 학습법(LayerScale 있음)
VITS = {
    "deit_tiny": "deit_tiny_patch16_224.fb_in1k",
    "deit_small": "deit_small_patch16_224.fb_in1k",
    "vit_tiny_augreg": "vit_tiny_patch16_224.augreg_in21k_ft_in1k",
    "vit_small_augreg": "vit_small_patch16_224.augreg_in21k_ft_in1k",
    "deit3_small": "deit3_small_patch16_224.fb_in1k",
}


def match_norm(model: nn.Module) -> None:
    """체크포인트가 기대하는 정규화가 ImageNet 표준과 다르면 모델 입구에서 바꿔 준다.

    데이터 쪽(to_input)은 항상 ImageNet 표준 평균·표준편차로 정규화한 값을 준다.
    AugReg 체크포인트는 평균 0.5, 표준편차 0.5로 학습했으므로 입력을 되돌렸다가 다시 정규화한다.
    데이터 코드를 모델마다 가르지 않으려고 모델 쪽 hook으로 처리했다.
    """
    cfg = model.pretrained_cfg
    mean, std = tuple(cfg.get("mean", MEAN)), tuple(cfg.get("std", STD))
    if mean == MEAN and std == STD:
        return

    def fn(_module, args):
        x = args[0]
        old_mean, old_std = x.new_tensor(MEAN).view(1, 3, 1, 1), x.new_tensor(STD).view(1, 3, 1, 1)
        new_mean, new_std = x.new_tensor(mean).view(1, 3, 1, 1), x.new_tensor(std).view(1, 3, 1, 1)
        return ((x * old_std + old_mean - new_mean) / new_std,) + tuple(args[1:])

    model.register_forward_pre_hook(fn)


def fold_resnet(model: nn.Module) -> nn.Module:
    """ResNet의 모든 Conv-BN 쌍을 합친다(6-Conv와 같은 순서: folding 후 보정·양자화).

    BN은 추론 때 채널별 곱셈·덧셈이라 바로 앞 Conv의 가중치와 bias에 미리 합칠 수 있다.
    합친 뒤 BN 자리는 Identity로 바꿔 순전파 코드는 그대로 둔다.
    """
    model.eval()
    model.conv1, model.bn1 = fuse_conv_bn_eval(model.conv1, model.bn1), nn.Identity()
    for layer in (model.layer1, model.layer2, model.layer3, model.layer4):
        for block in layer:
            block.conv1, block.bn1 = fuse_conv_bn_eval(block.conv1, block.bn1), nn.Identity()
            block.conv2, block.bn2 = fuse_conv_bn_eval(block.conv2, block.bn2), nn.Identity()
            if block.downsample is not None:
                # downsample = [1x1 Conv, BN]. 합친 Conv 하나만 남긴다
                block.downsample = nn.Sequential(fuse_conv_bn_eval(block.downsample[0], block.downsample[1]))
    return model


def resnet18_units(model: nn.Module, quant_logits: bool = False) -> list[Unit]:
    units = [Unit("stem", model.maxpool, [model.conv1])]
    for li, layer in enumerate((model.layer1, model.layer2, model.layer3, model.layer4), start=1):
        for bi, block in enumerate(layer):
            convs = [block.conv1, block.conv2]
            if block.downsample is not None:
                convs.append(block.downsample[0])  # shortcut의 1x1 Conv도 같은 블록에 포함
            # 블록 출력 = shortcut을 더한 뒤 ReLU까지 지난 값(BasicBlock의 forward 출력)
            units.append(Unit(f"layer{li}.{bi}", block, convs))
    units.append(Unit("fc", model.fc, [model.fc], quant_act=quant_logits))
    return units


def deit_units(model: nn.Module, quant_logits: bool = False) -> list[Unit]:
    units = [Unit("patch_embed", model.patch_embed, [model.patch_embed.proj])]
    for i, block in enumerate(model.blocks):
        # attention의 qkv·proj, MLP의 fc1·fc2. LayerNorm에는 양자화할 가중치 행렬이 없다
        linears = [block.attn.qkv, block.attn.proj, block.mlp.fc1, block.mlp.fc2]
        units.append(Unit(f"block{i}", block, linears))
    units.append(Unit("head", model.head, [model.head], quant_act=quant_logits))
    return units


def fold_mobilenet(model: nn.Module) -> nn.Module:
    """MobileNetV3의 Conv-BN 쌍을 전부 합친다. torchvision은 [Conv, BN, (활성 함수)] 묶음(Conv2dNormActivation)으로 되어 있다."""
    model.eval()
    for seq in model.modules():
        if isinstance(seq, nn.Sequential) and len(seq) >= 2 and isinstance(seq[0], nn.Conv2d) and isinstance(seq[1], nn.BatchNorm2d):
            seq[0], seq[1] = fuse_conv_bn_eval(seq[0], seq[1]), nn.Identity()
    return model


def mobilenet_units(model: nn.Module, quant_logits: bool = False) -> list[Unit]:
    """MobileNetV3-Small의 단위 14개: stem, InvertedResidual 11개, 마지막 1x1 Conv, 분류기.

    ResNet-18과 같은 규칙이다. 블록 하나가 단위 하나이고, 블록 안의 모든 Conv(SE의 1x1 Conv 포함) 가중치와
    블록 출력(shortcut이 있으면 더한 뒤)을 양자화한다. 블록 출력에는 활성 함수가 없어서 음수도 나온다(비대칭 범위로 처리).
    분류기는 Linear 2개를 한 단위로 묶고 출력(logit)은 양자화하지 않는다.
    """
    feats = model.features
    units = [Unit("stem", feats[0], [feats[0][0]])]
    for i in range(1, len(feats) - 1):
        convs = [m for m in feats[i].modules() if isinstance(m, nn.Conv2d)]
        units.append(Unit(f"block{i}", feats[i], convs))
    units.append(Unit("last_conv", feats[-1], [feats[-1][0]]))
    linears = [m for m in model.classifier if isinstance(m, nn.Linear)]
    units.append(Unit("classifier", model.classifier, linears, quant_act=quant_logits))
    return units


def load_model(name: str, pretrained: bool = True, quant_logits: bool = False) -> tuple[nn.Module, list[Unit]]:
    """(추론 전용 모델, 단위 목록). pretrained=False는 테스트용(가중치를 내려받지 않음)."""
    if name == "resnet18":
        from torchvision.models import ResNet18_Weights, resnet18

        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        model = fold_resnet(model)
        units = resnet18_units(model, quant_logits)
    elif name == "mobilenet_v3_small":
        # 최종 보고서 보강(12-18): "앞쪽 단위가 민감하다"가 ResNet-18 한 모델만의 결과인지 보려고 추가한 두 번째 CNN
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

        model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
        model = fold_mobilenet(model)
        units = mobilenet_units(model, quant_logits)
    elif name in VITS:
        import timm

        model = timm.create_model(VITS[name], pretrained=pretrained).eval()
        match_norm(model)
        units = deit_units(model, quant_logits)
    else:
        raise ValueError(f"모르는 모델: {name} (가능: {MODELS + ('mobilenet_v3_small',) + tuple(VITS)})")
    for p in model.parameters():
        p.requires_grad_(False)  # PTQ라 학습하지 않는다
    return model, units


def unit_param_counts(units: list[Unit]) -> list[int]:
    """단위별 가중치 수. Weight Bit Cost(B = Σ N_i · b_i) 계산에 쓴다."""
    return [sum(w.numel() for w in u.fp) if u.fp else sum(m.weight.numel() for m in u.weights) for u in units]
