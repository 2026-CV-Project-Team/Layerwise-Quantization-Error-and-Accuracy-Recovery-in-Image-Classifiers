# 패치 토큰을 양자화했을 때 CLS 위치 정책의 모델·데이터셋 간 검증

## 질문과 실험 조건

AugReg ViT-Tiny에서 196개 패치 토큰을 양자화해도 CLS 뒤쪽 블록을 보호하면 정확도가 회복되고, 특정 채널 번호의 영향은 모델별로 달랐다. 이를 다른 ViT 체크포인트와 CIFAR 분류 모델에서 직접 확인했다. **이 실험은 각 블록 출력의 패치 토큰 196개와 CLS 토큰 1개를 모의 양자화한다.** 가중치와 patch embedding 출력은 FP32이고, 패치 토큰은 모든 정책에서 A6이다. CLS 블록 출력은 기본 A4이며 정책에 따라 선택 부분만 A8로 둔다. 패치와 CLS는 같은 블록·채널의 FP32 보정 min-max 눈금을 공유한다. 재학습 없는 양자화이고, 실행 텐서는 실제로 FP32다.

- ImageNet: 독립적인 DeiT-Tiny, AugReg-Small, DeiT-Small 체크포인트. 기존 train 2,048장의 보정 눈금을 재사용했다. DeiT-Tiny는 별도 test 10,000장, Small 모델은 test 앞 5,000장을 평가했다.
- CIFAR-10·100: 동일한 AugReg-Tiny ImageNet 체크포인트에서 각각 1 epoch 미세조정한 모델. 각 데이터셋의 train 2,048장으로 채널별 눈금을 새로 보정하고, 공식 test 10,000장을 평가했다. 두 CIFAR 모델은 **독립적으로 처음부터 학습한 모델이 아니다.**
- 독립 모델·데이터셋 교차 대조: `deit_tiny_patch16_224`를 같은 CIFAR-10 학습·보정 분할과 1 epoch 조건으로 미세조정했다. 학습 seed `20261216`, 백본 학습률 `2e-5`, 헤드 학습률 `5e-4`, 입력은 32×32를 224×224로 키우고 `(x−0.5)/0.5`로 정규화했다. 검증 정확도 94.73%, 공식 test FP32 94.62%였다. DeiT-Tiny는 AugReg와 다른 사전학습 체크포인트지만, CIFAR 미세조정 seed는 한 개다.
- 같은 비트 예산의 앞 6블록 A8과 뒤 6블록 A8을 비교했다. CLS 전체 A4와 전체 A8도 측정했다. 특정 채널 정책은 같은 블록에 같은 수의 A8 값을 배분한 대조와 비교했다.

## 패치 A6에서 CLS 블록 정책

| 모델·데이터셋 | CLS 전체 A4 | 앞 6블록 A8 | 뒤 6블록 A8 | CLS 전체 A8 | FP32 |
|---|---:|---:|---:|---:|---:|
| AugReg-Tiny · ImageNet | 10.44% | 10.38% | **73.89%** | 74.32% | 75.19% |
| DeiT-Tiny · ImageNet | 65.56% | 66.50% | **70.93%** | 71.89% | 71.91% |
| AugReg-Small · ImageNet | 76.00% | 70.58% | **81.56%** | 81.34% | 81.62% |
| DeiT-Small · ImageNet | 74.62% | 75.46% | **78.70%** | 78.88% | 79.14% |
| AugReg-Tiny · CIFAR-10 | 63.08% | 61.99% | **96.36%** | 96.54% | 96.72% |
| AugReg-Tiny · CIFAR-100 | 31.98% | 31.76% | **82.71%** | 83.26% | 83.38% |
| DeiT-Tiny · CIFAR-10 | 92.92% | 93.23% | **94.31%** | 94.54% | 94.62% |

이 일곱 평가에서 **뒤 6블록 A8은 같은 예산의 앞 6블록 A8보다 높다.** 짝지은 정확도 차이는 ImageNet DeiT-Tiny **+4.43%p**(근사 95% 구간 +3.76~+5.10), AugReg-Small **+10.98%p**(+9.90~+12.06), DeiT-Small **+3.24%p**(+2.38~+4.10), AugReg CIFAR-10 **+34.37%p**(+33.40~+35.34), AugReg CIFAR-100 **+50.95%p**(+49.90~+52.00), DeiT CIFAR-10 **+1.08%p**(+0.74~+1.42)다. ImageNet AugReg-Tiny의 같은 비교는 [이전 검증](../augreg_patch_cls_factorial/group_test10k/paired_with_reference.csv)에서 **+63.51%p**였다.

뒤 6블록 정책은 CLS 전체 A8보다 DeiT-Tiny에서 0.96%p, DeiT-Small에서 0.18%p, CIFAR-10에서 0.18%p, CIFAR-100에서 0.55%p 낮았다. AugReg-Small에서는 오히려 0.22%p 높았지만 짝지은 근사 95% 구간이 0을 포함한다. 즉 **전체 CLS를 A8로 두어야만 정확도가 회복되는 것은 아니지만, 뒤 6블록 정책이 모든 모델에서 정확히 동등하다고 검증된 것도 아니다.** 뒤 6블록 정책의 CLS 출력 이상적 packed 저장량은 전체 A8보다 25% 적다. 패치 출력까지 합치면 이 차이의 비중은 작다.

![모델과 데이터셋별 CLS 정책 정확도](summary/cross_model_policy_accuracy.png)

## 채널 번호는 그대로 옮겨지지 않음

| 모델·데이터셋 | CLS 전체 A4 | 선택 채널 A8 | 같은 위치의 대조 채널 A8 |
|---|---:|---:|---:|
| AugReg-Tiny · ImageNet | 10.44% | 채널 41: **57.20%** | 채널 34: 10.98% |
| DeiT-Tiny · ImageNet | 65.56% | 채널 41: 65.73% | 채널 34: 65.55% |
| AugReg-Small · ImageNet | 76.00% | 채널 202: **78.28%** | 채널 41: 75.66% |
| DeiT-Small · ImageNet | 74.62% | 채널 256: 74.92% | 채널 41: 75.02% |
| AugReg-Tiny · CIFAR-10 | 63.08% | 채널 41: **93.40%** | 채널 34: 64.86% |
| AugReg-Tiny · CIFAR-100 | 31.98% | 채널 41: **72.71%** | 채널 34: 33.85% |
| DeiT-Tiny · CIFAR-10 | 92.92% | 채널 41: 93.13% | 채널 34: 93.11% |

ImageNet DeiT-Tiny에서 채널 41 네 위치 A8과 전체 A4의 차이는 **+0.17%p**(근사 95% 구간 −0.30~+0.64)로 큰 효과를 확인하지 못했다. AugReg-Small에서는 같은 네 블록의 채널 202가 채널 41보다 **+2.62%p**(+1.71~+3.53) 높았다. CIFAR-10·100에서는 AugReg 계열의 채널 41 효과가 각각 전체 A4 대비 **+30.32%p**, **+40.73%p**였다. 반면 **같은 CIFAR-10으로 미세조정한 DeiT-Tiny**의 채널 41 이득은 **+0.21%p**(−0.04~+0.46)에 그쳤고, 채널 34와의 차이는 +0.02%p(−0.23~+0.27)였다. 따라서 **채널·블록 선택이 중요하다는 현상과 어떤 채널 번호가 중요한지는 별개**다. 후자는 체크포인트와 학습 데이터에 따라 다시 측정해야 한다.

## 해석 범위와 재현 자료

다른 ViT 체크포인트와 DeiT-Tiny의 CIFAR-10 미세조정 모델에서도 패치 A6 상태의 **뒤쪽 CLS 블록 보호 이득**은 관측됐다. 다만 6블록 정책은 사전에 지정한 대조이며, 각 모델의 최적 블록·채널 조합을 찾은 전수 탐색이 아니다. CIFAR-10·100의 AugReg 모델은 동일한 사전학습 가중치에서 갈라졌으므로 완전히 독립된 모델 두 개로 세지 않는다. 새 DeiT CIFAR 모델도 학습 seed 1개·1 epoch만 검사했다. A4 패치 조건은 ImageNet DeiT-Tiny까지 추가 평가했지만, Small·CIFAR 비교 표는 A6이다. 실제 추론 RAM·속도는 측정하지 않았다. 가중치 W4까지 포함한 전체 양자화에도 같은 정확도 수준이 유지된다는 뜻은 아니다.

[ImageNet DeiT-Tiny 원자료](deit_tiny_test10k/summary.csv), [AugReg-Small 원자료](augreg_small_test5k/summary.csv), [DeiT-Small 원자료](deit_small_test5k/summary.csv), [AugReg CIFAR-10 원자료](cifar10_test10k/summary.csv), [AugReg CIFAR-100 원자료](cifar100_test10k/summary.csv), [DeiT CIFAR-10 원자료](deit_tiny_cifar10_test10k/summary.csv), [이미지별 짝지은 비교](summary/paired_all.csv). 각 실험 폴더에 `per_image_predictions.csv`와 `run.json`이 있다. 코드는 [ImageNet 실험](../../src/verify_augreg_patch_cls_factorial.py), [CIFAR 미세조정](../../src/train_augreg_cifar.py), [CIFAR 실험](../../src/verify_cifar_patch_cls_transfer.py), [집계](../../src/summarize_vit_patch_cls_transfer.py)다. CIFAR 체크포인트와 원본 이미지는 로컬에만 있고 Git에는 포함하지 않는다.

새 DeiT CIFAR-10 [학습 기록](deit_tiny_cifar10_train/history.json)과 [고정 분할](deit_tiny_cifar10_train/split.json)을 저장했다. 로컬 체크포인트 `deit_tiny_cifar10_train/best.pt`의 SHA-256은 `17FBB3E9A12EC0FB7B6A8BF5A7F7A71AA38F4BC92DAC0C06D2612C69AABC1869`다.
