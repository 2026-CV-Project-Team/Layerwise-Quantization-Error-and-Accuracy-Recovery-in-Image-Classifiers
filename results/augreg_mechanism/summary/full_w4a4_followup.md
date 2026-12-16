# AugReg 후속 검증: 전체 W4A4와 다른 체크포인트

## 질문과 조건

[PR #36](https://github.com/2026-CV-Project-Team/Layerwise-Quantization-Error-and-Accuracy-Recovery-in-Image-Classifiers/pull/36)의 ViT-Tiny AugReg 채널별 범위 결과와 [기존 국소 진단](report.md)을 연결했다. 국소 진단에서는 블록 한 개의 채널 41만 양자화하고 나머지를 FP32로 두었다. 여기서는 **전체 모델의 가중치와 블록 출력을 모두 4비트**로 둔 채 CLS 범위만 바꾸었다.

- 모델: `vit_tiny_patch16_224.augreg_in21k_ft_in1k`, ImageNet test 10,000장. 서로 겹치지 않는 train 보정 세트 3개, 각 2,048장. 채널 순위는 rank 앞쪽 500장의 국소 4비트 오차로 정했다.
- `shared`: 모든 토큰이 채널별 min-max 범위를 함께 사용한다. `ranked_top1`: 각 블록에서 CLS 오차가 가장 큰 채널 하나를 분리한다. `cls41_allblocks`: 블록 0~11의 채널 41만 분리한다. `cls41_blocks7_10`: 블록 7~10의 채널 41만 분리한다. `cls_all`: 모든 블록의 CLS 모든 채널을 분리한다. 어느 조건에서도 패치의 범위와 가중치 4비트 조건은 같다.
- 실행은 PR #36의 `src/exp_vit_channels.py`를 기준으로 했다. 해당 브랜치 `feature/vit-generalization`의 `947338b`를 가져와 데이터 경로만 로컬 캐시로 연결하고, `TOP_K`에 고정 채널 조건을 추가했다. 이 PR의 [독립 실행 코드](../../../src/verify_augreg_full_w4a4.py)는 `shared`, `cls41_blocks7_10`, `cls_all`을 기존 main의 단위 양자화 코드로 재현한다.

## 전체 W4A4 결과

| 보정 seed | 공통 범위 | 채널 41, 블록 7~10 | 모든 CLS 채널 |
|---:|---:|---:|---:|
| 0 | 1.90% | 11.49% | 27.42% |
| 1 | 1.94% | 12.56% | 28.04% |
| 2 | 2.03% | 12.68% | 28.01% |

seed 0에서 각 블록의 오차 1위 채널을 분리하면 **11.50%**, 채널 41을 모든 블록에서 분리하면 **11.70%**였다. 따라서 팀원 PR의 `k=1` 개선은 이 체크포인트에서 주로 **블록 7~10의 CLS 채널 41**로 설명된다. 이 구간의 채널 41 분리 이득은 세 보정 세트에서 **+9.59~+10.65%p**였다. 그러나 모든 CLS 채널을 분리한 정확도는 약 27~28%이므로, 채널 41만 해결하면 전체 W4A4가 복원된다고 말할 수 없다. FP32 정확도는 75.19%다. [집계표](full_w4a4_repeats.csv).

기존 main의 단위 양자화 코드만 사용한 [독립 실행](full_w4a4_standalone.csv)도 seed 0에서 **FP32 75.19%, 공통 1.91%, 채널 41 분리 11.46%, 모든 CLS 채널 분리 27.26%**로 같은 결론을 냈다. PR #36 경로와의 차이는 조건별로 0~0.16%p였다. 독립 코드는 test 배치를 128장씩 처리하고 PR #36 경로는 250장씩 처리한다. 두 코드의 출력이 완전히 동일하다고 주장하지 않는다.

## ViT-Small AugReg와의 비교

팀원 PR #36에서 ViT-Small AugReg의 두드러진 채널로 나온 **채널 202, 블록 6**을 같은 ImageNet test 이미지의 무작위 500장에서 조사했다. 보정 범위는 공통 **[−295.92, 7.20]**, CLS 전용 **[−12.04, −7.44]**였다. CLS값이 공통 4비트에서 0으로 반올림된 이미지는 **426/500장(85.2%)**이었다. CLS 범위를 분리하면 0으로 반올림된 이미지는 없었다. [원자료 요약](small_checkpoint_outlier.json).

하지만 최대 절댓값 패치의 위치는 Tiny와 달랐다. Tiny 블록 9 채널 41은 **500/500장 코너**, Small 블록 6 채널 202는 **0/500장 코너**였다. Small의 코너와 중앙 위치 임베딩을 바꿔도 최대값의 중앙 이동은 나타나지 않았다. Small의 위치 임베딩 전체를 좌우 반전해도 기존 최대 위치의 거울 위치로 옮겨 간 이미지는 **15/500장**이었다. [위치 개입 요약](small_position_control.json), [전체 위치 반전 요약](small_posflip.json).

![두 AugReg 체크포인트에서 최대 절댓값 패치 위치](../figures/cross_checkpoint_spatial.png)

두 체크포인트 모두 일부 패치값이 CLS보다 훨씬 커서 같은 채널의 CLS 눈금이 거칠어질 수 있다. **코너 집중과 그 위치 임베딩에 의한 이동은 이 Tiny 체크포인트에서 확인한 경로**이며, Small에도 같은 공간 원인이 있다고 일반화할 수 없다. Small의 큰 값이 생기는 정확한 연산 경로는 이번 비교에서 특정하지 않았다. 눈금 소실만으로 분류 정확도 영향도 단정할 수 없다.

## 재현과 범위

```powershell
python -m src.verify_augreg_full_w4a4 --seeds 0 1 2 --n-test 10000 --out results/augreg_full_w4a4/summary/accuracy.csv
python -m src.qualitative_augreg_small_outlier --n-test 500 --seed 20261211 --out results/augreg_small_outlier
python -m src.verify_augreg_small_position --indices-csv results/augreg_small_outlier/per_image.csv --n 500 --out results/augreg_small_position
python -m src.verify_augreg_small_posflip --indices-csv results/augreg_small_outlier/per_image.csv --out results/augreg_small_posflip
python -m src.plot_augreg_cross_checkpoint --tiny results/augreg_outlier_20261211/per_image.csv --small results/augreg_small_outlier/per_image.csv --out results/augreg_mechanism/figures/cross_checkpoint_spatial.png
```

실험은 모의 양자화이며 실제 정수 추론의 속도·메모리는 측정하지 않았다. 같은 test 10,000장을 앞선 PR에서도 사용했으므로 새로운 독립 평가 세트가 아니다. ViT-Small의 공간 검사는 test에서 고정 seed로 뽑은 500장이며, 채널·블록 선택은 PR #36 결과를 따른다. 사용자 환경은 PyTorch 2.8 CPU와 timm 1.0.30이고, 동일 코드의 `shared` 수치가 PR #36의 1.84% 대신 1.90%로 나오는 작은 차이가 있었다.
