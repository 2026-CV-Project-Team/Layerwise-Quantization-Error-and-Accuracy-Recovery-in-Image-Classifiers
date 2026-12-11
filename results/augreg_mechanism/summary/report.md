# ViT-Tiny AugReg 채널 41: 코너 이상값과 CLS 양자화 오차

2026-12-11. [PR #36](https://github.com/2026-CV-Project-Team/Layerwise-Quantization-Error-and-Accuracy-Recovery-in-Image-Classifiers/pull/36)이 보고한 ViT-Tiny AugReg의 채널 41 현상을 공간 위치, 블록 내부 연산, 분류 정확도 개입으로 확인했다. 이 PR은 **별도의 진단 실험**이며 PR #36의 5개 ViT 결과를 대체하지 않는다. 모델은 `vit_tiny_patch16_224.augreg_in21k_ft_in1k`, 입력 정규화는 평균·표준편차 각각 0.5다.

## 핵심 결론

이 체크포인트에서는 **학습된 코너 위치 임베딩의 영향이 블록 7 MLP에서 큰 패치 채널 41 값으로 나타난다.** 그 값까지 담는 공통 4비트 눈금을 쓰면 같은 채널의 작은 CLS값이 0으로 반올림된다. 블록 7~10에서 이 손실이 분류 정확도에 크게 작용하지만, **블록 11에서는 CLS값이 0이 되어도 정확도 영향이 없다.** 따라서 오차의 크기뿐 아니라 발생 위치에서 최종 출력까지의 전달 효과를 봐야 한다.

블록 9 CLS 채널 41은 이미지마다 약간 달라지지만 평균은 약 −13이다. 0으로 바꾸면 정확도가 크게 떨어지고, 보정 세트 평균값으로 고정하거나 이미지 간 값을 섞으면 정확도가 거의 유지됐다. 이 조건에서는 **이미지별 작은 변화보다 0이 아닌 기준 수준이 보존되는 것**이 중요하다는 해석을 지지한다. 후속 연산 중 어느 부분이 이 수준을 이용하는지는 특정하지 않았다.

## 실험 조건과 분리

- 독립 ImageNet train 보정 세트 5개, 각각 2,048장. ImageNet val 기반 test 10,000장은 보정·rank와 겹치지 않는다. 모델 학습 seed를 바꾼 반복은 아니다.
- 공간 지도·위치 개입·블록 추적은 test에서 고정 난수로 고른 500장. FP32 정확도 개입 및 국소 양자화 전파는 test 10,000장.
- 국소 양자화는 **블록 출력 한 개의 채널 41만** 4비트 또는 6비트로 바꾸고, 다른 채널·가중치·블록은 FP32로 둔다. 전체 W4A4 추론 정확도와 구분한다. 프로젝트의 `act_qparams`와 `fake_quant_act`를 그대로 사용한다.
- 대응 정확도 차이의 95% 구간은 동일 이미지별 정오 차이를 3,000~5,000회 부트스트랩해 계산했다. 위치 임베딩 교환과 내부값 치환은 진단용 개입이다.

## 1. 큰 패치값은 어디서 생기는가

채널 41에서 이미지별 최대 패치 절댓값 중앙값은 블록 6 **8.69**에서 블록 7 **543.39**로 뛰었다. 블록 7의 어텐션 출력은 **0.99**, MLP 출력은 **535.46**이었다. 블록 7~11에서는 관찰한 500장 모두 최대값 패치가 네 코너 중 하나였다. 이미지 좌우 반전 뒤에도 최대값은 500/500장 코너에 있었다. 회색 단색 이미지에서도 코너값 356이 나왔다.

코너와 중앙의 **위치 임베딩 벡터를 맞바꾸면** 최대값 위치가 500/500장 모두 중앙으로 이동했다. 코너 위치 임베딩을 평균 패치 위치 임베딩으로 바꾸면 최대 절댓값 중앙값이 **547.26→11.79**로 줄었다. 이는 이미지 속 물체 종류만이 아니라 학습된 위치 정보가 이상값의 위치·크기를 좌우한다는 근거다. 그림: [같은 이미지의 위치 교환 전후](../figures/position_intervention.png). 원자료: [위치 개입](position_control.json), [블록별 추적](trajectory.csv), [블록 7 내부](block7_stages.csv).

큰 코너값을 분류에 불필요한 잡음으로 볼 수도 없었다. FP32 모델 블록 9의 코너 패치 4개에서 채널 41을 보통 패치값으로 대체하면 정확도가 **75.19→70.70%** (−4.49%p, 95% CI −5.10~−3.86)로 떨어졌다. 같은 개수의 중앙 패치를 대체한 대조군은 **75.14%**였다. [집계](corner_signal.csv).

## 2. 공통 4비트 눈금은 CLS를 어떻게 바꾸는가

블록 9 채널 41의 seed 0 보정 범위는 CLS·패치 공통 **[−590.47, 8.15]**, CLS 전용 **[−15.41, −10.56]**이다. 공통 범위에서는 테스트 10,000장의 CLS값이 **모두 0**, CLS 전용 범위에서는 **하나도 0이 아니었다**. 5개 보정 세트 모두 블록 6의 CLS 0 비율은 0%, 블록 7~11의 비율은 100%였다. [보정 세트·블록별 범위와 국소 오차](channel41_ranges.csv).

| 채널 41을 국소 양자화한 블록 | 공통 4비트 Top-1 | CLS 전용 4비트 Top-1 | 차이 및 95% 구간 |
|---:|---:|---:|---:|
| 6 | 75.15% | 75.22% | +0.07%p (−0.05~+0.19) |
| **7** | **24.88%** | **74.62%** | **+49.74%p (+48.68~+50.81)** |
| 8 | 35.65% | 74.58% | +38.93%p (+37.89~+39.94) |
| 9 | 61.77% | 75.10% | +13.33%p (+12.51~+14.15) |
| 10 | 72.03% | 75.14% | +3.11%p (+2.54~+3.67) |
| **11** | **75.21%** | **75.20%** | **−0.01%p (−0.12~+0.10)** |

FP32는 **75.19%**다. 블록 11의 예외는 “CLS가 0이면 반드시 정확도가 떨어진다”는 설명을 반박한다. 시각 자료: [값의 급증과 블록별 정확도](../figures/mechanism_sweep.png). [정확도](block_sweep.csv), [대응 비교](block_sweep_pairs.csv).

블록 9에서 CLS만 공통 범위로 4비트 양자화하면 **62.75%**, 패치만 바꾸면 **75.18%**였다. 공통 범위 **61.77%**에서 CLS 전용 범위 **75.10%**로 옮기면 +13.33%p(95% CI +12.52~+14.17), 오답→정답 1,637장, 정답→오답 304장이었다. 6비트에서도 공통 **74.11%**, CLS 전용 **75.25%**였다. [조건별 결과](propagation.csv), [대응 비교](propagation_pairs.csv).

보정 세트 5개에서 블록 9의 공통 4비트 정확도는 **61.74~61.79%**, CLS 전용은 **75.09~75.19%**, 이득은 **+13.33~+13.44%p**였다. [반복 결과](propagation_seeds.csv).

## 3. 거의 일정한 CLS값의 어떤 부분이 필요한가

블록 9 CLS 채널 41의 평균·표준편차는 보정 세트에서 **−13.14±0.63**, test에서 **−13.10±0.62**였다. 다른 모든 값은 FP32로 유지하고 CLS 채널 41 하나만 바꿨다.

| 개입 | Top-1 | FP32 대비 차이 및 95% 구간 | FP32와 다른 예측 |
|---|---:|---:|---:|
| 원래 값 | 75.19% | 기준 | 0장 |
| **0으로 고정** | **62.75%** | **−12.44%p (−13.26~−11.65)** | **2,831장** |
| 보정 세트 평균 −13.14로 고정 | 75.22% | +0.03%p (−0.12~+0.18) | 97장 |
| 테스트 이미지 간 값 무작위 교환 | 75.11% | −0.08%p (−0.26~+0.09) | 133장 |
| 평균−1 또는 평균+1 | 75.25% / 75.27% | 구간 모두 0 포함 | 186장 / 228장 |

이미지 간 교환은 test 표현을 사용하는 **진단 개입**이며 실행 정책이 아니다. 평균값 고정의 정확도 유지도 이 체크포인트·이 채널에 한정된다. [조건별 결과](cls_constant.csv), [대응 비교](cls_constant_pairs.csv).

## 해석 범위와 발표 제안

이 실험은 PR #36이 남긴 “큰 patch 토큰이 왜 생기는가”와 “거의 일정한 CLS 채널이 왜 중요한가”를 **ViT-Tiny AugReg 한 체크포인트**에서 구체화한다. 다른 ViT의 주요 채널·위치 패턴을 같은 것으로 일반화할 수 없다. 위치 임베딩 교환과 채널값 치환은 학습 분포 밖 표현을 만들 수 있으며 실제 양자화 정책의 속도·메모리 효율을 검증하지 않는다. 전체 W4A4의 정확도는 PR #36의 별도 실험으로 판단해야 한다.

발표에는 ① [위치 교환 그림](../figures/position_intervention.png)으로 코너값의 원인을, ② [블록별 그림](../figures/mechanism_sweep.png)으로 “오차 발생과 최종 영향은 다르다”는 결론을 보여 주면 된다. 블록 11의 예외를 반드시 언급해야 한다.

## 재현 명령

ImageNet 전처리 캐시와 사전학습 모델이 준비된 환경에서 저장소 루트 기준이다. 보정 seed 1~4의 캐시가 없다면 각 seed에 대해 `python -m src.imagenet_data --calib --calib-seed N` 다음 `python -m src.imagenet_data --cache --calib-seed N`을 실행한다. 원본 이미지 다운로드와 캐시 구축은 `README.md`의 준비 절을 따른다.

```powershell
python -m src.qualitative_augreg_outlier --n-test 500 --bits 4 --out results/augreg_outlier_20261211
python -m src.verify_augreg_position_outlier --indices-csv results/augreg_outlier_20261211/per_image.csv --n 500 --out results/augreg_position_control_20261211
python -m src.verify_augreg_outlier_trajectory --indices-csv results/augreg_outlier_20261211/per_image.csv --n 500 --out results/augreg_outlier_trajectory_20261211
python -m src.verify_augreg_block7_origin --indices-csv results/augreg_outlier_20261211/per_image.csv --n 500 --out results/augreg_block7_origin_20261211
python -m src.verify_augreg_corner_signal --n 10000 --out results/augreg_corner_signal_20261211
python -m src.verify_augreg_channel41_ranges --seeds 0 1 2 3 4 --n 10000 --out results/augreg_channel41_ranges_20261211.csv
python -m src.verify_augreg_channel41_propagation --n 10000 --out results/augreg_channel41_propagation_20261211
foreach ($seed in 1..4) { python -m src.verify_augreg_channel41_propagation --ranges results/augreg_channel41_ranges_20261211.csv --seed $seed --n 10000 --conditions baseline shared4 separate4 --out "results/augreg_channel41_propagation_seed${seed}_20261211" }
python -m src.verify_augreg_channel41_block_sweep --seed 0 --n 10000 --out results/augreg_channel41_block_sweep_20261211
python -m src.verify_augreg_cls41_constant --n 10000 --out results/augreg_cls41_constant_20261211
```

요약 코드는 `src/summarize_augreg_channel41_propagation.py`, `src/summarize_augreg_channel41_block_sweep.py`, `src/summarize_augreg_cls41_constant.py`다. 이미지별 예측과 전처리 이미지 캐시는 저장소의 `.gitignore` 규칙에 따라 PR에 포함하지 않았다.

전체 모델 W4A4에서 채널 41을 분리한 효과와 ViT-Small AugReg의 공간 패턴은 [후속 검증](full_w4a4_followup.md)에 정리했다.
