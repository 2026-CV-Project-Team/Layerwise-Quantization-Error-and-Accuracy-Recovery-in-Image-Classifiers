# 층별 양자화 오차와 분류 정확도 회복

컴퓨터비전 프로젝트(2026년 2학기) 기말 과제. 팀원: 김진서, 이하형, 정채호준

재학습 없는 양자화(PTQ)에서 "오차가 큰 층"과 "정확도를 망치는 층"이 같은지 보고, 다르다면 무엇이 민감도를 정하는지, 그걸 알면 정확도를 얼마나 되찾을 수 있는지를 CNN(ResNet-18, MobileNetV3-Small)과 ViT 5종에서 실험했다.

## 최종 결과물

| 자료 | 위치 |
|---|---|
| 최종 보고서 제출본 (22쪽, 교수님 양식) | [PDF](docs/final/최종보고서_김진서_이하형_정채호준.pdf), [hwpx](docs/final/최종보고서_김진서_이하형_정채호준.hwpx) |
| 최종 보고서 상세판 (35쪽, 개조식) | [hwpx](docs/final/최종보고서_상세판_김진서_이하형_정채호준.hwpx) (제출본과 수치는 같고, 표와 그림이 더 많음) |
| 최종 발표자료 (21장) | [PDF](docs/final/최종발표_김진서_이하형_정채호준.pdf), [pptx](docs/final/최종발표_김진서_이하형_정채호준.pptx) |
| 보고서 · 발표자료 그림 26개 | [docs/final/figures/](docs/final/figures/) (`python -m src.figures_report`로 다시 그림) |
| 1차 중간발표 (6-Conv) | [docs/김진서_정채호준_이하형_6-Conv_quantization_presentation.pdf](docs/김진서_정채호준_이하형_6-Conv_quantization_presentation.pdf) |

## 결과 요약

숫자는 전부 ImageNet-1K 기준이고, 정확도는 최종 평가용 10,000장에서 잰 값이다. 자세한 조건과 표는 아래 각 절과 보고서에 있다.

**1. 오차가 큰 층과 민감한 층은 다르다 (ResNet-18)**

- 마지막 블록에 쌓인 오차의 80~90%는 앞 단위에서 넘어온 것이고, 그 층에서 새로 생긴 몫은 9~18%다. 교차항은 6% 미만.
- 반대로 정확도는 앞쪽 단위가 좌우한다. 같은 크기의 오차라도 최종 출력에서 stem은 3.94배로 커지고 layer4.1은 0.11배로 줄어든다(rank 앞쪽 2,000장 기준. 보고서 표 3은 5,000장 기준이라 stem이 3.97배로 조금 다르다).
- 이 차이는 그 단위 뒤에 남은 계산의 Jacobian 이득(2.40 → 0.02)으로 설명된다. 1차 근사로 예측한 증폭률이 실제 값과 중앙값 1.00~1.12배로 맞는다.
- 실제 양자화 오차는 같은 크기의 무작위 오차보다 1.4~6.0배 더 커진다. 가중치 오차가 채널 평균을 통째로 옮기는 성분(이득이 큰 방향)에 몰려 있기 때문이고, 이 성분을 보정 세트로 추정해서 빼면 W4A4 정확도가 17.13% → 34.88%로 오른다(+17.8%p, 95% 구간 16.9~18.7).
- MobileNetV3-Small에서도 앞쪽 단위의 증폭률이 크다(stem 7.80배, 채널별 범위 W6A6). 다만 "누적 오차 순위와 복원 효과 순위가 반대"(ResNet-18 ρ = -0.94)까지는 재현되지 않았다(ρ = -0.13).

**2. 그래서 비트는 앞쪽에 줘야 한다 (ResNet-18, 가중치 저장 용량이 같을 때)**

| 용량 한도 | 균등 비트 | 4·8비트 혼합 | 4·5·6·8비트 혼합 |
|---|---|---|---|
| 전 단위 5비트 | 58.52% | 66.22% | 67.86% |
| 전 단위 6비트 | 67.25% | 66.86% | 68.64% |

FP32는 69.19%, 전 단위 8비트는 68.94%다. 단위 하나씩만 낮춰 본 30번의 측정으로 고른 조합이 직접 탐색한 조합과 거의 같다(5비트 한도에서 68.14% 대 67.86%, 6비트 한도에서는 같은 조합이 뽑혀 68.64%).

저장 용량만 맞추면 앞쪽(계산량이 많은 층)에 비트를 몰아주는 쪽이 당연히 유리하다. 그래서 연산량(곱셈 횟수 × 비트², 균등 비트 이하)까지 같이 묶어서 다시 골랐다. 이득은 줄지만 남는다.

| 한도 | 균등 비트 | 용량만 맞춘 혼합 | 용량·연산량 둘 다 맞춘 혼합 |
|---|---|---|---|
| 전 단위 5비트 | 58.52% | 67.86% (+9.3%p, 8.6~10.1) | 64.39% (+5.9%p, 5.1~6.7) |
| 전 단위 6비트 | 67.25% | 68.64% (+1.4%p, 0.9~1.9) | 68.17% (+0.9%p, 0.4~1.4) |

괄호 안은 균등 비트와의 차이와 95% 구간(같은 이미지를 짝지은 부트스트랩 10,000번). 보정 seed를 바꿔도 둘 다 맞춘 혼합이 +6.8%p, +0.7%p로 앞선다.

**3. ViT는 층이 아니라 cls 토큰 방향이 민감하다 (ViT 5종)**

- 뒤쪽 블록으로 갈수록 cls 토큰 방향의 이득이 커지고(DeiT-Tiny 0.85 → 26.3) patch 토큰 방향은 0이 된다.
- cls 토큰의 오차는 블록 출력 오차의 약 0.4%뿐인데, 블록 10에서는 출력 오차의 92~99%를 만든다(채널별 범위, W6A6, 1차 근사).
- 범위를 토큰 전체가 같이 쓰면 patch 토큰이 범위를 정해서 cls 토큰이 눈금을 거의 못 받는다. 채널별 범위에 cls 토큰 범위만 따로 주면 W4A4에서 다섯 모델 모두 오른다.

| 모델 (FP32) | 채널별 범위 | + cls 범위 분리 | 차이 |
|---|---|---|---|
| DeiT-Tiny (71.90) | 33.76 | 43.98 | +10.2%p |
| DeiT-Small (79.73) | 58.97 | 67.79 | +8.8%p |
| DeiT III-Small (81.36) | 49.90 | 58.29 | +8.4%p |
| ViT-Tiny AugReg (75.19) | 1.86 | 28.40 | +26.5%p |
| ViT-Small AugReg (81.80) | 47.12 | 55.14 | +8.0%p |

W4A4, 보정 seed 3개 평균(%). CNN과 달리 블록별로 비트를 섞는 건 효과가 없었다(DeiT-Tiny, 4·8비트 16,384개 조합 전수).

위 표는 범위를 min-max로 잡고 블록 출력만 양자화한 조건이라, 조건을 바꿔서 다시 봤다(보정 seed 0, W4A4).

| 모델 | 채널별 | + patch 극단값 절단 | + cls 분리 | 절단 + cls 분리 | 절단한 상태에서 cls 분리 효과 (95% 구간) |
|---|---|---|---|---|---|
| DeiT-Tiny | 33.22 | 45.79 | 43.01 | 48.34 | +2.6%p (1.9~3.2) |
| DeiT-Small | 58.59 | 67.29 | 67.56 | 69.37 | +2.1%p (1.5~2.7) |
| DeiT III-Small | 49.22 | 61.20 | 57.86 | 63.54 | +2.3%p (1.7~3.0) |
| ViT-Tiny AugReg | 1.84 | 3.30 | 27.73 | 36.34 | +33.0%p (32.1~34.0) |
| ViT-Small AugReg | 47.10 | 58.03 | 54.30 | 61.83 | +3.8%p (3.1~4.5) |

- 솔직하게 적으면, 4개 모델에서는 patch 범위의 극단값(99.9% 분위수)만 잘라도 cls 범위 분리만큼 오른다. 그래도 자른 상태에서 cls 범위를 따로 주면 다섯 모델 모두 더 오르고, 둘을 같이 쓴 조건이 다섯 모델 모두 가장 높다.
- 블록 안쪽 Linear 4개의 입력과 분류기 입력까지 양자화해도 cls 범위 분리 효과는 남는다(W4A4 +3.1~+18.8%p, W5A5 +1.0~+33.3%p). W6A6 이상에서는 채널별 범위만으로 충분해서 차이가 거의 없다.

**4. 큰 patch 값은 어디서 오는가 (ViT-Tiny AugReg, 이하형)**

- 채널 41의 patch 최댓값이 블록 6 출력 8.69에서 블록 7 MLP 출력 535로 뛴다. 500장 모두 네 모서리 patch였고, 모서리와 가운데의 위치 임베딩을 바꾸면 큰 값도 가운데로 옮겨 간다.
- 그 채널 하나만 4비트로 양자화하면 블록 7에서는 24.88%까지 떨어지고 cls 범위를 따로 주면 74.62%로 돌아온다. 블록 11에서는 차이가 없다(75.21% 대 75.20%). 오차의 크기만이 아니라 그 뒤의 전달 경로가 함께 정확도를 정한다는 뜻이다.

### 읽을 때 주의할 점

- 모의 양자화(fake quantization)이고, 활성값은 단위(블록)의 **출력만** 양자화했다. 블록 안쪽 활성값까지 양자화하는 다른 논문의 W4A4 같은 표기와 조건이 달라서 정확도를 나란히 놓으면 안 된다. 범위는 min-max가 기본이고, 분위수 절단과 블록 안쪽 양자화는 ViT에서 보정 seed 하나로만 다시 확인했다.
- 채널별 범위와 patch 이상치는 이미 알려진 것이다(FQ-ViT, RepQ-ViT, "Vision Transformers Need Registers" 등). 우리가 따로 본 건 cls / patch 범위를 나눴을 때의 비교, 토큰 종류별 Jacobian 이득, 큰 patch 값이 cls 오차로 이어지는 경로다.
- ViT 5종은 모두 patch 16, 블록 12개, Tiny·Small 크기의 cls 토큰 분류 모델이다. Base 이상이나 평균 풀링 모델은 안 봤다.
- 큰 patch 값의 원인은 ViT-Tiny AugReg 한 모델에서만 확인했다.
- 연산량은 "단위의 비트가 그 단위 안의 모든 연산에 적용된다"고 가정한 대리 지표다. 실제 지연 시간을 잰 게 아니다. MobileNetV3-Small은 보정 seed 하나다.
- 이하형의 토큰 간 전달 실험(1,000장 기준)과 나머지 실험을 한 조건으로 다시 맞춰 보는 검증은 하지 못했다.

## 문서 안내

이 README의 아래쪽은 실험을 한 순서대로 적은 기록이다. 각 절의 "잠정"은 그 절을 쓸 때의 상태이고, 최종으로 쓴 숫자와 문장은 보고서를 기준으로 한다.

| 내용 | 어디에 |
|---|---|
| 6-Conv + 3D-Shapes 예비실험 (1차 중간발표) | 아래 "6-Conv 결과", "도메인 실험 1차", "최종 출력 오차" |
| ResNet-18, DeiT-Tiny 층별 민감도와 오차 전달 | 아래 "ImageNet 사전학습 모델", "오차 전달 분석" |
| 같은 용량에서의 비트 배분 | 아래 "ResNet-18 4·8비트 전수 비교", "ResNet-18: 5·6비트까지 섞기", "DeiT-Tiny: 블록별 4·8비트 배분" |
| 2차 발표 피드백 보완 (교차항, Jacobian, cls 제거 실험) | 아래 "2차 발표 피드백 보완" |
| ViT 5종 확장, 채널 단위 분석 | 아래 "ViT 5종으로 넓히기" |
| 과업 비교 (CIFAR-10/100, Flowers102) | 아래 "과업 비교" |
| 최종 보고서 보강 (오차 방향, 연산량 한도, MobileNetV3-Small, ViT 조건 바꿔 다시 보기) | 아래 "최종 보고서 보강 실험" |
| 양자화 방식(반올림 규칙)별 오차 전달 (이하형) | [docs/imagenet_rounding_mode_propagation.md](docs/imagenet_rounding_mode_propagation.md), [docs/vit_rounding_calibration.md](docs/vit_rounding_calibration.md) |
| patch → cls 오차 전달 경로 (이하형) | [docs/vit_cls_error_path.md](docs/vit_cls_error_path.md), [results/deit_token_causality/summary/report.md](results/deit_token_causality/summary/report.md), [results/deit_tiny_cls8_pr26_exact/summary/report.md](results/deit_tiny_cls8_pr26_exact/summary/report.md) |
| ViT-Tiny AugReg 채널 41 원인 (이하형) | [results/augreg_mechanism/summary/report.md](results/augreg_mechanism/summary/report.md), [results/augreg_cls41_cause/report.md](results/augreg_cls41_cause/report.md) |
| 실험 규격 (6-Conv) | [docs/experiment_spec.md](docs/experiment_spec.md) |

## 환경

```bash
pip install -r requirements.txt
```

3D-Shapes 데이터(3dshapes.h5, 약 255MB)는 용량 때문에 레포에 안 올렸다. 아래에서 받아서 `data/3dshapes.h5`로 넣으면 됨.

- https://github.com/deepmind/3dshapes-dataset
- https://storage.googleapis.com/3d-shapes/3dshapes.h5

다른 경로에 두고 싶으면 환경변수 `SHAPES3D_H5`에 경로를 넣으면 된다. 실행할 때 파일 해시(SHA-256)를 확인하니까 다른 파일이면 바로 에러 남.

## 실행 방법

```bash
# 테스트
python -m unittest discover -s tests -t .

# FP32 학습만
python -m src.train --seed 0

# 본 실험 (seed 하나에 M4 맥 기준 13분 정도, 끝난 seed는 건너뜀)
python -m src.exp_6conv --seeds 0 1 2 3 4

# 조건 추가 (학습해둔 모델 그대로 쓰고 조건만 더 돌림, seed 하나에 1분 안쪽)
python -m src.exp_extra --conditions W5A5 --seeds 0 1 2 3 4

# 도메인 실험 1차 (배경 변경, noise, blur. 재학습 없음, 30분 정도)
python -m src.exp_domain --seeds 0 1 2 3 4

# 결과 집계 -> results/6conv_fold/summary/
python -m src.analyze --exp results/6conv_fold

# 최종 출력(logit) 오차 (저장된 모델 그대로, seed 하나에 4분 정도) + 집계
python -m src.exp_output_error --seeds 0 1 2 3 4
python -m src.output_summary

# 그림 -> results/6conv_fold/figures/ (집계 CSV만 읽음)
python -m src.figures --exp results/6conv_fold
```

## 폴더

```
src/
  data.py, models.py, train.py     6-Conv: 데이터 분할, 모델, FP32 학습
  quant/                           fake quantization, Conv-BN folding, 단위별 on/off와 보정 (units.py가 ResNet·ViT 단위 정의)
  exp_6conv.py, exp_extra.py, exp_domain.py, exp_output_error.py    6-Conv 실험
  imagenet_data.py, imagenet_models.py                              ImageNet 분할과 사전학습 모델
  exp_imagenet*.py                 ResNet-18, DeiT-Tiny 조건별·단위별 실험, 오차 전달, 보정 반복, 4·8비트 전수
  exp_resnet_bits4568.py, exp_deit_mixed48.py, bit_search.py        같은 용량에서의 비트 배분
  exp_cross_terms.py, exp_jacobian.py, exp_deit_cls.py, exp_deit_tokens.py   2차 피드백 보완 (교차항, Jacobian, cls 토큰)
  exp_vit_models.py, exp_vit_channels.py                            ViT 5종 확장, 채널 단위 분석
  exp_tasks.py                     과업 비교 (CIFAR-10/100, Flowers102)
  exp_error_direction.py, exp_mean_shift.py, exp_resnet_cost.py, exp_cnn_second.py, exp_vit_robust.py, stats_ci.py   최종 보고서 보강 (오차 방향, 연산량 한도, MobileNetV3-Small, ViT 재검증, 신뢰구간)
  exp_imagenet_propagation_rounding*.py, exp_deit_*.py, exp_augreg_*.py, *_augreg_*.py   이하형 실험 (반올림 규칙, 토큰 간 전달, AugReg 채널 41)
  analyze.py, *_summary.py, summarize_*.py                          집계
  figures*.py, plot_*.py           그림 (집계 CSV만 읽음). figures_report.py가 보고서용 그림
tests/            단위 테스트 (python -m unittest discover -s tests -t .)
docs/             실험 규격, 발표자료, 이하형 실험 문서
docs/final/       최종 보고서, 발표자료, 보고서 그림
results/          summary(집계 CSV, report.md)랑 그림 PNG만 올림 (모델, 이미지별 예측은 제외)
```

## 실험 설정 (6-Conv)

- 모델: Conv 6개 (16/16/32/32/64/64), MaxPool은 Conv2, 4, 6 뒤에만, GAP + Linear head 3개
- 양자화: W는 symmetric per-channel, A는 asymmetric per-tensor, 둘 다 min-max. calibration 2,048장
- BN은 folding한 다음에 양자화. Head랑 입력 이미지는 양자화 안 함
- 층 하나 = Conv의 W + 그 블록 출력 A
- 조건: FP32, W8A8, W6A6, W5A5, W4A8, W4A4, W32A4, W4A32 (W5A5는 나중에 추가)
- seed 5개 (0~4). 분할은 고정이고 seed는 초기값이랑 학습 순서만 바꿈
- 층 순위는 rank 1만 장으로 정하고, 최종 평가는 test 1만 장으로 따로 함

측정하는 것

| 이름 | 설명 |
|---|---|
| 단독 하락 | FP32 모델에서 한 층만 양자화했을 때 정확도 하락 |
| 복원 이득 | 전부 양자화한 모델에서 한 층만 FP32로 되돌렸을 때 정확도 회복 |
| NMSE | 층 출력 오차. 그 층만 양자화했을 때(단독)랑 전부 양자화했을 때(누적) 둘 다 |
| C→W, W→C | 양자화 전후로 정답/오답이 바뀐 이미지 수 |
| 순위 상관 | NMSE 순위랑 복원 순위의 Spearman ρ, top-k 겹침 |
| Mixed precision | 층마다 4/8비트 고르는 64가지 조합 전부 |

## 6-Conv 결과 (5 seed)

집계 파일은 results/6conv_fold/summary/에 있음. 정확도는 test 1만 장, 세 과제 평균 기준.

| 조건 | 정확도(%) | seed 범위 |
|---|---|---|
| FP32 | 100 | - |
| W8A8 | 100 | 틀리게 바뀐 이미지 0개 |
| W6A6 | 100 | 틀리게 바뀐 이미지 0개 |
| W5A5 | 98.68 ± 0.75 | 97.86 ~ 99.64 |
| W4A32 | 89.94 ± 4.87 | 82.65 ~ 95.65 |
| W4A8 | 89.89 ± 5.00 | 82.36 ~ 95.59 |
| W32A4 | 85.69 ± 8.52 | 72.35 ~ 93.13 |
| W4A4 | 58.31 ± 13.16 | 43.71 ~ 71.76 |

![비트 수별 정확도](results/6conv_fold/figures/fig1_bits.png)

W4A4에서 층별로 본 것 (rank 1만 장, seed 평균)

| 층 | 복원 이득(%p) | 단독 하락(%p) | 누적 NMSE | 단독 NMSE |
|---|---|---|---|---|
| Conv1 | 19.21 | 5.56 | 0.046 | 0.046 |
| Conv2 | 10.08 | 1.36 | 0.123 | 0.044 |
| Conv3 | 11.73 | 0.63 | 0.224 | 0.056 |
| Conv4 | 12.74 | 2.94 | 0.235 | 0.038 |
| Conv5 | 4.91 | 1.15 | 0.365 | 0.038 |
| Conv6 | -0.45 | 0.00 | 1.302 | 0.082 |

![층별 결과](results/6conv_fold/figures/fig2_layers.png)

검은 점은 seed 하나씩. (d)는 누적 NMSE 순위랑 복원 이득 순위를 seed별로 찍은 것이고, 대각선 위에 있어야 두 순위가 같은 것.

- 8비트, 6비트에서는 정확도가 안 변함. 5비트부터 조금씩 틀리기 시작하고(평균 -1.3%p) 4비트에서 크게 무너짐
  - 5비트에서 제일 많이 떨어지는 과제는 Color (96.95%), Shape은 거의 그대로 (99.91%)
- NMSE 순위랑 복원 이득 순위가 안 맞음. 누적 NMSE 기준 ρ 평균 -0.62, 1등 층은 5개 seed 전부 다름
  - 층이 6개뿐이라 |ρ| 0.886 이상이어야 유의한데, 넘은 건 seed 1개
  - 누적 NMSE는 뒤 층일수록 앞 층 오차가 쌓여서 커지는 것도 감안해야 함
- Conv6은 단독 NMSE가 5개 중 4개 seed에서 제일 큰데, 혼자 양자화했을 때 정확도 하락은 전부 0
- Conv1 ~ 5만 8비트로 두고 Conv6만 4비트로 해도 (평균 5.95비트) 5개 seed 전부 100%
- seed마다 편차가 커서 층 사이의 작은 차이는 해석하기 어려움
- BN folding은 결과에 거의 영향이 없었음. 11/9 예비 실험(folding 없음)이랑 수치가 거의 같음

Mixed precision은 두 가지로 나눠서 봄 (서로 다른 실험)

1. 상위 k개 층만 8비트 (어떤 지표가 중요한 층을 잘 찾는지). test 정확도(%)

| 층 고르는 기준 | k=1 | k=2 | k=3 |
|---|---|---|---|
| 복원 이득 순위 | 76.2 | 90.7 | 95.1 |
| 누적 NMSE 순위 | 58.1 | 62.8 | 77.6 |
| 앞층부터 | 74.0 | 83.0 | 94.9 |
| 무작위 평균 | 67.4 | 75.5 | 84.3 |

2. 같은 저장 비용에서 비교 (B = 층별 가중치 수 x 비트의 합). 64조합의 Pareto frontier, rank로 고르고 test로 평가

| 조합 (Conv1~6 비트) | 평균 비트 | test 정확도(%) |
|---|---|---|
| 444444 | 4.00 | 58.31 ± 13.16 |
| 844444 | 4.02 | 73.98 ± 11.06 |
| 884444 | 4.15 | 82.99 ± 8.30 |
| 888444 | 4.41 | 94.89 ± 3.30 |
| 884844 | 4.67 | 95.03 ± 3.60 |
| 888844 | 4.92 | 98.67 ± 2.70 |
| 884884 | 5.69 | 98.94 ± 1.27 |
| 888884 | 5.95 | 100.00 |

![Pareto](results/6conv_fold/figures/fig3_pareto.png)

- frontier가 거의 "앞 층부터 8비트"임. 앞 층은 가중치 수가 적어서 싸고, 복원 이득도 커서 그런 것
- 그래서 비트 예산을 평균 5, 6으로 맞추면 어떤 순위를 쓰든 같은 조합(888844, 888884)이 나옴. 점수를 비용으로 나눠서 골라도 마찬가지
- 예산 7에서는 NMSE 순위만 Conv6을 먼저 골라서 100%가 안 됨 (98.9%)

## 도메인 실험 1차 (5 seed)

학습해둔 모델은 그대로 두고 평가 이미지만 바꿈. calibration도 원본 이미지로 한 것 그대로. test 1만 장, 세 과제 평균(%).

| 입력 | FP32 | W8A8 | W6A6 | W5A5 | W4A8 | W32A4 | W4A4 |
|---|---|---|---|---|---|---|---|
| 원본 | 100 | 100 | 100 | 98.68 | 89.89 | 85.69 | 58.31 |
| 배경(벽, 바닥 색) 변경 | 100 | 100 | 100 | 98.71 | 89.81 | 85.59 | 58.35 |
| Noise σ=0.01 | 100 | 100 | 100 | 96.77 | 88.55 | 86.62 | 52.76 |
| Noise σ=0.03 | 99.78 | 99.69 | 98.01 | 84.11 | 79.80 | 69.69 | 47.06 |
| Blur σ=0.5 | 100 | 100 | 100 | 98.18 | 89.14 | 82.61 | 56.76 |
| Blur σ=1.0 | 96.43 | 96.47 | 95.72 | 85.42 | 71.43 | 65.99 | 44.93 |

![도메인](results/6conv_fold/figures/fig4_domain.png)

- 배경만 바꾼 건 차이 없음. 근데 지금 모델은 벽, 바닥 색을 학습 때 전부 봤기 때문에 이건 분포 변화 실험은 아님 (그건 색 조합을 빼고 다시 학습해야 해서 2차로 미룸)
- Noise σ=0.03은 FP32에서는 거의 안 떨어지는데(99.78) 비트가 낮을수록 많이 떨어짐. W6A6 98.01, W5A5 84.11
  - seed 편차도 커짐. W5A5 표준편차가 원본 0.75에서 15.52로
  - Conv1만 W4A4로 했을 때 하락이 원본 5.6%p에서 26.9%p로 커짐
- Blur σ=1.0은 FP32부터 떨어지고(96.43, 주로 Scale) 양자화하면 더 떨어짐
- 누적 NMSE 순위와 복원 이득 순위가 안 맞는 건 모든 입력에서 똑같이 나옴 (ρ 평균 -0.52 ~ -0.62, 1등 층 겹침 0)
- 복원 이득 순위 자체는 입력이 바뀌어도 대체로 유지됨 (원본 순위와의 ρ 평균 0.77 ~ 0.99). Conv1이 계속 1등인 경우가 많음

## 최종 출력 오차 (6-Conv, 5 seed)

층별로는 출력 오차(NMSE)를 쟀는데 최종 출력은 정답을 맞혔는지만 봤어서, 최종 출력(과제별 Head의 logit)에서도 FP32랑 얼마나 다른지 쟀다. 저장된 모델과 보정 범위를 그대로 썼고, W4A4 예측이 본 실험 기록이랑 똑같은지 seed마다 확인함.

- 최종 출력 NMSE = ‖z − ẑ‖² / ‖z‖² (z: FP32 logit, ẑ: 양자화 모델 logit). 층별 NMSE랑 같은 식
- KL = KL(softmax(z) ‖ softmax(ẑ)). 확률이 얼마나 바뀌었는지. 보조 지표로 넣은 거라 잠정
- Head는 양자화하지 않으니까 최종 출력 오차는 전부 앞 층에서 넘어온 것
- 최종 출력 오차 감소량 = (전 층 양자화 상태의 최종 출력 NMSE) − (층 i만 FP32로 되돌렸을 때의 최종 출력 NMSE)

조건별 (test 1만 장, 세 과제 평균)

| 조건 | 정확도(%) | 최종 출력 NMSE | KL |
|---|---|---|---|
| W8A8 | 100 | 0.0019 ± 0.0010 | 0.0001 |
| W6A6 | 100 | 0.040 ± 0.019 | 0.002 |
| W5A5 | 98.68 | 0.142 ± 0.034 | 0.048 |
| W4A8 | 89.89 | 0.287 ± 0.115 | 0.322 |
| W4A32 | 89.94 | 0.282 ± 0.116 | 0.319 |
| W32A4 | 85.69 | 0.475 ± 0.104 | 0.463 |
| W4A4 | 58.31 | 1.145 ± 0.447 | 2.393 |

W4A4 층별 (rank 1만 장, seed 평균). 전 층 W4A4일 때 최종 출력 NMSE는 1.147

| 층 | 층 누적 NMSE | 복원 이득(%p) | 복원 시 최종 출력 NMSE | 최종 출력 오차 감소량 | 그 층만 양자화했을 때 최종 출력 NMSE |
|---|---|---|---|---|---|
| Conv1 | 0.046 | 19.20 | 0.592 | 0.556 | 0.193 |
| Conv2 | 0.123 | 10.07 | 0.888 | 0.259 | 0.100 |
| Conv3 | 0.224 | 11.73 | 0.682 | 0.466 | 0.157 |
| Conv4 | 0.235 | 12.73 | 0.731 | 0.416 | 0.150 |
| Conv5 | 0.365 | 4.91 | 1.076 | 0.071 | 0.111 |
| Conv6 | 1.302 | -0.45 | 1.120 | 0.028 | 0.013 |

순위 상관 (W4A4, seed 평균 ρ, 괄호는 |ρ| ≥ 0.886인 seed 수)

| 비교 | ρ |
|---|---|
| 층 누적 NMSE vs 최종 출력 오차 감소량 | -0.49 (0/5) |
| 최종 출력 오차 감소량 vs 복원 이득 | 0.89 (2/5) |
| KL 감소량 vs 복원 이득 | 0.94 (3/5) |
| 그 층만 양자화했을 때 최종 출력 KL vs 단독 하락 | 0.99 (5/5) |

- 층 출력 오차가 제일 큰 Conv6은 되돌려도 최종 출력 오차가 거의 안 줄어듦 (1.147 → 1.120). 제일 많이 줄어드는 건 Conv1 (→ 0.592)
- 최종 출력 오차 감소량 순위는 복원 이득(정확도) 순위랑 잘 맞음. 반대로 층 누적 NMSE 순위랑은 안 맞음
- 그래서 "층 출력 오차가 큰 층 ≠ 최종 출력을 많이 망가뜨리는 층"이 정확도뿐 아니라 최종 출력 오차로 봐도 같게 나옴
- W8A8, W6A6은 정확도가 100%라 정확도로는 층 순위를 못 매기는데, 최종 출력 오차로는 매길 수 있음. W6A6에서도 감소량은 Conv1·3·4가 크고 Conv6이 제일 작음(0.0125, 0.0130, 0.0106 vs 0.0018). 다만 값이 작아서 seed 편차가 크다(층 누적 NMSE와의 ρ 0.02 ± 0.72)
- 전체 표: `results/6conv_fold/summary/output_conditions.csv`, `output_layers.csv`, `output_rank_corr.csv`

## ImageNet 사전학습 모델 (ResNet-18, DeiT-Tiny)

6-Conv에서 본 결과가 실제로 많이 쓰는 모델에서도 나오는지 확인하려고 추가한 실험이다. 재학습 없이 사전학습 가중치를 그대로 쓴다. 아직 1회 측정이고 아래 "잠정" 항목은 팀에서 확정하기 전이다.

### 데이터 받기

Hugging Face [timm/imagenet-1k-wds](https://huggingface.co/datasets/timm/imagenet-1k-wds)를 쓴다. 페이지에서 약관에 동의하고 Read 토큰으로 로그인해야 받을 수 있다.

```bash
python -c "from huggingface_hub import login; login()"

# val 묶음 받기 (약 7GB) -> data/imagenet/raw
python -c "from huggingface_hub import snapshot_download; snapshot_download('timm/imagenet-1k-wds', repo_type='dataset', allow_patterns=['imagenet1k-validation-*.tar'], local_dir='data/imagenet/raw')"

# 보정용 train 2,048장 받기, rank/test 목록 만들기, 전처리 배열 만들기
python -m src.imagenet_data --calib --val --cache
```

`data/splits/imagenet_*.json`에 우리가 쓴 분할 목록이 들어 있어서, `--calib --val` 없이 `--cache`만 돌려도 같은 이미지를 쓸 수 있다(보정용 JPEG는 따로 받아야 함).

### 실행

```bash
# FP32 기준 정확도 + 전 단위 동일 비트 조건 (12분 정도)
python -m src.exp_imagenet

# 단위별 복원·교체 실험 (조건 하나에 5~6분)
python -m src.exp_imagenet_units --models resnet18 --conditions W4A4 W5A5
python -m src.exp_imagenet_units --models deit_tiny --conditions W4A4 W5A5 W6A6

# 최종 출력(logit) 오차. 조건별 + 단위별 실험을 돌린 조건 전부 (두 모델 50분 정도) + 집계
python -m src.exp_imagenet_output --models resnet18 deit_tiny
python -m src.output_summary

# 정책별 상위 k 단위 8비트 승격 (최종 출력 기준 out, out_kl은 output_units.csv가 있어야 함)
python -m src.exp_imagenet_mixed --models resnet18 --bases W4A4 W5A5
python -m src.exp_imagenet_mixed --models deit_tiny --bases W5A5 W6A6

# 보정 세트 반복 측정 (보정 seed 하나에 2시간 정도, 받기 -> 전처리 -> 위 단계 전부 -> 집계)
python -m src.exp_imagenet_repeat --seeds 1 2 3 4
python -m src.exp_imagenet_repeat --summary-only   # 집계만

# 오차 전달 분석 (rank 앞쪽 2,000장. ResNet-18 20분, DeiT-Tiny 25분 정도) + 집계 + 그림
python -m src.exp_imagenet_propagation --models resnet18 deit_tiny
python -m src.propagation_summary
python -m src.figures_propagation

# DeiT-Tiny 블록 출력 범위를 토큰·채널별로 나누기 (rank 앞쪽 2,000장 5분 정도, test는 고른 방식만 10분 정도)
python -m src.exp_deit_tokens
python -m src.exp_deit_tokens --test --variants tensor_minmax cls_mixed channel_minmax clsch2_minmax

# ResNet-18 단위별 4·8비트 1,024조합 전수 + Pareto (rank 5,000장 30분 정도, test 평가 15분 정도) + 그림
python -m src.exp_imagenet_mixed48 --check    # 빠른 방식과 보통 방식의 결과가 같은지 확인
python -m src.exp_imagenet_mixed48
python -m src.exp_imagenet_mixed48 --test
python -m src.figures_mixed48

# DeiT-Tiny cls 토큰만 따로 다루기: 증폭률 다시 재기, cls만 8비트, 보정 seed 0·1 (rank 앞쪽 2,000장 40분 정도, test 15분 정도)
python -m src.exp_deit_cls --seeds 0 1
python -m src.exp_deit_cls --test --variants tensor_minmax tensor_minmax+c8 cls_mixed cls_mixed+c8 clsch2_minmax clsch2_minmax+c8

# ResNet-18 4·5·6·8비트 조합 (rank 5,000장 3시간 반 정도, test 20분 정도)
python -m src.exp_resnet_bits4568 --check
python -m src.exp_resnet_bits4568
python -m src.exp_resnet_bits4568 --test
python -m src.exp_resnet_bits4568 --test --calib-seed 1    # 같은 후보를 보정 세트만 바꿔서 다시 잼

# DeiT-Tiny 블록별 4·8비트 조합 (rank 앞쪽 2,000장. 전수 16,384개는 설정 하나에 3시간 정도, 축소 범위는 20분 정도, test 15분 정도)
python -m src.exp_deit_mixed48 --check
python -m src.exp_deit_mixed48 --batch 125                                # cls 토큰 분리(cls_mixed+c8), W와 A 같은 비트, 전수
python -m src.exp_deit_mixed48 --mode weight --batch 125                  # 가중치만 4·8비트, 활성값은 8비트
python -m src.exp_deit_mixed48 --variant tensor_minmax --scope reduced    # 기본 규칙은 계획서의 축소 범위만
python -m src.exp_deit_mixed48 --test                                     # 설정마다 같은 옵션에 --test를 붙여서 실행
python -m src.exp_deit_mixed48 --test --calib-seed 1 --select-seed 0      # seed 0에서 고른 후보를 보정 세트만 바꿔서 다시 잼
python -m src.figures_final

# 2차 발표 피드백 보완 (rank 앞쪽 2,000장. 제거 실험 2시간, 교차항 2시간, Jacobian은 500장으로 50분 정도)
python -m src.exp_deit_cls --seeds 0 1 --variants channel_minmax+c8 clsch_minmax clsch_minmax+c8
python -m src.exp_deit_cls --test --seeds 0 1 --variants tensor_minmax tensor_minmax+c8 cls_minmax cls_minmax+c8 channel_minmax channel_minmax+c8 clsch_minmax clsch_minmax+c8 clsch2_minmax clsch2_minmax+c8
python -m src.exp_cross_terms --models resnet18 deit_tiny --seeds 0 1     # 누적 오차 = 넘어온 오차 + 새 오차 + 교차항
python -m src.exp_jacobian --check                                         # MPS float32 JVP와 CPU float64 JVP 비교
python -m src.exp_jacobian --models resnet18 deit_tiny --seeds 0 1        # 증폭률을 Jacobian으로 설명
python -m src.figures_feedback                                             # -> fig16~fig18

# ViT 5종으로 넓히기 (가중치 4개는 timm이 Hugging Face에서 받음, 합쳐서 약 290MB. 보정 seed 2는 아래 첫 줄로 받음)
python -m src.imagenet_data --calib --cache --calib-seed 2                 # 보정 seed 2 받기 + 전처리 배열
python -m src.exp_vit_models --seeds 0 1 2 --variants tensor_minmax tensor_minmax+c8 cls_minmax cls_minmax+c8 channel_minmax channel_minmax+c8 clsch2_minmax clsch2_minmax+c8 token_minmax   # test 1만 장. seed 하나에 4시간 정도 (Tiny 25분, Small 80분)
python -m src.exp_jacobian --models deit_tiny vit_tiny_augreg deit_small vit_small_augreg deit3_small --seeds 0 --variants tensor_minmax channel_minmax --bits 4 6 --out results/vit_models/jacobian   # 3시간 정도
python -m src.exp_vit_channels --seeds 0 1 2                               # 채널별 범위에서 cls 오차가 큰 이유. seed 하나에 5분 정도
python -m src.exp_vit_channels --seeds 0 --acc                             # 오차가 큰 채널 k개만 cls 범위를 따로 준 정확도. test 1만 장, 80분 정도
python -m src.figures_vit                                                  # -> results/vit_models/figures/fig19~fig26

# 최종 보고서 보강 (한 번에 하나씩 돌릴 것. 16GB 맥에서 둘을 같이 돌리면 많이 느려짐)
python -m src.exp_error_direction --seeds 0 1                              # ResNet-18 오차 방향 분해 (rank 500장)
python -m src.exp_mean_shift --seeds 0 1                                   # 채널 평균 이동을 빼면 정확도가 얼마나 돌아오는지 (test 1만 장)
python -m src.exp_resnet_cost                                              # 용량·연산량을 같이 묶은 비트 배분 + 95% 구간 (--calib-seed 1 로 반복)
python -m src.exp_cnn_second --bits 4 5 6 --act channel                    # MobileNetV3-Small (가중치는 torchvision이 받음, 약 10MB)
python -m src.exp_vit_robust --seeds 0                                     # ViT 5종: 분위수 절단 조건. 모델 하나에 1~3시간
python -m src.exp_vit_robust --seeds 0 --inner --variants tensor_minmax channel_minmax clsch2_minmax   # 블록 안쪽 Linear 입력까지 양자화
python -m src.exp_vit_robust --summarize                                   # 조건 간 차이와 95% 구간 -> results/vit_robust/summary/diffs.csv
python -m src.figures_report                                               # -> docs/final/figures/*.png

# 과업 비교: CIFAR-10 / CIFAR-100 / Flowers102 받기(약 700MB) -> ResNet-18 미세조정 -> 층별 분석 -> 집계 -> 그림
python src/task_data.py
python -m src.train_tasks          # CIFAR 하나에 25분, Flowers102 10분 정도
python -m src.exp_tasks            # 과업 하나에 13분 정도
python -m src.tasks_summary
python -m src.figures_tasks
```

### 설정

| 항목 | 내용 |
|---|---|
| 모델 | ResNet-18 (torchvision, IMAGENET1K_V1), DeiT-Tiny (timm `deit_tiny_patch16_224`) |
| 데이터 | 보정 train 2,048장, rank val 5,000장, test val 10,000장 (서로 안 겹침) |
| 단위 | ResNet-18: Stem, BasicBlock 8개, FC (10개) / DeiT-Tiny: Patch Embed, Block 12개, Head (14개) |
| 양자화 | 단위 안의 Conv/Linear 가중치 + 단위 출력 활성값. 규칙은 6-Conv와 같음 (W 대칭 per-channel, A 비대칭 per-tensor min-max) |
| ResNet BN | Conv에 합친 뒤 보정·양자화 |

잠정으로 둔 것

- 블록 안쪽의 중간 활성값은 양자화하지 않고 블록 출력만 양자화한다.
- FC/Head는 가중치만 양자화하고 logit은 양자화하지 않는다.
- Stem 출력은 MaxPool 뒤, Patch Embed 출력은 projection 직후로 본다.
- rank/test는 클래스 균형으로 뽑았다 (클래스당 5장, 10장).
- 전처리는 모델별 공식 설정을 따랐다 (ResNet-18: 256 bilinear, DeiT-Tiny: 248 bicubic, 둘 다 가운데 224).

### 결과 (1회 측정)

조건별 top-1 정확도 (test 10,000장, %)

| 조건 | ResNet-18 | DeiT-Tiny |
|---|---|---|
| FP32 | 69.19 | 71.90 |
| W8A8 | 68.94 | 71.47 |
| W6A6 | 67.25 | 62.33 |
| W5A5 | 58.52 | 6.75 |
| W4A4 | 17.13 | 0.13 |
| W4A8 | 44.28 | 64.07 |
| W32A4 | 36.58 | 0.11 |
| W4A32 | 44.30 | 64.36 |

FP32 정확도는 알려진 수치(ResNet-18 69.8%, DeiT-Tiny 72.2%)와 거의 같다. DeiT-Tiny는 활성값을 줄였을 때 훨씬 빨리 무너진다.

ResNet-18 W4A4 단위별 결과 (rank 5,000장, 전체 양자화 16.92%)

| 단위 | 복원 이득 (%p) | 단독 하락 (%p) | 누적 NMSE | 단독 NMSE |
|---|---|---|---|---|
| stem | 18.82 | 18.08 | 0.091 | 0.091 |
| layer1.0 | 5.62 | 5.18 | 0.250 | 0.100 |
| layer1.1 | 4.38 | 1.90 | 0.439 | 0.091 |
| layer2.0 | 5.04 | 4.34 | 0.710 | 0.174 |
| layer2.1 | 4.84 | 1.06 | 0.849 | 0.150 |
| layer3.0 | 3.14 | 1.44 | 0.876 | 0.141 |
| layer3.1 | 3.18 | 2.44 | 1.097 | 0.214 |
| layer4.0 | 2.18 | 1.06 | 1.370 | 0.179 |
| layer4.1 | 0.54 | 0.20 | 1.498 | 0.205 |
| fc | 0.64 | 0.62 | 1.171 | 0.027 |

오차 순위와 복원 순위 비교 (rank 5,000장)

| 모델 | 조건 | 전체 양자화 (%) | ρ (누적 NMSE vs 복원 이득) | 복원 이득 상위 3 | 누적 NMSE 상위 3 |
|---|---|---|---|---|---|
| ResNet-18 | W4A4 | 16.92 | -0.94 | stem, layer1.0, layer2.0 | layer4.1, layer4.0, fc |
| ResNet-18 | W5A5 | 60.02 | -0.63 | stem, layer1.0, layer2.0 | layer4.0, layer4.1, layer3.1 |
| DeiT-Tiny | W4A4 | 0.06 | 0.13 | (전부 0.2%p 이하) | head, block11, block10 |
| DeiT-Tiny | W5A5 | 6.74 | 0.26 | block9, block8, block11 | head, block11, block10 |
| DeiT-Tiny | W6A6 | 63.92 | 0.12 | block9, patch_embed, block11 | head, block11, block10 |

- ResNet-18은 6-Conv와 같은 모양이다. 오차는 뒤쪽 단위가 큰데 복원 이득은 Stem이 가장 크다.
- DeiT-Tiny는 뚜렷한 관계가 없다. W4A4에서는 단위 하나를 복원해도 회복이 안 되고, W6A6의 이득은 1%p 안팎이라 잡음과 구분이 안 된다.
- 누적 NMSE는 뒤로 갈수록 쌓이는 값이라 깊이와 섞여 있다. 단독 NMSE로 보면 ResNet-18 W4A4의 ρ는 -0.26이다.
- 전체 표는 `results/imagenet/summary/units.csv`, `rank_corr.csv`에 있다.

아직 안 한 것: 정책 6개(Early-High, Late-High, NMSE, 단독 민감도, 복원 이득, Random)로 상위 1·2·3 단위를 8비트로 올리는 비교, test 평가.

### 최종 출력 오차 (1회 측정)

6-Conv의 최종 출력 오차와 같은 지표(최종 logit의 NMSE, KL). 분류기 logit은 양자화하지 않으므로 오차는 분류기 가중치 양자화와 앞 단위에서 넘어온 것. 단위별 실험의 예측과 같은지 상태마다 확인함.

조건별 (test 10,000장)

| 조건 | ResNet-18 정확도 | ResNet-18 NMSE | ResNet-18 KL | DeiT-Tiny 정확도 | DeiT-Tiny NMSE | DeiT-Tiny KL |
|---|---|---|---|---|---|---|
| W8A8 | 68.94 | 0.003 | 0.005 | 71.47 | 0.044 | 0.021 |
| W6A6 | 67.25 | 0.055 | 0.110 | 62.33 | 0.729 | 0.540 |
| W5A5 | 58.52 | 0.260 | 0.616 | 6.75 | 2.131 | 4.010 |
| W4A4 | 17.13 | 1.170 | 4.481 | 0.13 | 2.224 | 5.216 |
| W4A8 | 44.28 | 0.511 | 1.519 | 64.07 | 0.410 | 0.326 |
| W4A32 | 44.30 | 0.511 | 1.515 | 64.36 | 0.368 | 0.297 |
| W32A4 | 36.58 | 0.661 | 2.223 | 0.11 | 2.223 | 5.213 |

- DeiT-Tiny는 활성값 4·5비트에서 최종 출력 NMSE가 2.1~2.2로 거의 같아짐(정확도도 거의 0). NMSE가 포화돼서 이 구간 비교는 KL이 나음

단위별 (rank 5,000장). 최종 출력 오차 감소량 = 전 단위 양자화 상태의 최종 출력 NMSE − 단위 i만 FP32로 되돌렸을 때의 값

| 모델 | 조건 | 전 단위 양자화 최종 NMSE | 감소량 상위 3 | 복원 이득 상위 3 |
|---|---|---|---|---|
| ResNet-18 | W4A4 | 1.169 | stem 0.41, layer2.0 0.21, layer4.0 0.20 | stem, layer1.0, layer2.0 |
| ResNet-18 | W5A5 | 0.259 | stem 0.13, layer1.0 0.05, layer4.0 0.02 | stem, layer1.0, layer2.0 |
| DeiT-Tiny | W4A4 | 2.226 | block6 0.60, block7 0.52, block5 0.38 | (전부 0.2%p 이하) |
| DeiT-Tiny | W5A5 | 2.140 | block9 0.22, block8 0.17, patch_embed 0.10 | block9, block8, block11 |
| DeiT-Tiny | W6A6 | 0.725 | block10 0.13, block11 0.11, block9 0.11 | block9, patch_embed, block11 |

순위 상관 (Spearman ρ)

| 모델 | 조건 | 단위 누적 NMSE vs 최종 출력 오차 감소량 | 최종 출력 오차 감소량 vs 복원 이득 | KL 감소량 vs 복원 이득 | 그 단위만 양자화했을 때 최종 출력 KL vs 단독 하락 |
|---|---|---|---|---|---|
| ResNet-18 | W4A4 | -0.52 | 0.55 | 0.93 | 0.97 |
| ResNet-18 | W5A5 | -0.56 | 0.67 | 0.83 | 0.59 |
| DeiT-Tiny | W4A4 | -0.26 | -0.08 | 0.15 | 0.96 |
| DeiT-Tiny | W5A5 | 0.05 | 0.90 | 0.99 | 0.92 |
| DeiT-Tiny | W6A6 | 0.30 | 0.81 | 0.85 | 0.88 |

- ResNet-18도 6-Conv처럼 단위 출력 오차가 큰 뒤쪽 단위보다 stem을 되돌릴 때 최종 출력 오차가 가장 많이 줄어듦
- 최종 출력 KL 감소량은 복원 이득(정확도)과 순위가 잘 맞음 (DeiT-Tiny W4A4 제외. 이 조건은 정확도가 0에 가까워서 복원 이득 자체가 잡음)
- DeiT-Tiny W4A4는 정확도로는 단위 차이가 안 보였는데, 최종 출력 오차로 보면 block5~7을 되돌릴 때 많이 줄어듦. 정확도가 무너진 조건에서도 단위를 비교할 수 있음
- DeiT-Tiny는 단위 출력 누적 NMSE와 최종 출력 오차 감소량 순위가 거의 무관함(ρ -0.26 ~ 0.30)
- 최종 출력 오차는 정답 라벨 없이 잴 수 있어서, 보정 데이터만으로 중요한 단위를 고르는 기준으로 쓸 수 있음. Mixed 정책 비교 결과는 아래
- 전체 표: `results/imagenet/summary/output_conditions.csv`, `output_units.csv`, `output_rank_corr.csv`

### 보정 세트 반복 측정 (중간, seed 0·1)

사전학습 모델은 고정이라 실행마다 바뀌는 건 보정 이미지 2,048장뿐임. 그래서 보정 세트만 seed를 바꿔 새로 뽑고(train 묶음이 겹치지 않게) 같은 실험을 다시 돌림. rank/test는 그대로.
원래 seed 0~4 다섯 개를 돌리려 했는데 노트북 발열 때문에 seed 1에서 멈춤. seed 1은 조건별 정확도, 단위별 복원·교체, 최종 출력 오차까지 끝났고 정책별 승격(mixed)은 안 끝남. 그래서 아래는 seed 2개 결과라 잠정임.

조건별 test 정확도 (%), seed 0 / seed 1

| 모델 | W8A8 | W6A6 | W5A5 | W4A4 | W32A4 | W4A32 |
|---|---|---|---|---|---|---|
| ResNet-18 | 68.94 / 68.98 | 67.25 / 67.41 | 58.52 / 57.59 | 17.13 / 14.00 | 36.58 / 32.68 | 44.30 / 44.30 |
| DeiT-Tiny | 71.47 / 71.35 | 62.33 / 61.61 | 6.75 / 5.80 | 0.13 / 0.10 | 0.11 / 0.19 | 64.36 / 64.36 |

- W만 양자화(W4A32)는 보정이랑 상관없어서 완전히 같음. 흔들리는 건 활성값 쪽이고, A 4비트에서 3~4%p까지 차이 남
- 복원 이득 1위 단위는 두 seed 모두 같음: ResNet-18 stem(W4A4 16.75 ± 2.93%p, W5A5 6.17 ± 0.30%p), DeiT-Tiny block9(W5A5 9.29 ± 0.18%p, W6A6 1.65 ± 0.41%p)
- ρ(누적 NMSE vs 복원 이득): ResNet-18 W4A4 -0.94 / -0.82, W5A5 -0.63 / -0.60로 음의 상관 유지. DeiT-Tiny는 -0.06 ~ 0.27로 두 seed 모두 유의하지 않음
- 아직 못 본 것: 정책별 승격 결과가 보정 세트를 바꿔도 같은지, seed 3개 이상에서의 편차
- 표: `results/imagenet_calib/summary/` (conditions_repeat, units_repeat, rank_corr_seeds, rank_corr_repeat). seed 1 원본 요약은 `results/imagenet_calib/s1/summary/`

## 최종 출력 오차를 Mixed 정책 기준으로 쓰기

복원했을 때 최종 출력 오차가 많이 줄어드는 층(단위)부터 8비트로 올리는 정책 2개를 추가함. 기준 순위는 다른 정책처럼 rank 묶음에서만 정하고 test로 평가.

- 최종 출력 NMSE 감소 순위 (ImageNet 정책 이름 `out`)
- 최종 출력 KL 감소 순위 (`out_kl`)
- 복원 이득·단독 하락은 정답 라벨이 있어야 계산되는데, 이 두 개는 FP32 출력이랑만 비교해서 라벨이 필요 없음. 측정에 드는 순전파 횟수는 복원 이득과 같음

6-Conv, 상위 k개 층만 8비트 (test 정답률 %, 세 과제 평균, 5 seed). 64조합은 이미 다 평가돼 있어서 새로 돌리지 않고 찾아서 씀

| 층 고르는 기준 | k=1 | k=2 | k=3 |
|---|---|---|---|
| 최종 출력 KL 감소 | 76.17 | 91.40 | 96.45 |
| 최종 출력 NMSE 감소 | 76.16 | 89.14 | 94.94 |
| 복원 이득 | 76.17 | 90.66 | 95.10 |
| 앞층부터 | 73.98 | 82.99 | 94.89 |
| 누적 NMSE | 58.14 | 62.80 | 77.58 |
| 무작위 조합 평균 | 67.36 | 75.51 | 84.33 |
| rank 전수 조사 최적 | 78.44 | 93.08 | 97.99 |

같은 예산(평균 5·6·7비트)으로 고를 때는 다른 순위 기준들과 거의 같은 조합이 나와서 차이 없음 (98.67, 100.00, 99.97). 표는 `results/6conv_fold/summary/output_mixed.csv`

ImageNet, 상위 3개 단위만 8비트 (test 정답률 %, 괄호는 평균 가중치 비트)

| 모델 · 기준 비트 | 최종 출력 KL 감소 | 최종 출력 NMSE 감소 | 복원 이득 | 단독 하락 | 앞쪽부터 | 누적 NMSE |
|---|---|---|---|---|---|---|
| ResNet-18 W4A4 (17.13) | 54.80 (4.11) | 46.96 (5.34) | 54.80 (4.11) | 54.80 (4.11) | 50.05 (4.05) | 19.26 (7.05) |
| ResNet-18 W5A5 (58.52) | 67.73 (5.08) | 67.02 (5.96) | 67.73 (5.08) | 67.23 (5.32) | 67.37 (5.04) | 59.86 (7.46) |
| DeiT-Tiny W5A5 (6.75) | 32.93 (5.70) | 33.44 (5.55) | 32.93 (5.70) | 23.96 (5.55) | 18.85 (5.55) | 24.57 (5.57) |
| DeiT-Tiny W6A6 (62.33) | 65.51 (6.47) | 65.51 (6.47) | 66.10 (6.37) | 66.50 (6.37) | 65.66 (6.37) | 64.66 (6.38) |

- KL 감소 기준은 ResNet-18 두 조건, DeiT-Tiny W5A5에서 복원 이득 기준이랑 같은 단위를 고름 (ResNet stem·layer1.0·layer2.0, DeiT block8·9·11). 라벨 없이 같은 결과가 나온다는 뜻
- NMSE 감소 기준은 ResNet에서 layer4.0을 골라서(가중치가 많은 단위) 비트는 더 쓰고 정확도는 낮음. DeiT-Tiny W5A5에서는 33.44로 제일 높음
- DeiT-Tiny W6A6은 모든 정책이 64~67% 사이라 구분이 어려움. 여기서는 최종 출력 기준이 단독 하락·복원 이득보다 1%p 정도 낮음
- 상위 k개 비교라 정책마다 비트 비용이 다름. 같은 저장 비용 조건 비교는 아직 안 함
- ImageNet은 1회 측정
- 표는 `results/imagenet/summary/mixed_topk.csv` (정책 `out`, `out_kl`)

## 오차 전달 분석 (ResNet-18, DeiT-Tiny)

누적 NMSE 순위랑 복원 이득 순위가 왜 다른지 직접 재 본 실험. 단위 하나만 양자화하고, 그 오차가 뒤 단위들과 최종 출력(logit)에서 얼마가 되는지 잼.
rank 앞쪽 2,000장만 썼고(발열 때문에 줄임) 보정 세트는 하나(seed 0)라서 전부 잠정임. 정확도 차이 1~2%p는 해석 안 함.
"층 오차 크기와 민감도는 다르다", "층별 영향은 더해진다"는 건 이미 알려진 얘기임(HAWQ, ZeroQ 계열). 여기서는 그걸 Hessian 추정 없이 직접 측정해서 CNN이랑 ViT에서 어떻게 다른지 본 것.

### 오차 크기는 비슷한데 출력까지 가는 비율이 다름

![mechanism](results/imagenet_propagation/figures/fig7_mechanism.png)

- 단위 하나만 양자화했을 때 그 단위 출력의 오차(위 줄)는 단위마다 비슷함. ResNet-18 W4A4 0.09~0.21, DeiT-Tiny W5A5 0.07~0.13
- 그 오차가 최종 출력에서 얼마가 되는지(가운데 줄)는 10배 넘게 다르고, 복원 이득(아래 줄)은 이쪽을 따라감
- 증폭률 = 최종 출력 오차 / 단위 출력 오차 (상대 오차끼리의 비율이라 절대 배율은 아님)

| 모델 | 증폭률 |
|---|---|
| 6-Conv W4A4 (5 seed) | Conv1~5 2.2~4.2배, Conv6 0.16배 |
| ResNet-18 W4A4 | stem 3.9배, layer1.0 1.3배, 그 뒤 0.3~0.7배, layer4.1 0.11배 |
| DeiT-Tiny W5A5 | patch_embed 3.4배, block0 2.9배, block2~5 0.4~0.6배, block9~11 3.0~3.9배 (U자) |

복원 이득과의 순위 상관 ρ (rank 앞쪽 2,000장)

| 조건 | 누적 NMSE | 단위 출력 오차 | 그 단위가 만든 최종 출력 오차 |
|---|---|---|---|
| ResNet-18 W4A4 | -0.92 | -0.28 | 0.70 |
| ResNet-18 W5A5 | -0.62 | -0.22 | 0.92 |
| DeiT-Tiny W5A5 | 0.31 | 0.60 | 0.88 |

![propagation](results/imagenet_propagation/figures/fig6_propagation.png)

- ResNet-18: stem에서 생긴 오차 0.09가 뒤로 가면서 layer4.0에서 0.53까지 커짐. 반대로 layer4.1 자기 오차 0.20은 평균 풀링이랑 fc를 지나면 0.02가 됨
- 전부 양자화했을 때 layer4.1 위치의 누적 오차 1.50 중 layer4.1에서 새로 생긴 몫은 13%. 나머지는 앞에서 넘어온 것. DeiT-Tiny block11은 5%
  - (12/9 보완) 이 비율은 교차항과 비선형을 무시한 근사라 숫자 하나로 쓰면 안 됨. 정확히 나눈 값은 아래 "2차 발표 피드백 보완"의 "누적 오차를 자체 몫과 넘어온 몫으로 나눌 수 있는가"에 있음(재는 방법에 따라 11~20%)
- 누적 NMSE가 뒤 단위일수록 큰 건 넘어온 오차가 쌓여서이고, 그 단위를 복원해도 넘어온 오차는 안 없어짐

### 단위별 오차를 더하면 조합의 오차가 예측되는가

단위마다 비트를 다르게 준 무작위 조합(ResNet-18 60개, DeiT-Tiny 40개)을 실제로 평가하고, 단일 측정값(단위 하나만 그 비트로 양자화했을 때의 최종 출력 NMSE)을 더한 예측이랑 비교함.

![additivity](results/imagenet_propagation/figures/fig8_additivity.png)

| 모델 | 비트 묶음 | 실제 / 예측 (중앙값, 범위) | 예측-실제 순위 상관 | 예측 오차-정확도 순위 상관 |
|---|---|---|---|---|
| ResNet-18 | {6,8} | 1.02 (0.95~1.17) | 0.99 | -0.58 |
| ResNet-18 | {5,6,8} | 1.01 (0.95~1.14) | 0.98 | -0.97 |
| ResNet-18 | {4,5,6,8} | 1.04 (0.89~1.29) | 0.98 | -0.98 |
| ResNet-18 | {4,8} | 1.08 (0.95~1.26) | 0.98 | -0.96 |
| DeiT-Tiny | {6,8} | 1.03 (0.96~1.05) | 0.99 | -0.79 |
| DeiT-Tiny | {5,6,8} | 1.01 (0.76~1.08) | 0.88 | -0.69 |
| DeiT-Tiny | {4,5,6,8} | 0.58 (0.49~1.06) | 0.60 | -0.70 |
| DeiT-Tiny | {4,8} | 0.46 (0.21~1.02) | 0.72 | -0.95 |

- ResNet-18은 4비트 단위가 섞여도 합으로 예측이 됨. 단일 측정 40번(단위 10개 x 비트 4종)으로 조합의 오차 순위를 거의 맞춤
- DeiT-Tiny는 예측값이 1 근처까지는 맞고, 그보다 크면 실제 오차가 2 근처에서 더 안 커져서(출력이 이미 망가진 상태) 예측이 과하게 나옴. 4비트 단위가 들어가면 대부분 이 구간
- {6,8}에서 정확도 상관이 낮은 건 정확도가 거의 안 변하는 구간이라 그럼
- 4·8비트 조합 전수(DeiT-Tiny 16,384개)를 다 돌리는 대신, 맞는 구간에서는 이 예측으로 후보를 먼저 추릴 수 있음. 아직 Pareto 선택에 써 보지는 않음

### W와 A 중 어느 쪽인가

- ResNet-18 stem(4비트): W만 양자화하면 최종 출력 오차 0.14(정확도 -6.0%p), A만 하면 0.32(-15.1%p). 다른 단위는 W, A가 비슷하거나 W가 더 큼
- DeiT-Tiny(5비트): 모든 블록에서 오차의 92~99%가 A에서 옴. W만 5비트로 하면 최종 출력 오차 0.003~0.02

### 보정 방법을 바꿔도 같은가

활성값 범위를 min-max 대신 분위수로 잡아 봄(표본 근사). rank 앞쪽 2,000장 정확도(%)

| 모델 | 보정 | W4A4 | W5A5 | W6A6 | W8A8 |
|---|---|---|---|---|---|
| ResNet-18 | min-max | 16.75 | 59.50 | 67.70 | 69.95 |
| ResNet-18 | 99.99 백분위수 | 39.05 | 64.40 | 69.55 | 69.65 |
| ResNet-18 | 99.9 백분위수 | 41.25 | 64.85 | 68.40 | 69.25 |
| DeiT-Tiny | min-max | 0.05 | 6.55 | 62.05 | 72.30 |
| DeiT-Tiny | 99.99 백분위수 | 0.65 | 31.75 | 51.35 | 56.75 |
| DeiT-Tiny | 99.9 백분위수 | 15.95 | 41.80 | 47.40 | 48.40 |

- ResNet-18은 분위수로 잡으면 4비트 정확도가 두 배 넘게 오르는데, 복원 이득 1위는 여전히 stem(+14.0%p)이고 ρ(누적 NMSE, 복원 이득)도 -0.92로 같음. min-max 때문에 생긴 결과는 아님
- DeiT-Tiny는 반대로 8비트에서도 72.30 -> 56.75로 떨어짐. 극단값 0.01%를 잘랐을 뿐인데 무너짐

![tokens](results/imagenet_propagation/figures/fig9_tokens.png)

- 이유를 보려고 블록 출력 오차를 cls 토큰과 patch 토큰으로 나눠 잼(블록 하나만 W5A5)
- min-max: 앞·중간 블록은 cls 오차가 0.03 정도로 작은데 block8부터 커져서 block9~11은 0.36~0.42 (patch는 계속 0.1 근처). 분류기는 cls 토큰만 읽으니까 뒤쪽 블록이 최종 출력을 크게 흔드는 것과 맞음
- 99.99 백분위수: patch 오차는 0.02로 줄지만 block0~5에서 cls 오차가 0.42~0.49가 됨. 이 블록들은 하나만 양자화해도 정확도가 6~9%p 떨어짐. 잘려 나간 극단값이 cls 토큰 쪽이었다는 뜻으로 보임(직접 확인은 아직 안 함)
- 범위 하나로는 cls 토큰과 patch 토큰을 둘 다 맞추기 어려워 보임. cls 토큰에 범위를 따로 주는 실험은 아직 안 함
- 이 경우는 가산성도 안 맞음: block0~5는 하나만 양자화하면 각각 6~9%p 떨어지는데, 전부 양자화한 상태에서 하나만 복원하면 1~5%p만 회복됨(다른 블록에서 또 잘리기 때문으로 보임)

### 한계

- rank 앞쪽 2,000장, 보정 세트 1개, 측정 1회. 반복 측정은 안 함
- 무작위 조합은 전수가 아님. ResNet-18 1,024조합 전수로 예측을 검증하는 건 아직 안 함
- 분위수 보정은 표본 160만 개로 한 근사
- 표: `results/imagenet_propagation/summary/` (units, matrix, rank_corr, additivity, additivity_family, split, calib, sixconv)

## DeiT-Tiny: cls 토큰과 채널에 범위를 따로 주기

오차 전달 분석에서 "범위 하나로는 cls 토큰과 patch 토큰을 둘 다 못 맞추는 것 같다"고 한 걸 확인한 실험.
W는 그대로 두고 블록 출력 A의 범위만 바꿈. 방식 비교는 rank 앞쪽 2,000장, 그중 고른 4개만 test 1만 장으로 다시 평가함. 보정 세트 1개, 측정 1회라 잠정임.

### 블록 출력에서 cls 토큰과 patch 토큰의 값 범위 (보정 2,048장)

| 블록 | cls 최댓값 | patch 최댓값 | patch 99.99 백분위수 |
|---|---|---|---|
| block0 | 15.3 | 8.8 | 4.0 |
| block4 | 11.5 | 5.4 | 3.1 |
| block8 | 10.9 | 19.3 | 12.5 |
| block11 | 10.9 | 26.7 | 18.7 |

- 앞쪽 블록(block0~5)은 cls 토큰 값이 patch보다 훨씬 큼. 범위를 분위수로 자르면 cls가 잘려 나감
- 뒤쪽 블록(block8~11)은 patch 값이 더 커서 범위가 patch에 맞춰지고, cls는 그 넓은 범위의 눈금으로 양자화됨
- 전체 표: `results/deit_tokens/summary/ranges.csv`

### 범위 방식별 정확도

rank 앞쪽 2,000장 (FP32 72.60%)

| 방식 | 블록당 범위 수 | W4A4 | W5A5 | W6A6 | W8A8 |
|---|---|---|---|---|---|
| 범위 하나, min-max (기본 규칙) | 1 | 0.05 | 6.55 | 62.05 | 72.30 |
| 범위 하나, 99.99 백분위수 | 1 | 0.65 | 31.75 | 51.35 | 56.75 |
| cls 1개 + patch 1개, 둘 다 min-max | 2 | 0.80 | 51.70 | 69.50 | 72.40 |
| cls min-max + patch 99.99 백분위수 | 2 | 5.95 | 57.90 | 70.30 | 72.10 |
| 토큰 위치마다 | 197 | 4.00 | 58.30 | 69.35 | 72.25 |
| 채널마다 | 192 | 35.10 | 67.50 | 71.30 | 72.55 |
| cls 1개 + patch 채널마다 | 193 | 27.95 | 63.75 | 70.75 | 72.60 |
| cls 채널마다 + patch 채널마다 | 384 | 43.75 | 67.90 | 71.15 | 72.25 |

test 1만 장 (FP32 71.90%, rank에서 고른 4개만)

| 방식 | W4A4 | W5A5 | W6A6 | W8A8 |
|---|---|---|---|---|
| 범위 하나, min-max (기본 규칙) | 0.13 | 6.75 | 62.33 | 71.47 |
| cls min-max + patch 99.99 백분위수 | 5.17 | 58.10 | 68.33 | 71.55 |
| 채널마다 | 33.22 | 65.50 | 70.44 | 71.70 |
| cls 채널마다 + patch 채널마다 | 43.01 | 67.25 | 70.59 | 71.78 |

- cls 토큰에 범위 하나만 따로 줘도 W5A5가 6.75 -> 58.10%, W6A6이 62.33 -> 68.33%로 올라옴(test). 토큰 위치마다 범위를 준 것(rank 58.30%)과 같은 수준이라, 토큰별 범위의 효과는 대부분 cls 하나에서 나오는 것으로 보임
- 4비트는 cls 분리만으로는 안 되고(5.17%) 채널별 범위가 필요함(33.22%). 채널 간 범위 차이는 FQ-ViT가 이미 지적한 문제
- 둘을 합치면 4비트에서 43.01%로 가장 높음. cls 분리와 채널 분리가 서로 다른 부분을 잡는 것으로 보임. 대신 cls도 채널별로 줘야 하고, cls에 범위 하나만 주고 patch만 채널별로 하면 채널별만 쓴 것보다 낮음(rank 27.95 vs 35.10%)
- 전부 W5A5로 양자화했을 때 block11 출력의 cls 토큰 오차(NMSE): 범위 하나 1.31 -> cls 분리 0.50~0.74 -> 채널별 0.26 -> 둘 다 0.16 (`tokens.csv`)

### 관련 연구와 한계

- cls 토큰이 양자화에 취약하다는 건 PTQ4VM(Visual Mamba)이, 토큰 이상치가 범위를 부풀린다는 건 RegCache(CLIP, DINOv2 등)가, 채널 간 범위 차이는 FQ-ViT가 이미 다룸. 여기서 한 건 지도학습 DeiT에서 층별 복원 -> 오차 전달 -> 토큰별 오차 순서로 원인을 좁히고, cls 하나만 분리한 최소 방식이 토큰별·채널별 방식에 비해 어느 정도인지 비교한 것
- 모의 양자화라 정확도만 봄. 토큰별·채널별 범위를 실제 정수 연산에 쓰려면 뒤 연산(LayerNorm, 행렬곱)에서 scale을 맞추는 비용이 생기는데 그건 따지지 않음
- DeiT-Tiny 하나, 보정 세트 1개, 측정 1회. rank 2,000장으로 방식을 고른 뒤 test를 평가함
- cls + patch 분위수 방식의 분위수는 표본 근사

## ResNet-18 4·8비트 전수 비교: 같은 저장 용량에서 Uniform 대 Mixed-Precision

1차 발표 코멘트("동일한 저장 용량에서 Uniform과 Mixed-Precision의 정확도 비교")와 계획서 2.2, 2.3절의 실험.
단위 10개 각각에 W4A4 또는 W8A8을 배정한 2^10 = 1,024개 조합을 rank 5,000장으로 전부 평가하고, 추정 저장 용량 대 정확도의 Pareto 후보를 고름.
후보는 rank로만 정하고 test 1만 장은 그 후보에만 씀. 보정 세트 1개, 측정 1회라 잠정임.

- 저장 용량은 계획서 4절 규칙으로 계산함(가중치 수 x 비트 + bias 32비트 + scale 등 메타데이터 23KB). 실제 파일 크기를 잰 건 아님
- ResNet-18이 한 줄로 이어진 구조라 앞쪽 단위의 계산을 조합끼리 같이 써서 30분 정도에 끝남. 조합 9개는 모델 전체를 따로 돌린 것과 logit이 완전히 같은 걸 확인함(`--check`)

### 같은 저장 용량 비교

| 설정 | 단위별 비트 (stem ... fc) | 저장 용량 | FP32 대비 | rank | test |
|---|---|---|---|---|---|
| FP32 | | 46.74MB | 100% | 70.42 | 69.19 |
| 전 단위 4비트 | 4 4 4 4 4 4 4 4 4 4 | 5.89MB | 12.6% | 16.92 | 17.13 |
| stem~layer2.0만 8비트 | 8 8 8 8 4 4 4 4 4 4 | 6.08MB | 13.0% | 60.78 | 59.37 |
| 전 단위 5비트 | 5 5 5 5 5 5 5 5 5 5 | 7.35MB | 15.7% | 60.02 | 58.52 |
| stem~layer3.1만 8비트 | 8 8 8 8 8 8 8 4 4 4 | 7.28MB | 15.6% | 67.62 | 66.22 |
| stem~layer3.1 + fc 8비트 | 8 8 8 8 8 8 8 4 4 8 | 7.53MB | 16.1% | 68.62 | 66.86 |
| 전 단위 6비트 | 6 6 6 6 6 6 6 6 6 6 | 8.81MB | 18.8% | 68.60 | 67.25 |
| 전 단위 8비트 | 8 8 8 8 8 8 8 8 8 8 | 11.73MB | 25.1% | 70.40 | 68.94 |

![fig12](results/imagenet_quantization/figures/fig12_pareto.png)

- 전 단위 5비트(7.35MB)와 같은 용량 이하에서 4·8비트 조합이 test 66.22%로 7.7%p 높음(58.52%)
- 앞쪽 4개 단위만 8비트로 올린 조합(6.08MB)이 전 단위 5비트보다 17% 작으면서 정확도는 더 높음(59.37 vs 58.52%)
- 전 단위 6비트(8.81MB) 용량에서는 차이가 없음. 그 용량 이하에서 가장 좋은 조합이 rank 68.62 vs 68.60%, test 66.86 vs 67.25%. 대신 용량은 14% 작음(7.53MB)
- 그래서 Mixed의 이득은 낮은 용량 구간에서 크고 6비트 근처에서는 사라짐. 여기서는 4비트와 8비트 둘만 섞었으므로 5·6비트까지 섞으면 달라질 수 있음(뒤의 "ResNet-18: 5·6비트까지 섞기" 절에서 함)

### 어느 단위를 올리느냐가 결과를 정함

- 같은 수의 단위를 8비트로 올려도 고르는 단위에 따라 rank 정확도가 크게 다름. 3개를 올린 120개 조합이 19.64~56.50%, 5개를 올린 252개 조합이 26.86~63.54%
- 전 단위 5비트 용량 이하인 조합 238개 중 그보다 정확도가 높은 건 27개뿐임. 아무렇게나 섞으면 Uniform보다 나쁨
- Pareto 후보 17개는 전부 "앞쪽 단위부터 차례로 8비트"인 조합임. 가중치의 72%가 있는 layer4.0, layer4.1은 마지막에야 올라감
- 오차 전달 분석의 결과(앞쪽 단위의 오차가 출력까지 크게 전달되고 뒤쪽은 묻힘)와 같은 방향이고, 앞쪽 단위는 가중치 수도 적어서 올리는 비용이 쌈

### 탐욕 경로

전체 4비트에서 시작해 "rank 정확도 증가 / 저장 바이트 증가"가 가장 큰 단위를 하나씩 8비트로 올리는 방법.

| 단계 | 올린 단위 | 저장 용량 | rank | test |
|---|---|---|---|---|
| 0 | | 5.89MB | 16.92 | 17.13 |
| 1 | stem | 5.89MB | 35.36 | 34.26 |
| 2 | layer1.0 | 5.93MB | 45.22 | 43.88 |
| 3 | layer1.1 | 5.96MB | 51.32 | 50.05 |
| 4 | layer2.0 | 6.08MB | 60.78 | 59.37 |
| 5 | layer2.1 | 6.23MB | 62.64 | 61.80 |
| 6 | layer3.1 | 6.82MB | 65.82 | 64.46 |
| 7 | fc | 7.07MB | 66.92 | 65.30 |
| 8 | layer3.0 | 7.53MB | 68.62 | 66.86 |
| 9 | layer4.0 | 9.37MB | 70.08 | 68.59 |
| 10 | layer4.1 | 11.73MB | 70.40 | 68.94 |

- 탐욕 경로의 11개 조합이 전부 전수 Pareto 후보 위에 있음(같은 용량 이하의 전수 최고 정확도와 차이 0). 전수 1,024번 대신 55번 평가로 같은 조합을 찾을 수 있다는 뜻
- Pareto 후보 17개 중 6개는 탐욕 경로에 없음. 경로가 지나가지 않는 용량 구간의 후보들임
- 전체 표: `results/imagenet_quantization/summary/resnet18_mixed_4_8.csv`(1,024개), `resnet18_pareto.csv`, `resnet18_greedy.csv`, `resnet18_same_storage.csv`

### 한계

- 보정 세트 1개. 후보를 rank로 골랐기 때문에 후보의 rank 정확도는 조금 높게 나올 수 있음. 그래서 test 값을 같이 적음
- 4비트와 8비트만 섞음. DeiT-Tiny는 조합이 16,384개라 여기서는 하지 않음(뒤의 "DeiT-Tiny: 블록별 4·8비트 배분" 절에서 함)
- 저장 용량은 추정치이고 추론 속도·메모리는 재지 않음(모의 양자화)

## DeiT-Tiny: cls 토큰만 따로 다루면 뒤쪽 블록의 증폭이 사라지는가

오차 전달 분석에서 DeiT의 증폭률이 앞쪽과 뒤쪽 블록에서 높은 U자였고, 뒤쪽이 높은 원인으로 cls 토큰을 의심했음.
이걸 직접 확인하려고 cls 토큰(197개 중 1개)만 8비트로 양자화하고 증폭률을 다시 잼. 이름 뒤의 +c8이 그 표시임.
`범위 하나 +c8`은 범위는 그대로 두고 cls 토큰의 눈금만 촘촘하게 한 것이라, 범위가 안 맞는 문제와 눈금이 거친 문제를 나눠 볼 수 있음.
rank 앞쪽 2,000장, 증폭률은 보정 seed 0, 정확도는 보정 seed 0·1. 잠정임.

### 증폭률 (단위 하나만 W5A5, 최종 출력 오차 ÷ 그 단위 출력 오차)

| 단위 | 범위 하나 (기본) | 범위 하나 +c8 | cls 분리 +c8 |
|---|---|---|---|
| patch_embed | 3.44 | 3.44 | 3.44 |
| block0 | 2.95 | 2.96 | 2.03 |
| block2~5 | 0.43~0.55 | 0.23~0.49 | 0.32~0.57 |
| block8 | 2.10 | 0.23 | 0.22 |
| block9 | 3.04 | 0.19 | 0.16 |
| block10 | 3.93 | 0.16 | 0.13 |
| block11 | 3.87 | 0.09 | 0.07 |

- cls 토큰 하나만 8비트로 올리면 뒤쪽 블록(block8~11)의 증폭률이 2.1~3.9에서 0.09~0.23으로 떨어짐. 앞쪽(patch_embed, block0)은 그대로임
- 그 단위 출력에서 잰 cls 토큰 오차(NMSE)도 block9~11에서 0.36~0.42 -> 0.008~0.010으로 줄어듦
- 그래서 U자의 오른쪽은 cls 토큰 때문이고, 왼쪽은 ResNet-18과 같은 이유(앞에서 생긴 오차가 뒤로 전달됨)로 보임
- 복원 이득 1위도 바뀜: 기본은 block9(+8.7%p), cls를 8비트로 올리면 patch_embed(+7.55%p)
- 전체 표: `results/deit_cls/summary/units.csv`

### 정확도

rank 앞쪽 2,000장, W5A5 (FP32 72.60%). 활성값 평균 비트는 블록 출력의 토큰 평균

| 방식 | 활성값 평균 비트 | 보정 seed 0 | 보정 seed 1 |
|---|---|---|---|
| 범위 하나 (기본) | 5.00 | 6.55 | 5.25 |
| 범위 하나 +c8 | 5.02 | 46.85 | 44.80 |
| cls 분리 (둘 다 min-max) | 5.00 | 51.70 | 49.80 |
| cls 분리 (둘 다 min-max) +c8 | 5.02 | 57.35 | 56.60 |
| cls 분리 (patch는 99.99 백분위수) | 5.00 | 57.90 | 58.75 |
| cls 분리 (patch는 99.99 백분위수) +c8 | 5.02 | 63.20 | 64.60 |
| 채널마다 | 5.00 | 67.50 | 66.95 |
| cls 채널마다 + patch 채널마다 | 5.00 | 67.90 | 67.95 |
| cls 채널마다 + patch 채널마다 +c8 | 5.02 | 67.85 | 68.65 |

test 1만 장 (FP32 71.90%, 보정 seed 0. 평가할 방식은 rank 결과를 보기 전에 정함)

| 방식 | W4A4 | W5A5 | W6A6 | W8A8 |
|---|---|---|---|---|
| 범위 하나 (기본) | 0.13 | 6.75 | 62.33 | 71.47 |
| 범위 하나 +c8 | 0.69 | 46.40 | 67.55 | 71.47 |
| cls 분리 (patch는 99.99 백분위수) | 5.17 | 58.10 | 68.33 | 71.55 |
| cls 분리 (patch는 99.99 백분위수) +c8 | 9.53 | 62.54 | 69.29 | 71.55 |
| cls 채널마다 + patch 채널마다 | 43.01 | 67.25 | 70.59 | 71.78 |
| cls 채널마다 + patch 채널마다 +c8 | 43.92 | 66.86 | 70.69 | 71.78 |

- cls 토큰 하나만 8비트로 올려도 W5A5가 6.75 -> 46.40%(test). 활성값 평균 비트는 0.02 늘어남
- 범위 분리와 8비트를 같이 쓰면 더 올라감(58.10 -> 62.54%). 범위가 안 맞는 문제와 눈금이 거친 문제가 따로 있는 것으로 보임
- 채널별 범위를 쓰면 cls를 8비트로 올려도 차이가 없음(67.25 vs 66.86%). 채널별 범위가 cls 문제를 이미 대부분 해결한 것으로 보임
- 4비트는 cls만 챙겨서는 안 됨(9.53%). 채널별 범위가 필요함(43.01%)
- 보정 세트를 바꿔도 방식 순서가 같고 차이는 2%p 이내

### 한계

- 원리가 새로운 건 아님. cls 토큰에 step을 따로 주는 건 PTQ4VM(Visual Mamba)이 이미 함. 여기서 한 건 ViT에서 "뒤쪽 블록의 증폭이 cls 토큰 때문"이라는 걸 증폭률로 직접 확인한 것
- rank 2,000장이라 정확도 1~2%p 차이는 해석하지 않음. DeiT-Tiny 하나만 봄
- 토큰마다 비트나 scale이 다르면 실제 정수 연산에서는 scale을 맞추는 단계가 필요함. 모의 양자화라 그 비용은 재지 않음
- 뒤쪽 블록에서 patch 토큰 값이 왜 커지는지는 확인하지 않음

## 과업 비교: 같은 ResNet-18을 다른 문제에 쓰면 민감한 단위가 달라지는가

1차 발표 코멘트("같은 모델을 서로 다른 문제에 적용")를 받아서 한 실험.
ImageNet 사전학습 ResNet-18의 모든 층을 CIFAR-10, CIFAR-100, Flowers102에 각각 미세조정하고, ImageNet 때와 같은 양자화 규칙·단위 10개·입력 224x224로 층별 분석을 다시 돌림.
미세조정 seed 1개, 보정 세트 1개, 단위별 분석은 rank 앞쪽 2,000장. 잠정임.

### 설정 (잠정, 팀 확인 필요)

- 미세조정: SGD lr 0.01 cosine, batch 64, CIFAR 3 epoch, Flowers102 30 epoch. 세 과업에 같은 규칙
- CIFAR(32x32)는 모델에 넣기 직전에 224로 키움. Flowers102는 ImageNet과 같은 전처리
- 분할: calib 2,048장(Flowers102는 2,040장)은 train에서, rank와 test는 공식 test에서 겹치지 않게 뽑음. 번호는 `data/splits/tasks_*.json`
- Flowers102는 디스크 때문에 rank 2,000장, test 2,000장만 씀(공식 test 6,149장 중)

### 조건별 정확도 (test, %)

| 과업 | 클래스 수 | FP32 | W8A8 | W6A6 | W5A5 | W4A4 | W4A32 | W32A4 |
|---|---|---|---|---|---|---|---|---|
| ImageNet | 1,000 | 69.19 | 68.94 | 67.25 | 58.52 | 17.13 | 44.30 | 36.58 |
| Flowers102 | 102 | 93.50 | 93.25 | 92.30 | 86.50 | 56.35 | 81.40 | 68.95 |
| CIFAR-100 | 100 | 80.72 | 80.60 | 79.42 | 73.12 | 53.28 | 75.50 | 61.50 |
| CIFAR-10 | 10 | 95.38 | 95.30 | 95.42 | 94.22 | 81.64 | 92.20 | 89.76 |

- 4비트에서의 하락: ImageNet 52%p, Flowers102 37%p, CIFAR-100 27%p, CIFAR-10 14%p
- 클래스 수가 비슷한 Flowers102와 CIFAR-100이 다르게 나와서 클래스 수만으로는 설명되지 않음
- 네 과업 모두 A만 4비트(W32A4)가 W만 4비트(W4A32)보다 더 떨어짐

### 단위별 지표 (W4A4)

| 지표 | ImageNet | Flowers102 | CIFAR-100 | CIFAR-10 |
|---|---|---|---|---|
| stem 증폭률 | 3.94 | 3.34 | 2.33 | 1.55 |
| layer4.1 증폭률 | 0.11 | 0.06 | 0.04 | 0.02 |
| stem 복원 이득 (%p) | 18.15 | 22.70 | 13.35 | 4.00 |
| 그 이득 / (FP32 − 전부 양자화) | 0.34 | 0.62 | 0.49 | 0.29 |
| 복원 이득 1위 | stem | stem | stem | layer1.1 |
| 누적 NMSE 1위 | layer4.1 | layer4.0 | layer4.0 | layer4.0 |
| ρ(누적 NMSE, 복원 이득) | −0.92 | −0.27 | −0.78 | −0.33 |

![fig10](results/tasks/figures/fig10_tasks.png)

![fig11](results/tasks/figures/fig11_bits.png)

- 단위 10개의 증폭률 순서는 네 과업에서 거의 같음. 과업 쌍 6개의 Spearman ρ가 0.87~0.98 (`task_corr.csv`)
- 누적 NMSE가 가장 큰 단위는 네 과업 모두 뒤쪽 블록이고, 복원 이득은 앞쪽 단위가 큼. 누적 NMSE 순위가 복원 순위와 안 맞는다는 결과는 네 과업 모두에서 나옴(ρ가 전부 음수)
- 달라지는 건 크기임. stem 증폭률이 CIFAR-10 1.55 < CIFAR-100 2.33 < Flowers102 3.34 < ImageNet 3.94
- 그래서 과업이 바뀌면 "얼마나 민감한가"는 달라지고 "어디가 민감한가"는 유지되는 것으로 보임
- 전체 표: `results/tasks/summary/units.csv`, `rank_corr.csv`, `split.csv`

### 한계

- 미세조정 seed 1개라 과업 간 차이가 seed 차이보다 큰지는 확인하지 않음
- Flowers102는 학습 이미지가 2,040장뿐이라 가중치가 ImageNet 모델에서 덜 바뀌었을 수 있음. ImageNet과 비슷하게 나온 이유일 수 있는데 확인하지 않음
- 분류기만 바꾸는 방식(linear probe)과의 비교는 하지 않음. 그걸 하면 차이가 가중치 변화에서 오는지 데이터에서 오는지 나눠 볼 수 있음
- CIFAR-10 W5A5는 FP32와 1.75%p 차이라 복원 이득 순위에 의미가 거의 없음

## ResNet-18: 5·6비트까지 섞기 (4·5·6·8비트)

2차 발표에서 남긴 과제 중 하나. 앞 절에서는 4비트와 8비트 둘만 섞었는데, 단위마다 4·5·6·8비트 중 하나를 고르게 하면 같은 용량에서 더 나아지는지 봄.
조합이 4^10 = 1,048,576개라 전부 돌릴 수는 없어서 아래 묶음만 평가함(rank 5,000장, 새로 평가한 조합 1,330개). 어떤 묶음을 넣을지는 잠정이고 팀 확인이 필요함.

| 묶음 | 내용 | 조합 수 |
|---|---|---|
| front | 입력 쪽 단위일수록 비트가 같거나 많음 | 286 |
| back | 출력 쪽 단위일수록 비트가 같거나 많음 | 286 |
| gain | W4A4에서 복원 효과가 큰 단위일수록 비트가 같거나 많음 | 286 |
| single | 단위 하나만 4·5·6비트, 나머지 8비트 | 30 |
| add_nmse, add_kl | single 30개로 잰 단위별 오차를 더해서 용량 한도마다 예측 오차가 가장 작은 조합 | 39, 38 |
| random | 단위마다 비트를 무작위로 (seed 0) | 500 |
| greedy | 전체 4비트에서 한 단위를 한 단계씩 올리는 탐욕 경로 | 31 |
| b48 | 앞 절의 4·8비트 전수 표를 그대로 합침 | 1,024 |

후보는 rank로만 고르고 test 1만 장은 고른 후보에만 씀. 평가 방법(앞쪽 계산을 조합끼리 같이 쓰는 방식)은 앞 절과 같고 `src/bit_search.py`로 옮겨서 DeiT-Tiny와 같이 씀.

### 같은 저장 용량 비교

| 용량 한도 | 고른 방법 | 단위별 비트 (stem ... fc) | 저장 용량 | rank | test |
|---|---|---|---|---|---|
| 전 단위 5비트 | 전 단위 5비트 | 5 5 5 5 5 5 5 5 5 5 | 7.35MB | 60.02 | 58.52 |
| | 4·8비트만 (전수 최고) | 8 8 8 8 8 8 8 4 4 4 | 7.28MB | 67.62 | 66.22 |
| | 무작위 500개 중 최고 | 8 8 5 6 8 5 8 5 4 4 | 7.30MB | 68.08 | 67.36 |
| | front 최고 | 8 8 8 8 6 6 6 5 4 4 | 7.14MB | 69.04 | 67.64 |
| | 오차 합 예측 (add_nmse, add_kl 같음) | 8 8 8 8 6 5 6 5 4 6 | 7.15MB | 69.32 | 68.14 |
| | gain 최고 | 8 8 8 8 8 5 6 5 4 5 | 7.16MB | 69.34 | 68.19 |
| | 평가한 것 전체에서 rank 최고 | 8 8 8 8 6 6 6 5 4 5 | 7.20MB | 69.48 | 67.86 |
| 전 단위 6비트 | 전 단위 6비트 | 6 6 6 6 6 6 6 6 6 6 | 8.81MB | 68.60 | 67.25 |
| | 4·8비트만 (전수 최고) | 8 8 8 8 8 8 8 4 4 8 | 7.53MB | 68.62 | 66.86 |
| | 무작위 500개 중 최고 | 8 6 8 6 8 8 6 5 6 5 | 8.61MB | 69.52 | 68.35 |
| | front 최고 | 8 8 8 6 6 6 6 5 5 5 | 7.73MB | 70.00 | 68.36 |
| | 평가한 것 전체에서 rank 최고 (오차 합 예측이 고른 조합) | 8 8 8 8 8 8 6 6 5 6 | 8.62MB | 70.28 | 68.64 |
| | gain 최고 (탐욕 경로와 같음) | 8 8 8 8 8 6 8 6 5 6 | 8.68MB | 70.22 | 68.65 |

FP32는 rank 70.42%, test 69.19%. 전 단위 8비트(11.73MB)는 test 68.94%.

![fig15](results/imagenet_quantization/figures/fig15_bits4568.png)

- 전 단위 5비트 용량에서 4·5·6·8비트 조합이 test 67.86%로 전 단위 5비트보다 9.3%p, 4·8비트만 섞은 최고 조합보다 1.6%p 높음
- 전 단위 6비트 용량에서는 4·8비트만으로는 균등을 못 넘었는데(66.86 vs 67.25%) 5·6비트를 넣으면 68.64%로 1.4%p 높음. 앞 절에서 "6비트 근처에서는 이득이 사라진다"고 한 건 4·8비트만 썼기 때문이었음
- 7.20MB(전 단위 8비트의 61%)에서 test 67.86%로 전 단위 8비트와 1.1%p 차이
- 묶음 사이의 차이(test 67.4~68.2%)는 작음. test 1만 장의 표준오차가 0.5%p 정도라 어느 묶음이 제일 좋다고 하기는 어려움

### 비트를 어느 쪽에 더 주느냐

- back 묶음(출력 쪽에 더 많이)에서는 두 용량 한도 모두 균등 비트를 넘은 조합이 없음
- front 묶음은 5비트 한도 이하 167개 중 130개가, 6비트 한도 이하 261개 중 59개가 균등 비트보다 rank가 높음
- 무작위 조합은 5비트 한도 이하 94개 중 31개, 6비트 한도 이하 322개 중 5개만 균등 비트보다 높음. 무작위로 섞으면 대부분 균등보다 나쁘지만 500개 중 제일 좋은 건 front 최고와 0.3%p 차이임
- 5비트 한도에서 고른 조합들은(무작위 제외) 공통으로 stem~layer2.0이 8비트, layer4.1이 4비트임. layer4.1은 가중치가 가장 많은 단위인데 혼자 4비트로 내려도 rank가 0.32%p만 떨어짐(stem은 18.42%p)

### 단위 하나씩 잰 오차를 더해서 조합을 고르기

단위 하나만 4·5·6비트로 내린 30개 조합에서 최종 출력 오차 증가분을 재고, 조합의 오차는 그 합으로 예측함. 용량 한도마다 예측 오차가 가장 작은 조합을 전체 4^10개에서 고름.

- 무작위 500개 조합에서 예측 KL과 실제 rank 정확도의 Spearman 상관이 -0.989, 새로 평가한 1,330개 전체에서 -0.995
- 실제 KL은 예측보다 중앙값으로 1.23배 큼. 크기는 작게 예측하지만 순서는 맞음
- 이렇게 고른 조합의 test가 5비트 한도 68.14%, 6비트 한도 68.64%로 직접 평가해서 고른 것과 같은 수준임. 30번 측정으로 후보를 정할 수 있다는 뜻
- 오차 전달 분석 절에서 "아직 Pareto 선택에 써 보지는 않음"이라고 한 걸 여기서 해 본 것

### 보정 세트를 바꿔도 같은가 (seed 0, 1)

조합은 seed 0의 rank로 고른 그대로 두고, 양자화 범위를 정하는 보정 이미지 묶음만 seed 1로 바꿔서 test를 다시 잼. 다시 잰 조합은 72개(rank Pareto 후보, 탐욕 경로, 위 표의 조합).

| 용량 한도 | 고른 방법 | test (seed 0) | test (seed 1) | 차이 |
|---|---|---|---|---|
| 전 단위 5비트 | 전 단위 5비트 | 58.52 | 57.59 | -0.93 |
| | 4·8비트만 (전수 최고) | 66.22 | 66.67 | +0.45 |
| | 무작위 500개 중 최고 | 67.36 | 67.23 | -0.13 |
| | front 최고 | 67.64 | 67.46 | -0.18 |
| | 오차 합 예측 | 68.14 | 68.21 | +0.07 |
| | gain 최고 | 68.19 | 68.27 | +0.08 |
| | 평가한 것 전체에서 rank 최고 | 67.86 | 68.05 | +0.19 |
| 전 단위 6비트 | 전 단위 6비트 | 67.25 | 67.41 | +0.16 |
| | 4·8비트만 (전수 최고) | 66.86 | 67.05 | +0.19 |
| | 무작위 500개 중 최고 | 68.35 | 68.57 | +0.22 |
| | front 최고 | 68.36 | 68.23 | -0.13 |
| | 평가한 것 전체에서 rank 최고 | 68.64 | 68.73 | +0.09 |
| | gain 최고 | 68.65 | 68.82 | +0.17 |
| | 전 단위 8비트 (11.73MB) | 68.94 | 68.98 | +0.04 |

- test가 65% 이상인 조합 41개에서는 두 seed의 차이가 평균 0.17%p, 최대 0.45%p임
- 5·6비트를 넣은 조합이 균등 비트보다 높다는 결과는 seed 1에서도 같음(5비트 한도 +9.3 → +10.5%p, 6비트 한도 +1.4 → +1.3%p). 4·8비트만 섞은 것보다 높다는 것도 같음(5비트 한도 +1.6 → +1.4%p, 6비트 한도 +1.8 → +1.7%p)
- gain, 오차 합 예측, 전체 rank 최고 사이의 차이(0.3%p 이하)는 seed를 바꿨을 때의 차이와 비슷한 크기라 순서를 말할 수 없음
- 정확도가 낮은 조합은 seed에 따라 많이 달라짐. test 50% 미만 10개는 seed 1에서 평균 5.7%p 낮고(최대 7.5%p), 전 단위 4비트는 17.13 → 14.00%임. 낮은 비트 쪽 숫자는 보정 이미지에 따라 달라질 수 있는 값으로 봐야 함
- 보정 세트가 2개뿐이라 표준편차는 내지 못함. seed 1에서 rank 탐색을 다시 한 것도 아님(후보는 seed 0에서 고른 것)

### 한계

- 4^10개 중 일부 묶음만 평가함. 평가하지 않은 조합 중에 더 좋은 게 있을 수 있음
- rank와 test의 차이(0.7~1.6%p)는 FP32도 1.2%p라 대부분 두 분할의 차이임. 그래도 묶음별 최고는 rank로 골랐으니 test 값을 기준으로 봄
- 저장 용량은 추정치임. 5·6비트는 실제 하드웨어에서 8비트 칸에 저장될 수 있어서 용량 이득이 그대로 나오지 않을 수 있음
- 전체 표: `results/imagenet_quantization/summary/resnet18_bits4568.csv`, `_single.csv`, `_pareto.csv`, `_same_storage.csv`, `_greedy.csv`. seed 1로 다시 잰 값은 `_pareto_s1.csv`, `_same_storage_s1.csv`, `_greedy_s1.csv`(acc_rank는 seed 0의 값, acc_test가 seed 1의 값)

## DeiT-Tiny: 블록별 4·8비트 배분 (cls 토큰 분리 뒤)

2차 발표에서 남긴 다른 과제. 기본 규칙에서는 DeiT-Tiny W4A4가 0%대라 블록별로 비트를 나눠 봐도 의미가 없었는데, cls 토큰을 따로 다루면(cls_mixed+c8: cls 토큰은 자기 범위 + 8비트, patch 토큰은 99.99 분위수) test 기준 W4A4가 9.5%, W5A5가 62.5%까지 올라옴. 그 상태에서 ResNet-18과 같은 방식으로 단위 14개(patch_embed, block0~11, head)에 4비트 또는 8비트를 배정함.

- cls 토큰 분리 설정은 2^14 = 16,384개 조합을 전부 평가함(rank 앞쪽 2,000장). 계획서는 172시간으로 보고 축소 범위만 하기로 했는데, 앞쪽 계산을 같이 쓰는 방식으로 설정 하나에 3시간 정도에 끝남
- 기본 규칙(tensor_minmax)은 계획서의 축소 범위(8비트 단위 수 2개 이하 또는 12개 이상인 212개 + 탐욕 경로)만 평가함
- tied는 W와 A를 같은 비트로, weight는 가중치만 4·8비트로 고르고 활성값은 8비트로 둠. 모델 파일 크기는 가중치 비트로만 정해지고, DeiT-Tiny는 활성값 쪽이 약해서(W4A32 67.12%, W32A4 0.08%) 나눠서 봄
- 저장 용량에는 단위에 안 들어가는 파라미터(cls 토큰, 위치 임베딩, LayerNorm 19만 바이트)를 FP32로 더함

### 같은 저장 용량 비교 (test, %)

| 설정 | 전 단위 5비트 (3.90MB) | 같은 용량 이하 4·8비트 최고 | 전 단위 6비트 (4.60MB) | 같은 용량 이하 4·8비트 최고 | 전 단위 8비트 (6.01MB) |
|---|---|---|---|---|---|
| cls 분리, tied (전수) | 62.54 | 61.03 | 69.29 | 67.90 | 71.55 |
| cls 분리, weight (전수) | 70.02 | 68.58 | 71.45 | 70.25 | 71.55 |
| 기본 규칙, tied (축소 범위) | 6.75 | 0.83 | 62.33 | 31.35 | 71.47 |
| 기본 규칙, weight (축소 범위) | 69.77 | 67.92 | 71.11 | 69.10 | 71.47 |

FP32는 rank 72.60%, test 71.90%. "4·8비트 최고"는 rank로 고른 조합의 test 값임.

![fig13](results/imagenet_quantization/figures/fig13_deit_pareto.png)

- ResNet-18과 반대로, 같은 용량에서 4·8비트를 섞은 조합이 균등 비트를 넘지 못함. cls 분리 설정에서 1.2~1.5%p 낮음
- 전수 16,384개 중 5비트 한도 이하 536개, 6비트 한도 이하 8,192개를 다 봐도 rank에서 균등 비트보다 높은 조합이 0개임(tied, weight 둘 다)
- 기본 규칙에서는 차이가 더 큼(6비트 용량에서 31.35 vs 62.33%). cls 토큰 범위 문제는 블록 몇 개를 8비트로 올려서는 안 풀림
- weight 설정에서 전 단위 6비트(W6A8)가 71.45%로 전 단위 8비트와 0.1%p 차이이고 용량은 77%임. DeiT-Tiny에서는 "어느 블록에 비트를 더 주느냐"보다 "가중치와 활성값을 따로 다루느냐"의 효과가 큼
- rank에서는 전 단위 8비트(72.10%)보다 높은 조합이 21개 있었는데(최고 73.05%) 그 조합의 test는 70.78%로 전 단위 8비트(71.55%)보다 낮음. 2,000장으로 16,384개 중 최고를 고르면서 생긴 선택 편향임

### 어느 단위가 중요한가 (cls 분리, 전수)

단위별 주효과 = 그 단위가 8비트인 8,192개 조합의 평균 rank 정확도 − 4비트인 8,192개 조합의 평균.

| 단위 | tied 주효과 (%p) | weight 주효과 (%p) |
|---|---|---|
| patch_embed | 40.73 | 1.75 |
| block0 | 3.61 | 1.31 |
| block1 | 3.73 | 0.63 |
| block2 | 3.69 | 0.42 |
| block3~9 | 1.29~2.68 | 0.11~0.62 |
| block10 | 0.57 | -0.01 |
| block11 | 0.09 | 0.16 |
| head | 0.03 | -0.14 |

![fig14](results/imagenet_quantization/figures/fig14_unit_effect.png)

- tied에서는 patch_embed 하나가 거의 다 정함. patch_embed가 4비트인 조합은 최고가 39.70%, 8비트인 조합은 최저가 51.15%
- patch_embed 다음은 block0~2이고 뒤로 갈수록 작아져서 block11과 head는 0에 가까움. "입력 쪽이 중요하다"는 방향은 ResNet-18과 같음
- 다만 ResNet-18은 stem(22.92%p) 다음 단위들도 layer1.0~layer4.0이 2.45~7.65%p로 꽤 큰데, DeiT-Tiny는 patch_embed만 크고 블록 12개는 4%p 이하로 서로 비슷함. 블록끼리 차이가 작으니 섞어서 얻을 게 적고, 그래서 균등 비트를 못 넘는 것으로 보임(해석이고 따로 검증하지 않음)
- weight에서는 주효과가 전부 2%p 이하임. 가중치 4비트는 어느 블록에서든 크게 문제가 되지 않음

### 탐욕 경로 (cls 분리, tied)

| 단계 | 올린 단위 | 저장 용량 | rank | test |
|---|---|---|---|---|
| 0 | | 3.19MB | 9.45 | 9.53 |
| 1 | patch_embed | 3.26MB | 51.30 | 51.48 |
| 2 | block0 | 3.48MB | 56.95 | 57.75 |
| 3 | block8 | 3.71MB | 61.20 | 61.03 |
| 4 | block1 | 3.93MB | 65.15 | 63.85 |
| 5 | block7 | 4.15MB | 67.05 | 65.48 |
| 6 | block4 | 4.37MB | 68.10 | 66.81 |
| 7 | block2 | 4.59MB | 69.40 | 67.94 |
| 8 | block9 | 4.81MB | 70.90 | 68.64 |
| 9 | block6 | 5.03MB | 71.60 | 69.62 |
| 10 | block3 | 5.25MB | 71.70 | 70.18 |
| 11 | block11 | 5.48MB | 72.15 | 70.39 |
| 12 | block10 | 5.70MB | 72.65 | 70.68 |
| 13 | head | 5.79MB | 72.60 | 71.00 |
| 14 | block5 | 6.01MB | 72.10 | 71.55 |

- 탐욕 경로 15개 중 8개가 같은 용량 이하의 전수 최고 rank와 같고, 나머지 7개는 0.2~0.95%p 낮음. ResNet-18 4·8비트에서는 11개 전부 차이 0이었음
- test는 단계마다 계속 올라감(rank는 12단계 뒤로 내려가지만 2,000장의 오차 범위 안)

### 보정 세트를 바꿔도 같은가 (seed 0, 1)

ResNet-18과 같은 방법임. 조합은 seed 0의 rank로 고른 그대로 두고 보정 이미지 묶음만 seed 1로 바꿔서 test를 다시 잼. 값은 seed 0 → seed 1.

| 설정 | 전 단위 5비트 | 같은 용량 이하 4·8비트 최고 | 전 단위 6비트 | 같은 용량 이하 4·8비트 최고 | 전 단위 8비트 |
|---|---|---|---|---|---|
| cls 분리, tied | 62.54 → 63.32 | 61.03 → 61.21 | 69.29 → 69.59 | 67.90 → 67.96 | 71.55 → 71.82 |
| cls 분리, weight | 70.02 → 69.96 | 68.58 → 68.78 | 71.45 → 71.56 | 70.25 → 70.07 | 71.55 → 71.82 |
| 기본 규칙, tied | 6.75 → 5.80 | 0.83 → 0.67 | 62.33 → 61.61 | 31.35 → 28.96 | 71.47 → 71.35 |
| 기본 규칙, weight | 69.77 → 69.76 | 67.92 → 68.18 | 71.11 → 71.20 | 69.10 → 69.18 | 71.47 → 71.35 |

- 4·8비트를 섞은 조합이 균등 비트를 넘지 못한다는 결과는 seed 1에서도 같음. cls 분리 설정에서 섞은 쪽이 1.2~2.1%p 낮음(seed 0에서는 1.2~1.5%p)
- cls 분리 설정에서 다시 잰 조합의 두 seed 차이는 weight 26개가 평균 0.13%p(최대 0.33%p), tied는 전 단위 4비트를 빼면 26개가 평균 0.24%p(최대 0.78%p)임
- 전 단위 4비트(tied)는 9.53 → 13.93%로 4.4%p 달라짐. ResNet-18과 마찬가지로 정확도가 무너진 구간의 숫자는 보정 이미지에 따라 달라짐
- 전 단위 6비트(W6A8)와 전 단위 8비트의 차이는 seed 0에서 0.10%p, seed 1에서 0.26%p임
- seed 1에서는 16,384개 전수를 다시 돌리지 않음. "균등 비트보다 높은 조합이 0개"는 seed 0의 rank 표에서만 확인한 것임
- 표: 같은 이름에 `_s1`이 붙은 파일(`deit_tiny_<설정>_s1_same_storage.csv` 등). 이 파일의 acc_rank는 후보를 고를 때 쓴 seed 0의 값이고(균등 비트 행만 seed 1), acc_test가 seed 1의 값임

### 한계

- rank를 앞쪽 2,000장만 써서 조합 하나의 표준오차가 1%p 정도임. Pareto 후보의 rank 값은 test보다 최대 2.4%p 높게 나옴(FP32는 0.7%p 차이)
- 4비트와 8비트만 섞음. 5·6비트까지 섞는 건 DeiT-Tiny에서는 하지 않음
- 기본 규칙은 축소 범위라 주효과를 내지 못함
- cls 토큰 범위를 따로 두는 방식은 범위 값이 블록마다 하나씩 더 필요함(블록당 8바이트로 계산해 용량에 넣음)
- 전체 표: `results/imagenet_quantization/summary/deit_tiny_<설정>_mixed_4_8.csv`, `_pareto.csv`, `_greedy.csv`, `_same_storage.csv`, `_unit_effect.csv`. 전수로 돌리기 전에 축소 범위로 먼저 낸 결과는 `summary/deit_reduced/`

## 2차 발표 피드백 보완 (cls 토큰 제거 실험, 교차항, Jacobian)

2차 중간발표(12/7) 피드백에서 보완하라고 한 세 가지를 실험으로 확인한 것. 실험 구성은 잠정이고 팀 확인이 필요함.

- 3-3 cls 토큰 제거 실험 표(Baseline, A~F) -> 아래 "cls 토큰 제거 실험"
- 3-1 누적 오차를 "자체 13%, 전달 87%"로 딱 나눌 수 없음(비선형, 교차항) -> "누적 오차를 자체 몫과 넘어온 몫으로 나눌 수 있는가"
- 3-2 민감도 차이를 Jacobian으로 설명 -> "증폭률을 Jacobian으로 설명하기"

### cls 토큰 제거 실험 (DeiT-Tiny)

patch 토큰과 가중치의 비트는 그대로 두고, cls 토큰의 비트(그대로 / 8비트)와 블록 출력의 범위 방식만 바꿈.
피드백 표의 조건 7개에 "채널별 범위 + cls 8비트" 한 칸을 더해서 범위 4종 x cls 비트 2종을 다 채움.
E, F의 "채널별 + cls 범위 분리"는 cls 토큰에 범위를 1개 주는 방법과 cls도 채널마다 주는 방법이 있어서 둘 다 잼.

test 1만 장 (FP32 71.90%). 칸의 값은 보정 seed 0 / seed 1. 열 이름은 patch 토큰과 가중치의 비트

| 조건 | cls 비트 | 범위 | W4A4 | W5A5 | W6A6 |
|---|---|---|---|---|---|
| Baseline | 그대로 | 블록당 1개 (전체 공유) | 0.13 / 0.10 | 6.75 / 5.80 | 62.33 / 61.61 |
| A | 8 | 블록당 1개 (전체 공유) | 0.69 / 0.94 | 46.40 / 45.92 | 67.55 / 67.79 |
| B | 그대로 | cls 1개 + patch 1개 | 0.72 / 0.56 | 50.91 / 50.06 | 67.78 / 68.11 |
| C | 8 | cls 1개 + patch 1개 | 1.33 / 1.34 | 56.87 / 55.86 | 68.67 / 68.90 |
| D | 그대로 | 채널마다 | 33.22 / 34.01 | 65.50 / 66.02 | 70.44 / 70.48 |
| (추가) | 8 | 채널마다 | 44.22 / 44.73 | 67.35 / 67.06 | 70.72 / 70.71 |
| E | 그대로 | cls 1개 + patch 채널마다 | 28.10 / 28.49 | 63.63 / 62.73 | 69.62 / 69.97 |
| E' | 그대로 | cls 채널마다 + patch 채널마다 | 43.01 / 44.33 | 67.25 / 67.41 | 70.59 / 70.77 |
| F | 8 | cls 1개 + patch 채널마다 | 43.92 / 45.01 | 67.20 / 67.20 | 70.56 / 70.69 |
| F' | 8 | cls 채널마다 + patch 채널마다 | 43.92 / 45.19 | 66.86 / 67.44 | 70.69 / 70.85 |

- 범위를 전체가 같이 쓸 때(Baseline, A, B, C)는 cls 토큰 처리가 결과를 정함. W5A5에서 cls만 8비트로 올리면 +40%p(A), 범위만 나누면 +44%p(B), 둘 다 하면 +50%p(C)
- A와 B의 효과를 더하면 +84%p인데 실제 C는 +50%p임. 둘이 따로 쌓이는 게 아니라 같은 문제(cls 토큰의 눈금이 거친 것)를 다른 방법으로 푸는 것으로 보임
- 채널별 범위(D)는 cls를 따로 건드리지 않아도 W5A5 65.5~66.0%로 단일 요인 중 가장 큼. 그 위에 cls 처리를 더하면 67% 안팎으로 모이고(+1~2%p), 방법끼리의 차이는 0.6%p 이내라 seed 차이와 구분되지 않음
- 4비트에서는 채널별 범위 위에서도 cls 처리가 큼(D 33~34% -> 43~45%). cls 8비트, cls 채널별 범위 어느 쪽이든 비슷하게 올라감
- cls에 범위를 1개만 주고 patch만 채널별로 하면(E) 오히려 D보다 낮음(W5A5 63.6 vs 65.5%). cls도 채널마다 값 크기가 달라서 범위 1개로는 눈금이 거칠어지는 것으로 보임. 8비트를 주면(F) 차이가 없어짐
- 보정 seed를 바꿔도 큰 순서(Baseline < A < B < C < E < D < 나머지 넷)는 같음. W5A5 이상에서 seed 간 차이는 최대 1.0%p
- cls 8비트는 블록 출력의 cls 토큰 활성값만 8비트라는 뜻임(가중치는 그대로). 활성값 평균 비트는 5.00 -> 5.02
- rank 앞쪽 2,000장 값과 W8A8, 최종 출력 오차는 `results/deit_cls/summary/evals.csv` (set, calib_seed, variant 열로 구분. 방식 이름은 tensor_minmax = Baseline, +c8 = cls 8비트, cls_minmax = B, channel_minmax = D, clsch_minmax = E, clsch2_minmax = E')

### 누적 오차를 자체 몫과 넘어온 몫으로 나눌 수 있는가 (ResNet-18, DeiT-Tiny)

오차 전달 분석에서 "layer4.1 누적 오차 1.50 중 새로 생긴 몫 13%"라고 쓴 걸 다시 따져 본 것.
13%는 layer4.1만 양자화했을 때의 오차(0.20)를 전부 양자화했을 때의 오차(1.50)로 나눈 값이었음. 이 계산은 "자체 오차는 입력이 깨끗하든 이미 틀어졌든 같다", "두 오차는 그대로 더해진다"를 깔고 있어서 정확한 분해가 아님.

그래서 식이 정확히 맞는 방식으로 다시 잼. 단위 i의 출력에서

- T: 단위 0~i를 전부 양자화했을 때의 오차 (누적 오차)
- P: 단위 0~i-1만 양자화하고 단위 i는 FP32로 뒀을 때의 오차 (넘어온 오차)
- N: 위 두 출력의 차이 (단위 i를 양자화해서 새로 더해진 오차)
- C: 교차항. 2 x (넘어온 오차와 새 오차의 내적)
- T = P + N + C 는 항등식임(검산에서 차이 1e-6 이하)
- S: 단위 i만 양자화했을 때의 오차 (기존에 쓰던 값)

rank 앞쪽 2,000장, 보정 seed 0·1. 값은 전부 그 단위의 FP32 출력 대비 NMSE.

![fig16](results/imagenet_quantization/figures/fig16_terms.png)

분류기 바로 앞 단위에서의 비율 (%). 칸의 값은 보정 seed 0 / seed 1

| 조건 | 단위 | T | 넘어온 몫 P/T | 새로 생긴 몫 N/T | 교차항 C/T | 기존 계산 S/T |
|---|---|---|---|---|---|---|
| ResNet-18 W4A4 | layer4.1 | 1.50 / 1.41 | 80.1 / 84.5 | 17.5 / 13.6 | 2.4 / 1.9 | 13.7 / 10.6 |
| ResNet-18 W5A5 | layer4.1 | 0.42 / 0.43 | 85.8 / 90.1 | 12.5 / 8.7 | 1.7 / 1.2 | 11.8 / 8.1 |
| DeiT-Tiny W5A5, 기본 규칙 | block11 | 1.45 / 1.49 | 101.2 / 98.6 | 4.7 / 4.6 | -5.9 / -3.3 | 8.8 / 9.0 |
| DeiT-Tiny W5A5, cls 분리 +c8 | block11 | 0.92 / 0.90 | 96.8 / 97.5 | 4.8 / 4.8 | -1.6 / -2.3 | 6.7 / 6.8 |

- 결론의 방향은 그대로임. ResNet-18 layer4.1 누적 오차의 80~90%는 앞에서 넘어온 것
- 대신 "13%"처럼 숫자 하나로 쓰면 안 됨. 새로 생긴 몫은 재는 방법(S/T, N/T, (T-P)/T)과 보정 seed에 따라 W4A4에서 11~20%, W5A5에서 8~14%로 달라짐
- 교차항 자체는 작음. 단위 출력에서 |C|/T는 전 단위·전 조건 통틀어 최대 5.9%이고 6비트에서는 1.3% 이하임. 앞에서부터 순서대로 보면 새 오차가 넘어온 오차와 거의 직각이라 "넘어온 오차 + 새 오차"로 거의 나뉨
- 자체 오차도 고정된 값이 아님. 같은 단위라도 입력이 이미 틀어져 있으면 새로 만드는 오차가 달라짐. N/S가 ResNet-18 W4A4에서 0.87~1.56배, DeiT-Tiny 기본 W5A5에서 0.52~1.39배. 6비트에서는 ResNet-18 0.99~1.02배로 거의 같아짐. 비트가 낮을수록 비선형의 영향이 큼
- DeiT-Tiny 기본 규칙의 block11은 넘어온 몫이 100%를 넘음(seed 0). 교차항이 음수라서 block11의 양자화가 넘어온 오차를 일부 지운 것. 이런 경우는 "자체 몇 %"라는 말이 성립하지 않음

최종 출력(logit) 오차를 단위별 기여로 나누기. 보정 seed 0 (seed 1은 CSV)

| 조건 | 최종 출력 오차 | 앞 단위부터 하나씩 양자화: 증가분 합 + 교차 | 뒤 단위부터: 증가분 합 + 교차 | 하나씩 따로 잰 값의 합 + 쌍별 교차 + 나머지 |
|---|---|---|---|---|
| ResNet-18 W4A4 | 1.172 | 1.145 + 0.027 | 2.197 - 1.025 | 0.955 + 0.597 - 0.380 |
| ResNet-18 W5A5 | 0.257 | 0.254 + 0.003 | 0.443 - 0.186 | 0.246 + 0.082 - 0.072 |
| ResNet-18 W6A6 | 0.054 | 0.054 - 0.000 | 0.098 - 0.044 | 0.052 + 0.008 - 0.007 |
| DeiT-Tiny W5A5, 기본 규칙 | 2.122 | 3.576 - 1.454 | 21.724 - 19.602 | 2.576 + 2.657 - 3.110 |
| DeiT-Tiny W6A6, 기본 규칙 | 0.721 | 0.757 - 0.035 | 8.185 - 7.463 | 0.699 + 0.189 - 0.167 |
| DeiT-Tiny W5A5, cls 분리 +c8 | 0.408 | 0.444 - 0.036 | 0.901 - 0.493 | 0.410 + 0.130 - 0.132 |
| DeiT-Tiny W6A6, cls 분리 +c8 | 0.133 | 0.135 - 0.002 | 0.323 - 0.190 | 0.135 + 0.018 - 0.020 |

- 세 방식 다 식은 정확히 맞는데 단위별 몫은 나누는 순서에 따라 달라짐. 그래서 "이 단위의 책임은 몇 %"는 순서를 정해야만 말할 수 있음
- ResNet-18은 앞에서부터 나누면 교차항이 전체의 5% 안팎 이하라(seed 1 W4A4의 -5.2%가 최대) 거의 깔끔하게 나뉨. 뒤에서부터 나누면 증가분 합이 2배 가까이 나오고 그만큼 교차항이 음수가 됨
- 뒤에서부터가 큰 건 6비트에서도 그대로임(1.8배). 뒤 단위가 양자화돼 있으면 앞에서 온 작은 변화가 뒤 단위의 반올림 결과를 바꿔서 오차가 새로 생기기 때문으로 보임(추정, 따로 확인 안 함)
- 어느 단위의 몫이 큰지 순위는 ResNet-18에서는 세 방식이 비슷함(순위 상관 0.81~1.00). stem이 가장 크고 layer4.1이 가장 작다는 건 안 바뀜
- DeiT-Tiny 기본 규칙은 순서를 바꾸면 순위까지 뒤집힘(뒤에서부터 나눈 것과의 순위 상관 -0.13~-0.24). W5A5 정확도가 6.75%로 이미 무너진 상태라 뭘 더 양자화해도 출력이 크게 바뀌는 것. cls 분리 뒤에는 0.69~0.99로 올라옴
- 발표·보고서 문장(잠정): "13% 자체, 87% 전달" 대신 "앞에서부터 순서대로 나누면 layer4.1 누적 오차 중 넘어온 몫 80~90%, 새로 생긴 몫 9~18%, 교차항 1~2% (W4A4~W5A5, 보정 seed 2개)". 순서를 바꾸면 값이 달라진다는 것도 같이 적음
- 한계: rank 2,000장, 보정 seed 2개. 전 단위 같은 비트 조건만 봄. 단위 출력의 분해는 앞에서부터 순서로만 잼
- 전체 표: `results/error_terms/summary/unit_terms.csv`(단위 출력), `out_terms.csv`(최종 출력), `out_gram.csv`(단위 하나씩 양자화한 출력 오차끼리의 내적)

### 증폭률을 Jacobian으로 설명하기 (ResNet-18, DeiT-Tiny)

오차 전달 분석에서 잰 증폭률(최종 출력 오차 ÷ 그 단위 출력 오차)이 왜 단위마다 다른지를 Jacobian으로 따져 본 것.
단위 i의 출력을 h, 그 뒤의 FP32 계산을 g라고 하면 logit은 z = g(h)이고, 양자화 오차 δ가 작으면 g(h + δ) - g(h) ≈ Jδ (J = ∂g/∂h)임.
J 전체를 만들지는 않고 J에 벡터를 곱한 값만 forward-mode 자동미분(torch.func.jvp)으로 구함. 세 가지를 비교함

- 실제: 단위 하나만 양자화하고 잰 증폭률 (기존 값)
- Jacobian x 실제 오차: 그 단위의 실제 양자화 오차 δ에 J를 곱한 값
- Jacobian x 무작위 방향: 크기가 δ와 같은 무작위 방향에 J를 곱한 값. 양자화와 무관하게 모델이 원래 가진 평균 이득

rank 앞쪽 500장, 보정 seed 0·1. 분류기 단위는 출력이 곧 logit이라 뺌. 아래 숫자는 seed 평균

![fig17](results/imagenet_quantization/figures/fig17_jacobian.png)

증폭률

| 모델 | 단위 | 실제 | Jacobian x 실제 오차 | Jacobian x 무작위 방향 |
|---|---|---|---|---|
| ResNet-18 W4A4 | stem | 4.05 | 5.98 | 2.40 |
| | layer1.0 | 1.34 | 1.31 | 0.38 |
| | layer2.1 | 0.27 | 0.26 | 0.09 |
| | layer4.0 | 0.43 | 0.31 | 0.12 |
| | layer4.1 | 0.11 | 0.11 | 0.02 |
| DeiT-Tiny W5A5, 기본 규칙 | patch_embed | 3.54 | 3.44 | 5.96 |
| | block0 | 3.08 | 1.90 | 1.87 |
| | block4 | 0.43 | 0.42 | 0.44 |
| | block8 | 2.16 | 1.76 | 2.34 |
| | block11 | 3.89 | 4.33 | 4.76 |
| DeiT-Tiny W5A5, cls 분리 +c8 | block0 | 2.13 | 1.70 | 1.87 |
| | block4 | 0.35 | 0.36 | 0.44 |
| | block8 | 0.22 | 0.20 | 2.34 |
| | block11 | 0.07 | 0.07 | 4.77 |

- Jacobian 1차 근사가 증폭률의 크기를 대체로 맞힘. 실제 ÷ 예측의 중앙값이 조건별로 1.00~1.12이고, 8비트에서는 맨 앞 단위(stem 1.16배, patch_embed 1.25배)를 빼면 0.95~1.06배임
- 잘 안 맞는 곳은 맨 앞 단위임. ResNet-18 stem은 W4A4에서 0.68배, DeiT-Tiny block0은 W5A5에서 1.62배. 오차의 방향까지 보면 더 차이가 남. 실제 출력 오차와 예측의 방향 일치도(cos)가 뒤쪽 단위는 0.9 이상인데 stem은 W4A4 0.21, patch_embed는 W5A5 0.15. 앞 단위일수록 뒤에 비선형 연산이 많이 남아 있어서 1차 근사가 방향까지는 못 맞히는 것으로 보임
- ResNet-18: 모델이 원래 가진 이득(무작위 방향)이 뒤로 갈수록 작아짐(stem 2.40 -> layer4.1 0.02). 앞 단위의 오차는 남은 층을 다 지나고, 뒤 단위의 오차는 평균 풀링과 fc만 지나기 때문. "앞쪽 민감, 뒤쪽 둔감"은 Jacobian만 봐도 나옴
- ResNet-18의 양자화 오차는 무작위 방향보다 1.4~6.0배 더 커짐. 양자화 오차가 뒤 층이 잘 키우는 방향에 몰려 있다는 뜻인데 왜 그런지는 확인 안 함
- DeiT-Tiny 기본 규칙: 양자화 오차가 무작위 방향과 거의 같게 커짐(비율 0.58~1.02). U자 모양은 양자화 오차의 성질이 아니라 모델의 Jacobian이 원래 가진 모양임
- cls 분리 +c8: 뒤쪽 블록에서 실제 증폭률이 무작위 방향의 1~30%로 떨어짐(block6 0.31배 -> block11 0.014배). 모델의 이득은 그대로인데 오차가 이득이 큰 방향을 피해 가게 된 것

DeiT-Tiny 블록 출력에서 토큰 종류별 Jacobian 이득 (FP32 모델. cls 토큰 1개에만 또는 patch 토큰 196개에만 무작위 변화를 넣고 logit 변화를 잼)

![fig18](results/imagenet_quantization/figures/fig18_token_gain.png)

| 블록 | cls 방향 이득 | patch 방향 이득 | 무작위 방향 이득 중 cls 몫 | 기본 규칙의 예측 출력 오차 중 cls 몫 |
|---|---|---|---|---|
| block0 | 0.85 | 0.080 | 5% | 5% |
| block2 | 2.17 | 0.058 | 16% | 13% |
| block4 | 5.37 | 0.026 | 51% | 41% |
| block6 | 11.4 | 0.013 | 82% | 76% |
| block8 | 17.2 | 0.004 | 96% | 92% |
| block10 | 20.2 | 0.001 | 99% | 98% |
| block11 | 26.3 | 0 | 100% | 100% |

- cls 방향 이득은 뒤로 갈수록 커지고(0.85 -> 26.3) patch 방향 이득은 작아져서 마지막 블록에서 0이 됨. 분류기가 cls 토큰만 읽으니까 patch 토큰의 오차는 남은 블록의 attention을 거쳐 cls로 넘어가야만 출력에 닿는데, 남은 블록이 줄수록 그 길이 없어짐
- 그래서 U자의 왼쪽과 오른쪽은 길이 다름. 앞쪽 블록은 patch 토큰 196개를 통해(block0에서 95%), 뒤쪽 블록은 cls 토큰 1개를 통해(block8부터 92% 이상) 출력에 닿음. 두 길이 바뀌는 곳이 block4쯤이고 증폭률이 가장 낮은 곳과 같음
- 기본 규칙에서 cls 토큰이 받는 오차는 블록 출력 오차의 0.4~0.5%(197개 중 1개 몫 0.51%와 비슷함)인데, 이 0.5%가 block8~11에서 출력 오차의 92~100%를 만듦
- cls 분리 +c8을 하면 cls 토큰이 받는 오차가 0.01~0.09%로 줄어서 이득이 큰 길로 들어가는 오차 자체가 없어짐. "뒤쪽 블록이 매우 민감"한 건 기본 규칙에서만 그런 것이고, Jacobian으로 보면 민감한 건 블록이 아니라 cls 토큰 방향임
- 정리하면 ResNet-18은 단위의 깊이가 이득을 정하고, DeiT-Tiny는 깊이에 더해 "오차가 어느 토큰에 실리느냐"가 이득을 정함. 그래서 DeiT-Tiny는 범위 방식(오차를 토큰에 어떻게 나눠 주는지)에 따라 민감한 블록이 바뀜

한계

- rank 앞쪽 500장, 보정 seed 2개. ResNet-18 증폭률은 seed 간 차이가 단위에 따라 최대 26%까지 남
- 1차 근사라서 오차가 큰 조건(낮은 비트, 앞 단위)에서는 크기가 0.68~1.72배까지 어긋나고 방향은 더 안 맞음. Jacobian은 "왜 이런 모양인지"를 설명하는 용도이고 값을 정확히 예측하는 용도는 아님
- 단위 하나만 양자화한 경우만 봄. 여러 단위를 같이 양자화했을 때는 위의 교차항 실험처럼 순서와 상태에 따라 달라짐
- Jacobian의 특이값이나 Hessian은 구하지 않음(HAWQ 계열이 하는 것). 무작위 방향 이득은 평균적인 이득이고 최악 방향은 아님
- 토큰 종류별 이득은 여기서는 DeiT-Tiny 하나에서만 잼(다른 ViT 4종은 아래 "ViT 5종으로 넓히기"에서 잼). 분류에 cls 토큰 대신 patch 평균을 쓰는 모델은 다를 것으로 예상됨(확인 안 함)
- 전체 표: `results/jacobian/summary/units.csv` (amp_actual, amp_linear, amp_random, lin_ratio = 실제 ÷ 예측, align = 실제 오차 ÷ 무작위 방향, cos_actual_linear, gain_cls_tok, gain_patch_tok 등)

## ViT 5종으로 넓히기: 범위 하나를 쓰면 cls 토큰이 눈금을 못 받는가

2차 중간발표 피드백 3-3("patch 토큰과 cls 토큰의 양자화 범위 차이, 토큰 간 오차 전달은 더 연구 가능")과 4(ViT 중심이면 방법론 연구 가능)에 맞춰, DeiT-Tiny 하나에서 본 것이 다른 ViT에서도 나오는지 확인한 것.
실험 구성과 아래 "정리"의 문장은 잠정이고 팀 확인이 필요함.

### 설정

| 이름 | timm 체크포인트 | 폭 | 학습 | FP32 (test 1만 장) |
|---|---|---|---|---|
| DeiT-Tiny | deit_tiny_patch16_224.fb_in1k | 192 | ImageNet-1k, 증류 없음 | 71.90 |
| DeiT-Small | deit_small_patch16_224.fb_in1k | 384 | ImageNet-1k | 79.73 |
| DeiT III-Small | deit3_small_patch16_224.fb_in1k | 384 | ImageNet-1k, LayerScale 있음 | 81.36 |
| ViT-Tiny AugReg | vit_tiny_patch16_224.augreg_in21k_ft_in1k | 192 | ImageNet-21k 사전학습 뒤 1k 미세조정 | 75.19 |
| ViT-Small AugReg | vit_small_patch16_224.augreg_in21k_ft_in1k | 384 | ImageNet-21k 사전학습 뒤 1k 미세조정 | 81.80 |

- 다섯 모델 다 patch 16, 입력 224, 블록 12개, cls 토큰 1개(토큰 197개)라서 단위 14개(patch_embed, block0~11, head)를 그대로 씀
- 전처리(248로 줄이고 가운데 224)가 DeiT-Tiny와 같아서 받아 둔 전처리 배열을 같이 씀. AugReg 두 모델은 정규화 평균·표준편차가 0.5라서 모델 입구에서 값을 바꿔 줌(`imagenet_models.match_norm`). 안 바꾸면 ViT-Tiny AugReg FP32가 75.2%가 아니라 46.0%로 나옴(test 앞쪽 2,000장)
- 가중치 양자화 규칙은 그대로 두고 블록 출력 A의 범위 방식만 바꿈. 방식 9개(범위 하나 / cls 1개 + patch 1개 / 토큰 위치마다 / 채널마다 / cls 채널마다 + patch 채널마다, 그리고 앞의 넷과 마지막 방식에 cls 토큰만 8비트를 준 것)
- 비트는 W4A4, W5A5, W6A6, W8A8. 다른 논문들이 W4A4, W6A6으로 보고해서 이 둘을 중심으로 봄
- test 1만 장, 보정 seed 0·1·2(각 2,048장, 서로 안 겹침). 표의 값은 seed 3개 평균이고 괄호는 최소~최대
- 방식을 test로 고르지 않음. 다섯 모델에 같은 방식 9개를 전부 돌린 값임

### 범위 방식별 정확도 (test, %)

![fig19](results/vit_models/figures/fig19_vit_models.png)

| 모델 (FP32) | 범위 | W4A4 | W5A5 | W6A6 | W8A8 |
|---|---|---|---|---|---|
| DeiT-Tiny (71.90) | 범위 하나 | 0.11 (0.10~0.13) | 6.21 (5.80~6.75) | 62.00 (61.61~62.33) | 71.37 (71.29~71.47) |
|  | cls 1개 + patch 1개 | 0.72 (0.56~0.89) | 51.09 (50.06~52.30) | 68.07 (67.78~68.33) | 71.65 (71.59~71.77) |
|  | 토큰 위치마다 | 3.38 (3.29~3.46) | 58.54 (58.29~59.04) | 69.33 (69.12~69.52) | 71.69 (71.65~71.76) |
|  | 채널마다 | 33.76 (33.22~34.04) | 65.69 (65.50~66.02) | 70.44 (70.39~70.48) | 71.72 (71.70~71.73) |
|  | 채널마다 + cls 따로 | 43.98 (43.01~44.61) | 67.32 (67.25~67.41) | 70.72 (70.59~70.79) | 71.78 (71.73~71.82) |
| DeiT-Small (79.73) | 범위 하나 | 0.08 (0.06~0.09) | 0.10 (0.07~0.13) | 0.45 (0.34~0.56) | 77.68 (77.28~77.99) |
|  | cls 1개 + patch 1개 | 0.11 (0.08~0.13) | 2.45 (2.39~2.49) | 37.51 (37.27~37.95) | 79.29 (79.13~79.53) |
|  | 토큰 위치마다 | 0.21 (0.15~0.24) | 6.68 (6.39~6.99) | 64.71 (64.21~65.03) | 79.55 (79.54~79.57) |
|  | 채널마다 | 58.97 (58.59~59.19) | 76.46 (76.41~76.52) | 78.88 (78.81~78.94) | 79.73 (79.63~79.84) |
|  | 채널마다 + cls 따로 | 67.79 (67.56~67.91) | 77.42 (77.18~77.71) | 79.25 (79.17~79.36) | 79.79 (79.77~79.82) |
| DeiT III-Small (81.36) | 범위 하나 | 0.09 (0.09~0.10) | 0.11 (0.10~0.12) | 19.61 (16.21~22.39) | 80.22 (79.97~80.38) |
|  | cls 1개 + patch 1개 | 0.21 (0.15~0.30) | 6.01 (4.86~7.37) | 63.89 (62.86~65.58) | 80.64 (80.53~80.84) |
|  | 토큰 위치마다 | 0.21 (0.19~0.23) | 22.94 (22.38~23.34) | 72.92 (72.79~73.16) | 81.10 (80.99~81.25) |
|  | 채널마다 | 49.90 (49.22~50.60) | 77.09 (76.98~77.24) | 80.33 (80.29~80.38) | 81.37 (81.34~81.40) |
|  | 채널마다 + cls 따로 | 58.29 (57.86~58.69) | 77.70 (77.63~77.79) | 80.40 (80.34~80.49) | 81.35 (81.33~81.38) |
| ViT-Tiny AugReg (75.19) | 범위 하나 | 0.10 (0.10~0.10) | 0.10 (0.09~0.10) | 0.10 (0.10~0.10) | 0.49 (0.42~0.54) |
|  | cls 1개 + patch 1개 | 0.14 (0.09~0.18) | 0.43 (0.39~0.49) | 0.95 (0.90~1.00) | 49.32 (48.97~49.74) |
|  | 토큰 위치마다 | 0.37 (0.33~0.41) | 41.29 (40.84~41.61) | 69.72 (69.53~69.91) | 74.94 (74.81~75.14) |
|  | 채널마다 | 1.86 (1.84~1.89) | 31.75 (30.44~32.51) | 71.20 (71.10~71.34) | 75.01 (74.92~75.07) |
|  | 채널마다 + cls 따로 | 28.40 (27.73~29.01) | 66.47 (65.90~66.99) | 72.96 (72.77~73.12) | 75.14 (75.04~75.23) |
| ViT-Small AugReg (81.80) | 범위 하나 | 0.12 (0.11~0.13) | 0.11 (0.09~0.13) | 0.07 (0.04~0.09) | 72.11 (71.87~72.34) |
|  | cls 1개 + patch 1개 | 0.11 (0.10~0.13) | 0.14 (0.09~0.17) | 0.36 (0.29~0.40) | 77.68 (77.52~77.81) |
|  | 토큰 위치마다 | 0.11 (0.07~0.17) | 0.13 (0.11~0.15) | 0.43 (0.37~0.47) | 78.94 (78.74~79.12) |
|  | 채널마다 | 47.12 (47.10~47.15) | 76.90 (76.71~77.28) | 81.16 (81.03~81.32) | 81.84 (81.74~81.93) |
|  | 채널마다 + cls 따로 | 55.14 (54.30~55.69) | 78.23 (78.06~78.54) | 81.33 (81.25~81.40) | 81.78 (81.63~81.95) |

- 범위 하나(min-max)는 다섯 모델 전부 W5A5 이하에서 무너짐. DeiT-Tiny만의 현상이 아니었음. ViT-Tiny AugReg는 W8A8에서도 0.49%이고 ViT-Small AugReg도 W8A8에서 9.7%p가 빠짐
- cls 토큰에 범위 하나만 따로 주는 처방은 DeiT-Tiny에서만 통함(W5A5 6.21 -> 51.09%). 나머지 넷은 W5A5에서 0.1~6.0%로 그대로임. 앞 절에서 DeiT-Tiny 하나로 "cls만 분리하면 된다"고 본 건 일반화되지 않음
- 넷이 안 돌아오는 건 patch 토큰 쪽 값이 훨씬 넓어서임(아래 눈금 수 표). 채널마다 범위를 주면 다섯 모델 다 W6A6에서 FP32와 4.0%p 이내로 돌아옴
- 토큰 위치마다 범위를 주는 방식(범위 197개)은 모델을 가림. DeiT-Tiny와 ViT-Tiny AugReg는 W6A6에서 69%대까지 오는데 ViT-Small AugReg는 0.43%로 그대로 무너짐. 넓은 값이 특정 토큰 자리가 아니라 특정 채널에 있다는 뜻으로 보임
- 보정 seed를 바꿔도 순서는 같음. 무너지지 않은 칸에서 seed 간 차이는 대부분 1%p 안쪽이고 가장 큰 건 DeiT III-Small 범위 하나 W6A6의 6.2%p임

### 채널별 범위 위에서 cls 토큰을 따로 다루는 효과 (test, %)

| 조건 | 채널마다 | + cls 8비트 | + cls 범위 따로 | + 둘 다 | cls 범위 따로의 효과 (%p) |
|---|---|---|---|---|---|
| W4A4 DeiT-Tiny | 33.76 | 44.72 | 43.98 | 44.97 | +10.2 (+9.8~+10.6) |
| W4A4 DeiT-Small | 58.97 | 67.80 | 67.79 | 67.75 | +8.8 (+8.7~+9.0) |
| W4A4 DeiT III-Small | 49.90 | 55.17 | 58.29 | 58.45 | +8.4 (+8.1~+8.6) |
| W4A4 ViT-Tiny AugReg | 1.86 | 29.39 | 28.40 | 30.32 | +26.5 (+25.9~+27.2) |
| W4A4 ViT-Small AugReg | 47.12 | 55.34 | 55.14 | 55.89 | +8.0 (+7.2~+8.5) |
| W5A5 DeiT-Tiny | 65.69 | 67.11 | 67.32 | 67.20 | +1.6 (+1.4~+1.8) |
| W5A5 DeiT-Small | 76.46 | 77.44 | 77.42 | 77.41 | +1.0 (+0.7~+1.2) |
| W5A5 DeiT III-Small | 77.09 | 77.67 | 77.70 | 77.78 | +0.6 (+0.5~+0.7) |
| W5A5 ViT-Tiny AugReg | 31.75 | 66.47 | 66.47 | 66.92 | +34.7 (+33.6~+36.5) |
| W5A5 ViT-Small AugReg | 76.90 | 78.23 | 78.23 | 78.31 | +1.3 (+1.3~+1.4) |

- W4A4에서는 채널별 범위 위에 cls 토큰에 범위를 따로 주면 다섯 모델 다 오름. +8.0~+10.2%p이고 ViT-Tiny AugReg는 +26.5%p. seed 3개에서 전부 같은 방향이고 seed 간 폭(최대 1.3%p)보다 훨씬 큼
- W5A5에서는 네 모델이 +0.6~+1.6%p로 작고 ViT-Tiny AugReg만 +34.7%p. 2차 발표 피드백 보완에서 "채널별 위에서는 +1~2%p"라고 쓴 건 W5A5 DeiT-Tiny 기준이었고, 비트가 낮거나 모델이 바뀌면 다름
- cls 8비트와 cls 범위 따로는 효과가 비슷하고 둘 다 해도 거의 더 오르지 않음(DeiT III-Small을 빼면 세 방법의 차이가 1.9%p 이내). DeiT-Tiny에서 본 것처럼 같은 문제를 다른 방법으로 푸는 것으로 보임. DeiT III-Small만 W4A4에서 범위 따로(58.29%)가 8비트(55.17%)보다 3.1%p 높음
- cls 범위 따로는 블록마다 scale이 채널 수만큼 더 드는 것이고(192 또는 384개), cls 8비트는 활성값 평균 비트가 4.00 -> 4.02로 느는 것임

### 범위 하나를 쓰면 cls 토큰이 쓰는 눈금 수

범위 하나를 쓰면 눈금 간격이 (전체 최댓값 - 최솟값) / (2^비트 - 1)로 정해짐. cls 토큰의 값 범위가 이 간격으로 몇 칸인지 셈(5비트 기준 31칸 중 몇 칸).

![fig20](results/vit_models/figures/fig20_cls_levels.png)

| 모델 | cls 범위 (block11) | patch 범위 (가장 넓은 블록) | cls 눈금 수: block0~3 평균 | block8~11 평균 | 가장 적은 블록 |
|---|---|---|---|---|---|
| DeiT-Tiny | -2.6 ~ 10.9 | -14 ~ 27 (block10) | 25.3 | 9.9 | 8.1 (block9) |
| DeiT-Small | -23.4 ~ 27.6 | -37 ~ 142 (block7) | 24.3 | 7.2 | 5.2 (block6) |
| DeiT III-Small | -302.8 ~ 54.6 | -676 ~ 1156 (block11) | 29.1 | 13.2 | 6.1 (block11) |
| ViT-Tiny AugReg | -8.1 ~ 6.0 | -592 ~ 40 (block10) | 17.8 | 0.9 | 0.6 (block7) |
| ViT-Small AugReg | -19.9 ~ 11.9 | -388 ~ 44 (block9) | 28.2 | 4.3 | 2.2 (block6) |

- 다섯 모델 다 앞쪽 블록에서는 cls 토큰이 31칸 중 18~29칸을 쓰다가 뒤쪽에서 1~13칸으로 줄어듦. patch 토큰의 범위가 뒤로 갈수록 넓어지기 때문
- ViT-Tiny AugReg는 block7부터 patch 최솟값이 -590 근처로 튀어서 cls 토큰 전체가 눈금 1칸 안에 들어감(0.6~1.2칸). 5비트든 8비트든 cls 토큰이 거의 상수가 되는 것이고, 범위 하나로는 W8A8에서도 0.49%인 이유임
- 뒤쪽 블록의 눈금 수가 적은 모델일수록 범위 하나의 W8A8 하락폭이 큼(ViT-Tiny AugReg 74.7%p > ViT-Small AugReg 9.7%p > DeiT-Small 2.1%p > DeiT-Tiny 0.5%p). 다만 DeiT III-Small은 block8~11 평균이 13.2칸으로 가장 많은데도 W6A6이 19.61%로 DeiT-Tiny(9.9칸, 62.00%)보다 낮아서 눈금 수 하나로 다 설명되지는 않음
- 전체 표: `results/vit_models/summary/ranges.csv` (levels_cls, range_ratio, rms_cls, rms_patch 등)

### 채널별 범위에서도 cls 토큰의 오차가 patch보다 큼

FP32 블록 출력을 그 자리에서 바로 반올림했을 때의 오차(앞 단위에서 넘어온 오차 없음). rank 앞쪽 500장, 4비트, block8~11 평균 NMSE

![fig21](results/vit_models/figures/fig21_local.png)

| 모델 | patch 토큰 (채널마다) | cls 토큰 (채널마다) | cls ÷ patch | cls 토큰 (채널마다 + cls 따로) |
|---|---|---|---|---|
| DeiT-Tiny | 0.035 | 0.112 | 3.2배 | 0.0105 |
| DeiT-Small | 0.038 | 0.134 | 3.6배 | 0.0096 |
| DeiT III-Small | 0.038 | 0.058 | 1.5배 | 0.0027 |
| ViT-Tiny AugReg | 0.010 | 0.579 | 58.4배 | 0.0096 |
| ViT-Small AugReg | 0.035 | 0.093 | 2.6배 | 0.0062 |

- 채널마다 범위를 줘도 뒤쪽 블록에서는 cls 토큰의 오차가 patch 토큰의 1.5~58배임. 앞쪽 블록(block0~4)에서는 반대로 cls가 더 작음
- cls 토큰에 범위를 따로 주면 cls 오차가 0.003~0.011로 내려감(10~60분의 1)
- ViT-Tiny AugReg가 block7~10에서 cls 오차 0.57~0.86으로 가장 크고, 위 표에서 cls를 따로 다루는 효과도 이 모델이 가장 큼(+26.5%p). 모델 5개라 상관을 말하기는 어렵고 방향만 맞음
- 채널별 범위도 결국 patch 196개가 정하고 cls가 같이 쓰는 구조라서 cls만 거칠어짐. 바로 아래 절에서 채널 단위로 확인함
- 전체 표: `results/vit_models/summary/local.csv`

### 채널별 범위에서 cls 오차가 큰 이유 (채널 단위로 나눠 봄)

위에서 추정으로 남겨 둔 부분을 채널 단위로 확인함. FP32 블록 출력을 그 자리에서 반올림한 오차이고, rank 앞쪽 500장, 4비트, 보정 seed 0·1·2 평균임.

비교한 범위는 셋임
- 채널마다(공유): 채널마다 범위 1개를 cls와 patch가 같이 씀 (channel_minmax)
- 극단값 자름: patch 쪽을 채널별 99.9 백분위수로 자르고 cls의 min-max와 합친 범위
- cls 따로: cls는 cls만의 채널별 범위 (clsch2_minmax)

![fig24](results/vit_models/figures/fig24_channel_clip.png)

cls 토큰 NMSE, block8~11 평균

| 모델 | 채널마다(공유) | 극단값 자름 | cls 따로 | 공유 ÷ 자름 | 공유 ÷ 따로 |
|---|---|---|---|---|---|
| DeiT-Tiny | 0.112 | 0.042 | 0.0105 | 2.7배 | 10.6배 |
| DeiT-Small | 0.134 | 0.052 | 0.0096 | 2.6배 | 14.0배 |
| DeiT III-Small | 0.058 | 0.025 | 0.0027 | 2.3배 | 21.1배 |
| ViT-Tiny AugReg | 0.579 | 0.545 | 0.0096 | 1.1배 | 60.1배 |
| ViT-Small AugReg | 0.093 | 0.042 | 0.0062 | 2.2배 | 14.9배 |

- 극단값을 잘라도 cls 오차는 2~3분의 1까지만 줄고, cls 범위를 따로 줘야 10~60분의 1이 됨. 원인의 대부분은 극단값이 아님
- ViT-Tiny AugReg는 극단값을 잘라도 거의 그대로임(1.1배). 아래 "원인 2" 때문임

**원인 1 (5종 공통): patch 196개의 값이 cls 1개의 값보다 넓게 퍼져 있음**

채널 범위의 폭을 cls만의 범위 폭으로 나눈 배수(채널별 값의 중앙값). 전체 = 꼬리 × 몸통이고, 꼬리는 양쪽 0.1% 극단값이 넓힌 몫, 몸통은 극단값을 빼고도 남는 몫임

| 모델 | 전체 (block0 → block11) | 꼬리 (블록별 최소~최대) | 몸통 (block0 → block11) |
|---|---|---|---|
| DeiT-Tiny | 13.2 → 2.8배 | 1.6~2.1배 | 6.3 → 1.6배 |
| DeiT-Small | 21.9 → 3.0배 | 1.6~1.9배 | 11.7 → 1.8배 |
| DeiT III-Small | 20.3 → 3.7배 | 1.6~2.0배 | 9.7 → 2.1배 |
| ViT-Tiny AugReg | 20.9 → 2.0배 | 1.3~1.9배 | 11.7 → 1.4배 |
| ViT-Small AugReg | 20.3 → 3.4배 | 1.5~1.9배 | 10.8 → 2.0배 |

- 채널 범위는 cls에게 필요한 폭의 2~22배임. 그중 극단값 몫은 어느 블록에서나 1.3~2.1배로 비슷하고 나머지는 몸통임
- cls는 토큰 하나라 이미지가 바뀌어도 값이 조금만 변하는데, patch는 196개가 제각각이라 극단값이 없어도 넓음
- 뒤로 갈수록 배수가 줄어듦(DeiT III-Small만 block9까지 12~17배로 유지되다가 block10부터 줄어듦)
- 값 하나당 오차(제곱 평균)는 cls와 patch가 거의 같음(DeiT 3종에서 cls ÷ patch = 0.66~1.35). 같은 눈금을 쓰니 당연한 결과임.
  뒤쪽 블록에서 cls의 NMSE가 patch보다 큰 것은 오차가 커서가 아니라 cls 값이 작아서임(block10~11에서 값 제곱 평균이 patch의 2.3~3.4분의 1)
- 이 오차는 채널 전체에 퍼져 있음. DeiT-Tiny는 cls 오차의 절반이 채널 37~79개(192개 중), 90%가 120~167개에 걸쳐 있음

**원인 2 (AugReg 2종, DeiT-Small 일부): 채널 하나의 범위가 유독 넓고, cls 값이 그 채널에서 눈금 한 칸이 안 됨**

![fig25](results/vit_models/figures/fig25_channel_top.png)

| 모델 · 블록 | cls 오차 중 채널 하나의 몫 | 그 채널의 범위 폭 (채널 중앙값) | 4비트 눈금 한 칸 | 그 채널의 cls 값 (평균 ± 표준편차) | 크기가 큰 patch 토큰 (비율, 값 제곱합 몫) |
|---|---|---|---|---|---|
| ViT-Tiny AugReg block7 | 90% | 595 (9.7) | 39.7 | −9.4 ± 0.2 | 2.0%, 97% |
| ViT-Tiny AugReg block8 | 93% | 598 (11.2) | 39.8 | −12.3 ± 0.4 | 2.0%, 96% |
| ViT-Tiny AugReg block9 | 92% | 600 (12.3) | 40.0 | −13.1 ± 0.6 | 2.0%, 95% |
| ViT-Tiny AugReg block10 | 90% | 606 (13.1) | 40.4 | −12.8 ± 1.4 | 2.0%, 94% |
| ViT-Small AugReg block6 | 85% | 303 (8.2) | 20.2 | −9.3 ± 0.7 | 2.4%, 82% |
| DeiT-Small block5 | 52% | 122 (9.1) | 8.1 | 4.1 ± 0.3 | 1.6%, 22% |
| DeiT-Tiny block8 (비교용) | 3% | 25 (8.6) | 1.7 | 8.5 ± 0.4 | 0%, 0% |

- "크기가 큰 patch 토큰"은 L2 크기가 중앙값의 3배를 넘는 토큰임(보정 세트 256장, 토큰 약 5만 개에서 셈)
- ViT-Tiny AugReg block7~10은 patch 토큰의 2%가 값 제곱합의 94~97%를 갖고, 그 값이 채널 하나(41번)에 몰려 있음(patch 값 제곱합의 91~94%).
  그래서 41번 채널의 범위 폭이 약 600으로 보통 채널(10~13)의 46~61배가 됨
- cls 토큰도 값 제곱합의 51~79%가 같은 41번 채널에 있는데, 값이 −9~−13이고 이미지가 바뀌어도 거의 그대로임.
  4비트 눈금 한 칸이 약 40이라 이 값이 눈금 0.24~0.33칸이고, 반올림하면 0이 됨. cls 오차의 90~93%가 이 채널 하나에서 나옴
- 큰 토큰이 2%라서 0.1%나 1%를 잘라도 없어지지 않음. 극단값 자르기가 이 모델에서만 효과가 없던 이유임
- ViT-Small AugReg block6, DeiT-Small block5~7도 같은 모양이고 정도만 약함. DeiT-Tiny와 DeiT III-Small에는 큰 토큰이 없음(0%)
- 기존 연구와의 관계(조사 초안, 원문 확인 필요): 일부 patch 토큰의 크기가 유독 커지는 현상(Vision Transformers Need Registers),
  특정 차원의 값만 매우 커지는 현상(Massive Activations in Large Language Models, ViT 포함)이 보고돼 있음.
  여기서 본 것은 그 채널을 cls와 같이 쓰면 cls 쪽 값이 눈금 아래로 사라진다는 점임

**확인: cls 오차가 큰 채널 k개에서만 cls 범위를 따로 줌 (test 1만 장, 보정 seed 0, %)**

채널별 범위는 그대로 두고, 블록마다 cls 오차가 큰 채널 k개에서만 cls 토큰에 범위를 따로 줌. 원인 1이면 채널을 전부 줘야 오르고, 원인 2이면 채널 하나로 대부분 올라야 함

![fig26](results/vit_models/figures/fig26_channel_acc.png)

| 모델 | 비트 | k = 0 (채널마다 공유) | 1 | 4 | 16 | 전부 |
|---|---|---|---|---|---|---|
| DeiT-Tiny | W4A4 | 33.22 | 33.23 | 33.73 | 34.68 | 43.14 |
| | W5A5 | 65.50 | 65.75 | 65.98 | 65.62 | 66.91 |
| DeiT-Small | W4A4 | 58.59 | 58.44 | 59.58 | 60.41 | 67.29 |
| | W5A5 | 76.46 | 76.32 | 76.70 | 76.72 | 77.09 |
| DeiT III-Small | W4A4 | 49.22 | 49.12 | 49.00 | 49.46 | 54.24 |
| | W5A5 | 76.98 | 77.23 | 77.11 | 76.81 | 77.59 |
| ViT-Tiny AugReg | W4A4 | 1.84 | 11.52 | 13.16 | 16.81 | 27.30 |
| | W5A5 | 32.30 | 62.58 | 62.95 | 64.33 | 66.53 |
| ViT-Small AugReg | W4A4 | 47.10 | 47.85 | 47.05 | 47.98 | 54.54 |
| | W5A5 | 76.71 | 77.41 | 77.20 | 77.55 | 78.14 |

- 채널은 블록마다 rank 500장의 4비트 cls 오차가 큰 순서로 고름(test를 보고 고르지 않음). k = 0은 channel_minmax와 같은 설정이라 위 정확도 표의 seed 0 값과 5종 모두 일치함
- ViT-Tiny AugReg는 블록마다 채널 하나만 따로 줘도 W5A5가 32.3 → 62.6%로 오름(전부 줬을 때 오르는 폭의 88%). W4A4는 1.8 → 11.5%(38%)이고 나머지는 채널을 전부 줘야 오름.
  이 모델에서 cls를 따로 다루는 효과가 유독 컸던 것(+26.5%p)은 원인 2 때문으로 보임
- 나머지 넷은 k = 1에서 ±0.8%p 안, k = 16에서도 +1.8%p 이하이고, 전부 줘야 W4A4에서 +5.0~+9.9%p가 오름. 오차가 채널 전체에 퍼져 있다는 원인 1과 맞음
- ViT-Small AugReg는 큰 채널이 block6 한 곳에서만 두드러져서 k = 1 효과가 작음(+0.7%p). seed 하나라 1%p 안쪽 차이는 seed 간 차이(최대 1.3%p)와 구분 안 됨
- k = 전부는 clsch2_minmax와 거의 같은 설정임(차이는 patch 범위에 cls 값이 들어가는 것 하나). 네 모델은 0.5%p 안으로 같은데 DeiT III-Small W4A4만 54.2 대 57.9로 3.6%p 낮음.
  이 모델은 앞쪽 블록에서 cls 값이 patch 범위 밖으로 나가는 채널이 3~4% 있어서, patch 범위에서 cls를 빼는 것만으로 patch 쪽도 좁아지는 것으로 보임(추정)
- 전체 표: `results/vit_models/summary/channels.csv`(범위별 오차), `channel_stats.csv`(블록별 요약), `channel_acc.csv`(정확도)

### 토큰 종류별 Jacobian 이득 (FP32 모델, rank 앞쪽 500장, 보정 seed 0)

2차 발표 피드백 보완에서 DeiT-Tiny로 잰 것과 같은 방법임. 블록 출력에서 cls 토큰 1개에만 또는 patch 토큰 196개에만 무작위 변화를 넣고 logit이 얼마나 바뀌는지 잼.

![fig22](results/vit_models/figures/fig22_token_gain.png)

| 모델 | cls 방향 이득: block0 | block6 | block10 | patch 방향 이득: block0 | block6 | block10 | cls ÷ patch: block0 | block10 |
|---|---|---|---|---|---|---|---|---|
| DeiT-Tiny | 0.85 | 11.42 | 20.17 | 0.080 | 0.0130 | 0.00133 | 11배 | 약 1.5만 배 |
| DeiT-Small | 0.69 | 1.87 | 1.85 | 0.013 | 0.0007 | 0.00008 | 52배 | 약 2.4만 배 |
| DeiT III-Small | 1.29 | 0.06 | 0.05 | 0.371 | 0.0002 | 0.000005 | 3배 | 약 1.0만 배 |
| ViT-Tiny AugReg | 3.29 | 33.20 | 33.61 | 0.136 | 0.0467 | 0.00388 | 24배 | 약 0.9만 배 |
| ViT-Small AugReg | 0.72 | 3.20 | 2.70 | 0.030 | 0.0069 | 0.00014 | 24배 | 약 2.0만 배 |

- 다섯 모델 다 patch 방향 이득은 뒤로 갈수록 작아져서 block11에서 0이 되고(분류기가 cls 토큰만 읽음), cls ÷ patch 비율은 block0의 3~52배에서 block10의 약 1만~2만 배로 커짐
- 이득의 절댓값은 모델끼리 비교하면 안 됨. 블록 출력 값의 크기가 모델마다 달라서임(cls 토큰 RMS가 DeiT III-Small은 3.3~12.5, 나머지는 0.5~3.3). 같은 모델 안에서 cls와 patch를 비교하는 용도임

채널별 범위로 양자화했을 때 블록 출력 오차 중 cls 토큰 자리에 있는 몫과, 그 몫이 만드는 출력(logit) 오차의 몫. 출력 오차는 Jacobian에 실제 양자화 오차를 곱한 1차 근사값이고 W6A6 기준임

![fig23](results/vit_models/figures/fig23_cls_share.png)

| 모델 | 오차 중 cls 몫 (블록 평균) | 출력 오차 중 cls 몫: block0 | block4 | block6 | block8 | block10 | 50%를 넘는 첫 블록 | 실제 ÷ 1차 근사 (block2~11) |
|---|---|---|---|---|---|---|---|---|
| DeiT-Tiny | 0.41% | 5% | 32% | 63% | 86% | 99% | block6 | 0.97~1.01 |
| DeiT-Small | 0.42% | 14% | 66% | 84% | 94% | 99% | block4 | 0.97~1.01 |
| DeiT III-Small | 0.35% | 2% | 6% | 35% | 73% | 94% | block7 | 0.90~1.03 |
| ViT-Tiny AugReg | 0.39% | 8% | 24% | 54% | 98% | 98% | block6 | 0.93~1.12 |
| ViT-Small AugReg | 0.35% | 6% | 25% | 52% | 78% | 92% | block6 | 0.98~1.01 |

- cls 토큰 자리에 있는 오차는 전체의 0.35~0.42%임(197개 중 1개 몫 0.51%와 비슷함). 그런데 이 몫이 block4~7부터 출력 오차의 절반을 넘고 block10에서는 92~99%를 만듦. 다섯 모델 다 같은 모양임
- W6A6 채널별 범위에서는 1차 근사가 실제 출력 오차와 0.90~1.12배로 맞아서 위 몫을 그대로 읽어도 됨. W4A4에서도 모양은 같은데(50%를 넘는 첫 블록이 block4~6) ViT-Tiny AugReg는 근사가 0.58~1.46배로 어긋남
- 범위 하나 조건은 W6A6에서도 ViT-Tiny AugReg 같은 모델은 이미 무너져서 1차 근사가 안 맞음(실제 ÷ 근사가 최대 200배). 그래서 몫 표는 채널별 범위로만 읽음
- 전체 표: `results/vit_models/jacobian/summary/units.csv`

### 정리 (잠정)

- 분류기는 cls 토큰만 읽고, 뒤쪽 블록일수록 출력으로 가는 길이 cls 토큰 하나로 좁아짐(Jacobian). 그런데 범위를 정하는 건 196개인 patch 토큰이라서 cls 토큰은 눈금을 적게 받음(눈금 수). 이 두 가지가 겹쳐서 블록 출력 오차의 0.4%가 출력 오차의 대부분을 만듦. 다섯 모델에서 공통임
- 필요한 처방은 모델마다 다름. DeiT-Tiny는 cls 토큰에 범위 하나만 따로 줘도 W6A6에서 FP32와 3.8%p 차이까지 돌아오고, 나머지 넷은 patch 쪽 극단값 때문에 채널별 범위가 먼저 필요함
- 채널별 범위는 이미 알려진 처방인데, 그 위에서도 cls 토큰을 따로 다루면 W4A4에서 +8~+27%p가 더 오름. 비용은 블록마다 scale 한 벌 또는 평균 0.02비트임
- 채널별 범위에서도 cls가 손해를 보는 이유는 둘임. (1) patch 값이 cls 값보다 채널마다 2~22배 넓게 퍼져 있어서 채널 전체에서 조금씩 손해를 봄(5종 공통). (2) 값이 큰 patch 토큰 2%가 채널 하나의 범위를 수십 배로 늘려서 그 채널의 cls 값이 눈금 아래로 사라짐(AugReg). 극단값을 0.1~1% 자르는 것으로는 둘 다 다 풀리지 않고 cls 범위를 따로 줘야 풀림
- 보고서·발표 문장 후보(잠정): "ViT는 뒤쪽 블록이 민감한 게 아니라 cls 토큰 방향이 민감하다. 범위를 토큰 전체가 같이 쓰면 그 방향이 눈금을 가장 적게 받는다. 다섯 모델에서 같았고, 채널별 범위를 쓴 뒤에도 4비트에서는 cls 토큰을 따로 다루는 것만으로 8~27%p가 오른다"

### 관련 연구 (조사 초안, 원문 확인 필요)

아래는 조사한 내용을 정리한 초안이고, 논문 제목·수치는 보고서에 쓰기 전에 원문에서 다시 확인해야 함.

- 채널 간 범위 차이: FQ-ViT, RepQ-ViT가 LayerNorm 뒤 활성값의 채널별 차이를 다룸. 위의 "채널마다"는 이 계열과 같은 처방임
- 토큰마다 scale: PTQ4VM(Visual Mamba, cls 토큰을 따로 두면 크게 회복된다고 보고), ADFQ-ViT(토큰별 scale과 이상치 처리)가 있음. 토큰별 scale은 cls 분리를 포함하는 더 큰 처방임
- cls 토큰의 중요도: APHQ-ViT가 cls 토큰이 patch 토큰보다 훨씬 중요하다고 섭동 기반 Hessian으로 보임. "Rotation Is Token-Blind"는 3D 기하 transformer에서 특수 토큰의 영향력과 눈금 부족을 같이 다룸
- 토큰 이상치: "Vision Transformers Need Registers", RegCache, Bondarenko 등("Quantizable Transformers")이 일부 patch 토큰·일부 채널의 큰 값을 다룸. AugReg 모델에서 본 patch 극단값과 같은 종류로 보임
- 조사 범위에서는 ImageNet 분류 ViT에서 "cls / patch 두 묶음만 나눈 범위"를 따로 비교한 것과, 블록별로 cls·patch 방향 Jacobian 이득과 오차 몫을 나눠 잰 것은 찾지 못함. 못 찾은 것이지 없다고 확인한 건 아님
- 정확도 수치를 다른 논문과 나란히 놓으면 안 됨. 우리는 단위 14개의 출력만 양자화한 모의 양자화이고 범위는 min-max임(보정 뒤 최적화 없음). 참고로 DeiT-Tiny W4A4 보고값은 PTQ4ViT 36.96, RepQ-ViT 57.43, AdaLog 63.52, I&S-ViT 65.21, APHQ-ViT 66.66 수준이고 이들은 attention 안쪽까지 양자화하고 재구성 최적화를 쓰는 경우가 많음

### 한계

- 모델 5개가 전부 patch 16, 블록 12개, Tiny·Small 크기이고 cls 토큰으로 분류함. Base 이상, 다른 patch 크기, patch 평균으로 분류하는 모델(Swin 등), register 토큰이 있는 모델은 안 봄
- "마지막 블록에서 patch 이득 0"은 분류기가 cls만 읽는 구조에서 당연히 나오는 것임. 새로 잰 건 그 전환이 어느 블록에서 일어나는지와 오차 몫으로 얼마인지임
- Jacobian과 블록별 반올림 오차는 rank 앞쪽 500장이고, Jacobian은 보정 seed 0만 돌림. 토큰별 이득은 FP32 모델에서 잰 값이라 보정 seed와 무관함
- 범위는 min-max만 씀. 분위수로 자르거나 scale을 탐색하는 방식에서는 "범위 하나"의 무너짐이 덜할 수 있음(DeiT-Tiny에서는 99.99 백분위수로 잘라도 cls가 잘려서 안 됐음)
- 모의 양자화라 정확도만 봄. 토큰별·채널별 scale을 실제 정수 연산에 쓰는 비용은 따지지 않음
- 채널 단위 분석은 그 자리 반올림 오차(rank 500장)이고 분위수는 보정 256장으로 구함. 채널 k개 정확도 확인은 보정 seed 0 하나임
- 큰 patch 토큰이 왜 생기는지, 거의 상수인 그 채널의 cls 값이 왜 정확도에 중요한지는 안 봄. 큰 토큰의 기준(L2 크기가 중앙값의 3배)도 임의로 정한 것임
  - 이 질문은 이후 이하형이 ViT-Tiny AugReg에서 확인함(`results/augreg_mechanism/summary/report.md`). 모서리 위치 임베딩에서 시작해 블록 7 MLP에서 커지고, 오차의 영향은 블록마다 다름
- 이하형의 토큰 인과 실험(PR #27~#31, patch 오차가 뒤쪽 블록 attention을 거쳐 cls로 넘어감)과 모델 4종이 겹침. 두 결과를 한 이야기로 묶는 건 아직 안 함

## 최종 보고서 보강 실험

최종 보고서를 쓰면서 "이 결론이 조건 하나에서만 나온 건 아닌가" 싶은 곳을 다시 잰 실험들이다. 정확도는 전부 최종 평가 10,000장, 95% 구간은 같은 이미지를 짝지은 부트스트랩 10,000번(`src/stats_ci.py`)이다.

### 왜 실제 오차는 무작위 오차보다 더 커지는가 (ResNet-18)

Jacobian 분석에서 실제 양자화 오차가 같은 크기의 무작위 방향보다 1.4~6.0배 더 커진다는 것만 적고 이유는 못 댔었다. 오차를 가중치 쪽 / 활성값 쪽으로 나누고, 다시 "채널 평균을 통째로 옮기는 성분"과 나머지로 나눠 봤다(`results/error_direction/summary/units.csv`, rank 500장, 보정 seed 0·1).

- 가중치만 양자화하면 무작위 방향의 2.0~16.4배, 활성값만 양자화하면 8비트에서 1.0~1.3배다. 더 커지는 쪽은 가중치 오차다.
- 가중치 오차 에너지의 7~64%가 채널 평균 이동 성분이다(무작위 방향이면 0.03~2%). 이 성분의 이득은 나머지 성분의 2~46배다.
- stem은 이걸로 설명이 안 된다(평균 이동 몫이 작은데도 증폭률이 큼).

확인 삼아 단위 출력마다 채널 평균 이동을 보정 세트로 추정해서 빼 봤다(`results/mean_shift/summary/evals.csv`). 이미 알려진 bias correction과 같은 계열의 처리다.

| 비트 | 그대로 | 평균 이동 제거 | 차이 (95% 구간) |
|---|---|---|---|
| W4A4 | 17.13 | 34.88 | +17.8%p (16.9~18.7) |
| W5A5 | 58.52 | 62.43 | +3.9%p (3.2~4.7) |
| W6A6 | 67.25 | 68.12 | +0.9%p (0.4~1.3) |
| W8A8 | 68.94 | 69.02 | +0.1%p (-0.1~0.3) |

보정 seed 0 기준(%). seed 1에서도 W4A4 +17.4%p, W5A5 +4.8%p로 비슷하다.

### 연산량까지 묶은 비트 배분 (ResNet-18)

저장 용량만 맞춘 조합은 연산량(곱셈 횟수 × 가중치 비트 × 활성값 비트)이 균등 비트의 1.5~2.1배였다. 용량과 연산량을 둘 다 균등 비트 이하로 묶고 다시 골랐다(`results/resnet_cost/summary/compare.csv`, 고르는 건 rank 5,000장).

| 한도 | 조합 (stem → fc) | 용량 | 연산량(8비트 대비) | 정확도 | 균등 대비 (95% 구간) |
|---|---|---|---|---|---|
| 5비트 | 균등 | 7.35MB | 0.39 | 58.52% | - |
| 5비트 | 8 8 8 8 6 6 6 5 4 5 (용량만) | 7.20MB | 0.69 | 67.86% | +9.3%p (8.6~10.1) |
| 5비트 | 6 6 5 5 4 5 5 5 4 6 (둘 다) | 6.79MB | 0.39 | 64.39% | +5.9%p (5.1~6.7) |
| 6비트 | 균등 | 8.81MB | 0.56 | 67.25% | - |
| 6비트 | 8 8 8 8 8 8 6 6 5 6 (용량만) | 8.62MB | 0.82 | 68.64% | +1.4%p (0.9~1.9) |
| 6비트 | 8 6 6 6 5 6 6 6 5 8 (둘 다) | 8.31MB | 0.55 | 68.17% | +0.9%p (0.4~1.4) |

보정 seed 1(`compare_s1.csv`)에서는 용량만 +10.5%p / +1.3%p, 둘 다 +6.8%p / +0.7%p다. 연산량은 단위의 비트가 그 단위 안 연산 전체에 적용된다고 본 대리 지표라서 실제 속도와는 다를 수 있다.

### 두 번째 CNN: MobileNetV3-Small

CNN 결론이 ResNet-18 하나에서 나온 거라 구조가 다른 모델에 같은 측정을 했다(`results/cnn_second/summary/`, 단위 14개, 보정 seed 0).

| 활성값 범위 | W4A4 | W5A5 | W6A6 | W8A8 |
|---|---|---|---|---|
| 단위당 1개 | 0.10 | 0.41 | 1.35 | 1.61 |
| 채널별 | 0.69 | 25.15 | 53.39 | 66.74 |

FP32 67.47%.

- 범위를 단위당 하나만 쓰면 8비트에서도 무너진다. stem 출력의 채널 간 범위 차이가 커서다(범위 폭 최대 120.4, 중앙값 6.5, `stem_channels.csv`). ViT에서 patch 토큰이 범위를 정하고 cls 토큰이 눈금을 못 받는 것과 같은 모양이다.
- 채널별 범위(W6A6)에서 증폭률은 stem 7.80배, 블록 2 4.26배, 블록 3부터는 0.20~0.87배다. 앞쪽이 민감하다는 건 ResNet-18과 같다. Jacobian 1차 근사는 stem을 빼면 실제 값의 0.96~1.29배다.
- 누적 오차 순위와 복원 효과 순위의 상관은 -0.13이다. 안 맞는 건 같지만 ResNet-18(-0.94)처럼 뚜렷하게 반대는 아니다.

### ViT 5종: 조건을 바꿔도 cls 범위 분리가 남는가

"기준선이 약해서 나온 효과 아니냐"를 확인하려고 두 가지를 바꿨다(`results/vit_robust/summary/`, 보정 seed 0).

1. 범위 산정: patch 토큰의 채널별 범위를 99.9% 분위수로 자름. 결과 표는 위 "결과 요약"에 있다.
2. 양자화 위치: 블록 출력뿐 아니라 블록 안쪽 Linear 4개(qkv, attn.proj, fc1, fc2)의 입력과 분류기 입력까지 같은 비트로 양자화. attention의 행렬곱 입력과 softmax 출력은 안 건드렸다.

| 모델 | W4A4 채널별 | W4A4 + cls 분리 | 차이 (95% 구간) | W5A5 채널별 | W5A5 + cls 분리 | 차이 (95% 구간) |
|---|---|---|---|---|---|---|
| DeiT-Tiny | 12.38 | 23.35 | +11.0%p (10.2~11.8) | 61.16 | 64.02 | +2.9%p (2.2~3.5) |
| DeiT-Small | 27.60 | 45.12 | +17.5%p (16.6~18.5) | 73.54 | 75.44 | +1.9%p (1.3~2.5) |
| DeiT III-Small | 17.86 | 36.70 | +18.8%p (18.0~19.7) | 74.30 | 75.34 | +1.0%p (0.5~1.6) |
| ViT-Tiny AugReg | 0.27 | 3.34 | +3.1%p (2.7~3.4) | 26.39 | 59.66 | +33.3%p (32.2~34.3) |
| ViT-Small AugReg | 8.44 | 18.58 | +10.1%p (9.4~10.9) | 72.12 | 73.80 | +1.7%p (1.1~2.3) |

블록 안쪽까지 양자화한 조건(%).

- 극단값 절단만으로 4개 모델은 +8.7~+12.6%p가 올라서 cls 범위 분리(+7.2~+9.8%p)와 비슷하거나 더 크다. cls 범위 분리의 효과 크기는 범위를 어떻게 잡느냐에 달려 있다는 뜻이라, 보고서에서는 둘을 같이 쓰는 걸 조치로 적었다.
- 블록 출력 전체가 범위 하나를 같이 쓰는 상태에서 99.99% 분위수로 자르면 W8A8에서도 55.4~67.2%로 떨어진다. 값이 큰 patch 토큰이 분류에 실제로 쓰인다는 뜻이다.
- DeiT-Tiny는 보정 seed 1에서도 조건 간 순서가 같다(채널별 33.22→34.01, + 절단 45.79→46.89, + cls 분리 43.01→44.33, 둘 다 48.34→49.28). 나머지 4개 모델은 seed 하나뿐이다.

### 한계

- 분위수 절단과 블록 안쪽 양자화는 ViT에서만, 보정 seed 하나로 봤다. 모든 활성값을 양자화하는 다른 논문의 조건과는 여전히 다르다.
- 평균 이동 제거는 ResNet-18에서만 했다.
- MobileNetV3-Small은 보정 seed 하나이고, 비트 배분 탐색은 하지 않았다.
