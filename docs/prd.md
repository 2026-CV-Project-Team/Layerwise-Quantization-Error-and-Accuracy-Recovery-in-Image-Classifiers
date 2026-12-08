# ImageNet 층별 양자화 실험 계획서

## 0. 현재 진행 상태

문서 확인일은 **2026-12-08**이다. GitHub 최신 main의 **4bbbb1d**(2026-11-18)를 기준으로 코드와 저장된 CSV를 대조했다. 아래 완료 범위는 저장소에서 확인한 결과를 뜻한다. 추가 실험 실행 여부는 저장된 결과로 확인하며, 본문에서 계획으로 남아 있는 범위는 아래 표의 미완료 항목과 함께 읽는다.

| 항목 | main에서 확인한 구현·결과 | 남은 작업 |
| --- | --- | --- |
| 사전학습 모델 및 기본 설정 | 두 모델 모두 구현. 분류기 로짓은 FP32 유지가 기본이고 가중치는 양자화 대상에 포함 | 로짓까지 양자화하는 동일 비트 비교의 실행·결과 저장은 별도 확인 필요 |
| 전 단위 동일 비트 | 두 모델의 FP32, W8A8·W6A6·W5A5·W4A4·W4A8·W32A4·W4A32 결과 확보. rank 5,000장과 test 10,000장 사용 | 2.1절의 W만·A만 양자화를 5·6·8비트까지 모두 채운 결과는 미확인 |
| 단일 층 양자화·복원 | 기본 실험에서 ResNet-18 W4A4·W5A5, DeiT-Tiny W4A4·W5A5·W6A6 결과 확보. 정확도·복원 순위와 최종 출력 NMSE·KL은 rank 5,000장, 중간 층 NMSE는 rank 앞 1,000장 | 3절의 4·5·6·8비트 전체 조건 및 보정 seed 0~2 반복 완성 |
| 보정 세트 반복 | seed 0·1의 동일 비트, 위 단일 층 조건, 최종 출력 오차 결과와 2개 seed 집계 확보 | 계획한 seed 2와 seed 1의 정책별 8비트 승격 결과. 실행 스크립트는 기본적으로 새 seed 1~4를 실행하므로 계획한 seed를 명시하고 집계의 n_seeds를 확인 |
| 일부 단위의 8비트 승격 | ResNet-18 W4A4·W5A5 및 DeiT-Tiny W5A5·W6A6 기준에서 정책별 상위 1·2·3개 단위를 8비트로 높인 결과 확보. 평균 가중치 비트 기록 | 같은 저장 바이트 기준 Pareto 비교, 후보의 보정 세트 반복 |
| 4·8비트 조합 탐색 | 전수·축소 탐색 범위를 main PRD에서 보완 | ResNet-18 1,024조합 전수, DeiT-Tiny 212조합과 탐욕 경로의 실행 코드·완료 결과는 미확인 |
| 오차 전달·W/A 분리·보정 방식 | 전달 행렬, 복원, 무작위 조합, W/A 분리, 분위수 보정의 코드와 1차 결과 확보. rank 앞 2,000장, 보정 seed 0 | 보정 세트 반복과 전체 rank에서 확인. 조합 오차 예측을 Pareto 후보 선정에 적용 |
| DeiT 토큰·채널별 범위 | 8가지 방식의 rank 2,000장 결과, 그중 4가지 방식의 test 10,000장 결과 확보. 보정 seed 0, 1회 측정 | 보정 세트 반복, 범위별 메타데이터 비용과 정확도를 함께 비교 |
| 저장 용량·정성적 오류·비용 사례 | 저장 바이트 산정과 6절 분석 요구사항 정의 | 메타데이터 포함 저장 바이트 계산, 이미지별 오류 유형 분류, 비용 대비 정확도 저하 사례 문서는 미확인 |

### 확인한 근거

- 기본·최종 출력·8비트 승격 결과는 [results/imagenet/summary](https://github.com/2026-CV-Project-Team/Layerwise-Quantization-Error-and-Accuracy-Recovery-in-Image-Classifiers/blob/4bbbb1dbac02b7b148f7b9858626af05305c7c5c/results/imagenet/summary)에 있다. 단일 층 측정 범위는 [exp_imagenet_units.py](https://github.com/2026-CV-Project-Team/Layerwise-Quantization-Error-and-Accuracy-Recovery-in-Image-Classifiers/blob/4bbbb1dbac02b7b148f7b9858626af05305c7c5c/src/exp_imagenet_units.py), 최종 출력 측정은 [exp_imagenet_output.py](https://github.com/2026-CV-Project-Team/Layerwise-Quantization-Error-and-Accuracy-Recovery-in-Image-Classifiers/blob/4bbbb1dbac02b7b148f7b9858626af05305c7c5c/src/exp_imagenet_output.py)에서 확인했다.
- 반복 결과의 [conditions_repeat.csv](https://github.com/2026-CV-Project-Team/Layerwise-Quantization-Error-and-Accuracy-Recovery-in-Image-Classifiers/blob/4bbbb1dbac02b7b148f7b9858626af05305c7c5c/results/imagenet_calib/summary/conditions_repeat.csv)와 [units_repeat.csv](https://github.com/2026-CV-Project-Team/Layerwise-Quantization-Error-and-Accuracy-Recovery-in-Image-Classifiers/blob/4bbbb1dbac02b7b148f7b9858626af05305c7c5c/results/imagenet_calib/summary/units_repeat.csv)는 n_seeds=2이다. [반복 실행 코드](https://github.com/2026-CV-Project-Team/Layerwise-Quantization-Error-and-Accuracy-Recovery-in-Image-Classifiers/blob/4bbbb1dbac02b7b148f7b9858626af05305c7c5c/src/exp_imagenet_repeat.py)는 기존 seed 0 결과와 별도 보정 이미지 seed의 결과를 집계한다. 사전학습 모델의 가중치는 반복 간 고정한다.
- [오차 전달 결과](https://github.com/2026-CV-Project-Team/Layerwise-Quantization-Error-and-Accuracy-Recovery-in-Image-Classifiers/blob/4bbbb1dbac02b7b148f7b9858626af05305c7c5c/results/imagenet_propagation/summary)와 [DeiT 범위 비교 결과](https://github.com/2026-CV-Project-Team/Layerwise-Quantization-Error-and-Accuracy-Recovery-in-Image-Classifiers/blob/4bbbb1dbac02b7b148f7b9858626af05305c7c5c/results/deit_tokens/summary)는 서로 다른 실험 묶음이다. rank 2,000장 분석 결과와 기존 rank 5,000장 정확도를 비교할 때 평가 표본 수를 함께 표시한다.

## 1. 목적과 범위

ImageNet-1K에서 ResNet-18과 DeiT-Tiny의 층별 양자화 오차, 최종 분류 점수 오차, Top-1 정확도, 추정 모델 저장 용량을 비교한다. **양자화 오차가 큰 층을 복원하면 정확도도 많이 회복되는가**를 확인하고, 같은 저장 용량에서 정확도를 더 잘 유지하는 층별 비트 배정을 찾는다.

두 모델 모두 사전학습 가중치를 사용해 재학습이나 미세조정 없이 학습 후 양자화(PTQ)를 적용한다. 기존 [실험 규격](experiment_spec.md)의 학습 방식 미정 항목에 대해 이번 실험에서는 사전학습 모델 사용을 확정한다.

| 모델 | 사전학습 기준 | 양자화 단위와 순서 |
| --- | --- | --- |
| ResNet-18 | torchvision IMAGENET1K_V1 | Stem → BasicBlock 8개 → FC, 총 10개 |
| DeiT-Tiny | timm deit_tiny_patch16_224 | Patch Embedding → Transformer Block 12개 → Head, 총 14개 |

- **W**는 단위 안의 Conv·Linear 가중치이고, **A**는 해당 단위의 출력 활성값이다. ResNet의 downsample Conv는 해당 블록에 포함한다. 입력 이미지, 편향, 블록 내부의 중간 활성값은 FP32로 처리한다.
- 최종 분류기 FC·Head도 양자화 단위에 포함한다. W는 분류기 가중치에 적용한다. **분류기 출력 점수(로짓)는 기본적으로 FP32로 유지**하고, 로짓까지 양자화한 결과는 2.1절 동일 비트 조건에서만 별도로 기록한다.
  - 근거(11-18 측정, rank 5,000장, 로짓만 양자화하고 나머지는 FP32): 로짓 4비트에서 최고 점수가 둘 이상 같은 이미지가 ResNet-18 35.8%, DeiT-Tiny 18.6%였다. 이때 Top-1은 동률 처리 규칙(앞 번호 클래스 선택)에 따라 정해지고, 정확도는 ResNet-18 70.42 → 64.60%, DeiT-Tiny 73.36 → 72.00%로 떨어졌다. ResNet-18 로짓 6비트는 70.64%로 FP32보다 높게 나왔는데, 이것도 동률 처리 때문이다.
  - 로짓을 양자화하면 분류기 단위의 복원 이득과 단독 하락에 동률 처리 효과가 섞여, 층의 민감도를 비교하려는 목적과 맞지 않는다. 6-Conv(Head FP32)와 기존 ImageNet 결과와도 같은 조건이 된다.
- **구현 확인 보충**: main의 기본 실행 명령은 로짓 양자화를 켜지 않는다. FC·Head에 A만 지정한 기본 조건은 해당 단위의 활성값을 바꾸지 않으므로, 실제 양자화 적용 여부를 결과에 표시한다. 위 로짓 양자화 수치는 main PRD에 기록된 측정이며, 해당 비교의 별도 실행 경로와 저장된 결과 파일은 추가 확인 대상으로 둔다.

- ResNet은 Conv와 BatchNorm을 결합한 FP32 모델을 기준으로 한다. W는 출력 채널별 대칭 min-max, A는 텐서별 비대칭 min-max로 설정한다. 체크포인트, 전처리, 데이터 목록과 실행 환경을 기록한다.

### 데이터 분할과 사용 원칙

| 분할 | 규모 | 용도 |
| --- | ---: | --- |
| 보정용 train | 2,048장 | 모델별 FP32 순전파로 활성값 범위를 한 번 계산해 모든 조합에 재사용한다. |
| rank | 5,000장 | 층별 오차·복원 효과의 순위 산정, 4·8비트 조합 평가, Pareto 후보 선정에 사용한다. |
| test | 10,000장 | FP32, 2.1절의 전 단위 동일 비트 조건, rank에서 확정한 Pareto 후보를 최종 평가한다. |

**보정 세트 반복**: 사전학습 모델은 고정이라 실행마다 달라지는 것은 보정 이미지뿐이다. 기존 반복 측정(seed 0·1, PR #21)에서 활성값 4비트 정확도가 보정 세트에 따라 3~4%p 달라졌다(ResNet-18 W4A4 17.13 / 14.00%). 그래서 2.1절 동일 비트 조건과 3절 복원 실험은 보정 세트 seed 0~2(서로 겹치지 않는 train 이미지 2,048장씩)로 반복하고 평균 ± 표준편차로 보고한다. 2.2절 4·8비트 조합은 비용 때문에 seed 0으로만 평가하고, test에서 확정 후보만 seed 0~2로 다시 평가한다.

**현재 확보 범위**: 보정 세트 seed 0·1까지의 결과와 n_seeds=2 집계가 저장돼 있다. 계획한 seed 2 및 seed 1의 정책별 8비트 승격 결과 완성은 남은 작업이다. 후보는 seed 0의 rank에서 먼저 확정하고, test에서는 확정한 후보를 평가한다. 6.2절의 비용-정확도 사례 비교 쌍도 같은 절차로 최종 평가한다.

rank와 test는 서로 겹치지 않는 ImageNet 검증 이미지로 고정한다. 층 순위, 비트 배정, Pareto 후보는 **rank 5,000장**으로 확정하고 후보 ID를 저장한 뒤 test를 실행한다. test 결과는 확정된 후보의 최종 성능을 보고하는 데 사용한다.

## 2. 양자화 실험

이 절은 목표 실행 범위다. 현재 확보한 조건과 미완료 범위는 0절에 기록한다.

### 2.1 동일 비트 및 단일 층 비교

이전 ImageNet 실험에서 W8A8의 Top-1 정확도는 FP32 대비 ResNet-18에서 0.25%p, DeiT-Tiny에서 0.43%p 낮았다. 이를 근거로 양자화 비트를 **{4, 5, 6, 8}**로 좁힌다. 로짓 FP32 유지는 앞선 결과와 같은 조건이므로 기존 결과와 직접 비교할 수 있다. 전 단위 동일 비트 조건에서는 로짓까지 양자화한 결과도 함께 기록하고, 최고 점수 동률 비율을 같이 남긴다. [기존 ImageNet 조건별 결과](https://github.com/2026-CV-Project-Team/Layerwise-Quantization-Error-and-Accuracy-Recovery-in-Image-Classifiers/blob/e2ef69a/results/imagenet/summary/conditions.csv)

모델마다 W32A32를 FP32 기준으로 한 번 실행한다. 각 b ∈ {4, 5, 6, 8}에 대해 아래 조건을 전 단위에 적용한 경우와, 나머지 단위를 FP32로 두고 각 단위에 하나씩 적용한 경우를 평가한다. 단일 층 실험으로 W와 A의 영향을 분리하고, 전체 양자화 조건은 비트별 기준값 및 복원 실험의 출발점으로 사용한다.

| 실험 모드 | 조건 |
| --- | --- |
| W·A 동시 양자화 | WbAb |
| W만 양자화 | WbA32 |
| A만 양자화 | W32Ab |

### 2.2 단위별 4·8비트 전수 비교

6-Conv 실험과 같은 방식으로 각 단위에 **W4A4 또는 W8A8**을 독립적으로 배정한다. 8비트 단위는 어느 위치에나 올 수 있으며, 전체 4비트와 전체 8비트도 후보에 포함한다. 전체 4비트·8비트 끝점은 2.1절의 동일 조건 실행 결과를 재사용한다. 5·6비트 및 W만·A만 양자화의 비교는 2.1절에서 수행한다.

| 모델 | 단위 수 N | 배정 수 2^N | rank 평가 규모 | 예상 시간 (M4 MPS, FP32 추론 속도 기준 하한) |
| --- | ---: | ---: | ---: | ---: |
| ResNet-18 | 10 | 1,024 | 약 512만 장 추론 | 약 3.3시간 |
| DeiT-Tiny | 14 | 16,384 | 약 8,192만 장 추론 | 약 172시간 |

DeiT-Tiny 전수는 노트북 한 대로 실행하기 어렵다(11-17 반복 측정 중 발열로 비상 절전 발생). 그래서 범위를 다음처럼 나눈다.

| 모델 | 평가 범위 | 조건 수 | 예상 시간 |
| --- | --- | ---: | ---: |
| ResNet-18 | 2^10 전수 | 1,024 | 약 3.3시간 |
| DeiT-Tiny | 8비트 단위 수 n8 ≤ 2 또는 n8 ≥ 12 전수 | 212 | 약 2.2시간 |
| DeiT-Tiny | 탐욕 경로: 전체 4비트에서 시작해, 매 단계 저장 바이트 증가 대비 rank 정확도 증가가 가장 큰 단위 하나를 8비트로 올림 | 최대 105 | 약 1.1시간 |

- 탐욕 경로는 각 단계에서 남은 4비트 단위를 모두 시험하므로 단계 j에서 N−j개를 평가한다(합 N(N+1)/2 이하).
- 탐욕 경로가 전수 Pareto를 얼마나 잘 따라가는지는 **ResNet-18에서 전수 결과와 비교해 검증**한다. 같은 저장 용량에서 탐욕 경로와 전수 Pareto의 정확도 차이를 보고한다.
- DeiT-Tiny 결과는 전수가 아니라는 점과 평가 범위(212 + 탐욕 경로)를 명시해 보고한다.

중복 조건은 한 번만 평가하고 실제 고유 조합 수를 기록한다. 두 모델의 이 탐색과 Pareto 검증은 현재 미완료다.

먼저 두 모델의 대표 조합으로 조건당 시간과 결과 저장량을 측정한다. 이후 조합을 일정한 순서로 나눠 실행하고, 조합 ID별 상태를 기록해 중단한 지점부터 재개한다. 결과를 공유할 때는 모델별 완료 조건 수와 명목상 조합 수를 함께 보고한다. 전체 평가가 끝나기 전의 Pareto 후보는 rank에서만 잠정 집계한다.

### 2.3 저장 용량과 정확도의 Pareto 비교

모델별로 **추정 모델 저장 바이트는 낮을수록, rank Top-1 정확도는 높을수록** 유리한 것으로 본다. 다른 조합이 저장 용량 이하이면서 정확도 이상이고, 두 지표 중 하나 이상에서 더 좋으면 해당 조합은 제외한다. 남은 비지배 조합을 Pareto 후보로 저장한다.

같은 저장 용량과 정확도를 가진 배정은 비트 벡터가 숫자 순서로 가장 앞선 하나를 대표로 삼고 동률 조합 ID를 기록한다. rank에서 후보와 대표 배정을 확정한 뒤 test Top-1과 FP32 대비 정확도 변화를 평가한다. 결과 그래프에는 rank에서 정한 Pareto 후보와 그 후보의 test 정확도를 표시한다.

## 3. 단일 층 복원 실험

모든 단위를 같은 비트로 양자화한 W4A4·W5A5·W6A6·W8A8에서, **한 단위의 W와 A만 FP32로 복원**한다. 다른 N−1개 단위는 시작 비트를 유지한다. 비트 조건마다 ResNet-18에서 10개, DeiT-Tiny에서 14개의 복원 조건을 비교한다.

1. 전 단위 양자화 상태에서 각 단위의 출력 NMSE를 측정해 **층 오차 순위**를 정한다.
2. 한 단위씩 복원하고 전 단위 양자화 기준보다 얼마나 개선되는지 측정한다. **복원 이득(%p)**은 복원 후 Top-1에서 전 단위 양자화 Top-1을 뺀 값이다. **최종 출력 NMSE 감소량**은 전 단위 양자화 NMSE에서 복원 후 NMSE를 뺀 값이다.
   보조로 **최종 출력 KL 감소량**(FP32 softmax 대비 KL, 복원 전 − 복원 후)을 함께 기록한다. 기존 측정에서 KL 감소량과 복원 이득의 순위 상관은 ResNet-18 W4A4 0.93, DeiT-Tiny W5A5 0.99였고, 정답 라벨 없이 계산된다. W6A6·W8A8처럼 정확도가 거의 포화돼 복원 이득이 잡음 수준(±1%p 이하)인 조건에서는 이 값으로 순위를 보완한다.
3. 각 비트에서 층 오차 순위와 복원 이득 순위를 비교해 어떤 층이 상위에 드는지 보고한다. Spearman 순위 상관과 1위 일치 여부를 함께 기록한다. 동률을 표시하고, 값이 전부 같아 순위 상관을 계산할 수 있는 차이가 없으면 해당 지표를 산출 불가로 표시한다.

이 순위 비교에는 **rank 5,000장**을 사용한다. 단일 층을 FP32 기준에서 양자화하는 실험(2.1절)과 전 단위 양자화 상태에서 단일 층을 복원하는 실험(3절)은 각각의 기준에 맞춰 결과를 기록한다.

### 3.1 오차 전달 분석 (두 순위가 어긋나는 이유)

3절은 층 오차 순위와 복원 이득 순위가 같은지를 본다. 이 절은 **왜 다른지**를 재는 실험이다. 기존 ImageNet 결과(rank 5,000장)를 다시 정리하면서 세운 가설에서 출발한다.

| 관찰 (단위 하나만 양자화, 나머지 FP32) | ResNet-18 W4A4 | DeiT-Tiny W5A5 |
| --- | --- | --- |
| 그 단위 출력의 오차(NMSE) | 0.09 ~ 0.21로 단위마다 비슷 | 0.07 ~ 0.13으로 단위마다 비슷 |
| 같은 상태의 최종 출력 오차(NMSE) | stem 0.36, layer4.1 0.02 | patch_embed 0.29, block4 0.04, block10 0.50 |
| 증폭률 (최종 출력 오차 ÷ 단위 출력 오차) | stem 4.0배 → layer4.1 0.1배로 깊이에 따라 감소 | 양 끝 3 ~ 4배, 가운데 블록 0.4 ~ 0.5배 |
| 복원 이득과의 순위 상관 ρ | 단위 출력 오차 −0.26, 최종 출력 오차 0.79 | 단위 출력 오차 0.57, 최종 출력 오차 0.92 |

가설: **양자화가 각 단위에 만드는 오차의 크기는 비슷하고, 복원 효과를 정하는 것은 그 오차가 최종 출력까지 전달되는 비율이다.** 누적 NMSE는 앞에서 넘어온 오차가 쌓인 값이라 뒤 단위일수록 커지지만, 그 단위를 복원해도 넘어온 오차는 없어지지 않는다.

측정 (rank 앞쪽 2,000장, 발열 때문에 줄임. 정확도 차이 1 ~ 2%p는 해석하지 않음)

1. **전달 행렬**: 단위 i만 양자화한 상태에서 모든 단위 j의 출력 오차 NMSE[i, j]를 잰다. 마지막 열이 최종 출력 오차다. 전부 양자화한 상태의 행도 재서, 각 위치의 누적 오차 중 그 단위에서 새로 생긴 몫과 앞에서 넘어온 몫을 나눈다. DeiT-Tiny는 블록 출력을 cls 토큰과 patch 토큰으로 나눠서도 잰다(분류기는 cls 토큰만 사용).
2. **가산성**: 단위별 최종 출력 오차의 합이 여러 단위를 함께 양자화했을 때의 실제 오차와 맞는지 본다. 단위마다 비트를 다르게 준 무작위 조합(비트 묶음 {6,8}, {5,6,8}, {4,5,6,8}, {4,8}에서 ResNet-18 15개씩, DeiT-Tiny 10개씩)을 평가해, 단일 측정값의 합으로 만든 예측과 비교한다. 기존 결과에서 실제 ÷ 합은 ResNet-18 W5A5 1.04, DeiT-Tiny W6A6 1.03, ResNet-18 W4A4 1.22였다.
3. **W/A 분리**: 단위 i의 W만, A만 양자화했을 때의 최종 출력 오차를 재서 그 단위의 오차가 어느 쪽에서 오는지 본다(ResNet-18 4비트, DeiT-Tiny 5비트).
4. **보정 방법**: 활성값 범위를 분위수(99.99, 99.9 백분위수)로 잡아 1과 복원 실험을 다시 한다. 위 양상이 min-max라는 선택 때문에 생긴 것인지 확인하는 용도이고, 기본 규칙은 min-max 그대로다.

2.2절과의 관계: 가산성이 성립하는 구간에서는 조합의 최종 출력 오차를 단일 측정 N × 4번으로 예측할 수 있다. 예측이 맞으면 DeiT-Tiny처럼 전수가 어려운 모델에서 후보 조합을 먼저 추리는 데 쓰고, 맞지 않는 구간(오차가 큰 4비트 쪽)은 어디서부터 어긋나는지를 결과로 보고한다. ResNet-18 전수 1,024조합은 이 예측을 검증하는 자료로 쓴다.

예상 시간(M4 MPS): ResNet-18 약 15분, DeiT-Tiny 약 45분. 코드는 `src/exp_imagenet_propagation.py`, 집계는 `src/propagation_summary.py`.

**실행 상태와 집계 지표 보충**: 위 측정 목록은 실험 설계이며, 현재 실행된 조건은 아래와 같다. 코드의 own_share는 NMSE[i, i]를 해당 위치의 단독 오차 합으로 나눈 비율이고, add_ratio는 실제 누적 NMSE를 그 합으로 나눈 값이다. 이 비율은 가산성 여부와 함께 층별 기여도를 해석하는 보조 지표로 사용한다. 실제 누적 오차를 정확히 분할한 값으로 해석하지 않는다.

현재 1차 측정 결과가 main에 저장돼 있다. 전달 행렬·복원은 min-max에서 ResNet-18 4·5비트와 DeiT-Tiny 5비트, p99.99에서 ResNet-18 4비트와 DeiT-Tiny 5비트를 측정했다. W/A 분리는 ResNet-18 4비트와 DeiT-Tiny 5비트다. 무작위 조합은 비트 묶음 4종에서 ResNet-18 60개, DeiT-Tiny 40개를 평가했다. p99.9는 동일 비트 비교만 수행했다.

[실행 코드](https://github.com/2026-CV-Project-Team/Layerwise-Quantization-Error-and-Accuracy-Recovery-in-Image-Classifiers/blob/4bbbb1dbac02b7b148f7b9858626af05305c7c5c/src/exp_imagenet_propagation.py) · [집계 코드](https://github.com/2026-CV-Project-Team/Layerwise-Quantization-Error-and-Accuracy-Recovery-in-Image-Classifiers/blob/4bbbb1dbac02b7b148f7b9858626af05305c7c5c/src/propagation_summary.py) · [측정 결과](https://github.com/2026-CV-Project-Team/Layerwise-Quantization-Error-and-Accuracy-Recovery-in-Image-Classifiers/blob/4bbbb1dbac02b7b148f7b9858626af05305c7c5c/results/imagenet_propagation/summary)

가산성 비교에서 실제 NMSE ÷ 단독 NMSE 합의 중앙값은 {6,8} 조합에서 ResNet-18 1.016, DeiT-Tiny 1.025였다. DeiT-Tiny {4,8}에서는 0.456으로 차이가 커졌다. 비율을 모든 비트 조건의 일반 법칙으로 적용하지 않고, 반복 측정과 조합 탐색에서 검증한다. [가산성 집계](https://github.com/2026-CV-Project-Team/Layerwise-Quantization-Error-and-Accuracy-Recovery-in-Image-Classifiers/blob/4bbbb1dbac02b7b148f7b9858626af05305c7c5c/results/imagenet_propagation/summary/additivity_family.csv)

### 3.2 DeiT-Tiny 토큰·채널별 활성값 범위 비교

오차 전달 분석을 바탕으로 DeiT-Tiny 블록 출력 A의 범위를 분리하는 실험을 추가했다. W의 보정 규칙과 단위별 비트는 같은 조건으로 두고 A의 범위 방식만 비교했다. 기본 tensor_minmax, tensor_p99.99, cls_minmax, cls_mixed, token_minmax, channel_minmax, clsch_minmax, clsch2_minmax의 8가지 방식에 대해 4·5·6·8비트를 rank 앞 2,000장에서 평가했다.

rank에서 선택한 4가지 방식은 test 10,000장에서도 평가했다. 아래 표는 보정 seed 0의 1회 측정 결과다.

| 방식 | 블록당 A 범위 수 | test W4A4 | test W5A5 | test W6A6 | test W8A8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| tensor_minmax, 전체 범위 하나 | 1 | 0.13% | 6.75% | 62.33% | 71.47% |
| cls_mixed, cls min-max와 patch p99.99 | 2 | 5.17% | 58.10% | 68.33% | 71.55% |
| channel_minmax, 채널별 범위 | 192 | 33.22% | 65.50% | 70.44% | 71.70% |
| clsch2_minmax, cls·patch 각각 채널별 범위 | 384 | 43.01% | 67.25% | 70.59% | 71.78% |

최종 출력 NMSE·KL, 블록별 cls·patch NMSE와 보정 범위도 저장돼 있다. 보정 세트 반복과 범위 수에 따른 메타데이터 용량 비교는 남은 작업이다. [실행 코드](https://github.com/2026-CV-Project-Team/Layerwise-Quantization-Error-and-Accuracy-Recovery-in-Image-Classifiers/blob/4bbbb1dbac02b7b148f7b9858626af05305c7c5c/src/exp_deit_tokens.py) · [평가 결과](https://github.com/2026-CV-Project-Team/Layerwise-Quantization-Error-and-Accuracy-Recovery-in-Image-Classifiers/blob/4bbbb1dbac02b7b148f7b9858626af05305c7c5c/results/deit_tokens/summary/evals.csv) · [토큰별 오차](https://github.com/2026-CV-Project-Team/Layerwise-Quantization-Error-and-Accuracy-Recovery-in-Image-Classifiers/blob/4bbbb1dbac02b7b148f7b9858626af05305c7c5c/results/deit_tokens/summary/tokens.csv)

## 4. 측정 지표와 저장 용량 계산

현재 기본 층별 NMSE는 rank 앞 1,000장, 최종 출력 오차와 정확도는 rank 5,000장 또는 test 10,000장으로 계산했다. 3.1·3.2절 분석은 rank 앞 2,000장을 사용한다. 결과표에 각 지표의 표본 수를 함께 기록한다.

| 지표 | 측정 방법 |
| --- | --- |
| 층별 출력 오차 | 각 단위 출력이 FP32 모델의 같은 위치 출력과 얼마나 다른지 NMSE로 계산한다. 양자화하지 않은 단위도 기록해 앞 단위에서 전달된 오차를 볼 수 있게 한다. |
| 최종 출력층 오차 | 최종 분류기의 전체 클래스 점수(로짓)를 FP32 로짓과 비교해 NMSE를 계산한다. 분류기 A를 양자화한 경우 양자화 이후 로짓을 사용한다. |
| 품질·정확도 | ImageNet의 실제 라벨을 기준으로 Top-1 정확도(%)와 FP32 대비 변화(%p)를 기록한다. |

NMSE는 이미지마다 출력 차이의 제곱합을 FP32 기준 출력의 제곱합으로 나눈 뒤 해당 분할 전체에서 평균한다. 분모의 하한은 1e-12로 둔다. 조합별 결과에 rank와 test를 각각 표기한다.

### 모델 저장 용량 추정

아래는 구현할 산정 규칙이다. 현재 ImageNet의 mixed_topk.csv는 가중치 수로 가중한 평균 비트(avg_bits)를 기록하며, 메타데이터를 합산한 저장 바이트 및 같은 용량에서의 Pareto 결과는 아직 확인하지 못했다.

Mac의 MPS에서 **모의 양자화(fake quantization)**로 오차와 정확도를 평가한다. 이 방식에서는 저비트 값의 반올림을 재현한 텐서를 FP32로 저장하므로, Pareto 비교에는 아래 규칙으로 계산한 **추정 모델 저장 용량**을 사용한다. [PyTorch FakeQuantize 문서](https://docs.pytorch.org/docs/2.15/generated/torch.ao.quantization.fake_quantize.FakeQuantize.html)

- 파라미터 용량은 텐서마다 원소 수 × 저장 비트를 계산해 바이트로 올림한 뒤 합산한다. 양자화할 가중치는 배정한 W 비트 수를, 나머지 파라미터와 편향은 32비트를 적용한다. 공유 파라미터는 한 번만 센다.
- 메타데이터 용량은 스케일, 영점(zero-point), 비트 설정 등 모델과 양자화에 필요한 항목의 개수와 자료형에 따라 계산한다. 가중치·활성값 양자화 메타데이터와 공통 모델 메타데이터를 구분해 기록한다. 기본 형식(잠정)은 다음과 같다.
  - W: 출력 채널마다 FP32 스케일 1개(4바이트). 대칭 양자화라 영점은 저장하지 않는다.
  - A: 단위마다 FP32 스케일 1개와 정수 영점 1개(4 + 4바이트).
  - 비트 설정: 단위마다 W·A 비트 각 1바이트.
- **추정 모델 저장 바이트 = 파라미터 바이트 + 메타데이터 바이트**로 계산하고, 두 항목을 결과표에 함께 표시한다. A 비트 수는 가중치 저장 용량에 곱하지 않으며, A의 보정값은 메타데이터에 넣는다.
- 실제 패킹 모델의 상주 메모리와 활성값·임시 버퍼를 포함한 **추론 피크 메모리 실측은 확장 과제**로 둔다.

## 5. 결과 저장과 정렬

아래는 새 실험의 목표 폴더 구조다. 현재 main 결과의 위치는 0절과 아래 실제 저장 위치 표를 따른다.

모델과 실험 종류별로 결과를 저장한다. 단일 층 양자화와 복원은 양자화된 단위 수 k로 구분한다. 4·8비트 전수 실험에서는 모든 단위가 양자화되므로 **8비트로 배정한 단위 수**로 조합을 묶는다.

~~~text
results/imagenet_quantization/<model>/
  baseline/
  uniform/<wa|w_only|a_only>/
  single/<wa|w_only|a_only>/k=01/
  restore/k=<N-1>/
  mixed_4_8/n8=<8비트 단위 수>/
  pareto/
  case_analysis/qualitative/
  case_analysis/cost_accuracy/
~~~

각 그룹 안에서 순전파 순서의 단위 번호와 비트 벡터를 숫자 오름차순으로 정렬한다. 결과에는 모델·체크포인트, 분할, 양자화 모드, 단위별 W/A 비트, 층별·최종 NMSE, Top-1과 정확도 변화, 파라미터·메타데이터 추정 바이트, 조합 ID와 실행 상태를 기록한다. 복원 결과에는 층별 복원 이득을, Pareto 결과에는 rank에서 확정한 후보 ID와 해당 후보의 test 평가를 함께 저장한다.

### main에 저장된 실제 결과 위치

| 경로 | 저장 내용 |
| --- | --- |
| results/imagenet/summary/ | 보정 seed 0 기본 조건, 단일 층·복원, 최종 출력 NMSE·KL, 정책별 상위 1·2·3개 단위 승격 |
| results/imagenet_calib/s1/summary/ | 보정 seed 1 기본 조건, 단일 층·복원, 최종 출력 오차 |
| results/imagenet_calib/summary/ | seed 0·1 조건별·층별 평균과 표준편차, seed별 순위 상관 |
| results/imagenet_propagation/summary/ | 전달 행렬, 층별 오차, 가산성, W/A 분리, 분위수 보정, 6-Conv 비교 집계 |
| results/deit_tokens/summary/ | 범위 방식별 평가, cls·patch 보정 범위, 토큰별 출력 오차 |

위 경로는 분석 기준 main 커밋의 파일 위치이며, 이번 병합으로 docs 브랜치에서도 확인할 수 있다. 0절의 링크는 분석 당시 커밋의 결과를 가리킨다. 이미지별 예측 파일은 실험 코드의 저장 대상이며 Git에는 요약 CSV 위주로 올라와 있어, 6절의 개별 이미지 분석에는 실행 환경의 예측·이미지 파일을 확보해야 한다.

## 6. 추가 요청사항

### 6.1 오분류의 정성적 평가

이미지별 예측 변화를 살펴보고, **어느 단위의 양자화가 어떤 시각적 특징의 구분에 영향을 주었는지** 사례로 분석한다. FP32에서는 정답이었으나 양자화 후 오답으로 바뀐 이미지를 우선 살펴보고, 두 조건 모두 오답인 경우와 양자화 후 정답으로 바뀐 경우도 비교한다.

- 같은 이미지에서 FP32, 단일 층 양자화, 해당 층 복원 결과를 대조한다. 혼합 정밀도 조합에서 발견한 사례는 이미 수행한 단일 층 실험과 연결해 영향이 큰 단위를 확인한다.
- 모양·윤곽, 색, 질감·무늬, 작은 물체나 세부 부위, 배경과 물체의 혼동 등을 기준으로 오류를 분류한다. 여러 특징이 함께 관련되면 복수로 표시하고, 해석하기 어려운 사례는 판단 보류로 기록한다.
- 원본 이미지와 예측 클래스, 정답·오답 클래스의 최종 점수 변화, 층별·최종 출력 NMSE를 함께 제시한다. 특징 해석을 뒷받침할 때는 FP32와 양자화 모델의 같은 위치에서 얻은 특징맵이나 주목 영역 시각화도 비교한다.
- 결과 문서에는 관측한 변화와 그에 대한 해석을 각각 적는다. 특정 층의 양자화가 윤곽 구분을 어렵게 했다는 해석에는 단일 층 양자화·복원 결과와 이미지에서 확인한 근거를 연결한다.
- 각 사례에 이미지 ID, 모델·조건 ID, 대상 단위와 W/A 비트, 실제 라벨, 조건별 예측, 오류 유형, 관측과 해석을 기록한다. 오류 유형별 건수와 비교한 이미지 수를 함께 보고하고, 대표 이미지와 비교표를 `case_analysis/qualitative/`에 저장한다.

### 6.2 비용 대비 정확도가 낮은 구체적 사례

**추정 모델 저장 용량을 비용으로 사용**해 성능이 떨어지는 조합을 찾는다. 같은 모델·분할·저장 용량 계산 규칙에서 다음 사례를 확인한다.

| 사례 | 비교 방법 |
| --- | --- |
| 저장 용량을 더 쓰고도 정확도가 낮은 조합 | 더 적거나 같은 비용에서 더 높은 정확도를 얻는 다른 조합을 찾아 나란히 제시한다. |
| 절감한 용량에 비해 정확도 손실이 큰 조합 | FP32 또는 전체 8비트 대비 절감 바이트·절감률과 정확도 하락(%p)을 함께 기록한다. 비슷한 비용의 Pareto 후보와도 비교한다. |
| 특정 단위의 비트 증가 효과가 작은 조합 | 나머지 배정이 같고 한 단위만 4비트에서 8비트로 바꾼 쌍을 비교해 추가 바이트와 정확도 변화(%p)를 제시한다. 정확도 개선이 작거나 하락한 사례를 기록한다. |

각 사례에는 두 조합의 ID와 단위별 비트 배정, 파라미터·메타데이터 바이트, 총 추정 저장 용량, Top-1, 최종 출력 NMSE 및 조합 간 차이를 기록한다. 비용-정확도 그래프에서 해당 조합과 비교 대상을 표시하고, 오분류 분석과 연결할 수 있는 사례는 관련 이미지 ID도 함께 제시한다. 사례 비교표와 그래프는 `case_analysis/cost_accuracy/`에 저장한다.

사례와 비교 조합은 rank 5,000장에서 선정한다. 6.2절에서 확정한 비용-정확도 비교 쌍은 후보 ID와 선정 이유를 저장한 뒤 test에서도 평가해 결과를 보고한다. test의 개별 오분류 사례는 최종 평가 후 설명에 사용하며, 그 결과로 비트 배정이나 순위를 다시 선정하지 않는다.

## 7. 변경 이력

| 날짜 | 변경 | 이유 |
| --- | --- | --- |
| 11-17 | 비트 {4, 5, 6, 8}로 축소, 4·8비트 2^N 조합, 복원 실험 유지, 저장 용량 추정 (PR #20) | 전수 29^N 조합은 실행 불가, 복원은 연구 질문의 핵심 |
| 11-18 | 로짓 기본 FP32, 로짓 양자화는 2.1절에서만 별도 기록 | 로짓 4비트에서 Top-1 동률 18.6~35.8%, 정확도가 동률 처리 규칙에 좌우됨 |
| 11-18 | 2.1절·3절 보정 세트 seed 0~2 반복 | 활성값 4비트 정확도가 보정 세트에 따라 3~4%p 변동 |
| 11-18 | DeiT-Tiny 4·8비트를 n8 ≤ 2, n8 ≥ 12 전수 + 탐욕 경로로 축소, ResNet-18에서 탐욕 경로 검증 | DeiT-Tiny 전수 약 172시간, 노트북 발열 |
| 11-18 | 복원 순위에 최종 출력 KL 감소량 보조 지표 추가 | 6·8비트에서 정확도 포화로 복원 이득이 잡음 수준 |
| 11-18 | 메타데이터 기본 형식(잠정) 명시 | 저장 용량 계산에 필요 |
| 11-18 | 3.1절 오차 전달 분석 추가 (전달 행렬, 가산성, W/A 분리, 분위수 보정) | 두 순위가 어긋나는 이유를 직접 재기 위함. 단위 출력 오차는 비슷한데 최종 출력까지 전달되는 비율이 단위마다 크게 다름 |
| 2026-12-08 | main 4bbbb1d의 설정·코드·CSV 기준으로 상태 갱신, 오차 전달·토큰 범위 결과 반영, 정성·비용 사례 요청 보존 | 계획과 실제 완료 범위, 표본 수 및 반복 횟수를 구분 |
| 2026-12-08 | main을 docs에 병합하고 PRD 충돌 해결 | main의 설계·측정 기록을 우선 보존하고 진행 상태와 추가 요청사항을 보충 |
