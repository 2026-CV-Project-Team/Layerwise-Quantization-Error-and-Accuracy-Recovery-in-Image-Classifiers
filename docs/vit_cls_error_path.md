# ViT 양자화 오차가 CLS로 전달되는 경로 분석

## 무엇을 확인했나

기존 #23·#24의 DeiT-Tiny 결과를 확장해, 층에서 발생한 오차가 최종 CLS 출력에 도달하는 경로를 토큰 개입과 attention K/V 복원으로 확인했습니다. DeiT-Tiny, DeiT-Small, ViT-Tiny AugReg, DeiT III Small을 비교했습니다.

## 방법

- 한 단위만 양자화한 출력을 FP32 출력과 비교하고, 그 차이를 CLS 또는 패치에만 주입했습니다.
- 동일 L2 크기의 오차를 주입해 토큰별 민감도와 실제 양자화 오차 크기를 구분했습니다.
- CLS 쿼리가 읽는 패치 K/V를 지정 블록에서 FP32로 복원해 최종 logit NMSE 변화를 측정했습니다.
- rank 분석 뒤 별도 ImageNet 이미지 1,000장으로 네 체크포인트의 attention 개입을 확인했습니다.

## 주요 결과

| 체크포인트 | 초기 패치 오차의 최종 logit NMSE | block4 K/V 복원 | block11 K/V 복원 | block8~11 K/V 복원 |
|---|---:|---:|---:|---:|
| DeiT-Tiny | 0.2160 | 0.2208 | 0.0841 | 0.0065 |
| DeiT-Small | 0.3279 | 0.3220 | 0.1558 | 0.0281 |
| ViT-Tiny AugReg | 0.1101 | 0.1027 | 0.0710 | 0.0175 |
| DeiT III Small | 0.1402 | 0.1402 | 0.0084 | 0.0001 |

실제 초기 오차는 패치에 크게 발생하지만, 같은 L2 크기로 맞추면 CLS 오차가 최종 출력에 더 민감했습니다. 네 체크포인트에서 뒤쪽 attention의 패치 K/V를 CLS 쿼리에만 FP32로 제공하면 최종 점수 오차가 크게 줄었습니다. 따라서 '초기 패치 오차가 뒤쪽 attention에서 CLS로 전달된다'는 경로를 지지합니다.

## 코드·결과

- 실행·집계: `src/exp_deit_token_causality.py`, `src/exp_deit_token_allocation.py`, `src/deit_token_causality_summary.py`
- 독립 검증 표: `results/deit_token_causality/summary/checkpoint_attention_heldout1000.csv`
- 조건별 데이터와 그림: `results/deit_token_causality/summary/all_token_conditions.csv`, `attention_interventions.csv`, `fig_deit_token_paths.png`

## 해석 범위

FP32 K/V 복원은 전달 경로를 확인하는 개입입니다. 실제 정수 추론 구현이나 속도 향상을 검증한 결과는 아닙니다. 네 체크포인트와 실험한 비트·이미지 분할 밖으로 일반화하려면 추가 확인이 필요합니다.
