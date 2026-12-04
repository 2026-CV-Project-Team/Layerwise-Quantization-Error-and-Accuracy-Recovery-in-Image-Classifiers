# ViT 체크포인트별 양자화 규칙과 CLS·패치 보정의 상호작용

## 무엇을 확인했나

PR 1에서 확인한 CLS·패치 전달 경로를 바탕으로, 전체 ViT를 동일 비트로 양자화할 때 CLS와 패치의 활성값 범위를 따로 보정했습니다. 반올림·내림·0 방향 절삭이 모델에 따라 같은 순서의 정확도를 보이는지도 독립 ImageNet test 이미지에서 비교했습니다.

## 방법

- W6A6 모의 양자화, CLS min-max와 패치 백분위수 범위, 동일한 test 이미지 2,000장(인덱스 7,000~8,999), 보정 seed 0·1.
- AugReg와 DeiT III Small에서 세 정수화 규칙을 비교했습니다. 패치 백분위수 99.8을 공통 조건으로 두고 일부 대체 범위도 확인했습니다.
- 별도 실험에서 CLS만·패치만·둘 다 보정하고, AugReg의 block7~11을 하나씩 제외했습니다.
- 동일 이미지의 예측 차이를 bootstrap으로 비교했습니다.

## 주요 결과: 공통 패치 99.8 백분위수

| 모델 | 규칙 | seed 0 정확도 | seed 1 정확도 |
|---|---|---:|---:|
| ViT-Tiny AugReg | 반올림 | 58.30% | 61.45% |
| ViT-Tiny AugReg | 내림 | 27.45% | 27.25% |
| ViT-Tiny AugReg | 0 방향 절삭 | 16.90% | 22.80% |
| DeiT III Small | 반올림 | 70.80% | 74.60% |
| DeiT III Small | 내림 | 1.90% | 2.45% |
| DeiT III Small | 0 방향 절삭 | 29.85% | 39.95% |

내림과 0 방향 절삭의 정확도 순서가 두 모델에서 뒤집혔습니다. 모델 간 `(내림−절삭)` 차이의 차이는 seed 0에서 +38.5%p(95% CI 35.45~41.40), seed 1에서 +41.95%p(38.90~45.05)였습니다. 같은 양자화 규칙의 효과를 한 ViT에서 다른 ViT로 그대로 옮길 수 없다는 사례입니다.

AugReg의 반올림 조건에서는 패치 99.8 범위가 99.99보다 독립 test에서 5개 보정 seed 모두 +36.15~40.35%p 높았습니다. AugReg W6의 CLS만/패치만 보정은 각각 1.4%/0.1%였고, 함께 보정하면 60.1~62.3%였습니다(test 1,000장, seed 0·1). 뒤쪽 block7~11 중 한 블록만 보정에서 제외해도 정확도는 0~0.2% 수준이었습니다.

## 코드·결과

- 실행·집계: `src/exp_deit_small_policy.py`, `src/exp_augreg_local_quant_diagnostic.py`, `results/deit_token_causality/summary/rounding_model_heldout.py`
- 핵심 표: `results/deit_token_causality/summary/rounding_model_heldout_accuracy.csv`, `rounding_model_heldout_floor_trunc_interaction.csv`, `augreg_percentile_validation.csv`, `augreg_token_group_interaction.csv`, `augreg_late_block_leave_one_out.csv`
- 상세 조건과 그림: `results/deit_token_causality/summary/report.md`

## 해석 범위

두 모델·두 보정 seed의 W6A6 모의 양자화 결과입니다. 정확도 역전의 원인이 CLS 하나로 확정된 것은 아니며, 실제 정수 연산의 속도·메모리 비용은 측정하지 않았습니다. 백분위수 선택에 사용한 rank와 최종 test를 구분해 기록했습니다.
