# W6A6 양자화 방식별 CLS 경로: 독립 test 개입 실험

## 질문과 조건

PR #28에서 관찰한 내림(`floor`)과 0 방향 절삭(`trunc_zero`)의 모델별 정확도 역전이 CLS 자체의 오차인지, 패치에서 CLS로 읽히는 정보인지 확인했다. ViT-Tiny AugReg(`vit_tiny`)와 DeiT III Small(`deit3_small`)에 같은 W6A6 모의 양자화, CLS min-max + 패치 99.8 백분위수 보정을 적용했다. 세 정수화 규칙(`round`, `floor`, `trunc_zero`)과 보정 seed 0·1을 비교했다. 평가에는 앞선 PR #28의 7,000~8,999번과 겹치지 않는 ImageNet test 9,000~9,999번 1,000장을 사용했다.

같은 모델·보정 seed 안에서 CLS 및 패치의 보정 범위는 세 규칙 간 **수치까지 동일**했다. 규칙 이외의 보정 범위 차이가 결과를 만든 것은 아니다. 평가 구간은 671개 클래스를 포함하며 클래스 균형 표본은 아니다. 완료된 실행 96개와 조건·실행시간은 [manifest.csv](manifest.csv)에 있다.

## 1. 모델별 정확도 역전 재현

CLS·패치 결합 보정 후 Top-1 정확도(%):

| 모델 | 보정 seed | 반올림 | 내림 | 0 방향 절삭 |
|---|---:|---:|---:|---:|
| AugReg | 0 | 58.3 | 29.8 | 17.8 |
| AugReg | 1 | 62.7 | 30.1 | 24.1 |
| DeiT III | 0 | 73.5 | 2.4 | 31.2 |
| DeiT III | 1 | 75.7 | 3.1 | 38.3 |

AugReg에서는 내림이 절삭보다 높고, DeiT III에서는 반대다. 같은 이미지로 계산한 모델 간 `(내림−절삭)` 차이의 차이는 seed 0에서 +40.8%p, seed 1에서 +41.2%p다. 결과와 bootstrap 신뢰구간은 [floor_trunc_by_policy.csv](floor_trunc_by_policy.csv)에 있다.

## 2. 오차의 출발점: W/A 분리

DeiT III에서 내림은 **가중치만 양자화해도** 정확도가 seed 0·1 모두 3.0%였다. 활성값만 같은 규칙과 보정 범위로 양자화하면 각각 76.3%, 77.0%였다. 절삭의 가중치만 양자화한 정확도는 두 seed 모두 82.1%였다. AugReg에서는 내림의 가중치만 양자화한 정확도가 48.2%로 절삭의 71.5%보다 낮지만, 활성값만 양자화하면 내림 60.2~61.3%, 절삭 20.0~26.2%로 순서가 반대다. 모델 간 내림·절삭 상호작용은 가중치만 양자화할 때 +55.8%p(두 seed), 활성값만 양자화할 때 −3.2/−1.3%p였다. [wa_accuracy.csv](wa_accuracy.csv), [wa_floor_trunc_interaction.csv](wa_floor_trunc_interaction.csv).

따라서 최종 정확도 역전을 CLS 활성값 범위만으로 설명할 수 없다. 특히 DeiT III 내림의 붕괴에는 가중치 양자화가 필요하다. W-only와 A-only 결과를 더해 W+A 결과를 예측할 수는 없다.

## 3. 오차가 CLS 분류에 도달하는 경로

전체 모델을 양자화한 상태에서, 같은 이미지의 FP32 토큰 또는 attention Q/K/V를 지정 위치에만 제공했다. 패치 K/V 복원은 **CLS 쿼리가 읽는 값에만** 적용하고 패치 쿼리의 attention 출력은 원래 양자화 계산값으로 유지했다. block11 패치 출력이 개입 전과 같다는 검사도 각 배치에서 통과했다.

DeiT III 내림 정확도(%):

| 개입 | seed 0 | seed 1 |
|---|---:|---:|
| 개입 전 W6A6 | 2.4 | 3.1 |
| block11 CLS query(Q)만 FP32 | 1.7 | 2.2 |
| block11 패치 K만 FP32 | 1.9 | 2.3 |
| block11 패치 V만 FP32 | 62.0 | 62.8 |
| block11 패치 K+V FP32 | **81.2** | **81.2** |
| FP32 모델 | 82.3 | 82.3 |

V만 복원한 이득은 +59.6/+59.7%p, K+V를 함께 복원한 이득은 +78.8/+78.1%p다. K+V의 정확도는 V만 복원했을 때보다 +19.2%p(95% 이미지 bootstrap CI 16.7~21.8), +18.4%p(15.7~21.2) 높았다. K만 또는 CLS query만 복원해도 붕괴가 풀리지 않았다. [kv_component_repair_gain.csv](kv_component_repair_gain.csv), [kv_component_pairs.csv](kv_component_pairs.csv), [cls_query_control_repair_gain.csv](cls_query_control_repair_gain.csv).

block11 패치 K+V를 복원하면 모델 간 `(내림−절삭)` 차이의 차이가 +40.8→+6.8%p(seed 0), +41.2→+4.3%p(seed 1)로 줄었다. 감소량은 +34.0%p(95% CI 29.3~38.9), +36.9%p(31.9~41.8)다. 따라서 **마지막 attention에서 CLS가 읽는 패치 K/V가 관측된 역전의 큰 부분에 관여**한다. 남은 4~7%p와 다른 경로도 있다. [kv_mode_interaction.csv](kv_mode_interaction.csv), [kv_interaction_reduction.csv](kv_interaction_reduction.csv).

## 4. 패치 정보의 앞쪽 출발 위치

DeiT III 내림에서 block8의 **패치 토큰 출력만** FP32로 복원하면 2.4→78.8%(seed 0), 3.1→78.5%(seed 1)가 됐다. 같은 block의 CLS만 복원하면 2.0/2.8%였다. 패치 복원과 CLS 복원의 차이는 +76.8%p(95% CI 74.2~79.4), +75.7%p(72.9~78.3)다. block11의 패치 토큰 출력만 복원하는 대조는 정확도를 바꾸지 않았다. [repair_gain.csv](repair_gain.csv), [token_repair_pairs.csv](token_repair_pairs.csv).

하지만 마지막 attention의 V **가중치만** FP32로 되돌려도 DeiT III 내림은 2.3/3.4%에 머물렀다. 가장 효과가 큰 단일 양자화 단위인 patch embedding의 가중치를 되돌려도 8.0/8.7%였고, transformer 12개 블록의 가중치를 모두 되돌리면 59.6/63.9%였다. 단일 마지막 V 가중치의 오류보다는 여러 앞선 가중치 변화로 만들어진 패치 상태가 마지막 V 경로를 통해 읽히는 설명을 지지한다. 단일 단위 1위는 이 test에서 고른 **기술적 순위**로 별도 검증 순위가 아니다. [weight_source_gain.csv](weight_source_gain.csv), [weight_source_best_unit.csv](weight_source_best_unit.csv).

한 단위만 양자화해 오차를 주입하는 대조에서도 뒤쪽 패치 K/V를 복원하면 최종 점수 오차가 감소했다. 그러나 단독 양자화 오차의 규칙별 순위는 전체 모델의 정확도 순위와 일치하지 않았다. 누적·상호작용을 무시한 단일 층 오차로 전체 붕괴를 예측하기 어렵다. [late_kv_rescue.csv](late_kv_rescue.csv), [matched_token_sensitivity.csv](matched_token_sensitivity.csv).

## 해석 범위와 재현

- 이 결과는 **두 체크포인트**, 보정 seed 2개, 동일한 test 1,000장, W6A6 모의 양자화에 한정된다. 이미지 bootstrap CI는 고정 모델·고정 보정 세트에서의 이미지별 비교이며 모델 간 일반화 오차가 아니다.
- FP32 토큰·K/V 복원은 원인을 좁히는 **진단 개입**이다. 실제 정수 연산에서 그대로 구현할 수 있는 저비용 보정법이나 속도 향상을 제시하지 않는다.
- block8 패치 복원과 block11 K/V 복원은 서로 다른 개입이다. 두 이득을 가산적으로 해석하거나, 오차의 모든 원인이 CLS 하나라고 결론 낼 수 없다.
- [verify_vit_cls_mode_results.py](../../../src/verify_vit_cls_mode_results.py)로 144개 개입 전·FP32 이미지별 예측의 원래 정책 실행과의 **정확한 일치**, 단독 오차 주입 12조건의 메타데이터, 모델·seed별 세 규칙의 동일한 보정 범위를 확인했다.

실행 코드는 `src/exp_deit_small_policy.py`의 결합 보정 평가, `src/exp_vit_full_token_repair.py`의 전체 모델 개입, `src/exp_deit_token_causality.py`의 한 층 오차 전달, 그리고 `src/summarize_vit_*.py` 집계 파일에 있다. 재현에는 ImageNet 전처리 캐시와 공개 체크포인트가 필요하다. 원본 이미지·가중치·이미지별 예측 파일은 저장소에 올리지 않았다.
