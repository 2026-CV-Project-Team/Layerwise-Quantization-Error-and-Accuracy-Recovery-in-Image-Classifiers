# PR #26 DeiT-Tiny CLS 8비트 효과의 경로 검증

## 질문과 조건

[PR #26](https://github.com/2026-CV-Project-Team/Layerwise-Quantization-Error-and-Accuracy-Recovery-in-Image-Classifiers/pull/26)에서 CLS 토큰만 8비트로 올렸을 때 뒤쪽 층의 오차 전달 비율과 W5A5 정확도가 개선됐다. 이번 실험은 **같은 DeiT-Tiny 체크포인트**에서 그 개선이 CLS의 국소 양자화 오차를 줄인 결과인지, 패치 오차까지 함께 줄인 결과인지 구분한다.

- PR #26의 `exp_deit_tokens.collect`와 `ranges("cls_mixed")`를 사용해 **같은 보정 절차**로 범위를 재생성했다. 보정 2,048장, 배치 256, 배치마다 200,000개 표본, CLS min-max + 패치 99.99 백분위수다. 내보낸 범위는 [ranges_s0.json](ranges_s0.json), [ranges_s1.json](ranges_s1.json)에 기록했다.
- W5A5 모의 양자화, 반올림, 보정 seed 0·1. CLS 8비트 조건에서는 12개 block의 CLS 출력 활성값만 A8로 바꾸고 패치와 가중치는 5비트로 유지했다.
- ImageNet test 인덱스 9,000~9,999의 같은 1,000장으로 조건별 예측을 짝지어 비교했다. **PR #26의 test 10,000장에 포함된 부분집합**이므로 PR #26에 대한 독립 test 재검증은 아니다. 이미지 bootstrap 신뢰구간은 고정 체크포인트와 각 보정 seed에서의 이미지별 비교다.

## 전체 모델의 정확도와 경로 개입

Top-1 정확도(%). 각 칸은 보정 seed 0 / 1:

| 조건 | 정확도 |
|---|---:|
| FP32 | 73.4 / 73.4 |
| W5A5 `cls_mixed` | 59.1 / 60.1 |
| **CLS만 8비트**, 나머지 W5A5 | **65.4 / 64.1** |
| 뒤쪽 block8~11의 패치 한 토큰(99번)만 8비트 | 59.2 / 60.3 |
| W5A5 + 마지막 block의 패치 K/V FP32 복원 | 65.9 / 65.6 |
| CLS 8비트 + 마지막 패치 K/V 복원 | 70.4 / 68.9 |
| W5A5 + block8 패치 출력 FP32 복원 | 70.8 / 70.3 |
| CLS 8비트 + block8 패치 출력 복원 | 72.5 / 73.0 |

CLS 8비트 이득은 +6.3%p(95% 이미지 bootstrap CI 4.0~8.7), +4.0%p(1.8~6.1)였다. 비트 수가 같은 패치 한 토큰 대조는 +0.1/+0.2%p로 신뢰구간에 0이 포함됐다. PR #26의 전체 test `cls_mixed` 58.10%, `cls_mixed+c8` 62.54%와 평가 표본은 다르지만 같은 방향이다. [accuracy.csv](accuracy.csv), [paired_gains.csv](paired_gains.csv).

CLS 8비트를 적용해도 패치 K/V 복원의 추가 이득은 +4.5/+3.3%p, block8 패치 복원의 추가 이득은 +1.7/+2.7%p였다. 따라서 CLS 비트 증가가 **패치 오류 경로를 전부 제거하지는 않는다.** 복원 개입은 FP32 정보를 주입하므로 실제 배포 보정의 비용이나 가산적 기여도 추정으로 해석하지 않는다. CLS 8비트와 K/V 복원 간 정확도 상호작용의 신뢰구간에는 0이 포함됐다. [interaction.csv](interaction.csv).

## CLS 국소 오차와 뒤쪽 전달 비율

전체 W5A5 양자화에서 각 block 출력의 FP32 대비 누적 NMSE는 다음과 같다. 패치의 큰 누적 오차는 CLS 8비트로 거의 변하지 않은 반면, CLS 누적 오차는 줄었다.

| 위치·토큰 | seed 0 A5 → CLS A8 | seed 1 A5 → CLS A8 |
|---|---:|---:|
| block8 CLS 누적 NMSE | 0.143 → 0.037 | 0.141 → 0.035 |
| block8 패치 누적 NMSE | 0.66 → 0.66 | 0.64 → 0.63 |
| block11 CLS 누적 NMSE | 0.495 → 0.266 | 0.487 → 0.253 |
| block11 패치 누적 NMSE | 0.92 → 0.92 | 0.89 → 0.89 |

block11에서 **그 자리의 CLS 양자화 증가분**인 국소 NMSE는 seed 0에서 0.0517→0.00079, seed 1에서 0.0547→0.00083이었다. 패치의 국소 오차는 같은 방식으로 줄지 않았다. 이는 CLS A8이 정확히 CLS의 거친 양자화 눈금을 개선한다는 직접 관측이다. 누적 NMSE는 여러 앞선 층의 영향까지 포함하므로 국소 오차로 부르지 않는다. [state_change.csv](state_change.csv).

PR #26의 증폭률과 같은 개념을 확인하기 위해 **한 block의 W5A5만 적용**하고, 그 block의 CLS A5/A8을 비교했다. 증폭률은 `최종 logit NMSE / 그 block 전체 출력 NMSE`이며 절대 오차의 배율이 아니다.

| 단일 양자화 block | seed 0: A5 → CLS A8 | seed 1: A5 → CLS A8 |
|---|---:|---:|
| block8 증폭률 | 1.06 → 0.22 | 1.05 → 0.22 |
| block9 증폭률 | 0.60 → 0.16 | 0.68 → 0.16 |
| block10 증폭률 | 0.84 → 0.13 | 0.83 → 0.13 |
| block11 증폭률 | 1.15 → 0.07 | 1.24 → 0.07 |

block11의 **전체 국소 NMSE**는 seed 0에서 0.06139→0.06132로 거의 같았지만, 최종 logit NMSE는 0.07081→0.00415로 줄었다. seed 1에서도 같은 방향이다. 패치가 지배하는 전체 층 오차는 거의 그대로여도 **작은 CLS 국소 오차 성분을 줄이면 출력 오차가 크게 감소**한다. 이는 PR #26의 뒤쪽 증폭률 감소를 설명하는 구체적인 근거다. 다만 PR #26은 rank 앞 2,000장을 사용했고 여기서는 test 부분집합이므로 증폭률의 절댓값까지 같다고 주장하지 않는다. [source_change.csv](source_change.csv).

## 결론과 남은 범위

CLS A8은 뒤쪽 block에서 CLS에 직접 추가되는 양자화 오차와 그 최종 출력 영향을 줄인다. 패치 상태의 큰 누적 오차는 남아 있고, 패치 K/V 또는 block8 패치 복원은 CLS A8 이후에도 추가 이득이 있다. 따라서 **CLS 국소 오차와 패치→CLS 정보 경로가 모두 중요**하다는 해석을 지지한다. PR #26의 U자 오른쪽을 CLS 국소 양자화 오차가 키운다는 근거가 강화됐지만, 그 형태의 모든 부분이나 모든 ViT에 대한 유일한 원인으로 확정하지는 않는다.

한 체크포인트, 두 보정 seed, 같은 test 1,000장, W5A5 모의 양자화에 한정된다. CLS·패치 토큰별 실제 정수 연산의 재스케일링 비용은 측정하지 않았다. 원본 이미지, 모델 가중치, 이미지별 예측은 저장소에 포함하지 않았다. [manifest.csv](manifest.csv)는 네 개 주요 GPU 실행을 기록한다.

실행 코드: [범위 내보내기](../../../src/export_deit_cls_pr26_ranges.py), [전체 모델 개입](../../../src/exp_deit_cls8_mechanism.py), [한 층 오차 전달](../../../src/exp_deit_cls8_source_path.py), [검증·집계](../../../src/summarize_deit_cls8_mechanism.py). 실행에는 ImageNet 전처리 캐시와 DeiT-Tiny 체크포인트가 필요하다.
