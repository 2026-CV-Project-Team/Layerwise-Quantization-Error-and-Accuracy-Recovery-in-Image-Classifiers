# DeiT-Tiny CLS 분리·혼합 비트의 정확도와 메모리 비용

## 질문과 조건

[PR #26](https://github.com/2026-CV-Project-Team/Layerwise-Quantization-Error-and-Accuracy-Recovery-in-Image-Classifiers/pull/26)의 DeiT-Tiny 체크포인트에서 다음 네 조건을 같은 ImageNet test 인덱스 9,000~9,999의 1,000장과 보정 seed 0·1로 비교했다. 모든 양자화 조건의 가중치는 W5, 패치 출력은 A5다. 반올림 모의 양자화와 PR #26의 보정 2,048장·배치 256을 사용했다. CLS 분리 조건의 범위는 [PR #26의 `cls_mixed` 절차로 재생성한 값](../../deit_tiny_cls8_pr26_exact/summary/report.md)을 재사용했다.

| 조건 | CLS 처리 | seed 0 Top-1 | seed 1 Top-1 |
|---|---|---:|---:|
| `shared_a5` | CLS·패치가 같은 텐서 범위, 모두 A5 | 7.0% | 6.7% |
| `separate_a5` | CLS·패치 범위 분리, 모두 A5 | 59.1% | 60.1% |
| `separate_cls8` | 범위 분리, CLS만 A8 | **65.4%** | **64.1%** |
| `separate_cls_fp32` | 범위 분리, CLS만 FP32 | 64.6% | 63.9% |

CLS·패치 **범위 분리만으로** seed별 +52.1/+53.4%p 정확도가 올랐다(95% 이미지 bootstrap CI 각각 48.9~55.3, 50.2~56.6). 분리 A5에서 CLS A8로 올리면 +6.3/+4.0%p(3.9~8.7, 1.9~6.2), CLS FP32로 남기면 +5.5/+3.8%p(3.1~7.9, 1.7~5.9)였다. CLS FP32와 A8의 정확도 차이는 −0.8/−0.2%p로 신뢰구간에 0이 포함된다. [짝지은 정확도·메모리 표](accuracy_memory_tradeoff.csv), [신뢰구간](paired_gains.csv).

## 압축 저장량 계산

현재 코드는 모의 양자화이므로 실제 텐서는 FP32로 저장한다. 아래는 **가중치를 출력 채널별 5비트로 포장하고, 한 block의 출력 활성값을 토큰별 지정 비트로 포장하는 구현을 가정한 저장량**이다. 가중치의 채널별 scale은 FP32로, 나머지 양자화하지 않는 파라미터도 FP32로 계산했다. 범위 메타데이터는 각 그룹의 scale·zero를 각각 FP32 스칼라로 저장한다고 가정했다.

| 조건 | 모델 파라미터 저장량 추정 | 한 block 출력/이미지 | 12개 block 출력 합/이미지 | 12개 block 범위 메타데이터 |
|---|---:|---:|---:|---:|
| 공통 범위 A5 | 3,895,808 B | 23,640 B | 283,680 B | 96 B |
| CLS 분리 A5 | 3,895,808 B | 23,640 B | 283,680 B | 192 B |
| CLS 분리 A8 | 3,895,808 B | **23,712 B** | 284,544 B | 192 B |
| CLS 분리 FP32 | 3,895,808 B | **24,288 B** | 291,456 B | 96 B |

모델 전체를 FP32 파라미터로 저장하면 22,869,664 B다. W5 파라미터 추정치는 모든 네 조건에서 같다. **CLS 범위 분리 A5**는 block 출력 비트 수를 늘리지 않고 가정한 범위 메타데이터만 12개 block 합계 **96 B** 늘린다. CLS A8은 분리 A5보다 block 출력 **이미지당 72 B**, CLS FP32는 **648 B** 늘어난다. 활성값 한 층의 payload만 비교한 수치이며 추론 피크 메모리는 아니다. [저장량 계산표](storage_budget.csv), [파라미터 요소 수와 가정](model_storage.json).

## 현재 모의 양자화 구현의 CUDA 메모리

동일한 RTX 4060 Laptop GPU에서 현재 PyTorch 구현을 예열한 뒤 `torch.cuda.max_memory_allocated()`를 세 번씩 측정했다. 배치 1은 네 조건 모두 **80,119,808 B**, 배치 32는 모두 **155,066,368 B**였다. 이 코드의 `UnitQuantizer`는 원본 가중치와 모의 양자화 가중치를 FP32로 보관하고 활성값도 FP32 텐서로 계산하므로, 이 GPU 피크 수치에서는 압축 저장 이득이 나타나지 않는다. 이 수치는 위 표의 포장 저장량을 검증하는 수치가 아니며 실제 정수 추론의 메모리·시간·전력을 대표하지 않는다. [GPU 측정 원자료](fake_quant_cuda_peak.csv).

## 가능한 주장과 남은 검증

**같은 DeiT-Tiny W5A5 조건에서 CLS·패치 범위를 분리하면 활성값 payload 증가 없이 정확도가 크게 회복되고, CLS 한 토큰에만 더 높은 정밀도를 주면 적은 추가 비트로 정확도를 더 높일 수 있다.** 이번 표본에서는 CLS A8이 CLS FP32 보존과 정확도가 구별되지 않으면서 가정한 저장량은 더 작아, A8이 더 직접적인 비용·정확도 후보이다.

실제 메모리 절약이나 속도 향상은 **5비트 가중치·활성값 포장과 CLS 별도 scale을 지원하는 정수 커널**을 구현해 측정해야 주장할 수 있다. scale·zero 외의 정렬, 버퍼, 언패킹·재스케일링 비용도 이 저장량 계산에는 없다. 한 체크포인트, 두 보정 seed, PR #26 test에 포함된 같은 1,000장에 한정되며 모델 간 일반화 근거는 아니다.

실행·집계: [공통 범위 A5](../../../src/exp_deit_shared_a5.py), [CLS 분리 조건](../../../src/exp_deit_cls_token_budget.py), [CUDA 피크 측정](../../../src/probe_deit_fake_quant_memory.py), [짝지은 비교와 저장량 계산](../../../src/summarize_deit_memory_accuracy.py). 결과 파일과 실행 목록은 [summary 폴더](.)와 [manifest.csv](manifest.csv)에 있다. 원본 이미지·모델 가중치·이미지별 예측은 저장소에 포함하지 않는다.
