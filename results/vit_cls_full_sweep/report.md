# ViT CLS 채널 전수 조사

## 질문과 조건

블록 위치뿐 아니라 **CLS 채널 하나의 영향도 모델마다 다른가?** 앞선 연구에서 후보 채널만 본 ViT 체크포인트를 전체 채널로 넓혀 검사했다.

단독 양자화에서는 가중치, 패치 토큰, 다른 CLS 채널을 FP32로 두고 한 블록 출력의 CLS 채널 하나만 패치와 공유하는 눈금으로 4비트 모의 양자화했다. ImageNet train 2,048장(seed 0)으로 눈금을 보정했다. 서로 겹치지 않는 rank 500장에서 모든 블록·채널 위치를 선별하고, 블록별 상위 후보를 별도 test에서 재평가했다. 따라서 **전수 조사는 rank 500장 기준이며, test에서 모든 위치를 다시 평가한 것은 아니다.**

## 단독 4비트 양자화 결과

| 모델 | rank에서 전수 조사한 위치 | 별도 test 후보·이미지 | test에서 확인한 최대 정확도 하락 |
|---|---:|---:|---:|
| AugReg ViT-Tiny | 12×192=2,304 | 67개·10,000장 | 블록 7·채널 41: **45.42%p** |
| DeiT-Tiny | 12×192=2,304 | 36개·10,000장 | 블록 6·채널 96: **0.10%p** |
| AugReg ViT-Small | 12×384=4,608 | 71개·5,000장 | 블록 9·채널 202: **0.32%p** |
| DeiT-Small | 12×384=4,608 | 60개·5,000장 | 블록 2·채널 380: **0.10%p** |

AugReg ViT-Tiny의 큰 단일 채널 효과는 다른 세 체크포인트에서 재현되지 않았다. AugReg Small에서는 블록 6·채널 202도 **0.22%p** 하락했다. 그 모델의 이전 test 10,000장 평가에서는 블록 9·채널 202의 하락이 **0.45%p**였다. 모델과 블록 위치에 따라 같은 채널의 영향이 달라진다.

단독 양자화 효과와 전체 CLS 4비트 배경에서 채널 하나를 8비트로 복원하는 효과는 서로 다른 질문이다. 후자의 전수 조사와 선택 정책 검증은 아래에 이어서 기록한다.

## AugReg Small: 전체 4비트 배경에서 단독 복원

12×384=4,608개 위치를 rank 500장에서 **한 위치씩 A4→A8**로 복원했다. 단독 이득 상위는 블록 1·채널 101 및 블록 3·채널 383로 각각 +4.0%p였고, 기존 채널 202는 블록마다 +2.2~-8.2%p로 방향도 달랐다. 이 순위는 같은 500장에서 고른 결과이므로 별도 test 5,000장에서 정책으로 평가했다.

| test 정책 | top-1 | CLS 출력 저장량/이미지 |
|---|---:|---:|
| CLS 전체 A4 | 75.46% | 2,304 B |
| 전수 단독 복원 상위 4위치 A8 | 75.90% | 2,306 B |
| 같은 블록 수의 무작위 4위치 A8 | 75.82% | 2,306 B |
| 전수 단독 복원 상위 12위치 A8 | 75.36% | 2,310 B |
| 같은 블록 수의 무작위 12위치 A8 | 75.80% | 2,310 B |
| 기존 블록 6·8·9·10의 채널 202 A8 | **77.52%** | 2,306 B |

상위 4위치와 같은 예산 무작위 4위치의 차이는 **+0.08%p**(근사 95% 구간 −0.88~+1.04%p, McNemar p=0.90)로 이득을 확인하지 못했다. 상위 12위치는 무작위 12위치보다 −0.44%p(−1.42~+0.54%p)였다. 기존 채널 202 네 블록 정책은 상위 4위치보다 **+1.62%p**(+0.68~+2.56%p, p<0.001) 높았다. **단독 복원 순위가 좋은 조합을 보장하지 않는다.**

[전수 복원 원자료](augreg_small_restore_rank500/summary.csv), [선택 정책](augreg_small_restore_policies/policies.json), [test 결과](augreg_small_restore_test5k/summary.csv), [상위 4위치 대 무작위 비교](augreg_small_restore_test5k/top4_vs_random4.json), [기존 정책 대 상위 4위치 비교](augreg_small_restore_test5k/anchor_vs_top4.json).

### 더 정밀한 한 채널이 정확도를 낮춘 사례

rank 500장에서 블록 5·채널 202 하나를 A8로 올리자 이득이 −8.2%p였다. 별도 test 앞 5,000장에서 전체 CLS A4 **75.46% → 68.76%**였고, 추가로 남은 test 5,000장에서도 **76.06% → 67.62%**(−8.44%p, 같은 이미지의 근사 95% 구간 −9.61~−7.27%p, McNemar p<0.001)로 재현됐다. 그 채널만 FP32로 복원해도 **69.10%**였다.

뒤쪽 5,000장의 실제 전체 A4 경로에서 블록 5 양자화 직전 채널 202 값을 측정했다. 이 위치의 평균 절댓값 오차는 **A4 1.933, A8 0.088**이었고, **99.92%의 이미지에서 A8 값이 양자화 직전 값에 더 가까웠다.** 그럼에도 top-1은 떨어졌다. 국소 값 오차 감소가 분류 개선을 보장하지 않는 사례다. 양자화 직전 값은 앞선 블록의 CLS가 이미 A4인 경로에서 측정했다.

같은 test 뒤쪽 5,000장에서 블록 6·채널 202만 A8이면 **76.78%**, 블록 5·6을 함께 A8이면 **77.34%**였다. 블록 5 단독은 67.62%이므로 두 위치의 동시 이득은 단독 이득의 합보다 **+9.0%p** 크다(이미지별 근사 95% 구간 +7.59~+10.41%p). 같은 2위치 예산으로 블록 5+7은 71.76%, 5+8은 68.72%, 5+9는 70.16%, 5+10은 67.46%였다. 이는 **블록 5와 6의 특정 상호작용**을 가리키지만, 내부 어텐션·MLP 중 어느 계산이 원인인지는 아직 분리하지 않았다.

[첫 test 구간의 단독 복원](augreg_small_restore_single_test5k/summary.csv), [뒤쪽 test 구간의 복원·FP32 비교](augreg_small_b5_tail5k/summary.csv), [뒤쪽 test의 짝지은 비교](augreg_small_b5_tail5k/a8_vs_all4.json), [같은 예산의 블록 쌍 비교](augreg_small_b5_pair_tail5k/summary.csv), [상호작용 계산](augreg_small_b5_pair_tail5k/interaction.json), [실제 A4 경로의 값 오차](augreg_small_b5_levels_all4_tail5k/summary.json).

## DeiT-Small: 전체 채널 복원 선별

12×384=4,608개 위치를 rank 500장에서 한 위치씩 A4→A8로 복원했다. 선별 데이터의 단독 이득 상위는 블록 3·채널 206(+4.0%p), 블록 5·채널 156(+3.8%p) 등이었다. 전체 채널을 검사했으므로 앞선 10채널 후보 제한은 제거됐지만, test 5,000장에서 이 순위로 고른 정책의 이득은 나타나지 않았다.

| test 정책 | top-1 | CLS 출력 저장량/이미지 |
|---|---:|---:|
| CLS 전체 A4 | 74.62% | 2,304 B |
| 전수 단독 복원 상위 4위치 A8 | 74.56% | 2,306 B |
| 같은 블록 수의 무작위 4위치 A8 | 74.70% | 2,306 B |
| 전수 단독 복원 상위 12위치 A8 | 74.22% | 2,310 B |
| 같은 블록 수의 무작위 12위치 A8 | 75.24% | 2,310 B |
| 앞쪽 4블록 CLS 전체 A8 | 75.96% | 3,072 B |
| 뒤쪽 4블록 CLS 전체 A8 | **77.30%** | 3,072 B |

상위 4위치와 같은 예산 대조의 차이는 −0.14%p(근사 95% 구간 −0.97~+0.69%p, McNemar p=0.78)였다. 상위 12위치는 한 번 뽑은 무작위 12위치보다 −1.02%p(−1.90~−0.14%p, p=0.026)였다. 이는 탐색적 비교이며 무작위 대조를 반복 추출하거나 다중 비교를 보정하지 않았다. 뒤쪽 4블록 전체는 앞쪽 4블록 전체보다 **+1.34%p**(+0.48~+2.20%p, p=0.0025) 높았다. 이 조건에서 블록 위치의 효과는 확인됐지만 소수 채널 순위만으로 고른 정책의 이득은 확인되지 않았다.

[전수 복원 원자료](deit_small_restore_rank500/summary.csv), [선택 정책](deit_small_restore_policies/policies.json), [test 결과](deit_small_restore_test5k/summary.csv), [상위 4위치 대 무작위 비교](deit_small_restore_test5k/top4_vs_random4.json), [상위 12위치 대 무작위 비교](deit_small_restore_test5k/top12_vs_random12.json), [앞·뒤 블록 비교](deit_small_restore_test5k/late4_vs_early4.json).

## 원자료

- [AugReg Tiny 전수 조사 보고서](../augreg_all_cls_channels_by_block/report.md)
- [DeiT-Tiny rank 2,304위치](../deit_tiny_all_cls_channels_by_block/rank_summary.csv), [test 36위치](../deit_tiny_all_cls_channels_by_block/test_summary.csv), [실행 조건](../deit_tiny_all_cls_channels_by_block/run.json)
- [AugReg Small rank 4,608위치](augreg_small/rank_summary.csv), [test 71위치](augreg_small/test_summary.csv), [실행 조건](augreg_small/run.json)
- [DeiT-Small rank 4,608위치](deit_small/rank_summary.csv), [test 60위치](deit_small/test_summary.csv), [실행 조건](deit_small/run.json)
