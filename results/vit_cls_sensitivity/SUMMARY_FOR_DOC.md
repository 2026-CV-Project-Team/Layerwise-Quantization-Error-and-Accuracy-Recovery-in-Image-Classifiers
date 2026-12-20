# CLS 위치 민감도 축소 실험 최종 요약

블록은 0부터 센다. 블록 출력 CLS의 한 채널만 교란하며 패치·다른 채널·가중치는 FP32다. rank 500장으로 후보를 고르고, 독립 audit_fresh 2,000장과 test 10,000장으로 검증했다. rank에서 0.2%p는 이미지 1장이다.

| 실험 | 결과 | 자료 |
| --- | --- | --- |
| A1 강제 0 전수 | AugReg-Tiny 2,304위치 최대 64.0%p (0,115), DeiT-Tiny 2,304위치 최대 37.2%p (6,21), AugReg-Small 4,608위치 최대 49.8%p (8,202). 모두 rank 탐색값. | [Tiny](a1_augreg_tiny_zero_rank500/top20.csv), [DeiT](a1_deit_tiny_zero_rank500/top20.csv), [Small](a1_augreg_small_zero_rank500/top20.csv) |
| AugReg-Tiny 후보 재평가 | rank 상위 20개를 audit에서 평가하고 상위 5개만 test에 사용. test 하락 59.76/48.80/45.42/36.96/37.38%p. | [선택 보고](reduced_candidates_augreg_tiny/report.json), [test](reduced_augreg_tiny_test10k/summary.csv) |
| AugReg-Small 후보 재평가 | 같은 절차의 test 상위 5개 (8,202)/(9,202)/(7,202)/(4,242)/(10,202): 49.89/44.34/9.42/8.32/6.43%p 하락. | [선택 보고](reduced_candidates_augreg_small/report.json), [test](reduced_augreg_small_test10k/summary.csv) |
| A4 원인 대조 | AugReg-Tiny (7,41)은 강제 0·공유 A4에서 각각 45.42%p 하락, CLS 전용 A4에서는 큰 하락 소멸. AugReg-Small (8,202)은 강제 0에서 49.89%p, 공유 A4에서 0.02%p 하락. 민감도와 실제 오차 발생은 다르다. | [Tiny](a4_augreg_tiny_c41_test10k/summary.csv), [Small](a4_augreg_small_c202_test10k/summary.csv) |
| 전용 A4·잡음 지도 | 전용 A4 단일 위치 최대 하락은 AugReg-Tiny 0.6%p, DeiT-Tiny 0.0%p(rank). 작은 차이의 위치 순위는 해석하지 않는다. | [AugReg 상관](maps_augreg_tiny/spearman.csv), [DeiT 상관](maps_deit_tiny/spearman.csv) |
| B1 결합 효과 | AugReg-Tiny 상위 8개 강제 0 결합 하락 72.16%p, 무작위 8개 평균 7.66%p. 공유 A4는 58.48 대 7.44%p. DeiT-Tiny 공유 A4 상위 k=64/256 하락 0.47/1.10%p, 무작위 3회 평균 0.04/0.58%p. | [AugReg](b1_augreg_tiny_summary/joint_curves.csv), [DeiT](reduced_b1_deit_tiny_summary/topk_random_summary.csv) |
| CIFAR-10 | 기존 test 10,000장 결과 재사용: AugReg-Tiny 채널 41 블록 7·8의 공유 A4/강제 0 하락 14.02/12.86%p, 전용 A4는 거의 0. | [CSV](reduced_cifar10_channel41/summary.csv) |
| DeiT-Small 표본·재평가 | 블록당 무작위 100채널(총 1,200위치), rank 500장 최대 하락 54.8%p (3,331). audit→test에서 채널 331의 블록 3/6/8 하락은 51.65/17.15/4.10 → 53.04/19.93/4.23%p. 세 블록 모두 CLS 평균 절댓값 1위 채널. 표본은 전수 지도가 아니다. | [표본](reduced_deit_small_sample/report.json), [audit](deit_small_holdout/audit2000/summary.csv), [test](deit_small_holdout/test10k/summary.csv) |

결론: 위치별 영향은 체크포인트·블록·채널·눈금 조건에 따라 달라진다. 강제 0 민감도만으로 공유 A4 손실을 예측할 수 없다. 블록 출력 CLS만 조사했으며 전체 ViT 양자화 정책이나 실제 메모리·속도 이득은 입증하지 않았다. 단독 하락의 합에는 정확도 바닥 효과가 있다. 실행·중단 기록은 [PROGRESS.md](PROGRESS.md)에 있다. 요청에 따라 docs/cls_block_channel_crosscheck.md는 수정하지 않았다.

ALL_DONE
