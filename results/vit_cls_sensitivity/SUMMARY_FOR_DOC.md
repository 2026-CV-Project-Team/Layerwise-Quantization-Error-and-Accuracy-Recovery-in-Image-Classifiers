# CLS 위치 민감도: 중단 시점 요약

사용자 요청으로 축소 실험을 중단했다. **완료 보고서가 아니며 `ALL_DONE`을 쓰지 않는다.** 블록 번호는 0부터 시작한다. 한 번에 블록 출력 CLS의 한 채널만 교란했고 패치·다른 채널·가중치는 FP32다. rank 500장에서 후보를 고르고, 독립 audit_fresh 2,000장과 별도 test 10,000장으로 평가했다. rank의 정확도 간격은 0.2%p다.

| 실험 | 완료 결과 | 원자료 |
| --- | --- | --- |
| A4 전달 경로 | AugReg-Tiny (7,41) 강제 0·공유 A4 모두 45.42%p 하락, CLS 전용 A4는 하락 없음. AugReg-Small (8,202)은 강제 0에서 49.89%p, 공유 A4에서 0.02%p 하락. 위치 민감도와 실제 양자화 오차 발생은 구분해야 한다. | [Tiny](a4_augreg_tiny_c41_test10k/summary.csv), [Small](a4_augreg_small_c202_test10k/summary.csv) |
| A1 강제 0 지도 | AugReg-Tiny 2,304위치 최대 64.0%p (0,115), DeiT-Tiny 2,304위치 최대 37.2%p (6,21), AugReg-Small 4,608위치 최대 49.8%p (8,202). 모두 rank 500장 탐색값. | [Tiny](a1_augreg_tiny_zero_rank500/top20.csv), [DeiT](a1_deit_tiny_zero_rank500/top20.csv), [Small 상위 20](a1_augreg_small_zero_rank500/top20.csv) |
| Small 채널 202 | 블록 6~11 강제 0 하락 0.2/11.4/49.8/41.0/7.6/−0.2%p. | [블록별 CSV](a1_augreg_small_zero_rank500/channel202_blocks6_11.csv) |
| A3·A2 위치 지도 | CLS 전용 A4의 단일 위치 최대 하락은 AugReg-Tiny 0.6%p, DeiT-Tiny 0.0%p(rank). 두 seed 잡음의 최대 하락은 각각 Tiny 0.8/0.8, DeiT 0.2/0.4%p. 작은 값의 순위는 해석하지 않는다. | [AugReg 상관행렬](maps_augreg_tiny/spearman.csv), [DeiT 상관행렬](maps_deit_tiny/spearman.csv), `a2_*/map_summary.json`, `a3_*/map_summary.json` |
| B1 AugReg-Tiny | test에서 강제 0 상위 8개 결합 하락 72.16%p, 무작위 8개 5회 평균 7.66%p. 공유 A4는 58.48%p 대 7.44%p. k가 커지면 정확도 바닥 효과가 커져 단독 하락의 합과 비교에 주의가 필요하다. | [결합·무작위·가산 비교](b1_augreg_tiny_summary/joint_curves.csv) |
| 후보 재평가 Tiny | audit 상위 5개 `(0,115),(1,115),(7,41),(2,115),(8,41)`의 test 하락은 59.76/48.80/45.42/36.96/37.38%p. | [rank→audit→test](reduced_candidates_augreg_tiny/report.json), [test·95% 구간](reduced_augreg_tiny_test10k/summary.csv) |
| 후보 재평가 Small | audit 상위 5개 `(8,202),(9,202),(7,202),(4,242),(10,202)`의 하락은 49.25/43.3/9.1/8.35/6.85%p. test는 미실시. | [audit 20개](reduced_augreg_small_audit2000/summary.csv), [고정된 test 후보](reduced_candidates_augreg_small/test_positions.csv) |
| CIFAR-10 | 기존 완료 결과 재사용: AugReg-Tiny 채널 41 블록 7·8의 공유 A4/강제 0 하락은 14.02/12.86%p, 전용 A4는 거의 0. 공식 test 10,000장. | [기존 CSV](../augreg_c41_cross_dataset/cifar10/eval/summary.csv) |

**남은 축소 범위:** AugReg-Small audit 상위 5개 test 10,000장, DeiT-Tiny 공유 A4의 k=1/8/64/256·무작위 3회 B1, 선택 항목 DeiT-Small 무작위 1,200위치. `docs/cls_block_channel_crosscheck.md`는 이번 축소 요청에 따라 수정하지 않았다. 현재까지의 실행·중단 기록은 [PROGRESS.md](PROGRESS.md)에 있다.

중단됨
- 추가 완료: AugReg-Small audit 상위 5개 test 10,000장 하락 49.89/44.34/9.42/8.32/6.43%p (블록·채널: 8·202/9·202/7·202/4·242/10·202).
- 추가 완료: DeiT-Tiny 공유 A4 결합 test 10,000장. 상위 k=64/256 하락 0.47/1.10%p, 무작위 3회 평균 0.04/0.58%p. DeiT-Small 무작위 1,200위치 rank 500장에서 최대 54.8%p (3,331), audit 2,000장에서 51.65%p; test 10,000장은 진행 중.
- PR 중간 갱신: 위 완료 수치까지 반영. DeiT-Small test가 끝나야 ALL_DONE으로 표기한다.
