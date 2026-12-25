# CLS 위치 민감도 실험 진행 기록

## 재개 시점 상태 (2026-12-19)

| 항목 | 상태 | 근거 |
|---|---|---|
| A4 블록 노름·상대 오차·특징/KL | 부분 | 이전 실행의 AugReg-Tiny 보정 노름은 `a1_augreg_tiny_zero_rank500/calibration_cls_norm.csv`; 채널 41·202 비교와 특징/KL 미완료 |
| A1 AugReg-Tiny 강제 0 | 부분 | 이전 실행 500/500장·2,304위치의 정확도, 보정 크기, 이미지별 예측을 `a1_augreg_tiny_zero_rank500/`에 복사·검증; 새 설계의 최종 특징 상대 변화와 KL은 없음 |
| A1 DeiT-Tiny, A1 Small 2종 | 없음 | 해당 새 결과 없음 |
| A3 Tiny 전용 A4 전수 | 없음 | 기존 전용 눈금은 후보 위치만 검사 |
| A2 Tiny 잡음 전수 | 없음 | 해당 새 결과 없음 |
| B1, B2, B3 | 없음 | 해당 새 결과 없음 |
| 7절 문서 수정 | 부분 | 중단 전 기존 자료 기반의 4절 대표 표가 `docs/cls_block_channel_crosscheck.md`에 작업 중; 새 결과 반영은 실험 뒤 한 번에 수행 |

## 검증과 실행 규칙

- A1 AugReg-Tiny 원 실행 설정: `run.json`의 `mode=zero`, `split=rank`, `offset=0`, `n=500`, 한 CLS 위치 외 FP32, 2048장 보정, 889.36초. `summary.csv` 2,304행, 예측 배열 `(12,192,500)`, 기준 예측 `(500,)`, `image_ids.txt` 500개(고정 rank 분할의 정렬 순서)를 확인했다. 이전 원본 `results/vit_cls_location_maps/`는 수정하지 않는다.
- 기존 A1 결과는 정확도·예측 지도에는 재사용한다. 특징/KL은 기존 파일에서 복원할 수 없으므로 추가 계측이 필요하다. 이 이유를 기록하고 재계산 중복을 최소화한다.
- 모든 후속 결과는 이 폴더에 둔다. 긴 실행은 `logs/`에 로그를 남기고 체크포인트에서 재개한다. 기존 실험의 결과 폴더는 수정하지 않는다.

## 순서와 시간

`docs/task_cls_sensitivity.md` 6절 순서: A4 → A1 Tiny 2종 → A3 → A2 → 상관행렬 → B1 → A1 Small 2종 → B3 → B2 → 7절 문서 수정. A1 AugReg-Tiny 정확도 전수는 재사용한다. 선택 C1·C2는 P0~P2 뒤에 고려한다. 첫 소규모 AugReg-Tiny 강제 0 16장 시험은 42.5초(보정 포함), 500장 전수는 실제 889.36초였다. 다른 단계는 각 시험 실행 후 시간을 기록한다.

## 단계 기록

- 재개: 이전 실행 A1 AugReg-Tiny 500장 완결 파일을 새 폴더로 복사하고 행 수·예측 배열 크기·실행 설정을 확인했다. 원본은 유지했다.
- A4 Tiny 64장 시험: 4.1초(모델 로드 제외 추론 구간). 10,000장 약 11분으로 추정. 체크포인트를 배치마다 저장하는 코드로 본 실행을 시작.
- A4 AugReg-Tiny 채널 41 test 10,000장 완료(107.6초): `a4_augreg_tiny_c41_test10k/summary.csv`, `run.json`, 이미지 ID. 강제 0의 블록 7/8/9/10/11 하락은 45.42/37.38/12.44/3.10/−0.02%p이며 최종 특징 상대 변화·로짓 KL 기록.
- A4 AugReg-Small 2048장 보정 CLS 크기·L2 노름 완료: `a4_augreg_small_calibration/`. 채널 202의 64장 시험 후 test 실행 예정.
- A4 Small 64장 시험 5.1초; 10,000장 추정 약 14분(첫 배치 기준), 실제 시간은 run.json으로 기록.
- A4 AugReg-Small 채널 202 test 10,000장 완료(276.5초): `a4_augreg_small_c202_test10k/summary.csv`; 2048장 CLS 노름 `a4_augreg_small_calibration/calibration_cls_norm.csv`. 블록 8·9 강제 0 하락 49.89·44.34%p, 공유 A4 하락 0.02·0.45%p. 상대 오차·최종 특징·KL 모두 기록.
- A4 완료: Tiny 채널 41 블록 6~11, Small 채널 202 블록 4~11에 0/공유 A4/전용 A4 국소 개입의 이미지별 평균 지표와 대응 정확도 구간을 저장. 양 모델 2048장 보정 CLS L2 평균·중앙값 표 완료.
- A1 AugReg-Tiny 보충 지표 16장 시험 27.9초, 모든 저장 예측과 정확히 일치. 500장 보충 약 15분 추정; 기존 정확도·예측은 재사용하고 특징 변화·KL만 새로 계측.
- 정의 교정: 기존 `augreg_mechanism/summary/block_sweep.csv`의 shared4/separate4는 같은 채널 패치 196개도 양자화함(`verify_augreg_channel41_propagation.py:45-49`). 새 A4 표는 CLS 하나만 변경해 기존 전수 조사와 일치. 최종 문서 대표 표의 조건을 분리·교정할 것.
- A1 AugReg-Tiny rank500 강제 0 지도 집계 완료: `a1_augreg_tiny_zero_rank500/map_summary.json`, `top20.csv`, `location_map.png`. 2,304위치 최대 하락 64.0%p(블록0·채널115), 중앙값 0; 보정 평균|CLS|과 하락 Spearman 0.226, 기존 공유 A4와 0.323. 후보 검증 전 탐색값.
- A1 AugReg-Tiny 부족 지표 보충 완료(803.6초): `a1_augreg_tiny_supplement/augmented_summary.csv`. 2,304×500개 재계산 예측이 기존 저장 예측과 모두 정확히 일치했으며 정확도 원본은 수정하지 않음. 최종 특징 상대 변화·KL·예측 변경률 추가.
- A1 DeiT-Tiny 16장 시험에서 집계 변수 충돌을 발견해 본 실행 전 수정·재시험 완료. 재시험 34.7초, 500장 전수 약 18분 추정; 최종 특징/KL과 위치별 예측을 포함.
- A1 DeiT-Tiny rank500 강제 0 전수 완료(1005.8초): `a1_deit_tiny_zero_rank500/`에 2,304행, (12,192,500) 예측, 특징/KL, 2048장 보정 크기·노름, 이미지 ID, 히트맵 저장. 최대 하락 37.2%p(블록6·채널21), 중앙값 0, 공유 A4와 Spearman 0.284. test 검증 전 탐색값.
- A3 AugReg-Tiny 전용 A4 16장 시험 31.1초(group16) 통과. 전수 500장은 기존 A1과 동일한 group8로 약 17분 추정.
- A3 AugReg-Tiny 전용 A4 rank500 전수 완료(998.9초): 2,304행·예측 배열·최종 특징 변화·KL 확인. `a3_augreg_tiny_separate4_rank500/`; DeiT-Tiny 시험 자동 시작.
- a3_deit_tiny_separate4_rank500 16장 시험 17.1초; 500장 전수 약 8.9분 추정.
- 발표 그림 1 생성: AugReg-Tiny 채널 41의 공유 A4·전용 A4·강제 0 정확도와 공유 A4 CLS=0 비율. `figures/augreg_tiny_c41_trajectory.png`.
- A3 AugReg-Tiny 전용 눈금 지도 요약: 최대 하락 0.6%p(500장 3장), 중앙값 0, |하락|≤0.2%p 99.0%; 공유 A4와 위치별 Spearman 0.115. `a3_augreg_tiny_separate4_rank500/map_summary.json`.
- a3_deit_tiny_separate4_rank500 완료: 2,304위치·500장, 931.3초. 결과 results\vit_cls_sensitivity\a3_deit_tiny_separate4_rank500; 로그 results\vit_cls_sensitivity\logs\a3_deit_tiny_separate4_rank500.log.
- A3 DeiT-Tiny 전용 A4 지도 요약: 최대 양의 하락 0.0%p, 중앙값 0, |하락|≤0.2%p 100%; 공유 A4와 Spearman 0.069. `a3_deit_tiny_separate4_rank500/map_summary.json`.
- a2_augreg_tiny_noise_s0_rank500 16장 시험 17.4초; 500장 전수 약 9.1분 추정.
- a2_augreg_tiny_noise_s0_rank500 완료: 2,304위치·500장, 929초. 결과 results\vit_cls_sensitivity\a2_augreg_tiny_noise_s0_rank500; 로그 results\vit_cls_sensitivity\logs\a2_augreg_tiny_noise_s0_rank500.log.
- a2_augreg_tiny_noise_s1_rank500 16장 시험 27.3초; 500장 전수 약 14.2분 추정.
- a2_augreg_tiny_noise_s1_rank500 완료: 2,304위치·500장, 911.8초. 결과 results\vit_cls_sensitivity\a2_augreg_tiny_noise_s1_rank500; 로그 results\vit_cls_sensitivity\logs\a2_augreg_tiny_noise_s1_rank500.log.
- a2_deit_tiny_noise_s0_rank500 16장 시험 24.8초; 500장 전수 약 12.9분 추정.
- a2_deit_tiny_noise_s0_rank500 완료: 2,304위치·500장, 678.5초. 결과 results\vit_cls_sensitivity\a2_deit_tiny_noise_s0_rank500; 로그 results\vit_cls_sensitivity\logs\a2_deit_tiny_noise_s0_rank500.log.
- a2_deit_tiny_noise_s1_rank500 16장 시험 23.4초; 500장 전수 약 12.2분 추정.
- a2_deit_tiny_noise_s1_rank500 완료: 2,304위치·500장, 606초. 결과 results\vit_cls_sensitivity\a2_deit_tiny_noise_s1_rank500; 로그 results\vit_cls_sensitivity\logs\a2_deit_tiny_noise_s1_rank500.log.
- 지도 상관행렬 augreg_tiny 완료: results/vit_cls_sensitivity/maps_augreg_tiny/spearman.csv 및 four_map_correlation.png.
- 지도 상관행렬 deit_tiny 완료: results/vit_cls_sensitivity/maps_deit_tiny/spearman.csv 및 four_map_correlation.png.
- B1 augreg_tiny 16장 시험 21초; test10k 추정 3.7시간.
- B1 augreg_tiny test10k 완료: 12블록 공유/전용 A4, 상위 k·무작위 5회 0/공유 A4; 2988.2초. results\vit_cls_sensitivity\b1_augreg_tiny_test10k
- 축소 범위 1: AugReg-Small A1 16장 시험 82초. 500장 전수 예상 42.7분.
- 기존 완료 B1 AugReg-Tiny의 누적·무작위·가산 예측 요약을 보충했다: `b1_augreg_tiny_summary/joint_curves.csv`, `joint_curves.png`.
- 사용자 범위 변경: 전체 P2 자동 실행은 중단하고 AugReg-Small 전수, AugReg 상위20→5 재평가, DeiT-Tiny 축소 B1, 기존 CIFAR 대조 재사용, DeiT-Small 1,200위치 표본, 3,000자 요약만 수행한다. 기존 교차 검증 문서는 수정하지 않는다.
- 축소 범위 1 완료: AugReg-Small A1 4,608위치·500장, 2122.7초. 상위20/채널202 블록6~11은 'results\vit_cls_sensitivity\a1_augreg_small_zero_rank500'에서 요약.
- AugReg-Small A1 요약: 상위는 (8,202) 49.8, (9,202) 41.0, (7,202) 11.4%p. 전체 상위20은 `a1_augreg_small_zero_rank500/top20.csv`, 채널202 블록6~11은 `channel202_blocks6_11.csv`(0.2/11.4/49.8/41.0/7.6/−0.2%p). rank500 탐색값.
- 축소 범위 2 augreg_tiny 완료: rank 상위20 audit_fresh 2,000장, audit 상위5 test 10,000장. results\vit_cls_sensitivity\reduced_candidates_augreg_tiny/report.json
- 사용자 중단 요청으로 실행 종료: AugReg-Tiny 상위20 audit2000·상위5 test10k 완료, AugReg-Small 상위20 audit2000 완료. Small test는 시작 전 중단; DeiT-Tiny 축소 B1·DeiT-Small 표본 미실시. 대기 중인 백그라운드 작업도 중단했다.
- CIFAR-10 채널41 블록6~11의 0/공유 A4/전용 A4 test10k는 기존 `results/augreg_c41_cross_dataset/cifar10/eval/summary.csv`에 완료돼 있어 재실행하지 않음. `ALL_DONE` 미기록: 축소 범위의 남은 항목 미완료.
- 축소 범위 2 augreg_tiny 완료: rank 상위20 audit_fresh 2,000장, audit 상위5 test 10,000장. results\vit_cls_sensitivity\reduced_candidates_augreg_tiny/report.json
- 축소 범위 2 augreg_small 완료: rank 상위20 audit_fresh 2,000장, audit 상위5 test 10,000장. results\vit_cls_sensitivity\reduced_candidates_augreg_small/report.json
- 축소 범위 3: DeiT-Tiny B1 16장·16정책 시험 5.6초.
- 축소 범위 3 완료: DeiT-Tiny 공유 A4 k=1,8,64,256; 무작위 각 3회, test 10,000장. results/vit_cls_sensitivity/reduced_b1_deit_tiny_summary/topk_random_summary.csv
- 축소 범위 4 완료(기존 검증 결과 재사용): CIFAR-10 채널41 블록6~11 0/공유 A4/전용 A4, 공식 test 10,000장. results\vit_cls_sensitivity\reduced_cifar10_channel41/summary.csv
- 축소 범위 5 선택 실행: DeiT-Small 12블록×무작위 100채널, 16장 시험 34.4초.
- 축소 범위 5 완료: DeiT-Small 무작위 1,200위치·rank 500장; 전수 지도 아님. results\vit_cls_sensitivity\reduced_deit_small_sample/report.json
- 추가 검증: DeiT-Small 표본 상위 3위치 (3,331),(6,331),(8,331)를 audit_fresh 2,000장으로 재평가 시작. test 후보는 audit 결과로 고정한다.
- 추가 검증 완료: DeiT-Small 채널331 블록3/6/8 강제 0 audit 2,000장 51.65/17.15/4.10%p, test 10,000장 53.04/19.93/4.23%p. results/vit_cls_sensitivity/deit_small_holdout/test10k/summary.csv
- 축소 범위와 추가 holdout 모두 완료. SUMMARY_FOR_DOC.md 갱신 및 PR 반영 대상 확정.
ALL_DONE
