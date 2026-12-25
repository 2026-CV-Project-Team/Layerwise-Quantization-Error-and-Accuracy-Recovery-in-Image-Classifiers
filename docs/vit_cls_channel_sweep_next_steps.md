# CLS 채널 전수 조사: 재개 계획

## 완료 기록 (2026-12-18)

아래 중단 지점과 재개 명령은 당시의 실행 기록이다. 이후 DeiT-Tiny test 10,000장을 완료했고, AugReg Tiny의 2,304개 복원 위치 전수 선별과 별도 test 10,000장 정책 검증도 마쳤다. 네 모델의 전체 채널 선별과 독립 이미지 정책 검증 결과는 [최종 보고서](../results/vit_cls_full_sweep/report.md)에 정리했다. 전수 단독 순위로 만든 새 정책은 기존 AugReg Tiny 채널 41 연속 경로를 넘지 못했고, 다른 세 모델에서도 같은 예산 대조보다 뚜렷한 이득을 보이지 않았다. 따라서 아래 5번의 조건부 W4A4 확장 조건은 충족되지 않았으며, 이 조사 범위의 실험은 완료했다.

작성 시점: 2026-12-18 (KST). 작업 브랜치 `codex/augreg-cls41-mechanism`. 실험 루트 `D:\2026_2_ComputerVision`, Python `C:\Users\1369g\OneDrive\Documents\ChatGPT\컴비프\.venv-layerwise\Scripts\python.exe` (PyTorch CUDA).

## 이미 끝난 일

- **단독 A4 양자화 전수 선별:** AugReg Tiny와 DeiT-Tiny 각 2,304위치, AugReg Small과 DeiT-Small 각 4,608위치. rank 500장으로 전체를 선별하고 블록별 후보를 별도 test에서 재평가했다. [결과 보고서](../results/vit_cls_full_sweep/report.md).
- **A4 배경의 단독 A8 복원 전수 선별:** AugReg Small·DeiT-Small 각 4,608위치, DeiT-Tiny 2,304위치의 rank 500장 완료. Small 두 모델의 상위 4·12위치 정책은 별도 test 5,000장에서 같은 예산의 무작위 정책을 넘지 못했다.
- **AugReg Small의 블록 5·채널 202 역효과:** test 뒤쪽 5,000장에서 CLS 전체 A4 76.06%, 해당 위치만 A8 67.62%, 블록 5+6의 채널 202를 함께 A8 77.34%. 실제 A4 경로에서 단독 위치의 평균 절댓값 오차는 A4 1.933→A8 0.088로 줄었지만 분류는 악화됐다. 블록 5+6의 단독 효과 합을 넘는 상호작용은 +9.0%p. 이는 **AugReg Small의 이 보정 조건**에서 확인한 결과이며 다른 모델로 일반화하지 않는다.

## 중단 지점

`results/vit_cls_full_sweep/deit_tiny_restore_test10k/progress.json`에 **5,120/10,000장**의 통계와 이미지별 예측이 저장돼 있다. 사용자가 작업을 멈추도록 요청해 세션을 종료했다. 아래 명령을 같은 작업 디렉터리에서 다시 실행하면 코드가 체크포인트를 읽고 이어서 평가한다. `progress.json`은 재개 전 삭제하거나 다른 정책 파일로 덮어쓰지 않는다.

```powershell
& 'C:\Users\1369g\OneDrive\Documents\ChatGPT\컴비프\.venv-layerwise\Scripts\python.exe' -m src.verify_vit_cls_selective_precision --model deit_tiny_patch16_224 --ranges results/deit_tiny_all_cls_channels_by_block/calibration_ranges.csv --split test --n 10000 --batch 64 --progress-every 512 --policy-file results/vit_cls_full_sweep/deit_tiny_restore_policies/policies.json --policies all_cls4 all_cls8 cross_top4 cross_random4_blockmatched cross_top12 cross_random12_blockmatched cross_anchor cross_early4_all cross_late4_all --save-predictions --out results/vit_cls_full_sweep/deit_tiny_restore_test10k
```

## 재개 후 실행 순서

1. **DeiT-Tiny test 완결:** 위 명령으로 10,000장을 채우고 `summary.csv`, `run.json`, `per_image_predictions.csv` 생성 확인. `src.compare_vit_cls_paired`로 상위 4위치 대 블록 수를 맞춘 무작위 4위치, 상위 12위치 대 무작위 12위치, 뒤쪽 4블록 대 앞쪽 4블록을 같은 이미지에서 비교한다.
2. **AugReg Tiny 복원 전수 조사:** 아직 기존 16개 후보 채널만 A4 배경에서 복원해 보았다. 아래 명령으로 12×192=2,304개 전체 위치를 rank 500장에서 선별한다. 기존 [A4 단독 양자화 전수 조사](../results/augreg_all_cls_channels_by_block/report.md)와 별도 실험이다.

```powershell
& 'C:\Users\1369g\OneDrive\Documents\ChatGPT\컴비프\.venv-layerwise\Scripts\python.exe' -m src.verify_augreg_cls_restore_grid --model vit_tiny_patch16_224.augreg_in21k_ft_in1k --ranges results/augreg_all_cls_channels_by_block/calibration_ranges.csv --split rank --n 500 --batch 16 --group 16 --progress-every 100 --out results/vit_cls_full_sweep/augreg_tiny_restore_rank500
```

3. **AugReg Tiny 선택 정책 검증:** `src.select_vit_cross_joint_policies`에 위 `summary.csv`, 같은 보정 범위, `--anchor-channel 41 --anchor-blocks 7 8 9 10`을 주어 상위 4·12위치와 블록 수를 맞춘 무작위 대조를 만든다. `src.verify_vit_cls_selective_precision`으로 test 10,000장에 `all_cls4`, `all_cls8`, `cross_top4`, `cross_random4_blockmatched`, `cross_top12`, `cross_random12_blockmatched`, `cross_anchor`, `cross_early4_all`, `cross_late4_all`을 평가하고 짝지은 차이를 계산한다. 기존 채널 41 네 블록 정책 60.36%와 같은 조건인지 검산한다.
4. **네 모델 종합:** 단독 A4 영향과 A4 배경의 단독 A8 복원 효과를 구분한 표를 보고서에 완성한다. rank 500장의 최고값은 후보 탐색 수치로만 두고, 결론은 별도 test의 조합 정책과 같은 예산 대조를 기준으로 쓴다. 모델별 채널 번호의 전이 가능성, 블록 위치 효과, AugReg Small의 블록 5+6 상호작용을 분리해 설명한다.
5. **조건부 추가 실험:** 전수 조사로 만든 정책이 test에서 기존 정책·무작위 대조보다 뚜렷이 높을 때만 전체 W4A4와 보정 seed 반복으로 실용성을 검증한다. 이득이 없으면 탐색을 더 늘리지 않고 결론을 확정한다. AugReg Small의 블록 5+6 현상은 내부 경로까지 설명할 필요가 있을 때, 블록 6 양자화 직전 채널 202의 값과 눈금을 `b5 A4`·`b5 A8` 조건에서 비교한다. 지금 자료만으로 내부 어텐션 또는 MLP를 원인이라고 단정하지 않는다.

## 완료 기준

네 모델의 전체 채널 선별과 독립 이미지 정책 검증을 끝내고, 원자료·조건·수치가 보고서와 일치하는지 확인한 뒤 기존 연구 브랜치와 초안 PR에 반영한다. 속도와 메모리 수치는 모의 양자화의 이론적 packed 저장량으로 표시하고 실제 추론 속도로 표현하지 않는다.
