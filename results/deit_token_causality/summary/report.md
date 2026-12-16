# DeiT-Tiny CLS와 패치의 양자화 오차 전달

기준 실험은 ImageNet rank 앞 2,000장, W5A5, 보정 seed 0의 min-max다. 같은 이미지에서 한 단위를 양자화한 출력과 FP32 출력을 얻고, 뒤쪽 계산을 FP32로 유지하면서 실제 오차를 CLS와 패치로 나눠 주입했다.

## 토큰 단위 개입 (rank 2,000장, 최종 logit NMSE)

| 오차 시작 단위 | 둘 다 | CLS만 | 패치만 |
| --- | --- | --- | --- |
| block0 | 0.2083 | 0.0065 | 0.2100 |
| block11 | 0.4914 | 0.4914 | 0.0000 |
| block4 | 0.0409 | 0.0171 | 0.0241 |
| block8 | 0.2341 | 0.1930 | 0.0209 |

실제 양자화 오차에서는 block0에서 패치가, block8에서 CLS가 최종 점수 오차를 더 크게 만들었다. block11 뒤의 패치만 바꿔서는 최종 점수가 바뀌지 않았고, 이는 분류기가 최종 CLS를 읽는 구조와 일치한다.

## 동일 L2 크기로 넣은 오차

| 오차 시작 단위 | CLS만 | 패치만 |
| --- | --- | --- |
| block0 | 0.0008 | 0.0001 |
| block11 | 0.0230 | 0.0000 |
| block4 | 0.0046 | 0.0000 |
| block8 | 0.0144 | 0.0000 |

동일한 입력 L2 크기에서 CLS에 넣은 오차가 더 크게 전달됐으며, 초기 블록의 실제 패치 오차가 큰 결과와 구분된다. 패치에는 모든 패치의 실제 양자화 오차 방향을 사용했다. 같은 방향을 CLS 하나와 무작위 패치 하나로 옮긴 대조 결과는 조건별 CSV에 있다.

## Attention에서 CLS가 읽는 패치 K/V 복원

같은 이미지의 FP32 패치 K/V를 CLS 쿼리에만 사용했다. 해당 블록에서 패치 쿼리의 출력은 개입 직전과 같은 입력에 원래 attention을 적용한 값이다. 그 다음 블록부터는 개입된 CLS도 입력에 포함된다. 복원하는 블록을 바꿔 같은 시작 오차를 비교했다.

| 모델 | 비트 | 보정 seed | 분할 | 장수 | 시작 단위 | 개입 | 기준 NMSE | 개입 후 NMSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| deit_tiny | 6 | 0 | rank | 2000 | patch_embed | patch_only_clean_kv_block10 | 0.1008 | 0.0583 |
| deit_tiny | 6 | 0 | rank | 2000 | patch_embed | patch_only_clean_kv_block11 | 0.1008 | 0.0475 |
| deit_tiny | 6 | 0 | rank | 2000 | patch_embed | patch_only_clean_kv_block4 | 0.1008 | 0.1016 |
| deit_tiny | 6 | 0 | rank | 2000 | patch_embed | patch_only_clean_kv_late | 0.1008 | 0.0048 |
| deit_tiny | 6 | 0 | rank | 2000 | block0 | patch_only_clean_kv_block10 | 0.0553 | 0.0340 |
| deit_tiny | 6 | 0 | rank | 2000 | block0 | patch_only_clean_kv_block11 | 0.0553 | 0.0179 |
| deit_tiny | 6 | 0 | rank | 2000 | block0 | patch_only_clean_kv_block4 | 0.0553 | 0.0561 |
| deit_tiny | 6 | 0 | rank | 2000 | block0 | patch_only_clean_kv_late | 0.0553 | 0.0012 |
| deit_tiny | 5 | 0 | test | 2000 | patch_embed | patch_only_clean_kv_block10 | 0.2977 | 0.1656 |
| deit_tiny | 5 | 0 | test | 2000 | patch_embed | patch_only_clean_kv_block11 | 0.2977 | 0.1606 |
| deit_tiny | 5 | 0 | test | 2000 | patch_embed | patch_only_clean_kv_block4 | 0.2977 | 0.3013 |
| deit_tiny | 5 | 0 | test | 2000 | patch_embed | patch_only_clean_kv_late | 0.2977 | 0.0154 |
| deit_tiny | 5 | 0 | test | 2000 | block0 | patch_only_clean_kv_block10 | 0.2157 | 0.1290 |
| deit_tiny | 5 | 0 | test | 2000 | block0 | patch_only_clean_kv_block11 | 0.2157 | 0.0846 |
| deit_tiny | 5 | 0 | test | 2000 | block0 | patch_only_clean_kv_block4 | 0.2157 | 0.2208 |
| deit_tiny | 5 | 0 | test | 2000 | block0 | patch_only_clean_kv_late | 0.2157 | 0.0066 |
| deit_tiny | 5 | 0 | rank | 2000 | patch_embed | patch_only_clean_kv_all | 0.2826 | 0.0000 |
| deit_tiny | 5 | 0 | rank | 2000 | patch_embed | patch_only_clean_kv_block10 | 0.2826 | 0.1574 |
| deit_tiny | 5 | 0 | rank | 2000 | patch_embed | patch_only_clean_kv_block11 | 0.2826 | 0.1514 |
| deit_tiny | 5 | 0 | rank | 2000 | patch_embed | patch_only_clean_kv_block4 | 0.2826 | 0.2859 |
| deit_tiny | 5 | 0 | rank | 2000 | patch_embed | patch_only_clean_kv_early | 0.2826 | 0.2776 |
| deit_tiny | 5 | 0 | rank | 2000 | patch_embed | patch_only_clean_kv_late | 0.2826 | 0.0148 |
| deit_tiny | 5 | 0 | rank | 2000 | patch_embed | patch_only_clean_kv_middle | 0.2826 | 0.2606 |
| deit_tiny | 5 | 0 | rank | 2000 | block0 | patch_only_clean_kv_all | 0.2100 | 0.0000 |
| deit_tiny | 5 | 0 | rank | 2000 | block0 | patch_only_clean_kv_block10 | 0.2100 | 0.1270 |
| deit_tiny | 5 | 0 | rank | 2000 | block0 | patch_only_clean_kv_block11 | 0.2100 | 0.0818 |
| deit_tiny | 5 | 0 | rank | 2000 | block0 | patch_only_clean_kv_block4 | 0.2100 | 0.2147 |
| deit_tiny | 5 | 0 | rank | 2000 | block0 | patch_only_clean_kv_early | 0.2100 | 0.2099 |
| deit_tiny | 5 | 0 | rank | 2000 | block0 | patch_only_clean_kv_late | 0.2100 | 0.0064 |
| deit_tiny | 5 | 0 | rank | 2000 | block0 | patch_only_clean_kv_middle | 0.2100 | 0.2012 |
| deit_tiny | 5 | 1 | rank | 2000 | patch_embed | patch_only_clean_kv_block10 | 0.2633 | 0.1472 |
| deit_tiny | 5 | 1 | rank | 2000 | patch_embed | patch_only_clean_kv_block11 | 0.2633 | 0.1382 |
| deit_tiny | 5 | 1 | rank | 2000 | patch_embed | patch_only_clean_kv_block4 | 0.2633 | 0.2664 |
| deit_tiny | 5 | 1 | rank | 2000 | patch_embed | patch_only_clean_kv_late | 0.2633 | 0.0136 |
| deit_tiny | 5 | 1 | rank | 2000 | block0 | patch_only_clean_kv_block10 | 0.2533 | 0.1522 |
| deit_tiny | 5 | 1 | rank | 2000 | block0 | patch_only_clean_kv_block11 | 0.2533 | 0.1009 |
| deit_tiny | 5 | 1 | rank | 2000 | block0 | patch_only_clean_kv_block4 | 0.2533 | 0.2595 |
| deit_tiny | 5 | 1 | rank | 2000 | block0 | patch_only_clean_kv_late | 0.2533 | 0.0081 |
| deit_tiny | 6 | 1 | rank | 2000 | patch_embed | patch_only_clean_kv_block10 | 0.0912 | 0.0530 |
| deit_tiny | 6 | 1 | rank | 2000 | patch_embed | patch_only_clean_kv_block11 | 0.0912 | 0.0427 |
| deit_tiny | 6 | 1 | rank | 2000 | patch_embed | patch_only_clean_kv_block4 | 0.0912 | 0.0917 |
| deit_tiny | 6 | 1 | rank | 2000 | patch_embed | patch_only_clean_kv_late | 0.0912 | 0.0044 |
| deit_tiny | 6 | 1 | rank | 2000 | block0 | patch_only_clean_kv_block10 | 0.0685 | 0.0421 |
| deit_tiny | 6 | 1 | rank | 2000 | block0 | patch_only_clean_kv_block11 | 0.0685 | 0.0224 |
| deit_tiny | 6 | 1 | rank | 2000 | block0 | patch_only_clean_kv_block4 | 0.0685 | 0.0697 |
| deit_tiny | 6 | 1 | rank | 2000 | block0 | patch_only_clean_kv_late | 0.0685 | 0.0015 |
| deit_small | 5 | 0 | rank | 1000 | patch_embed | patch_only_clean_kv_block10 | 0.6315 | 0.3575 |
| deit_small | 5 | 0 | rank | 1000 | patch_embed | patch_only_clean_kv_block11 | 0.6315 | 0.3767 |
| deit_small | 5 | 0 | rank | 1000 | patch_embed | patch_only_clean_kv_block4 | 0.6315 | 0.6201 |
| deit_small | 5 | 0 | rank | 1000 | patch_embed | patch_only_clean_kv_late | 0.6315 | 0.0794 |
| deit_small | 5 | 0 | rank | 1000 | block0 | patch_only_clean_kv_block10 | 0.3222 | 0.1794 |
| deit_small | 5 | 0 | rank | 1000 | block0 | patch_only_clean_kv_block11 | 0.3222 | 0.1518 |
| deit_small | 5 | 0 | rank | 1000 | block0 | patch_only_clean_kv_block4 | 0.3222 | 0.3162 |
| deit_small | 5 | 0 | rank | 1000 | block0 | patch_only_clean_kv_late | 0.3222 | 0.0280 |

같은 시험 이미지 1,000장에서 block0의 패치 오차를 남긴 뒤, 각 체크포인트의 CLS가 읽는 K/V만 되돌렸다. 모든 조건은 W5A5와 보정 seed 0이다.

| 체크포인트 | 패치 오차만 | block4 K/V | 마지막 K/V | 들어오는 CLS | 마지막 CLS·K/V | block8–11 K/V | 후반 K/V 복원 Top-1 증가 (%p) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DeiT-Tiny | 0.2160 | 0.2208 | 0.0841 | 0.0818 | 0.0000 | 0.0065 | 3.9000 |
| DeiT-Small | 0.3279 | 0.3220 | 0.1558 | 0.0867 | 0.0000 | 0.0281 | 1.9000 |
| ViT-Tiny AugReg | 0.1101 | 0.1027 | 0.0710 | 0.0255 | 0.0000 | 0.0175 | 2.4000 |
| DeiT III Small | 0.1402 | 0.1402 | 0.0084 | 0.0219 | 0.0000 | 0.0001 | 15.7000 |

[네 체크포인트의 동일 이미지 attention 대조](checkpoint_attention_heldout1000.csv)

[전체 출발 위치별 CLS·패치 오차 그림](fig_deit_depth_sweeps.png)

## 보정 seed별 반복 (rank 2,000장)

| 비트 | 출발 단위 | 보정 반복 수 | 패치 NMSE가 CLS보다 컸던 반복 수 |
| --- | --- | --- | --- |
| 5 | block0 | 5 | 5 |
| 5 | block11 | 5 | 0 |
| 5 | block4 | 5 | 5 |
| 5 | block8 | 5 | 0 |
| 6 | block0 | 5 | 5 |
| 6 | block11 | 5 | 0 |
| 6 | block4 | 5 | 5 |
| 6 | block8 | 5 | 0 |

[동일한 1,000장에서 Tiny와 Small 전 블록 비교](fig_deit_tiny_small.png)

## DeiT-Small 체크포인트 비교

| 비트 | 보정 seed | 분할 | 장수 | 양자화한 항목 | 보정 방식 | 오차 시작 단위 | 둘 다 | CLS만 | 패치만 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 0 | rank | 512 | a | minmax | block4 | 1.0530 | 0.0470 | 1.1106 |
| 5 | 0 | rank | 512 | a | patch_p99.99 | block4 | 0.0627 | 0.0470 | 0.0201 |
| 5 | 0 | rank | 512 | a | p99.99 | block4 | 0.6284 | 0.6498 | 0.0201 |
| 5 | 0 | test | 1000 | a | minmax | block4 | 1.0581 | 0.0472 | 1.1123 |
| 5 | 0 | test | 1000 | a | patch_p99.99 | block4 | 0.0636 | 0.0472 | 0.0210 |
| 5 | 0 | test | 1000 | a | p99.99 | block4 | 0.6161 | 0.6453 | 0.0210 |
| 5 | 0 | rank | 512 | w | minmax | block4 | 0.0033 | 0.0011 | 0.0024 |
| 5 | 1 | rank | 512 | wa | minmax | block0 | 0.3729 | 0.0472 | 0.3242 |
| 5 | 1 | rank | 512 | wa | minmax | block11 | 1.0756 | 1.0756 | 0.0000 |
| 5 | 1 | rank | 512 | wa | minmax | block4 | 1.2264 | 0.0485 | 1.3085 |
| 5 | 1 | rank | 512 | wa | minmax | block8 | 0.9546 | 0.3439 | 0.3599 |
| 6 | 0 | rank | 512 | wa | minmax | block0 | 0.0955 | 0.0132 | 0.0839 |
| 6 | 0 | rank | 512 | wa | minmax | block11 | 0.7613 | 0.7613 | 0.0000 |
| 6 | 0 | rank | 512 | wa | minmax | block4 | 0.1116 | 0.0543 | 0.0655 |
| 6 | 0 | rank | 512 | wa | minmax | block8 | 0.4377 | 0.3332 | 0.0416 |
| 5 | 0 | rank | 512 | wa | minmax | block0 | 0.3757 | 0.0474 | 0.3339 |
| 5 | 0 | rank | 512 | wa | minmax | block11 | 1.0840 | 1.0840 | 0.0000 |
| 5 | 0 | rank | 512 | wa | minmax | block4 | 1.0628 | 0.0470 | 1.1247 |
| 5 | 0 | rank | 512 | wa | minmax | block8 | 0.9512 | 0.3427 | 0.3515 |
| 5 | 0 | rank | 256 | wa | minmax | block0 | 0.3689 | 0.0492 | 0.3269 |
| 5 | 0 | rank | 256 | wa | minmax | block11 | 1.0816 | 1.0816 | 0.0000 |
| 5 | 0 | rank | 256 | wa | minmax | block4 | 1.0927 | 0.0477 | 1.1623 |
| 5 | 0 | rank | 256 | wa | minmax | block8 | 0.9718 | 0.3494 | 0.3554 |
| 5 | 0 | rank | 1000 | wa | minmax | block0 | 0.3668 | 0.0472 | 0.3222 |
| 5 | 0 | rank | 1000 | wa | minmax | block11 | 1.0852 | 1.0852 | 0.0000 |
| 5 | 0 | rank | 1000 | wa | minmax | block4 | 1.0366 | 0.0477 | 1.0922 |
| 5 | 0 | rank | 1000 | wa | minmax | block8 | 0.9692 | 0.3493 | 0.3541 |
| 6 | 1 | rank | 1000 | wa | minmax | block0 | 0.0866 | 0.0124 | 0.0757 |
| 6 | 1 | rank | 1000 | wa | minmax | block11 | 0.7807 | 0.7807 | 0.0000 |
| 6 | 1 | rank | 1000 | wa | minmax | block4 | 0.1220 | 0.0529 | 0.0727 |
| 6 | 1 | rank | 1000 | wa | minmax | block8 | 0.4457 | 0.3407 | 0.0429 |

## 중간 블록 시작 오차 크기 비교 (두 모델에 동일한 rank 이미지 512장)

| 모델 | 장수 | 조건 | 시작 패치 L2 | 최종 logit NMSE |
| --- | --- | --- | --- | --- |
| deit_tiny | 512 | matched_patches | 1.0000 | 0.0000 |
| deit_tiny | 512 | patch_only | 30.8288 | 0.0240 |
| deit_small | 512 | matched_patches | 1.0000 | 0.0000 |
| deit_small | 512 | patch_only | 195.0194 | 1.1247 |

## 가중치와 활성값 중 어떤 양자화가 오차를 만드는가 (DeiT-Tiny)

| 비트 | 보정 seed | 시작 블록 | 가중치만 양자화 | 활성값만 양자화 |
| --- | --- | --- | --- | --- |
| 5 | 0 | block0 | 0.0107 | 0.2083 |
| 5 | 0 | block11 | 0.0031 | 0.4879 |
| 5 | 0 | block4 | 0.0032 | 0.0379 |
| 5 | 0 | block8 | 0.0040 | 0.2278 |
| 5 | 1 | block0 | 0.0107 | 0.2494 |
| 5 | 1 | block11 | 0.0031 | 0.5128 |
| 5 | 1 | block4 | 0.0032 | 0.0417 |
| 5 | 1 | block8 | 0.0040 | 0.2254 |
| 6 | 0 | block0 | 0.0023 | 0.0523 |
| 6 | 0 | block11 | 0.0007 | 0.1348 |
| 6 | 0 | block4 | 0.0007 | 0.0100 |
| 6 | 0 | block8 | 0.0010 | 0.0629 |
| 6 | 1 | block0 | 0.0023 | 0.0660 |
| 6 | 1 | block11 | 0.0007 | 0.1416 |
| 6 | 1 | block4 | 0.0007 | 0.0112 |
| 6 | 1 | block8 | 0.0010 | 0.0618 |

표의 값은 두 별도 개입에서의 최종 logit NMSE다. 같은 조건에서 CLS와 패치로 나눈 수치는 CSV에 있다.

[W/A 분리와 토큰 경로](weight_activation_paths.csv)

## 오차 크기를 다르게 맞춘 대조

완료된 짝 비교 52개 중 52개에서 같은 시작 L2의 CLS 오차가 패치 오차보다 최종 점수를 더 많이 바꿨다.
시험한 시작 L2는 0.5, 1, 2, 4, 5, 10, 20다. 실제 오차 방향의 비교와 동일한 무작위 방향을 CLS 또는 한 패치에 넣은 비교를 함께 기록했다.

[오차 크기와 토큰별 최종 NMSE](dose_response.csv)

## 같은 수의 토큰을 8비트로 올렸을 때 (test)

| 기본 비트 | 비교 | 보정 반복 수 | 평균 Top-1 (%) | 균일 양자화 대비 (%p) |
| --- | --- | --- | --- | --- |
| 5 | all_cls8 | 5 | 46.3940 | 40.1280 |
| 5 | early_cls8 | 5 | 5.6640 | -0.6020 |
| 5 | late_cls8 | 5 | 38.6620 | 32.3960 |
| 5 | late_patch8 | 5 | 6.2940 | 0.0280 |
| 5 | uniform | 5 | 6.2660 | 0.0000 |
| 6 | all_cls8 | 5 | 67.6320 | 5.8880 |
| 6 | early_cls8 | 5 | 61.7500 | 0.0060 |
| 6 | late_cls8 | 5 | 66.3540 | 4.6100 |
| 6 | late_patch8 | 5 | 61.8680 | 0.1240 |
| 6 | uniform | 5 | 61.7440 | 0.0000 |

## 범위와 파일

최초 오차 주입, attention K/V 복원, 전체 모델의 비트 배분은 각각 다른 실험이다. 한 부위의 개입 효과를 전체 오차의 가산적 몫으로 해석할 수 없다. 같은 이미지로 여러 조건을 비교했으며, 이미지 bootstrap은 고정 보정에서의 비교를 나타낸다. 모의 양자화 결과다.

- [토큰별 오차 전달 그림](fig_deit_token_paths.png)
- [토큰 경로 비교](token_path_comparison.csv) · [attention 개입](attention_interventions.csv) · [토큰 비트 배분](allocation_results.csv)
- [이미지별 paired 비교](paired_nmse.csv)

- [Small 비트·보정 교차 비교](small_bits_seeds_matched.csv)
- [Small 중간층의 보정 방식 test 비교와 신뢰구간](small_calibration_test_paired.csv)

Small의 보정 개입은 한 번에 block4 또는 block5 출력 활성값 한 곳에서 수행했다. 모델 전체에 같은 방식으로 보정한 성능과는 비교 범위가 다르다.

## 재현 명령

ImageNet seed 0–4의 보정 캐시와 DeiT용 rank·test 캐시, timm의 공개 Tiny·Small 체크포인트를 준비한다.

```powershell
python -m src.exp_deit_token_causality --n 2000 --batch 48 --matched-norm 1 --out results/deit_token_causality/w5a5_seed0_rank2000
python -m src.exp_deit_causality_suite --small --budget-min 380
python -m src.deit_token_causality_summary
python -m src.deit_token_causality_report
```

Small block4의 별도 test에서는 아래 패치만 백분위 조건과, 백분위 옵션을 모두 제거한 min-max 조건, --patch-percentile-only만 뺀 공유 백분위 조건을 비교한다. 각 실행의 출력 경로를 구분한다.

```powershell
python -m src.exp_deit_token_causality --model deit_small --split test --n 1000 --batch 48 --sources block4 --source-quant a --out results/deit_token_causality/small_block4_test_patch_pctl --act-percentile 99.99 --patch-percentile-only
```

[앞 블록 양자화 후 관측한 활성값 범위와 범위 초과율](small_quantized_input_ranges.csv)

## ViT를 전부 양자화한 상태에서의 보정 정책 (test)

| 모델 | 비트 | 정수화 규칙 | 이미지 수 | 시작 이미지 인덱스 | 정책 | 보정 seed 수 | 평균 Top-1 (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| deit3_small | 5 | round | 2000 | 2000 | cls_minmax_patch_percentile_all | 1 | 25.5000 |
| deit3_small | 5 | round | 2000 | 2000 | fp32 | 1 | 81.8000 |
| deit3_small | 5 | round | 2000 | 2000 | group_cls_minmax_all | 1 | 0.7000 |
| deit3_small | 5 | round | 2000 | 2000 | patch_group_percentile_all | 1 | 0.4500 |
| deit3_small | 5 | round | 2000 | 2000 | uniform | 1 | 0.2000 |
| deit3_small | 6 | floor | 2000 | 7000 | cls_minmax_patch_percentile_all | 2 | 2.2125 |
| deit3_small | 6 | floor | 2000 | 7000 | fp32 | 2 | 80.5000 |
| deit3_small | 6 | floor | 2000 | 7000 | uniform | 2 | 0.3500 |
| deit3_small | 6 | round | 2000 | 2000 | cls_minmax_patch_percentile_all | 1 | 70.7000 |
| deit3_small | 6 | round | 2000 | 2000 | fp32 | 1 | 81.8000 |
| deit3_small | 6 | round | 2000 | 2000 | group_cls_minmax_all | 1 | 45.0500 |
| deit3_small | 6 | round | 2000 | 2000 | patch_group_percentile_all | 1 | 39.3000 |
| deit3_small | 6 | round | 2000 | 2000 | uniform | 1 | 22.5000 |
| deit3_small | 6 | round | 2000 | 7000 | cls_minmax_patch_percentile_all | 2 | 72.2125 |
| deit3_small | 6 | round | 2000 | 7000 | fp32 | 2 | 80.5000 |
| deit3_small | 6 | round | 2000 | 7000 | uniform | 2 | 17.8250 |
| deit3_small | 6 | trunc_zero | 2000 | 7000 | cls_minmax_patch_percentile_all | 2 | 21.8375 |
| deit3_small | 6 | trunc_zero | 2000 | 7000 | fp32 | 2 | 80.5000 |
| deit3_small | 6 | trunc_zero | 2000 | 7000 | uniform | 2 | 0.0500 |
| deit_small | 5 | round | 32 | 0 | fp32 | 1 | 84.3750 |
| deit_small | 5 | round | 32 | 0 | quantized_input_minmax_pass1 | 1 | 0.0000 |
| deit_small | 5 | round | 32 | 0 | quantized_input_minmax_pass3 | 1 | 0.0000 |
| deit_small | 5 | round | 32 | 0 | uniform | 1 | 0.0000 |
| deit_small | 5 | round | 64 | 0 | all_cls8 | 1 | 0.0000 |
| deit_small | 5 | round | 64 | 0 | fp32 | 1 | 82.8125 |
| deit_small | 5 | round | 64 | 0 | group_cls_minmax_all | 1 | 1.5625 |
| deit_small | 5 | round | 64 | 0 | group_cls_minmax_late | 1 | 1.5625 |
| deit_small | 5 | round | 64 | 0 | group_minmax_all | 1 | 0.0000 |
| deit_small | 5 | round | 64 | 0 | group_minmax_middle_late | 1 | 0.0000 |
| deit_small | 5 | round | 64 | 0 | group_patch_minmax_all | 1 | 0.0000 |
| deit_small | 5 | round | 64 | 0 | late_cls8 | 1 | 0.0000 |
| deit_small | 5 | round | 64 | 0 | middle45_patch | 1 | 0.0000 |
| deit_small | 5 | round | 64 | 0 | uniform | 1 | 0.0000 |
| deit_small | 5 | round | 2000 | 0 | act6_all | 2 | 0.2500 |
| deit_small | 5 | round | 2000 | 0 | act6_early | 2 | 0.2000 |
| deit_small | 5 | round | 2000 | 0 | act6_late | 2 | 0.2250 |
| deit_small | 5 | round | 2000 | 0 | act6_middle | 2 | 0.1250 |
| deit_small | 5 | round | 2000 | 0 | act6_middle_late | 2 | 0.1750 |
| deit_small | 5 | round | 2000 | 0 | act7_all | 2 | 68.0250 |
| deit_small | 5 | round | 2000 | 0 | act7_early_else6 | 2 | 0.7000 |
| deit_small | 5 | round | 2000 | 0 | act7_early_late_else6 | 2 | 24.6250 |
| deit_small | 5 | round | 2000 | 0 | act7_early_middle_else6 | 2 | 21.0750 |
| deit_small | 5 | round | 2000 | 0 | act7_late_else6 | 2 | 10.3000 |
| deit_small | 5 | round | 2000 | 0 | act7_middle_else6 | 2 | 14.7000 |
| deit_small | 5 | round | 2000 | 0 | act7_middle_late_else6 | 2 | 60.6750 |
| deit_small | 5 | round | 2000 | 0 | act8_all | 2 | 77.2500 |
| deit_small | 5 | round | 2000 | 0 | all_blocks_percentile_patch | 2 | 0.1750 |
| deit_small | 5 | round | 2000 | 0 | all_blocks_percentile_shared | 2 | 4.8750 |
| deit_small | 5 | round | 2000 | 0 | all_cls8 | 2 | 2.6000 |
| deit_small | 5 | round | 2000 | 0 | fp32 | 2 | 79.5000 |
| deit_small | 5 | round | 2000 | 0 | group_cls_minmax_all | 2 | 1.3000 |
| deit_small | 5 | round | 2000 | 0 | group_cls_minmax_late | 2 | 1.2000 |
| deit_small | 5 | round | 2000 | 0 | group_minmax_all | 2 | 2.4750 |
| deit_small | 5 | round | 2000 | 0 | group_minmax_middle_late | 2 | 1.8750 |
| deit_small | 5 | round | 2000 | 0 | group_patch_minmax_all | 2 | 0.1250 |
| deit_small | 5 | round | 2000 | 0 | late_cls8 | 2 | 2.0250 |
| deit_small | 5 | round | 2000 | 0 | quantized_input_minmax_pass1 | 2 | 0.1000 |
| deit_small | 5 | round | 2000 | 0 | quantized_input_minmax_pass3 | 2 | 0.1500 |
| deit_small | 5 | round | 2000 | 0 | uniform | 2 | 0.1250 |
| deit_small | 5 | round | 2000 | 0 | weight6_act5_all | 2 | 0.0750 |
| deit_small | 5 | round | 2000 | 2000 | act6_all | 2 | 0.4250 |
| deit_small | 5 | round | 2000 | 2000 | act7_all | 2 | 66.4250 |
| deit_small | 5 | round | 2000 | 2000 | act7_core_four_else6 | 2 | 22.7000 |
| deit_small | 5 | round | 2000 | 2000 | act7_keep_seven_else6 | 2 | 57.3250 |
| deit_small | 5 | round | 2000 | 2000 | act7_keep_six_else6 | 2 | 53.1250 |
| deit_small | 5 | round | 2000 | 2000 | act7_middle_late_else6 | 2 | 60.1000 |
| deit_small | 5 | round | 2000 | 2000 | fp32 | 2 | 79.0500 |
| deit_small | 5 | round | 2000 | 2000 | uniform | 2 | 0.1250 |
| deit_small | 5 | round | 10000 | 0 | fp32 | 2 | 79.7300 |
| deit_small | 5 | round | 10000 | 0 | late_cls8 | 2 | 1.9100 |
| deit_small | 5 | round | 10000 | 0 | middle45_patch | 2 | 0.1100 |
| deit_small | 5 | round | 10000 | 0 | middle45_patch_late_cls8 | 2 | 2.9767 |
| deit_small | 5 | round | 10000 | 0 | middle45_shared | 2 | 0.1033 |
| deit_small | 5 | round | 10000 | 0 | uniform | 2 | 0.0933 |
| deit_small | 6 | floor | 2000 | 2000 | cls_minmax_patch_percentile_all | 2 | 50.1750 |
| deit_small | 6 | floor | 2000 | 2000 | fp32 | 2 | 79.0500 |
| deit_small | 6 | floor | 2000 | 2000 | group_cls_minmax_all | 2 | 16.6250 |
| deit_small | 6 | floor | 2000 | 2000 | patch_group_percentile_all | 2 | 32.0500 |
| deit_small | 6 | floor | 2000 | 2000 | uniform | 2 | 4.5250 |
| deit_small | 6 | round | 2000 | 0 | all_cls8 | 2 | 33.9250 |
| deit_small | 6 | round | 2000 | 0 | cls_all_patch_percentile_middle_late | 2 | 74.4500 |
| deit_small | 6 | round | 2000 | 0 | cls_minmax_patch_percentile_all | 2 | 76.2500 |
| deit_small | 6 | round | 2000 | 0 | cls_minmax_patch_percentile_middle_late | 2 | 74.8000 |
| deit_small | 6 | round | 2000 | 0 | fp32 | 2 | 79.5000 |
| deit_small | 6 | round | 2000 | 0 | group_cls_minmax_all | 2 | 33.1000 |
| deit_small | 6 | round | 2000 | 0 | group_cls_minmax_late | 2 | 24.1000 |
| deit_small | 6 | round | 2000 | 0 | group_minmax_all | 2 | 38.5000 |
| deit_small | 6 | round | 2000 | 0 | group_minmax_middle_late | 2 | 32.6250 |
| deit_small | 6 | round | 2000 | 0 | group_patch_minmax_all | 2 | 0.6750 |
| deit_small | 6 | round | 2000 | 0 | late_cls8 | 2 | 23.2750 |
| deit_small | 6 | round | 2000 | 0 | patch_group_percentile_all | 2 | 21.2000 |
| deit_small | 6 | round | 2000 | 0 | quantized_input_minmax_pass1 | 2 | 0.4250 |
| deit_small | 6 | round | 2000 | 0 | quantized_input_minmax_pass3 | 2 | 0.2750 |
| deit_small | 6 | round | 2000 | 0 | uniform | 2 | 0.5000 |
| deit_small | 6 | round | 8000 | 2000 | cls_minmax_patch_percentile_all | 2 | 75.8875 |
| deit_small | 6 | round | 8000 | 2000 | fp32 | 2 | 79.7875 |
| deit_small | 6 | round | 8000 | 2000 | group_cls_minmax_all | 2 | 32.4937 |
| deit_small | 6 | round | 8000 | 2000 | patch_group_percentile_all | 2 | 20.9563 |
| deit_small | 6 | round | 8000 | 2000 | uniform | 2 | 0.3500 |
| deit_small | 6 | round | 10000 | 0 | fp32 | 2 | 79.7300 |
| deit_small | 6 | round | 10000 | 0 | late_cls8 | 2 | 23.3250 |
| deit_small | 6 | round | 10000 | 0 | middle45_patch | 2 | 3.2150 |
| deit_small | 6 | round | 10000 | 0 | middle45_patch_late_cls8 | 2 | 52.6400 |
| deit_small | 6 | round | 10000 | 0 | middle45_shared | 2 | 2.0800 |
| deit_small | 6 | round | 10000 | 0 | uniform | 2 | 0.3800 |
| deit_small | 6 | trunc_zero | 2000 | 2000 | cls_minmax_patch_percentile_all | 2 | 5.7250 |
| deit_small | 6 | trunc_zero | 2000 | 2000 | fp32 | 2 | 79.0500 |
| deit_small | 6 | trunc_zero | 2000 | 2000 | group_cls_minmax_all | 2 | 0.1250 |
| deit_small | 6 | trunc_zero | 2000 | 2000 | patch_group_percentile_all | 2 | 0.0750 |
| deit_small | 6 | trunc_zero | 2000 | 2000 | uniform | 2 | 0.1250 |
| deit_tiny | 6 | round | 2000 | 2000 | cls_minmax_patch_percentile_all | 1 | 68.3000 |
| deit_tiny | 6 | round | 2000 | 2000 | fp32 | 1 | 71.6500 |
| deit_tiny | 6 | round | 2000 | 2000 | group_cls_minmax_all | 1 | 66.6500 |
| deit_tiny | 6 | round | 2000 | 2000 | patch_group_percentile_all | 1 | 64.9000 |
| deit_tiny | 6 | round | 2000 | 2000 | uniform | 1 | 62.3000 |
| vit_tiny | 5 | round | 1000 | 9000 | cls_minmax_patch_percentile_all | 2 | 20.7750 |
| vit_tiny | 5 | round | 1000 | 9000 | fp32 | 2 | 76.5000 |
| vit_tiny | 5 | round | 1000 | 9000 | uniform | 2 | 0.0000 |
| vit_tiny | 6 | floor | 2000 | 7000 | cls_minmax_patch_percentile_all | 2 | 28.0625 |
| vit_tiny | 6 | floor | 2000 | 7000 | fp32 | 2 | 74.5500 |
| vit_tiny | 6 | floor | 2000 | 7000 | uniform | 2 | 0.4250 |
| vit_tiny | 6 | round | 512 | 6000 | activations_only_all | 2 | 0.3906 |
| vit_tiny | 6 | round | 512 | 6000 | fp32 | 2 | 74.0234 |
| vit_tiny | 6 | round | 512 | 6000 | quantize_early | 2 | 68.2617 |
| vit_tiny | 6 | round | 512 | 6000 | quantize_early_middle | 2 | 0.0000 |
| vit_tiny | 6 | round | 512 | 6000 | quantize_encoder | 2 | 0.3906 |
| vit_tiny | 6 | round | 512 | 6000 | quantize_late | 2 | 0.3906 |
| vit_tiny | 6 | round | 512 | 6000 | quantize_middle | 2 | 0.0000 |
| vit_tiny | 6 | round | 512 | 6000 | restore_acts_late | 2 | 0.0000 |
| vit_tiny | 6 | round | 512 | 6000 | restore_acts_middle | 2 | 0.3906 |
| vit_tiny | 6 | round | 512 | 6000 | restore_acts_middle_late | 2 | 67.5781 |
| vit_tiny | 6 | round | 512 | 6000 | restore_both_late | 2 | 0.0000 |
| vit_tiny | 6 | round | 512 | 6000 | restore_both_middle | 2 | 0.3906 |
| vit_tiny | 6 | round | 512 | 6000 | uniform | 2 | 0.3906 |
| vit_tiny | 6 | round | 512 | 6000 | weights_only_all | 2 | 74.2188 |
| vit_tiny | 6 | round | 1000 | 1000 | cls_minmax_patch_percentile_all | 2 | 61.2000 |
| vit_tiny | 6 | round | 1000 | 1000 | cls_minmax_patch_percentile_blocks7_8_10_11 | 2 | 0.0000 |
| vit_tiny | 6 | round | 1000 | 1000 | cls_minmax_patch_percentile_blocks7_8_9_10 | 2 | 0.1000 |
| vit_tiny | 6 | round | 1000 | 1000 | cls_minmax_patch_percentile_blocks7_8_9_10_11 | 2 | 59.8000 |
| vit_tiny | 6 | round | 1000 | 1000 | cls_minmax_patch_percentile_blocks7_8_9_11 | 2 | 0.0000 |
| vit_tiny | 6 | round | 1000 | 1000 | cls_minmax_patch_percentile_blocks7_9_10_11 | 2 | 0.2000 |
| vit_tiny | 6 | round | 1000 | 1000 | cls_minmax_patch_percentile_blocks8_9_10_11 | 2 | 0.0500 |
| vit_tiny | 6 | round | 1000 | 1000 | cls_minmax_patch_percentile_from_block7 | 2 | 59.8000 |
| vit_tiny | 6 | round | 1000 | 1000 | fp32 | 2 | 76.4000 |
| vit_tiny | 6 | round | 1000 | 1000 | group_cls_minmax_all | 2 | 1.4000 |
| vit_tiny | 6 | round | 1000 | 1000 | patch_group_percentile_all | 2 | 0.1000 |
| vit_tiny | 6 | round | 1000 | 1000 | uniform | 2 | 0.1000 |
| vit_tiny | 6 | round | 2000 | 2000 | cls_minmax_patch_percentile_all | 1 | 24.4500 |
| vit_tiny | 6 | round | 2000 | 2000 | fp32 | 1 | 75.1500 |
| vit_tiny | 6 | round | 2000 | 2000 | group_cls_minmax_all | 1 | 1.0000 |
| vit_tiny | 6 | round | 2000 | 2000 | patch_group_percentile_all | 1 | 0.1500 |
| vit_tiny | 6 | round | 2000 | 2000 | uniform | 1 | 0.1500 |
| vit_tiny | 6 | round | 2000 | 4000 | act7_all | 2 | 0.2000 |
| vit_tiny | 6 | round | 2000 | 4000 | act8_all | 2 | 0.4000 |
| vit_tiny | 6 | round | 2000 | 4000 | cls_minmax_patch_percentile_all | 2 | 25.2500 |
| vit_tiny | 6 | round | 2000 | 4000 | cls_minmax_patch_percentile_from_block7 | 2 | 22.7000 |
| vit_tiny | 6 | round | 2000 | 4000 | fp32 | 2 | 75.6500 |
| vit_tiny | 6 | round | 2000 | 4000 | uniform | 2 | 0.0500 |
| vit_tiny | 6 | round | 2000 | 7000 | cls_minmax_patch_percentile_all | 5 | 41.5050 |
| vit_tiny | 6 | round | 2000 | 7000 | fp32 | 5 | 74.5500 |
| vit_tiny | 6 | round | 2000 | 7000 | uniform | 5 | 0.0500 |
| vit_tiny | 6 | trunc_zero | 2000 | 7000 | cls_minmax_patch_percentile_all | 2 | 22.0625 |
| vit_tiny | 6 | trunc_zero | 2000 | 7000 | fp32 | 2 | 74.5500 |
| vit_tiny | 6 | trunc_zero | 2000 | 7000 | uniform | 2 | 0.0500 |

[전체 모형의 조건별 정확도와 logit 오차](small_full_model_policies.csv)

초기 구간별 활성값 6비트 시험의 일부 NMSE·KL 값이 저장되지 않았다. 해당 조건의 Top-1은 이미지별 예측 파일에서 복구했다.

[전체 모형의 이미지별 정확도 차이와 신뢰구간](small_full_model_paired.csv)

## 같은 비트에서 CLS와 패치의 보정 범위를 함께 바꾼 효과

공유 범위를 기준으로 CLS 범위만 분리, 패치 백분위만 적용, 두 보정을 결합한 조건을 같은 이미지에서 비교했다. 두 단독 정확도 증가분의 합과 결합 증가분의 차이도 계산했다.

[보정 결합 효과와 이미지별 차이](small_combined_range_effects.csv)

[8,000장 시험의 6비트 보정 방식별 정확도 그림](fig_small_w6a6_range_holdout.png)

같은 시험 이미지 2,000장과 보정 seed 0에서 네 체크포인트의 6비트를 비교했다.

| 체크포인트 | FP32 | 공유 범위 | CLS 범위만 분리 | 패치 백분위만 | 두 보정 결합 |
| --- | --- | --- | --- | --- | --- |
| DeiT-Small | 79.0500 | 0.4500 | 33.2500 | 23.1500 | 75.4500 |
| DeiT-Tiny | 71.6500 | 62.3000 | 66.6500 | 64.9000 | 68.3000 |
| ViT-Tiny AugReg | 75.1500 | 0.1500 | 1.0000 | 0.1500 | 24.4500 |
| DeiT III Small | 81.8000 | 22.5000 | 45.0500 | 39.3000 | 70.7000 |

[체크포인트별 6비트 정확도와 이미지별 신뢰구간](checkpoint_w6a6_range_calibration.csv)

## DeiT-Small의 구간별 양자화와 결합 양자화

FP32와 각 구간의 단독 양자화에서 모두 정답이었던 이미지를 골라, 같은 구간을 함께 양자화했을 때 틀린 이미지의 수를 셌다.

[개별 조건에서 맞았지만 결합 조건에서 틀린 이미지](small_joint_quantization_failures.csv)

## 체크포인트와 정수화 규칙 확장

[규칙별·체크포인트별 CLS/패치 오차 기여](other_models_and_rounding.csv)

같은 rank 이미지 1,000장과 보정 seed 0에서 층별 결과를 비교했다. 입력은 각 체크포인트의 정규화 설정을 사용했다.

| 체크포인트 | 비트 | 최소 점수 오차 블록 | 최대 점수 오차 블록 | 정확도 최대 하락 블록 | 하락 폭 (%p) | 패치 오차 영향이 더 큰 출발 블록 |
| --- | --- | --- | --- | --- | --- | --- |
| DeiT-Tiny | 5 | block4 | block10 | block10 | 3.8000 | block0, block1, block2, block3, block4 |
| DeiT-Small | 5 | block2 | block5 | block11 | 73.2000 | block0, block1, block2, block3, block4, block5, block6, block7, block8 |
| ViT-Tiny AugReg | 5 | block3 | block7 | block7 | 77.5000 | block0, block1, block2, block3, block4, block7, block8, block9 |
| DeiT III Small | 5 | block6 | block0 | block11 | 81.1000 | block0, block1, block2, block3, block4, block5, block6 |
| DeiT-Tiny | 6 | block4 | block11 | block10 | 1.1000 | block0, block1, block2, block3, block4 |
| DeiT-Small | 6 | block2 | block11 | block8 | 3.0000 | block0, block1, block2, block3, block4, block5 |
| ViT-Tiny AugReg | 6 | block3 | block10 | block10 | 77.5000 | block0, block1, block2, block3, block4, block7, block8 |
| DeiT III Small | 6 | block5 | block0 | block11 | 37.2000 | block0, block1, block2, block3, block4, block5 |

[체크포인트별 층별 오차 그림](fig_checkpoint_layer_profiles.png)

[같은 1,000장의 층별 수치](checkpoint_profiles_rank1000.csv)

같은 보정 seed·이미지·출발 블록에서 반올림과 다른 방식을 비교했다. 패치와 CLS 중 점수 오차가 컸던 쪽이 바뀐 조건의 수를 기록했다.

| 모델 | 비트 | 비교 방식 | seed 수 | 짝 비교 수 | 영향이 큰 토큰이 바뀐 수 |
| --- | --- | --- | --- | --- | --- |
| deit_small | 5 | floor | 3 | 20 | 8 |
| deit_small | 5 | trunc_zero | 3 | 20 | 2 |
| deit_small | 6 | floor | 3 | 36 | 9 |
| deit_small | 6 | trunc_zero | 3 | 36 | 9 |
| deit_tiny | 5 | floor | 3 | 20 | 1 |
| deit_tiny | 5 | trunc_zero | 3 | 20 | 6 |
| deit_tiny | 6 | floor | 3 | 36 | 0 |
| deit_tiny | 6 | trunc_zero | 3 | 36 | 3 |

[정수화 규칙별 출발 오차·최종 점수·정확도 비교](rounding_path_comparisons.csv)

## 같은 패치 수로 attention 경로 비교

CLS가 참조하는 정도가 큰 패치, 작은 패치, 무작위 패치, 초기 K/V 오차가 큰 패치를 비교했다.
다른 패치 선택 기준은 복원한 전체 K/V 오차 에너지가 다를 수 있으며, 에너지도 원본 CSV에 기록했다.

[패치 선택 규칙별 개입 결과](selected_patch_attention.csv)

## 이미지별 attention 경로 대조

CLS 입력 복원은 뒤쪽 블록에 도달하기 전부터 CLS에 있던 오차를 제거한다. 패치 K/V 복원은 해당 블록의 CLS 쿼리가 읽는 패치의 키와 값을 FP32 기준으로 바꾼다. 단독 효과와 동시 효과를 같은 이미지에서 비교했다.
일부 조건에서는 패치 선택 기준끼리 주입한 K/V 보정 에너지를 이미지마다 맞추고, 무작위 선택 대비 최종 NMSE 차이를 구했다. 양수는 무작위 선택 대비 개선을 뜻한다.

Head별 조건은 한 번에 한 head에서만 패치 K/V를 바꿨다. Head 사이의 복원 에너지를 맞춘 결과를 같은 이미지에서 짝 비교했다.

[복원 경로·패치·head 선택의 이미지별 차이와 신뢰구간](paired_attention_routing.csv)

## 인코더·최종 LayerNorm·분류기의 오차 전달

이미지별 L2 오차의 RMS를 시작 활성값, 인코더 마지막 CLS, 최종 LayerNorm 이후 CLS, 분류 점수에서 각각 구했다. 같은 이미지 집합의 인접 단계 RMS 비율로 인코더의 전달 효과와 최종 정규화·분류의 효과를 비교했다. 입력 오차가 0인 비율은 비워 뒀다.

[모델·비트·출발 블록별 단계별 오차 비율](representation_stage_gains.csv)

DeiT-Tiny의 2,000장 반복 결과에서 인코더 전달 비율은 시작 블록에 따라 크게 달라졌다. 같은 세 블록에서 최종 LayerNorm과 분류기의 변화는 작았다.

| 비트 | 출발 블록 | 입력 오차 | 반복 수 | 인코더 | LayerNorm | 분류기 |
| --- | --- | --- | --- | --- | --- | --- |
| 5 | block0 | cls_only | 5 | 0.2021 | 3.2305 | 1.5180 |
| 5 | block0 | patch_only | 5 | 0.0687 | 3.3934 | 1.5788 |
| 5 | block4 | cls_only | 5 | 0.5023 | 3.2262 | 1.4545 |
| 5 | block4 | patch_only | 5 | 0.0344 | 3.4432 | 1.4971 |
| 5 | block8 | cls_only | 5 | 0.8934 | 3.2871 | 1.4416 |
| 5 | block8 | patch_only | 5 | 0.0175 | 3.3582 | 1.4742 |
| 6 | block0 | cls_only | 5 | 0.2016 | 3.1496 | 1.4990 |
| 6 | block0 | patch_only | 5 | 0.0720 | 3.3344 | 1.6013 |
| 6 | block4 | cls_only | 5 | 0.4791 | 3.3257 | 1.4622 |
| 6 | block4 | patch_only | 5 | 0.0333 | 3.4370 | 1.5001 |
| 6 | block8 | cls_only | 5 | 0.8682 | 3.3593 | 1.4360 |
| 6 | block8 | patch_only | 5 | 0.0152 | 3.3976 | 1.4669 |

## 점수 오차와 분류 정확도의 관계

최종 점수 변화에서 공통 이동, 중심화된 원본 점수의 스케일 변화, 나머지 오차를 분리했다. 공통 이동과 양수 스케일만 있는 경우 점수 순위는 유지된다. 정확도 변화가 생긴 이미지의 원래 정답 점수 여유도 함께 기록했다.

일부 조건에서는 FP32 점수 방향을 이용해 스케일만 원래대로 되돌리거나, 남은 오차만 제거했을 때의 정확도도 비교했다.

[점수 오차 성분과 분류 변화](logit_score_components.csv)

[FP32와 오차 주입 후 CLS가 읽는 패치의 겹침과 분포 차이](attention_selection_agreement.csv)

## 마지막 블록의 CLS 범위 분리 비교

동일한 비트와 이미지에서 CLS 보정 범위만 바꿨다. 패치의 보정 범위와 뒤쪽 계산 방식은 동일하다.

[공유 범위와 CLS 독립 범위의 이미지별 차이](cls_minmax_calibration_paired.csv)

## 전체 양자화에서 활성값 오차가 누적되는 경로

각 블록에서 양자화 직전의 오차, 그 블록의 활성값 양자화가 추가한 변화, 양자화 직후의 오차를 같은 FP32 정규화 기준으로 구했다. 패치와 CLS에 대해 각각 기록했다.

[6·7비트 블록별 활성값 오차 그림](fig_small_full_activation_path.png)

[전체 모델의 블록별 오차와 0이 된 활성값 비율](small_full_activation_trajectory.csv)

## ViT-Tiny AugReg의 보정 범위 선택과 독립 test

패치 분위수는 rank 앞 1,000장과 보정 seed 0·1의 평균 정확도로 선택했다. 선택한 99.8과 기존 99.99를 같은 test 이미지에서 비교했다. 6비트는 보정 seed 0~4, 5비트는 0~1을 반복했다. 95% 구간은 이미지별 짝지은 부트스트랩이다.

| 비트 | 보정 seed | test 장수 | 99.8 정확도 | 99.99 정확도 | 이득 (%p) | 95% 하한 | 95% 상한 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 0 | 1000 | 30.1000 | 5.7000 | 24.4000 | 21.5000 | 27.2000 |
| 5 | 1 | 1000 | 39.4000 | 7.9000 | 31.5000 | 28.4000 | 34.7000 |
| 6 | 0 | 2000 | 58.3000 | 22.0500 | 36.2500 | 33.9500 | 38.6000 |
| 6 | 1 | 2000 | 61.4500 | 25.3000 | 36.1500 | 33.8000 | 38.6000 |
| 6 | 2 | 2000 | 60.6000 | 20.2500 | 40.3500 | 38.0000 | 42.6012 |
| 6 | 3 | 2000 | 61.4500 | 23.4500 | 38.0000 | 35.7000 | 40.4000 |
| 6 | 4 | 2000 | 59.9000 | 22.3000 | 37.6000 | 35.3000 | 39.9500 |

![두 seed의 5·6비트 패치 분위수별 rank 정확도](fig_augreg_percentile_curve.png)

[6비트 이미지별 검증](augreg_percentile_validation.csv) · [5비트 이미지별 검증](augreg_w5_percentile_validation.csv)

## AugReg의 정수화 방식별 보정 범위 탐색

W6의 rank 앞 1,000장에서 반올림, 내림, 0방향 절삭과 패치 분위수를 교차했다. 아래는 탐색 결과이며 독립 test 검증은 아니다. 모든 분위수·보정 seed 결과는 CSV에 있다.

| 정수화 | 보정 seed | 패치 분위수 | 공통 범위 정확도 | 분리 범위 정확도 |
| --- | --- | --- | --- | --- |
| floor | 0 | 99.5000 | 0.3000 | 17.1000 |
| floor | 0 | 99.8000 | 0.3000 | 27.8000 |
| floor | 0 | 99.9000 | 0.3000 | 30.9000 |
| floor | 1 | 99.8000 | 0.4000 | 29.1000 |
| floor | 1 | 99.9000 | 0.4000 | 32.3000 |
| round | 0 | 99.5000 | 0.0000 | 53.7000 |
| round | 0 | 99.8000 | 0.0000 | 60.0000 |
| round | 0 | 99.9000 | 0.0000 | 59.0000 |
| round | 1 | 99.5000 | 0.0000 | 57.8000 |
| round | 1 | 99.8000 | 0.0000 | 64.0000 |
| round | 1 | 99.9000 | 0.0000 | 62.3000 |
| trunc_zero | 0 | 99.5000 | 0.0000 | 22.3000 |
| trunc_zero | 0 | 99.8000 | 0.0000 | 17.7000 |
| trunc_zero | 0 | 99.9000 | 0.0000 | 11.5000 |
| trunc_zero | 1 | 99.5000 | 0.0000 | 28.2000 |
| trunc_zero | 1 | 99.8000 | 0.0000 | 22.8000 |
| trunc_zero | 1 | 99.9000 | 0.0000 | 15.1000 |

두 보정 seed에서 반올림 99.8, 내림 99.9, 0방향 절삭 99.5가 비교한 후보 중 각각 높았다. 아래 독립 test에서 이 선택을 같은 이미지로 검증했다.

[전체 rank 탐색 결과](augreg_rounding_percentile_rank.csv)

## 정수화 규칙과 ViT 체크포인트의 독립 test 상호작용

두 체크포인트에 같은 W6, 보정 seed 0·1, ImageNet test 2,000장(인덱스 7,000~8,999)을 사용했다. 규칙별 직접 비교는 패치 분위수를 99.8로 고정했다. 아래 정확도는 CLS 독립 min-max와 패치 분위수를 함께 적용한 결과다.

| 체크포인트 | 정수화 | 보정 seed | 공통 범위 | 토큰별 범위 |
| --- | --- | --- | --- | --- |
| augreg | round | 0 | 0.0500 | 58.3000 |
| augreg | round | 1 | 0.0500 | 61.4500 |
| augreg | floor | 0 | 0.3500 | 27.4500 |
| augreg | floor | 1 | 0.5000 | 27.2500 |
| augreg | trunc_zero | 0 | 0.0500 | 16.9000 |
| augreg | trunc_zero | 1 | 0.0500 | 22.8000 |
| deit3 | round | 0 | 19.2500 | 70.8000 |
| deit3 | round | 1 | 16.4000 | 74.6000 |
| deit3 | floor | 0 | 0.3500 | 1.9000 |
| deit3 | floor | 1 | 0.3500 | 2.4500 |
| deit3 | trunc_zero | 0 | 0.0500 | 29.8500 |
| deit3 | trunc_zero | 1 | 0.0500 | 39.9500 |

![두 ViT 모델의 방식별 독립 test 정확도](fig_rounding_model_heldout.png)


모델 상호작용은 각 모델의 (반올림 정확도 - 다른 규칙 정확도)를 구하고 두 모델 간 차이를 낸 값이다. 같은 이미지의 짝지은 부트스트랩 95% 구간을 제시한다.

| 보정 seed | 비교 규칙 | AugReg 반올림 이득 | DeiT-III 반올림 이득 | 모델 간 차이 | 95% 하한 | 95% 상한 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | floor | 30.8500 | 68.9000 | -38.0500 | -40.7000 | -35.2500 |
| 0 | trunc_zero | 41.4000 | 40.9500 | 0.4500 | -2.6500 | 3.5000 |
| 1 | floor | 34.2000 | 72.1500 | -37.9500 | -40.7000 | -35.3000 |
| 1 | trunc_zero | 38.6500 | 34.6500 | 4.0000 | 0.9000 | 7.1000 |

내림과 0방향 절삭의 정확도 순위는 두 모델에서 반대였다. 같은 99.8 분위수에서 (내림 - 절삭) 차이의 모델 간 차이를 이미지별 짝 부트스트랩으로 검증했다.

| 보정 seed | AugReg 내림-절삭 | DeiT-III 내림-절삭 | 모델 간 차이 | 95% 하한 | 95% 상한 |
| --- | --- | --- | --- | --- | --- |
| 0 | 10.5500 | -27.9500 | 38.5000 | 35.4500 | 41.4013 |
| 1 | 4.4500 | -37.5000 | 41.9500 | 38.9000 | 45.0500 |

분위수 비교에서 AugReg의 내림 99.9와 절삭 99.5는 rank에서 정한 선택이다. DeiT-III의 99.8·99.99 비교는 사전에 고정한 두 범위의 차이이며 각 규칙의 최적 범위를 찾은 결과는 아니다.

| 체크포인트 | 정수화 | 보정 seed | 범위 A | 범위 B | A 정확도 | B 정확도 | 차이 | 95% 하한 | 95% 상한 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| augreg | round | 0 | 99.8000 | 99.9900 | 58.3000 | 22.0500 | 36.2500 | 33.9500 | 38.6000 |
| augreg | round | 1 | 99.8000 | 99.9900 | 61.4500 | 25.3000 | 36.1500 | 33.8000 | 38.5500 |
| augreg | floor | 0 | 99.9000 | 99.8000 | 28.1000 | 27.4500 | 0.6500 | -0.8000 | 2.1500 |
| augreg | floor | 1 | 99.9000 | 99.8000 | 29.4500 | 27.2500 | 2.2000 | 0.7500 | 3.6500 |
| augreg | trunc_zero | 0 | 99.5000 | 99.8000 | 21.9000 | 16.9000 | 5.0000 | 3.4000 | 6.6000 |
| augreg | trunc_zero | 1 | 99.5000 | 99.8000 | 26.6500 | 22.8000 | 3.8500 | 2.1500 | 5.4500 |
| deit3 | round | 0 | 99.8000 | 99.9900 | 70.8000 | 70.2000 | 0.6000 | -0.7000 | 1.9000 |
| deit3 | round | 1 | 99.8000 | 99.9900 | 74.6000 | 73.2500 | 1.3500 | 0.0988 | 2.6500 |
| deit3 | floor | 0 | 99.8000 | 99.9900 | 1.9000 | 2.3000 | -0.4000 | -1.0500 | 0.2500 |
| deit3 | floor | 1 | 99.8000 | 99.9900 | 2.4500 | 2.2000 | 0.2500 | -0.3500 | 0.8000 |
| deit3 | trunc_zero | 0 | 99.8000 | 99.9900 | 29.8500 | 6.5500 | 23.3000 | 21.3000 | 25.2000 |
| deit3 | trunc_zero | 1 | 99.8000 | 99.9900 | 39.9500 | 11.0000 | 28.9500 | 26.8000 | 31.1513 |

실험은 모의 양자화로 수행했다. 이미지 부트스트랩 구간은 고정된 두 보정 seed에서의 이미지 표본 불확실성만 나타내며, 모든 ViT나 하드웨어 성능으로 일반화하지 않는다.

[조건별 정확도](rounding_model_heldout_accuracy.csv) · [같은 모델 내 규칙별 짝 비교](rounding_model_heldout_mode_pairs.csv) · [반올림 대비 모델 상호작용](rounding_model_heldout_interaction.csv) · [내림·절삭 역전](rounding_model_heldout_floor_trunc_interaction.csv) · [분위수별 짝 비교](rounding_model_heldout_range_pairs.csv)

## AugReg 보정 선택의 DeiT-III 외부 모델 검증

AugReg rank에서 선택한 패치 99.8 분위수를 DeiT-III Small 6비트에 그대로 적용했다. 동일한 test 2,000장(인덱스 7,000~8,999)에서 99.99와 비교한 결과다. 95% 구간은 이미지별 짝지은 부트스트랩이다.

| 보정 seed | 99.8 정확도 | 99.99 정확도 | 이득 (%p) | 95% 하한 | 95% 상한 |
| --- | --- | --- | --- | --- | --- |
| 0 | 70.8000 | 70.2000 | 0.6000 | -0.7000 | 1.8500 |
| 1 | 74.6000 | 73.2500 | 1.3500 | 0.1000 | 2.6000 |

AugReg의 큰 개선폭이 다른 ViT에 그대로 적용되지는 않았다. 이 비교는 두 체크포인트의 보정 범위 민감도가 다름을 보여주며, 아키텍처 전체에 대한 일반화는 뜻하지 않는다.

[동일 이미지 검증과 discordant count](deit3_percentile_validation.csv)

## AugReg 뒤쪽 블록의 CLS·패치 결합 효과

99.8 분위수로 보정한 6비트에서 CLS 범위 분리와 패치 범위 보정을 각각, 그리고 함께 적용했다. test 1,000장(인덱스 1,000~1,999), 두 보정 seed의 짝 비교다.

| 보정 seed | 공통 범위 | CLS만 | 패치만 | 결합 | 상호작용 (%p) |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.1000 | 1.4000 | 0.1000 | 60.1000 | 58.7000 |
| 1 | 0.1000 | 1.4000 | 0.1000 | 62.3000 | 60.9000 |

[이미지별 결합 효과와 95% 구간](augreg_token_group_interaction.csv)

## AugReg block7~11 중 한 블록씩 보정 제외

6비트, 99.8 분위수의 동일한 test 1,000장에서 block7~11 보정을 모두 적용한 경우와 하나씩 제외한 경우를 비교했다. 이 조건에서의 필요성을 나타내며 실제 정수 연산 비용은 측정하지 않았다.

| 보정 seed | 제외 블록 | 다섯 블록 | 하나 제외 | 하락 (%p) |
| --- | --- | --- | --- | --- |
| 0 | 7 | 58.3000 | 0.0000 | 58.3000 |
| 0 | 8 | 58.3000 | 0.2000 | 58.1000 |
| 0 | 9 | 58.3000 | 0.0000 | 58.3000 |
| 0 | 10 | 58.3000 | 0.0000 | 58.3000 |
| 0 | 11 | 58.3000 | 0.1000 | 58.2000 |
| 1 | 7 | 61.3000 | 0.1000 | 61.2000 |
| 1 | 8 | 61.3000 | 0.2000 | 61.1000 |
| 1 | 9 | 61.3000 | 0.0000 | 61.3000 |
| 1 | 10 | 61.3000 | 0.0000 | 61.3000 |
| 1 | 11 | 61.3000 | 0.1000 | 61.2000 |

[블록 제거 이미지별 차이와 95% 구간](augreg_late_block_leave_one_out.csv)

[block7~11의 공통 범위와 토큰별 범위 비율](augreg_late_range_widths.csv)

## AugReg의 국소 활성값 양자화와 NMSE 역전

독립 test 512장의 FP32 block7~11 출력에 저장된 6비트 보정 범위를 국소 적용했다. 이 출력은 다음 블록으로 전달하지 않으므로 전체 모형 정확도와 구분해야 한다. 아래 값은 다섯 블록의 평균이다.

| 보정 seed | 토큰 | 범위 | 0 비율 | 클리핑 비율 | 전체 NMSE | 제곱오차 중 클리핑 몫 | 범위 안 NMSE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | cls | separate | 0.1912 | 0.0000 | 0.0062 | 0.0000 | 0.0062 |
| 0 | cls | shared | 0.9958 | 0.0000 | 0.4701 | 0.0000 | 0.4701 |
| 0 | patch | separate | 0.0928 | 0.0040 | 0.8976 | 0.9998 | 0.0033 |
| 0 | patch | shared | 0.9903 | 0.0000 | 0.0548 | 0.0000 | 0.0548 |
| 1 | cls | separate | 0.1950 | 0.0000 | 0.0065 | 0.0001 | 0.0065 |
| 1 | cls | shared | 0.9958 | 0.0000 | 0.4694 | 0.0000 | 0.4694 |
| 1 | patch | separate | 0.0924 | 0.0040 | 0.8977 | 0.9998 | 0.0033 |
| 1 | patch | shared | 0.9905 | 0.0000 | 0.0549 | 0.0000 | 0.0549 |

패치 전용 범위는 일부 극단값을 잘라 전체 제곱오차가 커질 수 있지만, 범위 안의 일반적인 값은 더 세밀하게 표현한다. 이 때문에 국소 NMSE와 분류 정확도의 변화 방향이 다를 수 있다.

[블록별 원자료](augreg_local_quant_diagnostic_detailed.csv) · [다섯 블록 평균](augreg_local_quant_diagnostic_summary.csv)

## 장시간 실행 상태

- 집계 시점 종료. 완료 139건, 실패 0건.
- [조건별 실행 이력](../suite/status.jsonl)

최초 실행 시간 제한에 도달한 조건은 `layer_sweep_w5a5_s0_rank5000`이다. 이후 재개해 완료한 결과도 집계에 포함했다.
