"""정확도 차이의 신뢰구간 (같은 이미지끼리 짝지은 부트스트랩).

왜 필요한가
- test 10,000장으로 잰 정확도 하나의 표본 오차는 대략 ±0.9%p(95%)다. 그런데 보고서에는 +0.6~+1.6%p 같은
  작은 차이로 결론을 낸 곳이 있었다.
- 두 조건을 같은 이미지로 쟀으므로, 이미지별 정답 여부를 짝지어 비교하면 차이의 오차는 훨씬 작다
  (두 조건이 같이 맞히거나 같이 틀리는 이미지는 차이에 영향을 주지 않기 때문).

방법
- 이미지 번호를 복원 추출로 다시 뽑아(기본 10,000번) 두 조건의 정확도 차이를 매번 계산하고,
  그 분포의 2.5%, 97.5% 지점을 95% 구간으로 쓴다.
- 보정 seed가 여러 개면 seed별 정답 여부를 평균한 값(이미지별 0~1)을 넣으면 "seed 평균 정확도"의 차이가 된다.
  이때 구간은 test 이미지를 다시 뽑는 것에 대한 것이고, 보정 세트를 다시 뽑는 변동은 seed 간 표준편차로 따로 적는다.
"""
from __future__ import annotations

import numpy as np


def paired_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """(a − b의 정확도 차이 %p, 95% 구간 아래, 위). a, b는 이미지별 정답 여부(또는 seed 평균) 배열."""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(d)
    means = np.empty(n_boot)
    for s in range(0, n_boot, 500):  # 한 번에 다 뽑으면 (10,000 x 10,000) 정수라 메모리를 많이 써서 나눠서 한다
        idx = rng.integers(0, n, size=(min(500, n_boot - s), n))
        means[s : s + len(idx)] = d[idx].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(d.mean() * 100), float(lo * 100), float(hi * 100)


def acc_interval(a: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """정확도 하나의 (값 %, 95% 구간 아래, 위)."""
    return paired_diff(a, np.zeros(len(a)), n_boot, seed)
