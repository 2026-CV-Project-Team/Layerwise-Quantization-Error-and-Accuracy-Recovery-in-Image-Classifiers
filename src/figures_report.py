"""최종 보고서·발표자료에 넣은 도표. results/ 의 집계 CSV만 읽는다(모델을 다시 돌리지 않음).

    python -m src.figures_report     # -> docs/final/figures/*.png

여기서 만드는 그림(18개)
- terms:       ResNet-18 단위별 누적 오차 = 넘어온 오차(P) + 새로 생긴 오차(N) (+ 교차항)
- jac_res:     ResNet-18 단위별 증폭률. 실제 측정값과 Jacobian으로 예측한 값
- bits4568:    같은 저장 용량에서 균등 비트 / 4·8비트 혼합 / 4·5·6·8비트 혼합의 정확도
- vit5:        ViT 5종의 범위 부여 방식별 정확도 (W4A4)
- levels:      범위 하나를 같이 쓸 때 cls 토큰이 실제로 쓰는 눈금 수
- token_gain:  cls 토큰 방향과 patch 토큰 방향의 Jacobian 이득
- cls_share, cls_share5: 출력 오차 중 cls 토큰 몫
- ch_ratio, ch_top: 채널별 범위에서 cls 토큰 오차가 큰 원인(범위 폭, 채널 하나에 몰린 몫)
- deit_effect: DeiT-Tiny 단위별 4→8비트 주효과
- aug41_val, aug41_acc: ViT-Tiny AugReg 채널 41의 블록별 값과 그 채널만 4비트로 양자화했을 때의 정확도
- concept:     범위를 같이 쓸 때와 따로 쓸 때 cls 토큰이 쓰는 눈금 (DeiT-Tiny 블록 9의 실제 범위로 그린 개념도)
- dir_align, dir_dc: ResNet-18에서 실제 오차가 무작위 방향보다 더 커지는 이유(가중치/활성값 오차, 채널 평균 이동 성분)
- mbv3:        MobileNetV3-Small 단위별 증폭률. 실제 측정값과 Jacobian으로 예측한 값
- method:      측정 지표의 관계를 한 장에 정리한 흐름도(자체 오차, 최종 출력 오차, 증폭률, 1차 근사). 숫자 없이 정의만 그린 그림

docs/final/figures/ 의 나머지 8개(cum_own, amp_res, amp_vit, range, cls8, pareto, policy, tasks)는
2차 중간발표 때 만든 그림을 그대로 쓴 것이라 여기서 다시 만들지 않는다.
보고서에 한글로 들어가는 그림이라 축 글자도 한글이다. Pretendard가 없으면 시스템 한글 글꼴로 그린다.
"""
import glob, os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle

for f in glob.glob(os.path.expanduser("~/Library/Fonts/Pretendard-*.otf")):
    font_manager.fontManager.addfont(f)
_have = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((n for n in ("Pretendard", "Apple SD Gothic Neo", "AppleGothic", "Malgun Gothic", "NanumGothic") if n in _have), "sans-serif")
BLUE, BROWN, PALE, INK, GRID, GRAY = "#2F5597", "#A9541C", "#B4C3DE", "#1A1A1A", "#D9DEE7", "#8A8F98"
plt.rcParams.update({"font.family": FONT, "font.size": 17, "axes.edgecolor": "#8A8F98", "axes.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                     "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "xtick.color": "#444", "ytick.color": "#666", "ytick.major.size": 0, "xtick.major.size": 0,
                     "legend.frameon": False, "savefig.dpi": 200, "savefig.facecolor": "white", "axes.unicode_minus": False})
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # 레포 최상위
OUT = f"{R}/docs/final/figures"
RES = f"{R}/results/"
os.makedirs(OUT, exist_ok=True)
UNITS = ["stem", "1.0", "1.1", "2.0", "2.1", "3.0", "3.1", "4.0", "4.1", "fc"]
MODELS = [("deit_tiny", "DeiT-Tiny", BLUE, "-", "o"), ("deit_small", "DeiT-Small", BLUE, "--", "s"),
          ("deit3_small", "DeiT III-Small", "#7F97C4", ":", "^"),
          ("vit_tiny_augreg", "ViT-Tiny AugReg", BROWN, "-", "o"), ("vit_small_augreg", "ViT-Small AugReg", BROWN, "--", "s")]
MADE = []


def new(w, h):
    return plt.subplots(figsize=(w / 100, h / 100))


def save(fig, name):
    fig.tight_layout(pad=0.6)
    fig.savefig(f"{OUT}/{name}.png")
    plt.close(fig)
    MADE.append(name)


def labels(ax, xs, vals, fmt, dy, size=16, color=INK):
    for x, v in zip(xs, vals):
        ax.text(x, v + dy, fmt(v), ha="center", va="bottom", fontsize=size, fontweight="bold", color=color)


# 1. 누적 오차 = 넘어온 오차 + 새로 생긴 오차 + 교차항 (ResNet-18 W4A4, 보정 seed 0)
t = pd.read_csv(RES + "error_terms/summary/unit_terms.csv")
r = t[(t.model == "resnet18") & (t.bit == 4) & (t.calib_seed == 0)].sort_values("unit_idx")
fig, ax = new(1280, 430)
xs = list(range(10))
ax.bar(xs, r.P, 0.6, color=PALE, label="전달 오차(P)", edgecolor="white", linewidth=1.5)
ax.bar(xs, r.N, 0.6, bottom=r.P, color=BROWN, label="신규 오차(N)", edgecolor="white", linewidth=1.5)
labels(ax, xs, list(r["T"]), lambda v: f"{v:.2f}", 0.04)
for x, p, n in zip(xs[1:9], list(r.P)[1:9], list(r.N)[1:9]):
    ax.text(x, p + n / 2, f"{n:.2f}", ha="center", va="center", fontsize=13, fontweight="bold", color="white")
ax.set_xticks(xs, UNITS); ax.set_ylim(0, 1.8); ax.legend(loc="upper left", fontsize=17)
save(fig, "terms")

# 2. 증폭률: 실제 측정값과 Jacobian 예측 (ResNet-18 W4A4, 보정 seed 0·1 평균)
j = pd.read_csv(RES + "jacobian/summary/units.csv")
a = j[(j.model == "resnet18") & (j.bit == 4)].groupby("unit_idx")[["amp_actual", "amp_linear", "amp_random"]].mean()
fig, ax = new(1280, 430)
xs = list(range(9))
ax.bar([x - 0.27 for x in xs], a.amp_actual, 0.26, color=BLUE, label="실제 측정")
ax.bar(xs, a.amp_linear, 0.26, color=PALE, label="Jacobian × 실제 오차")
ax.bar([x + 0.27 for x in xs], a.amp_random, 0.26, color=BROWN, label="Jacobian × 무작위 방향")
labels(ax, [x - 0.27 for x in xs], list(a.amp_actual), lambda v: f"{v:.2f}", 0.06, 14)
labels(ax, [x + 0.27 for x in xs], list(a.amp_random), lambda v: f"{v:.2f}", 0.06, 13, BROWN)
ax.axhline(1, color="#666", linestyle="--", linewidth=1)
ax.set_xticks(xs, UNITS[:9]); ax.set_ylim(0, 6.6); ax.legend(loc="upper right", fontsize=17)
save(fig, "jac_res")

# 3. DeiT-Tiny: 블록 출력 오차 중 CLS 몫(0.5% 안팎)과 예측 출력 오차 중 CLS 몫 (W5A5 기본 규칙, seed 평균)
d = j[(j.model == "deit_tiny") & (j.variant == "tensor_minmax") & (j.bit == 5) & (j.unit_idx.between(1, 12))].groupby("unit_idx").mean(numeric_only=True)
share = (d.lin_cls / (d.lin_cls + d.lin_patch + d.lin_cross) * 100).tolist()
fig, ax = new(640, 420)
xb = list(range(12))
ax.bar(xb, share, 0.66, color=[BROWN if v >= 50 else PALE for v in share])
for x, v in zip(xb, share):
    if x in (0, 2, 4, 6, 8, 10, 11):
        ax.text(x, v + 2, f"{v:.0f}", ha="center", va="bottom", fontsize=15, fontweight="bold")
ax.set_xticks(xb, [str(i) for i in xb]); ax.set_xlabel("블록", fontsize=16); ax.set_ylabel("출력 오차 중 CLS 토큰 비중 (%)", fontsize=16); ax.set_ylim(0, 112)
save(fig, "cls_share")

# 4. 토큰 종류별 Jacobian 이득 (DeiT-Tiny, FP32)
fig, ax = new(640, 420)
ax.plot(xb, d.gain_cls_tok, color=BROWN, linewidth=2.4, marker="o", markersize=7, label="CLS 토큰 방향")
ax.plot(xb[:11], d.gain_patch_tok.tolist()[:11], color=BLUE, linewidth=2.4, marker="s", markersize=7, label="패치 토큰 방향")
ax.set_yscale("log"); ax.set_ylim(0.0006, 80)
ax.text(11, d.gain_cls_tok.iloc[-1] * 1.25, f"{d.gain_cls_tok.iloc[-1]:.1f}", ha="center", fontsize=15, fontweight="bold", color=BROWN)
ax.text(0, d.gain_cls_tok.iloc[0] * 1.5, f"{d.gain_cls_tok.iloc[0]:.2f}", ha="center", fontsize=15, fontweight="bold", color=BROWN)
ax.text(0, d.gain_patch_tok.iloc[0] * 0.42, f"{d.gain_patch_tok.iloc[0]:.3f}", ha="center", fontsize=15, fontweight="bold", color=BLUE)
ax.text(10, d.gain_patch_tok.iloc[10] * 0.42, f"{d.gain_patch_tok.iloc[10]:.3f}", ha="center", fontsize=15, fontweight="bold", color=BLUE)
ax.set_xticks(xb, [str(i) for i in xb]); ax.set_xlabel("블록", fontsize=16); ax.legend(loc="center left", fontsize=16)
save(fig, "token_gain")

# 5. ViT 5종: 범위 방식별 정확도 (W4A4, test 1만 장, 보정 seed 0·1·2 평균)
e = pd.read_csv(RES + "vit_models/summary/evals.csv")
e = e[(e.set == "test") & (e.bit == 4)]
m = e.groupby(["model", "variant"]).acc.mean()
fp = e.groupby("model").acc_fp32.first()
fig, ax = new(1280, 430)
xs = list(range(5))
V = [("tensor_minmax", "범위 1개 공유", PALE, -0.27), ("channel_minmax", "채널별 범위", BLUE, 0), ("clsch2_minmax", "채널별 범위 + CLS 범위 분리", BROWN, 0.27)]
for var, lab, col, dx in V:
    vals = [m[(k, var)] for k, *_ in MODELS]
    ax.bar([x + dx for x in xs], vals, 0.26, color=col, label=lab)
    labels(ax, [x + dx for x in xs], vals, lambda v: f"{v:.1f}", 1.0, 14, BROWN if col == BROWN else INK)
for x, (k, *_) in zip(xs, MODELS):
    ax.plot([x - 0.42, x + 0.42], [fp[k], fp[k]], color="#444", linestyle="--", linewidth=1.2)
    ax.text(x + 0.42, fp[k] + 1.2, f"FP32 {fp[k]:.1f}", ha="right", fontsize=13, color="#444")
ax.set_xticks(xs, [n for _, n, *_ in MODELS]); ax.set_ylim(0, 100); ax.legend(loc="upper center", fontsize=16, ncol=3, bbox_to_anchor=(0.5, 1.02))
save(fig, "vit5")

# 6. 범위 1개 공유 시 CLS 토큰이 쓰는 눈금 수 (5비트 31칸 중, 보정 seed 평균)
g = pd.read_csv(RES + "vit_models/summary/ranges.csv")
lv = g.groupby(["model", "unit_idx"]).levels_cls.mean()
front = [lv[k].loc[1:4].mean() for k, *_ in MODELS]
back = [lv[k].loc[9:12].mean() for k, *_ in MODELS]
fig, ax = new(640, 420)
ax.bar([x - 0.2 for x in xs], front, 0.38, color=PALE, label="블록 0~3 평균")
ax.bar([x + 0.2 for x in xs], back, 0.38, color=BROWN, label="블록 8~11 평균")
ax.axhline(31, color="#666", linestyle="--", linewidth=1); ax.text(4.45, 31.6, "전체 31칸", ha="right", fontsize=14, color="#666")
for x_, v_ in zip(xs, front):
    ax.text(x_ - 0.2, v_ + 0.5, f"{v_:.1f}", ha="center", va="bottom", fontsize=14, fontweight="bold", bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
labels(ax, [x + 0.2 for x in xs], back, lambda v: f"{v:.1f}", 0.5, 14, BROWN)
ax.set_xticks(xs, ["DeiT-T", "DeiT-S", "DeiT III-S", "ViT-T\nAugReg", "ViT-S\nAugReg"], fontsize=14); ax.set_ylim(0, 40)
ax.legend(loc="upper center", fontsize=15, ncol=2, bbox_to_anchor=(0.5, 1.02))
save(fig, "levels")


def lines(piv, name, ylabel, ylim, loc, logy=False):
    fig, ax = new(640, 420)
    for k, n, col, ls, mk in MODELS:
        ax.plot(xb, piv[k].tolist(), color=col, linestyle=ls, marker=mk, markersize=6, linewidth=2.0, label=n)
    if logy:
        ax.set_yscale("log")
    ax.set_xticks(xb, [str(i) for i in xb]); ax.set_xlabel("블록", fontsize=16); ax.set_ylabel(ylabel, fontsize=16); ax.set_ylim(*ylim)
    ax.legend(loc=loc, fontsize=12.5, ncol=2 if name == "ch_ratio" else 1, columnspacing=1.0)
    return fig, ax


# 7. ViT 5종: 채널별 범위에서 출력 오차 중 CLS 몫 (W6A6, 1차 근사, 보정 seed 0)
v = pd.read_csv(RES + "vit_models/jacobian/summary/units.csv")
x = v[(v.variant == "channel_minmax") & (v.bit == 6) & (v.unit_idx.between(1, 12))].copy()
x["share"] = x.lin_cls / (x.lin_cls + x.lin_patch + x.lin_cross) * 100
fig, ax = lines(x.pivot_table(index="unit_idx", columns="model", values="share"), "cls_share5", "출력 오차 중 CLS 토큰 비중 (%)", (0, 105), "upper left")
ax.axhline(50, color="#666", linestyle="--", linewidth=1)
save(fig, "cls_share5")

# 8. 채널 범위 폭 ÷ CLS 토큰에 필요한 폭 (4비트, 보정 seed 0·1·2 평균)
s = pd.read_csv(RES + "vit_models/summary/channel_stats.csv")
s4 = s[s.bit == 4]
fig, ax = lines(s4.pivot_table(index="unit_idx", columns="model", values="ratio_all"), "ch_ratio", "채널 범위 폭 ÷ CLS 필요 폭 (배)", (0, 36), "upper right")
ax.axhline(1, color="#666", linestyle="--", linewidth=1)
save(fig, "ch_ratio")

# 9. CLS 오차가 채널 1개에 몰린 정도 (4비트, 오차가 가장 큰 채널의 몫, seed 평균)
ts = s4.pivot_table(index="unit_idx", columns="model", values="top_share") * 100
fig, ax = new(640, 420)
ax.bar([i - 0.2 for i in xb], ts["deit_tiny"], 0.38, color=PALE, label="DeiT-Tiny")
ax.bar([i + 0.2 for i in xb], ts["vit_tiny_augreg"], 0.38, color=BROWN, label="ViT-Tiny AugReg")
for i in (7, 8, 9, 10):
    ax.text(i + 0.2, ts["vit_tiny_augreg"].iloc[i] + 2, f"{ts['vit_tiny_augreg'].iloc[i]:.0f}", ha="center", fontsize=14, fontweight="bold", color=BROWN)
ax.set_xticks(xb, [str(i) for i in xb]); ax.set_xlabel("블록", fontsize=16); ax.set_ylabel("오차 최대 채널 1개의 비중 (%)", fontsize=16); ax.set_ylim(0, 112)
ax.legend(loc="upper left", fontsize=15)
save(fig, "ch_top")

# 10. 같은 저장 용량에서 균등 비트 대 혼합 비트 (ResNet-18, test 1만 장, 보정 seed 0)
fig, ax = new(640, 420)
G = ["전 단위 5비트 용량 이하", "전 단위 6비트 용량 이하"]
A = [("균등 비트", PALE, [58.52, 67.25]), ("4·8비트 혼합", BLUE, [66.22, 66.86]), ("4·5·6·8비트 혼합", BROWN, [67.86, 68.64])]
for i, (lab, col, vals) in enumerate(A):
    xx = [g_ + (i - 1) * 0.27 for g_ in range(2)]
    ax.bar(xx, vals, 0.25, color=col, label=lab)
    labels(ax, xx, vals, lambda v_: f"{v_:.2f}", 0.8, 14, BROWN if col == BROWN else INK)
ax.set_xticks(range(2), G, fontsize=15); ax.set_ylim(0, 92); ax.legend(loc="upper center", fontsize=14, ncol=3, bbox_to_anchor=(0.5, 1.02), columnspacing=1.0, handlelength=1.2)
save(fig, "bits4568")

# 11. DeiT-Tiny 단위별 주효과 (CLS 분리, W·A 동일 비트, 16,384개 조합 전수)
u = pd.read_csv(RES + "imagenet_quantization/summary/deit_tiny_cls_mixed+c8_tied_unit_effect.csv")
fig, ax = new(1280, 380)
xv = list(range(14))
ax.bar(xv, u.effect_pp, 0.62, color=[BLUE] + [PALE] * 13)
labels(ax, xv, list(u.effect_pp), lambda v_: f"{v_:.1f}", 0.6, 15)
ax.set_xticks(xv, ["PE"] + [str(i) for i in range(12)] + ["Head"]); ax.set_ylim(0, 47)
save(fig, "deit_effect")

# 12·13. ViT-Tiny AugReg 채널 41: 큰 패치 값이 생기는 블록과 그때의 정확도
# 수치는 이하형 실험(PR #37)의 집계표 results/augreg_mechanism/summary/ 에서 읽는다.
PR37 = RES + "augreg_mechanism/summary/"
tr = pd.read_csv(PR37 + "trajectory.csv").sort_values("block")
fig, ax = new(640, 420)
ax.plot(xb, tr.median_max_abs_patch, color=BLUE, linewidth=2.4, marker="s", markersize=7, label="패치 토큰 최대값")
ax.plot(xb, tr.median_abs_cls, color=BROWN, linewidth=2.4, marker="o", markersize=7, label="CLS 토큰 값")
ax.set_yscale("log"); ax.set_ylim(0.2, 4000)
ax.text(6, tr.median_max_abs_patch.iloc[6] * 0.48, f"{tr.median_max_abs_patch.iloc[6]:.1f}", ha="center", fontsize=15, fontweight="bold", color=BLUE)
ax.text(7, tr.median_max_abs_patch.iloc[7] * 1.45, f"{tr.median_max_abs_patch.iloc[7]:.0f}", ha="center", fontsize=15, fontweight="bold", color=BLUE)
ax.text(9, tr.median_abs_cls.iloc[9] * 1.6, f"{tr.median_abs_cls.iloc[9]:.1f}", ha="center", fontsize=15, fontweight="bold", color=BROWN)
ax.text(11, tr.median_abs_cls.iloc[11] * 0.42, f"{tr.median_abs_cls.iloc[11]:.1f}", ha="center", fontsize=15, fontweight="bold", color=BROWN)
ax.set_xticks(xb, [str(i) for i in xb]); ax.set_xlabel("블록", fontsize=16); ax.set_ylabel("채널 41 값의 크기(절댓값)", fontsize=16)
ax.legend(loc="upper left", fontsize=15)
save(fig, "aug41_val")

bs = pd.read_csv(PR37 + "block_sweep.csv")
sh = bs[bs["mode"] == "shared4"].sort_values("block"); sp = bs[bs["mode"] == "separate4"].sort_values("block")
fp41 = float(bs[bs["mode"] == "baseline"].top1_pct.iloc[0])
fig, ax = new(640, 420)
xq = list(range(6))
ax.bar([x - 0.2 for x in xq], sh.top1_pct, 0.38, color=PALE, label="범위 공유")
ax.bar([x + 0.2 for x in xq], sp.top1_pct, 0.38, color=BROWN, label="CLS 범위 분리")
for x_, v_ in zip(xq, sh.top1_pct):   # FP32 점선과 겹치지 않게 높은 막대는 값 표시를 막대 안쪽에 둔다
    hi = v_ > 65
    ax.text(x_ - 0.2, v_ - 2.5 if hi else v_ + 1.0, f"{v_:.1f}", ha="center", va="top" if hi else "bottom", fontsize=14, fontweight="bold", color=INK)
ax.axhline(fp41, color="#444", linestyle="--", linewidth=1.2); ax.text(5.45, fp41 + 1.6, f"FP32 {fp41:.2f}", ha="right", fontsize=13, color="#444")
ax.set_xticks(xq, [str(int(b)) for b in sh.block]); ax.set_xlabel("채널 41을 4비트로 양자화한 블록", fontsize=16); ax.set_ylabel("정확도 (%)", fontsize=16); ax.set_ylim(0, 100)
ax.legend(loc="upper center", fontsize=15, ncol=2, bbox_to_anchor=(0.5, 1.02))
save(fig, "aug41_acc")

# 개념도: 범위를 같이 쓸 때와 따로 쓸 때 CLS 토큰이 쓰는 눈금 (DeiT-Tiny 블록 9의 실제 보정 범위, 5비트)
rg = pd.read_csv(RES + "vit_models/summary/ranges.csv")
c9 = rg[(rg.model == "deit_tiny") & (rg.calib_seed == 0) & (rg.unit == "block9")].iloc[0]
lo, hi = min(c9.patch_min, c9.cls_min), max(c9.patch_max, c9.cls_max)
fig, ax = new(1280, 400)
ax.grid(False); ax.set_yticks([]); ax.spines["bottom"].set_visible(False)
rows = [(2.0, "값의 범위"), (1.0, "범위 공유(32눈금)"), (0.0, "CLS 범위 분리(32눈금)")]
ax.barh(2.12, c9.patch_max - c9.patch_min, 0.2, left=c9.patch_min, color=PALE)
ax.barh(1.88, c9.cls_max - c9.cls_min, 0.2, left=c9.cls_min, color=BROWN)
ax.text(c9.patch_max + 0.5, 2.12, f"패치 토큰 196개  {c9.patch_min:.1f} ~ {c9.patch_max:.1f}", va="center", fontsize=15, color=BLUE)
ax.text(c9.cls_max + 0.5, 1.88, f"CLS 토큰 1개  {c9.cls_min:.1f} ~ {c9.cls_max:.1f}", va="center", fontsize=15, color=BROWN)
step = (hi - lo) / 31
for k in range(32):   # 공유: 전체 범위를 32눈금으로
    v = lo + k * step
    inside = c9.cls_min - step / 2 <= v <= c9.cls_max + step / 2
    ax.plot([v, v], [0.86, 1.14], color=BROWN if inside else "#9AA3B2", linewidth=2.6 if inside else 1.2)
n_in = sum(c9.cls_min - step / 2 <= lo + k * step <= c9.cls_max + step / 2 for k in range(32))
ax.text(c9.patch_max + 0.5, 1.0, f"CLS 토큰이 쓰는 눈금 {c9.levels_cls:.0f}칸(간격 {step:.2f})", va="center", fontsize=15, color=INK)
step2 = (max(c9.cls_max, 0) - min(c9.cls_min, 0)) / 31
for k in range(32):   # 분리: CLS 범위만 32눈금으로
    v = min(c9.cls_min, 0) + k * step2
    ax.plot([v, v], [-0.14, 0.14], color=BROWN, linewidth=1.4)
ax.text(c9.patch_max + 0.5, 0.0, f"CLS 토큰이 쓰는 눈금 31칸(간격 {step2:.2f})", va="center", fontsize=15, color=INK)
for y, name in rows:
    ax.text(lo - 1.2, y, name, ha="right", va="center", fontsize=16, fontweight="bold", color=INK)
    ax.plot([lo, hi], [y, y], color="#C8CDD6", linewidth=0.8, zorder=0)
ax.set_xlim(lo - 13.5, hi + 21); ax.set_ylim(-0.55, 2.5); ax.set_xticks([])
save(fig, "concept")

# 오차 방향 분석 (ResNet-18, 보정 seed 0·1 평균): 가중치 오차와 활성값 오차의 무작위 방향 대비 배수 / 채널 평균 이동 성분의 비중
ed = pd.read_csv(RES + "error_direction/summary/units.csv").groupby(["bit", "unit_idx", "case"], as_index=False).mean(numeric_only=True)
fig, ax = new(640, 420)
xs = list(range(9))
wv = ed[(ed.bit == 8) & (ed.case == "w")].sort_values("unit_idx")["align"]
av = ed[(ed.bit == 8) & (ed.case == "a")].sort_values("unit_idx")["align"]
ax.bar([x - 0.2 for x in xs], wv, 0.38, color=BLUE, label="가중치만 양자화")
ax.bar([x + 0.2 for x in xs], av, 0.38, color=BROWN, label="활성값만 양자화")
labels(ax, [x - 0.2 for x in xs], list(wv), lambda v: f"{v:.1f}", 0.2, 12)
ax.axhline(1, color="#666", linestyle="--", linewidth=1)
ax.set_xticks(xs, UNITS[:9], fontsize=13); ax.set_ylim(0, 18.5); ax.set_ylabel("무작위 방향 대비 배수", fontsize=15)
ax.legend(loc="upper left", fontsize=14)
save(fig, "dir_align")
fig, ax = new(640, 420)
e4 = ed[(ed.bit == 4) & (ed.case == "wa")].sort_values("unit_idx")
ax.bar([x - 0.2 for x in xs], e4.dc_share * 100, 0.38, color=PALE, label="오차 에너지 중 비중")
ax.bar([x + 0.2 for x in xs], e4.lin_dc_share.clip(upper=1) * 100, 0.38, color=BROWN, label="출력 오차 중 비중")
labels(ax, [x + 0.2 for x in xs], list(e4.lin_dc_share.clip(upper=1) * 100), lambda v: f"{v:.0f}", 1.5, 12, BROWN)
ax.set_xticks(xs, UNITS[:9], fontsize=13); ax.set_ylim(0, 118); ax.set_ylabel("채널 평균 이동 성분 (%)", fontsize=15)
ax.legend(loc="upper left", fontsize=14)
save(fig, "dir_dc")

# 두 번째 CNN (MobileNetV3-Small, 채널별 활성값 범위, W6A6): 증폭률 실측과 Jacobian 예측
mj = pd.read_csv(RES + "cnn_second/summary/jacobian_channel.csv")
mj = mj[mj.bit == 6].sort_values("unit_idx")
fig, ax = new(1280, 430)
xm = list(range(len(mj)))
ax.bar([x - 0.27 for x in xm], mj.amp_actual, 0.26, color=BLUE, label="실제 측정")
ax.bar(xm, mj.amp_linear, 0.26, color=PALE, label="Jacobian × 실제 오차")
ax.bar([x + 0.27 for x in xm[1:]], mj.amp_random.iloc[1:], 0.26, color=BROWN, label="Jacobian × 무작위 방향")
for x_, v_ in zip(xm, mj.amp_actual):
    ax.text(x_ - (0.42 if x_ == 0 else 0.27), v_ * 1.12, f"{v_:.2f}", ha="right" if x_ == 0 else "center", va="bottom", fontsize=13, fontweight="bold", color=INK)
ax.axhline(1, color="#666", linestyle="--", linewidth=1)
ax.set_yscale("log"); ax.set_ylim(0.05, 60)
ax.set_xticks(xm, ["stem"] + [str(i) for i in range(1, 12)] + ["last"]); ax.legend(loc="upper right", fontsize=16)
save(fig, "mbv3")

# 측정 지표의 관계 (보고서 그림 1). CSV를 읽지 않고 정의만 그리는 흐름도다.
# 한 단위만 양자화하고 나머지는 FP32로 둔 상태에서, 그 단위 출력의 오차 δ가 뒤쪽 계산 g를 지나
# 최종 출력 z에서 얼마나 커지는지를 재는 것이 증폭률이라는 걸 한눈에 보이게 하려고 넣었다.
# tight_layout을 쓰면 상자 위치가 틀어져서 save()를 안 쓰고 여백을 직접 잡는다.
with plt.rc_context({"font.size": 15, "mathtext.fontset": "dejavusans", "axes.grid": False}):
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.set_xlim(0, 160); ax.set_ylim(0, 51); ax.axis("off")

    def box(x, w, text, fill="white", edge=GRAY, color=INK, bold=False):
        ax.add_patch(Rectangle((x, 36), w, 12, facecolor=fill, edgecolor=edge, linewidth=1.3))
        ax.text(x + w / 2, 42, text, ha="center", va="center", color=color, fontsize=14, fontweight="bold" if bold else "normal")

    def arrow(x0, x1, color=GRAY):
        ax.annotate("", xy=(x1, 42), xytext=(x0, 42), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4, shrinkA=0, shrinkB=0))

    # 위쪽: 계산 흐름. 양자화하는 단위만 색을 넣고, 오차가 실려 나가는 화살표는 갈색
    box(2, 16, "입력"); arrow(18, 24)
    box(24, 24, "앞 단위(FP32)"); arrow(48, 54)
    box(54, 26, "해당 단위(양자화)", fill="#DCE4F2", edge=BLUE, color=BLUE, bold=True); arrow(80, 100, color=BROWN)
    ax.text(90, 45.5, r"$h+\delta$", ha="center", va="bottom", color=BROWN, fontsize=15)
    box(100, 30, r"이후의 FP32 계산  $g$"); arrow(130, 136)
    box(136, 22, r"최종 출력  $z$")
    # 아래쪽: 각 위치에서 재는 지표 (선 위치 x, 이름, 식을 놓을 x, 식, 색)
    for x, name, fx, formula, color in [(90, "자체 오차", 90, r"$\|\delta\|^2 \div \|h\|^2$", BROWN),
                                        (110, "1차 근사", 110, r"$J\delta,\ \ J=\partial g/\partial h$", GRAY),
                                        (147, "최종 출력 오차", 139, r"$\|g(h+\delta)-g(h)\|^2 \div \|z\|^2$", BLUE)]:
        ax.plot([x, x], [35, 29], color=color, lw=1.2)
        ax.text(x, 27.5, name, ha="center", va="top", color=color, fontsize=13.5, fontweight="bold")
        ax.text(fx, 22.2, formula, ha="center", va="top", color=INK, fontsize=14)
    ax.text(40, 27.5, "측정 조건", ha="center", va="top", color=INK, fontsize=13.5, fontweight="bold")
    ax.text(40, 22.2, "해당 단위만 양자화하고\n나머지는 FP32로 유지", ha="center", va="top", color="#444", fontsize=11.5, linespacing=1.4)
    ax.plot([2, 158], [14.5, 14.5], color=GRAY, lw=0.8)
    ax.text(80, 11.5, "증폭률 = 최종 출력 오차 ÷ 자체 오차", ha="center", va="top", color=INK, fontsize=15, fontweight="bold")
    ax.text(80, 5.6, r"$\delta$에 실제 양자화 오차를 넣으면 증폭률의 예측,  무작위 방향을 넣으면 모델 고유의 이득,  CLS·패치 토큰 몫만 넣으면 토큰 종류별 이득",
            ha="center", va="top", color="#444", fontsize=11.5)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    fig.savefig(f"{OUT}/method.png")
    plt.close(fig)
    MADE.append("method")

print(MADE)
