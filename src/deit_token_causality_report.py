"""Aggregate completed DeiT experiments without rerunning inference."""
from __future__ import annotations

import argparse
from itertools import combinations
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .deit_token_causality_summary import paired_interval
from .exp_imagenet import ROOT


def read_runs(root):
    rows, paths = [], []
    for path in sorted(root.rglob("run.json")):
        meta = json.loads(path.read_text(encoding="utf-8"))
        summary = path.with_name("summary.csv")
        if not summary.is_file():
            continue
        table = pd.read_csv(summary)
        calibration = "minmax"
        if meta.get("cls_minmax_only"):
            calibration = "cls_minmax"
        elif meta.get("activation_percentile") is not None:
            prefix = "patch_" if meta.get("patch_percentile_only") else ""
            calibration = f"{prefix}p{meta['activation_percentile']:g}"
        table = table.assign(
            job=path.parent.name, model=meta["model"], bit=meta["bit"], split=meta["split"],
            seed=meta["calib_seed"], images=meta["images"], image_offset=meta.get("image_offset", 0),
            matched_norm=meta.get("matched_norm"), rounding=meta.get("rounding", "round"),
            source_quant=meta.get("source_quantization", "wa"), calibration=calibration,
        )
        rows.append(table)
        paths.append((path.parent, meta))
    return pd.concat(rows, ignore_index=True), paths


def attention_table(paths):
    rows = []
    for job, meta in paths:
        if not (meta.get("attention_repair_blocks") or meta.get("attention_repair_groups")):
            continue
        source_rows = pd.read_csv(job / "per_image.csv")
        image_key = "image_index" if "image_index" in source_rows else "rank_index"
        for source, group in source_rows.groupby("source", sort=False):
            source_nmse = group.pivot(index=image_key, columns="condition", values="logit_nmse")
            base = "patch_only" if "patch_only" in source_nmse else "both"
            for name in source_nmse.columns:
                if not name.startswith("patch_only_clean_"):
                    continue
                delta = (source_nmse[base] - source_nmse[name]).to_numpy()
                low, high = paired_interval(delta)
                before, after = (float(source_nmse[k].mean()) for k in (base, name))
                rows.append({
                    "job": job.name, "model": meta["model"], "bit": meta["bit"], "seed": meta["calib_seed"],
                    "rounding": meta.get("rounding", "round"), "split": meta["split"], "images": meta["images"],
                    "image_offset": meta.get("image_offset", 0), "source": source, "repair": name,
                    "before": before, "after": after, "nmse_reduction": float(delta.mean()),
                    "bootstrap_lo": low, "bootstrap_hi": high,
                    "repair_kv_energy": (float(group.loc[group.condition.eq(name), "repair_kv_energy"].mean())
                                         if "repair_kv_energy" in group else np.nan),
                })
    return pd.DataFrame(rows)


def paired_routing(paths):
    rows = []
    for job, meta in paths:
        factorial = {"kv", "cls", "cls_kv"}.issubset(meta.get("attention_repair_modes", ()))
        matched = meta.get("attention_matches_repair_energy", False)
        if not (factorial or matched):
            continue
        data = pd.read_csv(job / "per_image.csv")
        for source, group in data.groupby("source", sort=False):
            scores = group.pivot(index="image_index", columns="condition", values="logit_nmse")
            correct = group.pivot(index="image_index", columns="condition", values="accuracy").astype(float)
            contrasts = []
            if factorial:
                baseline = "both" if source == "patch_embed" else "patch_only"
                base, base_accuracy = scores[baseline], correct[baseline]
                for block in meta["attention_repair_blocks"]:
                    template = f"patch_only_clean_{{}}_block{block}"
                    keys = [template.format(mode) for mode in ("cls", "kv", "cls_kv")]
                    if not set(keys).issubset(scores.columns):
                        continue
                    cls, kv, joint = (scores[key] for key in keys)
                    cls_accuracy, kv_accuracy, joint_accuracy = (correct[key] for key in keys)
                    contrasts.extend([
                        (f"block{block}", "restore_cls", base - cls, cls_accuracy - base_accuracy),
                        (f"block{block}", "restore_patch_kv", base - kv, kv_accuracy - base_accuracy),
                        (f"block{block}", "restore_both", base - joint, joint_accuracy - base_accuracy),
                        (f"block{block}", "extra_gain_of_joint", cls + kv - joint - base,
                         joint_accuracy + base_accuracy - cls_accuracy - kv_accuracy),
                    ])
            if matched:
                for name in scores:
                    match = re.fullmatch(r"patch_only_clean_(k|v|kv)_(block\d+)_random(\d+)_matched", name)
                    if match is None:
                        continue
                    mode, block, patches = match.groups()
                    for method in ("high", "low", "energy", "observed_high"):
                        alternative = f"patch_only_clean_{mode}_{block}_{method}{patches}_matched"
                        if alternative in scores:
                            contrasts.append((f"{block}_{mode}_{patches}", f"{method}_vs_random",
                                              scores[name] - scores[alternative], correct[alternative] - correct[name]))
            if matched and meta.get("attention_per_head_repairs"):
                for block in meta["attention_repair_blocks"]:
                    key = re.compile(rf"patch_only_clean_kv_block{block}_(head\d+)_matched")
                    heads = {key.fullmatch(name)[1]: name for name in scores if key.fullmatch(name)}
                    for a, b in combinations(sorted(heads), 2):
                        first, second = heads[a], heads[b]
                        contrasts.append((f"block{block}", f"{b}_vs_{a}",
                                          scores[first] - scores[second], correct[second] - correct[first]))
            for target, comparison, change, accuracy in contrasts:
                low, high = paired_interval(change.to_numpy())
                pp = 100.0 * accuracy
                low_pp, high_pp = paired_interval(pp.to_numpy())
                rows.append({"job": job.name, "model": meta["model"], "bit": meta["bit"],
                             "seed": meta["calib_seed"], "rounding": meta.get("rounding", "round"), "split": meta["split"],
                             "images": len(change), "image_offset": meta.get("image_offset", 0),
                             "source": source, "target": target, "comparison": comparison,
                             "nmse_gain": change.mean(), "bootstrap_lo": low, "bootstrap_hi": high,
                             "top1_gain_pp": pp.mean(), "bootstrap_lo_pp": low_pp, "bootstrap_hi_pp": high_pp})
    return pd.DataFrame(rows)


def matched_checkpoint_attention(root):
    suite = root / "suite"
    folders = {
        "DeiT-Tiny": suite / "attention_heldout_w5a5_s0",
        "DeiT-Small": root / "extended" / "general_deit_small_attention_heldout_w5a5_s0",
        "ViT-Tiny AugReg": suite / "general_vit_tiny_attention_w5a5_s0",
        "DeiT III Small": suite / "general_deit3_small_attention_w5a5_s0",
    }
    conditions = {
        "patch_only": "patch_only", "block4_kv": "patch_only_clean_kv_block4",
        "block11_kv": "patch_only_clean_kv_block11", "late_kv": "patch_only_clean_kv_late",
    }
    factorials = {
        "DeiT-Tiny": suite / "cls_kv_factorial_deit_tiny_w5a5_s0",
        "DeiT-Small": suite / "cls_kv_factorial_deit_small_w5a5_s0",
        "ViT-Tiny AugReg": root / "extended" / "cls_kv_factorial_vit_tiny_w5a5_s0",
        "DeiT III Small": root / "extended" / "cls_kv_factorial_deit3_small_w5a5_s0",
    }
    factorial_conditions = {"block11_cls": "patch_only_clean_cls_block11",
                            "block11_cls_kv": "patch_only_clean_cls_kv_block11"}
    rows = []
    for model, folder in folders.items():
        if not folder.joinpath("run.json").is_file():
            continue
        samples = same_image_samples(folder)
        key = "image_index" if "image_index" in samples else "rank_index"
        samples = samples[samples.source.eq("block0") & samples.condition.isin(conditions.values())]
        nmse = samples.pivot(index=key, columns="condition", values="logit_nmse")
        if len(nmse) != 1000 or not set(conditions.values()).issubset(nmse) or nmse.isna().any().any():
            continue
        means = {name: nmse[column].mean() for name, column in conditions.items()}
        means.update(dict.fromkeys(factorial_conditions, np.nan))
        factorial = factorials[model]
        if factorial.joinpath("run.json").is_file():
            extra = same_image_samples(factorial)
            extra = extra[extra.source.eq("block0")]
            for name, condition in factorial_conditions.items():
                values = extra.loc[extra.condition.eq(condition), "logit_nmse"]
                if len(values) == len(nmse):
                    means[name] = values.mean()
        change = (nmse[conditions["patch_only"]] - nmse[conditions["late_kv"]]).to_numpy()
        low, high = paired_interval(change)
        correct = samples.pivot(index=key, columns="condition", values="accuracy")
        shift = 100.0 * (correct[conditions["late_kv"]].astype(float) - correct[conditions["patch_only"]])
        rows.append({"model": model, "images": len(nmse), **means,
                     "late_nmse_reduction": change.mean(), "late_nmse_reduction_lo": low, "late_nmse_reduction_hi": high,
                     "late_top1_gain_pp": shift.mean()})
    return pd.DataFrame(rows)


def representation_stages(paths):
    columns = ["input_l2", "final_cls_l2", "post_norm_cls_l2", "logit_delta_l2"]
    frames = []
    for job, meta in paths:
        if len(meta.get("sources", ())) != 13:
            continue
        data = pd.read_csv(job / "per_image.csv")
        if not set(columns).issubset(data):
            continue
        groups = ["source", "condition"]
        data = data[data.condition.isin(("both", "cls_only", "patch_only"))].copy()
        data[columns] = data[columns].pow(2)
        rms = data.groupby(groups, sort=False)[columns].mean().pow(0.5).reset_index()
        start, cls, normalized, logits = (rms[column].replace(0, np.nan) for column in columns)
        rms["encoder_gain"] = rms["final_cls_l2"] / start
        rms["norm_gain"] = rms["post_norm_cls_l2"] / cls
        rms["classifier_gain"] = logits / normalized
        frames.append(rms.assign(job=job.name, model=meta["model"], bit=meta["bit"], seed=meta["calib_seed"],
                                 rounding=meta.get("rounding", "round"), split=meta["split"], images=meta["images"]))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def logit_component_table(paths):
    rows = []
    energy_keys = ("logit_offset_energy", "logit_scale_energy", "logit_affine_residual_energy")
    for job, meta in paths:
        if not meta.get("logit_error_components"):
            continue
        data = pd.read_csv(job / "per_image.csv")
        for (source, condition), group in data.groupby(["source", "condition"], sort=False):
            energy = group[list(energy_keys)]
            total = energy.sum(axis=1)
            fractions = energy.sum() / (total.sum() or np.nan)
            residual_fraction = energy["logit_affine_residual_energy"].div(total.replace(0, np.nan)).fillna(0.0)
            old_correct = group["ref_accuracy"]
            gained = group["accuracy"] & ~old_correct
            lost = old_correct & ~group["accuracy"]
            cut = group.loc[old_correct, "reference_margin"].median()
            nearer = old_correct & group["reference_margin"].le(cut)
            farther = old_correct & ~nearer
            replacement = {}
            if "source_cls_zero_fraction" in group and group.source_cls_zero_fraction.notna().any():
                zeros = group.source_cls_zero_fraction
                replacement.update({
                    "mean_source_cls_zero_pct": 100.0 * zeros.mean(),
                    "all_zero_source_cls_pct": 100.0 * zeros.eq(1).mean(),
                    "median_source_cls_norm_ratio": group.source_cls_norm_ratio.median(),
                })
            for part in ("scale_restored", "residual_removed"):
                key = f"logit_{part}_correct"
                if key in group:
                    change = 100.0 * (group[key].astype(float) - group["accuracy"])
                    low, high = paired_interval(change.to_numpy())
                    replacement.update({f"{part}_gain_pp": change.mean(), f"{part}_lo_pp": low, f"{part}_hi_pp": high})
            rows.append({
                "job": job.name, "model": meta["model"], "bit": meta["bit"], "seed": meta["calib_seed"],
                "split": meta["split"], "images": len(group), "source": source, "condition": condition,
                "source_quant": meta.get("source_quantization", "wa"),
                "cls_independent_range": meta.get("cls_minmax_only", False),
                "logit_nmse": group["logit_nmse"].mean(),
                "offset_energy_fraction": fractions[energy_keys[0]],
                "scale_energy_fraction": fractions[energy_keys[1]],
                "residual_energy_fraction": fractions[energy_keys[2]],
                "residual_nmse": (residual_fraction * group["logit_nmse"]).mean(),
                "median_projected_scale": group["logit_scale"].median(),
                "nonpositive_scale_pct": 100.0 * group["logit_scale"].le(0).mean(),
                "accuracy_drop_pp": 100.0 * (lost.mean() - gained.mean()),
                "lost_correct": int(lost.sum()), "gained_correct": int(gained.sum()),
                "median_reference_margin_lost": group.loc[lost, "reference_margin"].median() if lost.any() else np.nan,
                "reference_margin_cut": cut,
                "nearer_reference_correct": int(nearer.sum()),
                "farther_reference_correct": int(farther.sum()),
                "nearer_loss_pct": 100.0 * lost[nearer].mean(),
                "farther_loss_pct": 100.0 * lost[farther].mean(),
                **replacement,
            })
    return pd.DataFrame(rows)


def paired_cls_minmax(paths):
    rows = []
    keys = ["source", "condition", "image_index"]
    measured = ["accuracy", "logit_nmse", "logit_scale"]
    for job, meta in paths:
        if not meta.get("cls_minmax_only") or not meta.get("logit_error_components"):
            continue
        bit, seed, model = meta["bit"], meta["calib_seed"], meta["model"]
        base = job.with_name(f"logit_affine_probe_{model}_w{bit}a{bit}_s{seed}")
        if not (base / "run.json").is_file():
            continue
        before = pd.read_csv(base / "per_image.csv", usecols=keys + measured)
        after = pd.read_csv(job / "per_image.csv", usecols=keys + measured)
        data = before.merge(after, on=keys, suffixes=("_shared", "_cls"), validate="one_to_one")
        if len(data) != len(before) or len(data) != len(after):
            continue
        for (source, condition), group in data.groupby(keys[:2], sort=False):
            change = 100.0 * (group.accuracy_cls.astype(float) - group.accuracy_shared)
            low, high = paired_interval(change.to_numpy())
            rows.append({
                "model": model, "bit": bit, "seed": seed, "split": meta["split"], "images": len(group),
                "image_offset": meta.get("image_offset", 0), "source": source, "condition": condition,
                "shared_top1_pct": 100.0 * group.accuracy_shared.mean(),
                "cls_minmax_top1_pct": 100.0 * group.accuracy_cls.mean(),
                "gain_pp": change.mean(), "bootstrap_lo_pp": low, "bootstrap_hi_pp": high,
                "shared_nmse": group.logit_nmse_shared.mean(), "cls_minmax_nmse": group.logit_nmse_cls.mean(),
                "shared_scale_median": group.logit_scale_shared.median(), "cls_minmax_scale_median": group.logit_scale_cls.median(),
            })
    return pd.DataFrame(rows)


def paired_allocation(root):
    rows = []
    files = [*(root / "allocation").glob("*_predictions.npz"), *(root / "suite").glob("allocation_*/*_predictions.npz")]
    for path in sorted(files):
        with np.load(path) as content:
            if "uniform" not in content:
                continue
            labels = content["labels"]
            for a, b in (("late_cls8", "early_cls8"), ("late_cls8", "late_patch8"),
                         ("late_cls8", "uniform"), ("all_cls8", "late_cls8")):
                if a not in content or b not in content:
                    continue
                score_a, score_b = content[a] == labels, content[b] == labels
                change = 100.0 * (score_a.astype(float) - score_b)
                low, high = paired_interval(change)
                rows.append({
                    "run": path.stem, "images": len(change), "a": a, "b": b,
                    "gain_pp": change.mean(), "bootstrap_lo_pp": low, "bootstrap_hi_pp": high,
                    "fixed": int((score_a & ~score_b).sum()), "lost": int((~score_a & score_b).sum()),
                })
    return pd.DataFrame(rows)


def paired_small_policies(root):
    comparisons = (
        ("weights_only_all", "uniform"),
        ("activations_only_all", "uniform"),
        ("restore_acts_middle_late", "restore_acts_middle"),
        ("restore_acts_middle_late", "restore_acts_late"),
        ("middle45_patch", "middle45_shared"),
        ("middle45_patch_late_cls8", "late_cls8"),
        ("group_cls_minmax_all", "uniform"),
        ("group_patch_minmax_all", "uniform"),
        ("group_minmax_all", "uniform"),
        ("group_cls_minmax_late", "late_cls8"),
        ("group_minmax_all", "all_cls8"),
        ("quantized_input_minmax_pass1", "uniform"),
        ("quantized_input_minmax_pass3", "uniform"),
        ("act6_early", "uniform"),
        ("act6_middle", "uniform"),
        ("act6_late", "uniform"),
        ("act6_middle_late", "uniform"),
        ("act6_all", "uniform"),
        ("act6_all", "weight6_act5_all"),
        ("act7_all", "uniform"),
        ("act8_all", "uniform"),
        ("act8_all", "act7_all"),
        ("all_blocks_percentile_shared", "uniform"),
        ("all_blocks_percentile_patch", "uniform"),
        ("patch_group_percentile_all", "uniform"),
        ("cls_minmax_patch_percentile_all", "group_cls_minmax_all"),
        ("cls_minmax_patch_percentile_all", "patch_group_percentile_all"),
        ("cls_minmax_patch_percentile_middle_late", "uniform"),
        ("cls_all_patch_percentile_middle_late", "group_cls_minmax_all"),
    )
    rows = []
    for file in sorted(root.rglob("policy_predictions.npz")):
        marker = file.with_name("run.json")
        if not marker.is_file():
            continue
        meta = json.loads(marker.read_text(encoding="utf-8"))
        with np.load(file) as data:
            labels = data["labels"]
            cases = list(comparisons)
            start_block = meta.get("combined_range_start_block")
            if start_block is not None:
                name = f"cls_minmax_patch_percentile_from_block{start_block}"
                cases.extend(((name, "uniform"), (name, "cls_minmax_patch_percentile_all")))
            if meta.get("mixed_activation_bits"):
                lower, higher = meta["mixed_activation_bits"]
                for name in data:
                    if name.startswith(f"act{higher}_") and name.endswith(f"_else{lower}"):
                        cases.extend(((name, f"act{lower}_all"), (name, f"act{higher}_all")))
                        reference = f"act{higher}_middle_late_else{lower}"
                        if (meta.get("mixed_block_ablation") or meta.get("mixed_layout")) and name != reference:
                            cases.append((name, reference))
            for a, b in cases:
                if a not in data or b not in data:
                    continue
                a_correct, b_correct = data[a] == labels, data[b] == labels
                change = 100.0 * (a_correct.astype(float) - b_correct)
                low, high = paired_interval(change)
                rows.append({"job": file.parent.name, "model": meta["model"], "bit": meta["bit"], "seed": meta["calib_seed"],
                             "split": meta["split"], "images": len(labels), "image_offset": meta.get("image_offset", 0),
                             "a": a, "b": b,
                             "gain_pp": change.mean(), "bootstrap_lo_pp": low, "bootstrap_hi_pp": high,
                             "fixed": int((a_correct & ~b_correct).sum()),
                             "lost": int((~a_correct & b_correct).sum())})
    return pd.DataFrame(rows)


def combined_range_effects(root):
    keys = ("uniform", "group_cls_minmax_all", "patch_group_percentile_all", "cls_minmax_patch_percentile_all")
    rows = []
    for file in sorted(root.rglob("policy_predictions.npz")):
        marker = file.with_name("run.json")
        if not marker.is_file():
            continue
        meta = json.loads(marker.read_text(encoding="utf-8"))
        if not meta.get("combined_range_study"):
            continue
        with np.load(file) as data:
            if not all(key in data for key in keys):
                continue
            labels = data["labels"]
            shared, cls, patch, joint = (data[key] == labels for key in keys)
            interaction = 100.0 * (joint.astype(float) + shared - cls - patch)
            low, high = paired_interval(interaction)
            both_incorrect = ~cls & ~patch
            rows.append({
                "job": file.parent.name, "model": meta["model"], "bit": meta["bit"],
                "seed": meta["calib_seed"], "split": meta["split"],
                "images": len(labels), "image_offset": meta.get("image_offset", 0),
                "rounding": meta.get("rounding", "round"), "fp32_top1_pct": 100.0 * (data["fp32"] == labels).mean(),
                "shared_top1_pct": 100.0 * shared.mean(), "cls_only_top1_pct": 100.0 * cls.mean(),
                "patch_only_top1_pct": 100.0 * patch.mean(), "joint_top1_pct": 100.0 * joint.mean(),
                "joint_gain_above_sum_pp": interaction.mean(), "bootstrap_lo_pp": low, "bootstrap_hi_pp": high,
                "both_single_policies_incorrect": int(both_incorrect.sum()),
                "joint_correct_among_both_single_incorrect": int((both_incorrect & joint).sum()),
            })
    return pd.DataFrame(rows)


def matched_range_checkpoints(root):
    extended = root / "extended"
    cases = {
        "DeiT-Small": extended / "small_combined_ranges_holdout8000_s0",
        "DeiT-Tiny": extended / "checkpoint_full_range_deit_tiny_w6a6_s0",
        "ViT-Tiny AugReg": extended / "checkpoint_full_range_vit_tiny_w6a6_s0",
        "DeiT III Small": extended / "checkpoint_full_range_deit3_small_w6a6_s0",
    }
    conditions = {
        "fp32": "fp32", "shared": "uniform", "cls_only": "group_cls_minmax_all",
        "patch_only": "patch_group_percentile_all", "combined": "cls_minmax_patch_percentile_all",
    }
    rows = []
    shared_labels = None
    for model, folder in cases.items():
        marker = folder / "run.json"
        if not marker.is_file():
            continue
        meta = json.loads(marker.read_text(encoding="utf-8"))
        if meta.get("image_offset") != 2000 or meta["split"] != "test" or meta["calib_seed"] != 0:
            continue
        with np.load(folder / "policy_predictions.npz") as data:
            labels = data["labels"][:2000]
            if shared_labels is None:
                shared_labels = labels
            if len(labels) != 2000 or not np.array_equal(labels, shared_labels):
                continue
            correct = {name: data[key][:2000] == labels for name, key in conditions.items()}
            improvement = 100.0 * (correct["combined"].astype(float) - correct["shared"])
            low, high = paired_interval(improvement)
            rows.append({"model": model, **{name: 100.0 * values.mean() for name, values in correct.items()},
                         "gain_pp": improvement.mean(), "bootstrap_lo_pp": low, "bootstrap_hi_pp": high})
    return pd.DataFrame(rows)


def combined_range_figure(results, out):
    import matplotlib.pyplot as plt

    larger_test = results[results.job.str.startswith("small_combined_ranges_holdout8000_")].sort_values("seed")
    if larger_test.empty:
        return False
    labels = ("Shared min–max", "Separate CLS range", "Patch percentile", "Both calibrations")
    columns = ["shared_top1_pct", "cls_only_top1_pct", "patch_only_top1_pct", "joint_top1_pct"]
    positions = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8.0, 4.1), layout="constrained")
    bar_width = .65 / len(larger_test)
    for index, row in enumerate(larger_test.to_dict("records")):
        shift = (index - (len(larger_test) - 1) / 2.0) * bar_width
        bars = ax.bar(positions + shift, [row[column] for column in columns], width=bar_width,
                      label=f"Calibration seed {row['seed']}", color=("#336b91", "#bd6848")[index % 2])
        values = [row[column] for column in columns]
        ax.bar_label(bars, labels=[*(f"{value:.2f}" for value in values[:-1]), ""], fontsize=8, padding=3)
        final_bar = bars[-1]
        ax.text(final_bar.get_x() + final_bar.get_width() / 2, values[-1] - 2.0, f"{values[-1]:.2f}",
                color="white", fontsize=8, ha="center", va="top")
    fp32 = larger_test.fp32_top1_pct.iloc[0]
    ax.axhline(fp32, color="#444444", linestyle="--", linewidth=1.1, label=f"FP32 {fp32:.2f}%")
    ax.set_xticks(positions, labels)
    ax.set_ylabel("ImageNet Top-1 accuracy (%)")
    ax.set_title("DeiT-Small at W6A6, 8,000-image holdout")
    ax.set_ylim(0, 94)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.22)
    ax.legend(frameon=False, loc="upper left", ncol=3, fontsize=8)
    fig.savefig(out / "fig_small_w6a6_range_holdout.png", dpi=180)
    plt.close(fig)
    return True


def joint_small_failures(root):
    comparisons = (
        ("quantize_early_middle", ("quantize_early", "quantize_middle")),
        ("quantize_encoder", ("quantize_early", "quantize_middle", "quantize_late")),
    )
    rows = []
    for file in sorted(root.rglob("policy_predictions.npz")):
        marker = file.with_name("run.json")
        if not marker.is_file():
            continue
        meta = json.loads(marker.read_text(encoding="utf-8"))
        if not meta.get("scope_study"):
            continue
        with np.load(file) as data:
            labels = data["labels"]
            fp32_correct = data["fp32"] == labels
            for joint, individual in comparisons:
                if not all(name in data for name in (joint, *individual)):
                    continue
                eligible = fp32_correct.copy()
                for name in individual:
                    eligible &= data[name] == labels
                cases = int(eligible.sum())
                lost = (data[joint][eligible] != labels[eligible]).astype(float)
                low, high = paired_interval(100.0 * lost) if cases else (np.nan, np.nan)
                rows.append({
                    "job": file.parent.name, "model": meta["model"], "bit": meta["bit"],
                "seed": meta["calib_seed"], "split": meta["split"],
                    "images": len(labels), "joint": joint, "all_individually_correct": cases,
                    "failed_only_when_joint": int(lost.sum()), "failure_pct_among_individually_correct": 100.0 * lost.mean() if cases else np.nan,
                    "bootstrap_lo_pct": low, "bootstrap_hi_pct": high,
                })
    return pd.DataFrame(rows)


def mechanism_extras(paths, filename):
    rows = []
    for job, meta in paths:
        path = job / filename
        if path.is_file():
            rows.append(pd.read_csv(path).assign(job=job.name, model=meta["model"],
                                               bit=meta["bit"], seed=meta["calib_seed"], split=meta["split"]))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

def fmt_table(frame, fields, names):
    lines = ["| " + " | ".join(names) + " |", "| " + " | ".join("---" for _ in names) + " |"]
    for record in frame.to_dict("records"):
        values = [record[x] for x in fields]
        display = [f"{value:.4f}" if isinstance(value, float) else str(value) for value in values]
        lines.append("| " + " | ".join(display) + " |")
    return lines


def depth_figure(sweeps, out):
    from .deit_token_causality_summary import COLORS, LABELS
    import matplotlib.pyplot as plt
    if sweeps.empty:
        return False
    bits = sorted(sweeps.bit.unique())
    fig, axes = plt.subplots(1, len(bits), figsize=(5.8 * len(bits), 4.1), squeeze=False, layout="constrained", sharey=True)
    sources = ["patch_embed", *(f"block{i}" for i in range(12))]
    marks = np.arange(len(sources))
    for bit, ax in zip(bits, axes[0]):
        subset = sweeps[sweeps.bit == bit]
        counts = subset.seed.nunique()
        for condition in ("both", "patch_only", "cls_only"):
            part = subset.groupby("source")[condition].agg(["mean", "min", "max"]).reindex(sources)
            ax.plot(marks, part["mean"], marker="o", markersize=3, linewidth=1.7,
                    color=COLORS[condition], label=LABELS[condition])
            if counts > 1:
                ax.fill_between(marks, part["min"].to_numpy(float), part["max"].to_numpy(float),
                                color=COLORS[condition], alpha=0.12, linewidth=0)
        ax.set(title=f"W{bit}A{bit}, {counts} calibration set" + ("s" if counts > 1 else ""),
               xticks=marks, xticklabels=["Embed", *map(str, range(12))], xlabel="Block where error begins")
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0, 0].set_ylabel("Final logit NMSE")
    axes[0, -1].legend(frameon=False)
    fig.suptitle("DeiT-Tiny: contribution by token and source block")
    fig.savefig(out / "fig_deit_depth_sweeps.png", dpi=200)
    plt.close(fig)
    return True


def same_image_samples(path, n=1000):
    samples = pd.read_csv(path / "per_image.csv")
    key = "image_index" if "image_index" in samples else "rank_index"
    return samples.loc[samples[key].lt(n)]


def model_comparison_figure(root, out):
    from .deit_token_causality_summary import COLORS, LABELS
    import matplotlib.pyplot as plt
    root = root / "suite"
    paths = (root / "layer_sweep_w5a5_s0", root / "small_w5a5_s0")
    if not all((path / "run.json").is_file() for path in paths):
        return False
    sources = ["patch_embed", *(f"block{i}" for i in range(12))]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained", sharey=True)
    axes[0].set_ylabel("Final logit NMSE")
    for ax, path, model in zip(axes, paths, ("DeiT-Tiny", "DeiT-Small")):
        samples = same_image_samples(path)
        values = samples.groupby(["source", "condition"]).logit_nmse.mean().unstack().reindex(sources)
        for condition in ("both", "patch_only", "cls_only"):
            ax.plot(range(13), values[condition], marker="o", markersize=3, linewidth=1.8,
                    color=COLORS[condition], label=LABELS[condition])
        ax.set(title=model, xticks=range(13), xticklabels=["Embed", *map(str, range(12))],
               xlabel="Block where error begins")
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].legend(frameon=False)
    fig.suptitle("Matched 1,000 ImageNet images • W5A5 • calibration seed 0")
    fig.savefig(out / "fig_deit_tiny_small.png", dpi=200)
    plt.close(fig)
    return True


def checkpoint_profiles(root, out):
    import matplotlib.pyplot as plt

    suite = root / "suite"
    cases = {
        "DeiT-Tiny": (suite / "layer_sweep_w5a5_s0", suite / "layer_sweep_w6a6_s0"),
        "DeiT-Small": (suite / "small_w5a5_s0", root / "extended" / "rounding_deit_small_round_w6a6_s0_rank1000"),
        "ViT-Tiny AugReg": (suite / "general_vit_tiny_w5a5_s0", suite / "general_vit_tiny_w6a6_s0"),
        "DeiT III Small": (suite / "general_deit3_small_w5a5_s0", suite / "general_deit3_small_w6a6_s0"),
    }
    if not any(paths[0].joinpath("run.json").is_file() for paths in list(cases.values())[2:]):
        return pd.DataFrame()
    blocks = [f"block{i}" for i in range(12)]
    rows, profiles = [], []
    colors = dict(zip(cases, ("#2978a8", "#e58420", "#2a914e", "#9b5a99")))
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), sharey=True, layout="constrained")
    for position, (bit, ax) in enumerate(zip((5, 6), axes)):
        for model, paths in cases.items():
            path = paths[position]
            if not path.joinpath("run.json").is_file():
                continue
            samples = same_image_samples(path)
            values = samples.groupby(["source", "condition"]).logit_nmse.mean().unstack().reindex(blocks)
            both = samples[samples.condition.eq("both")]
            difference = 100.0 * (both.ref_accuracy.astype(float) - both.accuracy.astype(float))
            drop = difference.groupby(both.source).mean().reindex(blocks)
            profiles.append(values.assign(accuracy_drop_pp=drop).reset_index().assign(model=model, bit=bit, seed=0, images=1000))
            rows.append({
                "model": model, "bit": bit, "minimum": values.both.idxmin(), "maximum": values.both.idxmax(),
                "accuracy_drop_maximum": drop.idxmax(), "accuracy_drop_pp": drop.max(),
                "patch_dominant": ", ".join(values.index[values.patch_only > values.cls_only]),
            })
            ax.plot(range(12), values.both, marker="o", markersize=3, linewidth=1.7, color=colors[model], label=model)
        ax.set_title(f"W{bit}A{bit}")
        ax.set_xticks(range(12))
        ax.set_xlabel("Block where error begins")
        ax.set_yscale("log")
        ax.grid(axis="y", alpha=.22)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Final logit NMSE (log scale)")
    fig.suptitle("Matched 1,000 ImageNet images, calibration seed 0")
    fig.savefig(out / "fig_checkpoint_layer_profiles.png", dpi=180)
    plt.close(fig)
    pd.concat(profiles, ignore_index=True).to_csv(out / "checkpoint_profiles_rank1000.csv", index=False)
    return pd.DataFrame(rows)


def rounding_path_comparisons(table):
    samples = table[
        table.split.eq("rank") & table.source_quant.eq("wa") & table.calibration.eq("minmax")
        & table.condition.isin(("both", "patch_only", "cls_only")) & table.source.ne("patch_embed")
    ]
    baseline_mask = samples.job.str.fullmatch(
        r"(?:layer_sweep|small)_w[56]a[56]_s[012]|rounding_deit_small_round_w[56]a[56]_s[012]_rank1000"
    )
    changed_mask = samples.job.str.fullmatch(r"rounding_deit_(?:tiny|small)_(?:floor|trunc_zero)_w[56]a[56]_s[012]")
    baseline = samples[baseline_mask & samples.rounding.eq("round")]
    changed = samples[changed_mask]
    if baseline.empty or changed.empty:
        return pd.DataFrame()
    keys = ["model", "bit", "seed", "images", "image_offset", "source"]
    individual_values = ["logit_nmse", "input_l2", "accuracy_drop_pp"]
    reference = baseline.pivot(index=keys, columns="condition", values=individual_values)
    alternatives = changed.pivot(index=[*keys, "rounding"], columns="condition", values=individual_values)
    reference.columns = ["_".join(column) for column in reference.columns]
    alternatives.columns = ["_".join(column) for column in alternatives.columns]
    matches = alternatives.reset_index().merge(reference.reset_index(), on=keys,
                                               suffixes=("_alternative", "_round"), validate="many_to_one")
    for condition in ("both", "patch_only", "cls_only"):
        field = f"logit_nmse_{condition}"
        matches[f"{field}_change"] = matches[f"{field}_alternative"] - matches[f"{field}_round"]
    matches["patch_dominates_round"] = matches.logit_nmse_patch_only_round > matches.logit_nmse_cls_only_round
    matches["patch_dominates_alternative"] = matches.logit_nmse_patch_only_alternative > matches.logit_nmse_cls_only_alternative
    matches["dominant_token_changed"] = matches.patch_dominates_round != matches.patch_dominates_alternative
    return matches


def paired_small_ranges(root, out):
    rows = []
    for block in ("block4", "block5"):
        base_file = root / f"small_{block}_test_minmax" / "per_image.csv"
        if not base_file.is_file():
            continue
        base = pd.read_csv(base_file).query("condition == 'both'").set_index("image_index")
        for mode in ("pctl", "patch_pctl"):
            file = root / f"small_{block}_test_{mode}" / "per_image.csv"
            if not file.is_file():
                continue
            comparable = pd.read_csv(file).query("condition == 'both'").set_index("image_index")
            delta = (base.logit_nmse - comparable.logit_nmse).to_numpy()
            low, high = paired_interval(delta)
            rows.append({"block": block, "policy": mode, "images": len(delta),
                         "before_nmse": base.logit_nmse.mean(), "after_nmse": comparable.logit_nmse.mean(),
                         "nmse_reduction": delta.mean(), "bootstrap_lo": low, "bootstrap_hi": high})
    result = pd.DataFrame(rows)
    if not result.empty:
        result.to_csv(out / "small_calibration_test_paired.csv", index=False)
    return result


def full_activation_figure(trace, out):
    import matplotlib.pyplot as plt

    blocks = [f"block{i}" for i in range(12)]
    positions = np.arange(len(blocks))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True, layout="constrained")
    for ax, tokens, title in zip(axes, ("patch", "cls"), ("Patch tokens", "CLS token")):
        for bit, color in ((6, "#b54d34"), (7, "#336b91")):
            case = trace[trace.condition.eq(f"weights5_acts{bit}") & trace.tokens.eq(tokens)]
            averaged = case.groupby("unit")[["pre_quant_nmse", "post_quant_nmse"]].mean().reindex(blocks)
            ax.plot(positions, averaged.pre_quant_nmse, linestyle="--", color=color, label=f"A{bit}, before")
            ax.plot(positions, averaged.post_quant_nmse, marker="o", markersize=3, color=color, label=f"A{bit}, after")
        ax.set_title(title)
        ax.set_xticks(positions)
        ax.set_xlabel("Transformer block index")
        ax.grid(axis="y", alpha=.23)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("Activation NMSE vs FP32")
    axes[1].legend(frameon=False, loc="upper left")
    fig.savefig(out / "fig_small_full_activation_path.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "results" / "deit_token_causality")
    args = parser.parse_args()
    root = args.root
    out = root / "summary"
    out.mkdir(parents=True, exist_ok=True)
    table, paths = read_runs(root)
    table.to_csv(out / "all_token_conditions.csv", index=False)
    attention = attention_table(paths)
    attention.to_csv(out / "attention_interventions.csv", index=False)
    routing = paired_routing(paths)
    if not routing.empty:
        routing.to_csv(out / "paired_attention_routing.csv", index=False)
    stages = representation_stages(paths)
    if not stages.empty:
        stages.to_csv(out / "representation_stage_gains.csv", index=False)

    selected = table[table.condition.isin(("both", "cls_only", "patch_only"))].copy()
    groups = ["job", "model", "bit", "seed", "split", "images", "source_quant", "calibration", "rounding", "source"]
    comparisons = selected.pivot(index=groups, columns="condition", values="logit_nmse").reset_index()
    comparisons["patch_minus_cls"] = comparisons["patch_only"] - comparisons["cls_only"]
    comparisons.to_csv(out / "token_path_comparison.csv", index=False)

    suite_results = [p for p in (root / "suite").glob("allocation_*/*.csv")
                     if p.name.startswith(("test_w", "rank_w")) and p.with_name("suite_complete.json").is_file()]
    alloc_paths = [p for p in (root / "allocation").glob("*.csv") if p.name.startswith(("test_w", "rank_w"))] + suite_results
    allocation = pd.concat([pd.read_csv(path).assign(job=path.parent.name) for path in alloc_paths], ignore_index=True) if alloc_paths else pd.DataFrame()
    allocation.to_csv(out / "allocation_results.csv", index=False)
    paired_allocation(root).to_csv(out / "allocation_paired.csv", index=False)
    mechanism_extras(paths, "interaction.csv").to_csv(out / "token_logit_interaction.csv", index=False)
    mechanism_extras(paths, "attention_interaction.csv").to_csv(out / "attention_logit_interaction.csv", index=False)
    agreements = []
    for job, meta in paths:
        file = job / "attention_selection_agreement.csv"
        if file.is_file():
            data = pd.read_csv(file).drop(columns="image_index")
            means = data.groupby(["source", "repair_block"], sort=False).mean().reset_index()
            agreements.append(means.assign(job=job.name, model=meta["model"], bit=meta["bit"], seed=meta["calib_seed"],
                                           rounding=meta["rounding"], split=meta["split"], images=meta["images"],
                                           image_offset=meta.get("image_offset", 0), patches=meta["attention_patches_selected"]))
    if agreements:
        pd.concat(agreements, ignore_index=True).to_csv(out / "attention_selection_agreement.csv", index=False)

    primary = comparisons.query("job == 'w5a5_seed0_rank2000'")
    matched = table.query("job == 'w5a5_seed0_rank2000' and condition in ['matched_cls', 'matched_patches']")
    if not matched.empty:
        matched = matched.pivot(index="source", columns="condition", values="logit_nmse").reset_index()
        matched["cls_patch_ratio"] = matched.matched_cls / matched.matched_patches.replace(0, np.nan)

    lines = [
        "# DeiT-Tiny CLS와 패치의 양자화 오차 전달", "",
        "기준 실험은 ImageNet rank 앞 2,000장, W5A5, 보정 seed 0의 min-max다. 같은 이미지에서 한 단위를 양자화한 출력과 FP32 출력을 얻고, 뒤쪽 계산을 FP32로 유지하면서 실제 오차를 CLS와 패치로 나눠 주입했다.", "",
        "## 토큰 단위 개입 (rank 2,000장, 최종 logit NMSE)", "",
    ]
    if not primary.empty:
        lines += fmt_table(primary[primary.source != "patch_embed"], ("source", "both", "cls_only", "patch_only"),
                           ("오차 시작 단위", "둘 다", "CLS만", "패치만"))
        lines += ["", "실제 양자화 오차에서는 block0에서 패치가, block8에서 CLS가 최종 점수 오차를 더 크게 만들었다. block11 뒤의 패치만 바꿔서는 최종 점수가 바뀌지 않았고, 이는 분류기가 최종 CLS를 읽는 구조와 일치한다.", ""]
    if not matched.empty:
        lines += ["## 동일 L2 크기로 넣은 오차", ""]
        lines += fmt_table(matched, ("source", "matched_cls", "matched_patches"), ("오차 시작 단위", "CLS만", "패치만"))
        lines += ["", "동일한 입력 L2 크기에서 CLS에 넣은 오차가 더 크게 전달됐으며, 초기 블록의 실제 패치 오차가 큰 결과와 구분된다. 패치에는 모든 패치의 실제 양자화 오차 방향을 사용했다. 같은 방향을 CLS 하나와 무작위 패치 하나로 옮긴 대조 결과는 조건별 CSV에 있다.", ""]

    if not attention.empty:
        lines += ["## Attention에서 CLS가 읽는 패치 K/V 복원", "",
                  "같은 이미지의 FP32 패치 K/V를 CLS 쿼리에만 사용했다. 해당 블록에서 패치 쿼리의 출력은 개입 직전과 같은 입력에 원래 attention을 적용한 값이다. 그 다음 블록부터는 개입된 CLS도 입력에 포함된다. 복원하는 블록을 바꿔 같은 시작 오차를 비교했다.", ""]
        preferred = attention[
            attention.job.isin(("attention_w5a5_s0", "attention_heldout_w5a5_s0", "allocation_mechanism_w6a6_s0", "attention_w5a5_s1", "attention_w6a6_s1", "small_attention_w5a5_s0"))
            & attention.repair.isin(("patch_only_clean_kv_block4", "patch_only_clean_kv_block10",
                                     "patch_only_clean_kv_block11", "patch_only_clean_kv_late", "patch_only_clean_kv_early", "patch_only_clean_kv_middle", "patch_only_clean_kv_all"))
        ]
        if not preferred.empty:
            lines += fmt_table(preferred, ("model", "bit", "seed", "split", "images", "source", "repair", "before", "after"),
                               ("모델", "비트", "보정 seed", "분할", "장수", "시작 단위", "개입", "기준 NMSE", "개입 후 NMSE"))
            lines += [""]
        matched_attention = matched_checkpoint_attention(root)
        if not matched_attention.empty:
            matched_attention.to_csv(out / "checkpoint_attention_heldout1000.csv", index=False)
            lines += ["같은 시험 이미지 1,000장에서 block0의 패치 오차를 남긴 뒤, 각 체크포인트의 CLS가 읽는 K/V만 되돌렸다. 모든 조건은 W5A5와 보정 seed 0이다.", ""]
            lines += fmt_table(matched_attention, ("model", "patch_only", "block4_kv", "block11_kv", "block11_cls",
                                                    "block11_cls_kv", "late_kv", "late_top1_gain_pp"),
                               ("체크포인트", "패치 오차만", "block4 K/V", "마지막 K/V", "들어오는 CLS",
                                "마지막 CLS·K/V", "block8–11 K/V", "후반 K/V 복원 Top-1 증가 (%p)"))
            lines += ["", "[네 체크포인트의 동일 이미지 attention 대조](checkpoint_attention_heldout1000.csv)", ""]

    sweeps = comparisons[comparisons.job.str.startswith("layer_sweep_") & comparisons.images.eq(2000)]
    if depth_figure(sweeps, out):
        lines += ["[전체 출발 위치별 CLS·패치 오차 그림](fig_deit_depth_sweeps.png)", ""]
    if not sweeps.empty:
        layer_order = [f"block{i}" for i in range(12)]
        locations = []
        for (bit, seed), subgroup in sweeps.groupby(["bit", "seed"]):
            indexed = subgroup.set_index("source").reindex(layer_order)
            locations.append({
                "bit": bit, "seed": seed,
                "patch_dominant": ", ".join(indexed.index[indexed.patch_minus_cls > 0]),
                "cls_dominant": ", ".join(indexed.index[indexed.patch_minus_cls < 0]),
            })
        transitions = pd.DataFrame(locations)
        transitions.to_csv(out / "sweep_dominant_token_by_seed.csv", index=False)
        checks = sweeps[sweeps.source.isin(("block0", "block4", "block8", "block11"))].copy()
        checks["patch_higher"] = checks.patch_minus_cls > 0
        seed_counts = checks.groupby(["bit", "source"]).agg(repeats=("patch_higher", "size"), patch_higher=("patch_higher", "sum")).reset_index()
        lines += ["## 보정 seed별 반복 (rank 2,000장)", ""]
        lines += fmt_table(seed_counts, ("bit", "source", "repeats", "patch_higher"),
                           ("비트", "출발 단위", "보정 반복 수", "패치 NMSE가 CLS보다 컸던 반복 수"))
        lines += [""]

    small = comparisons[(comparisons.model == "deit_small") & comparisons.job.str.match("small_(w|cross|pilot|matched_pilot|block4_[aw]|block4_percentile|block4_patch_percentile|block4_test|block5_test)")
                        & comparisons.source.isin(("block0", "block4", "block8", "block11"))]
    if model_comparison_figure(root, out):
        lines += ["[동일한 1,000장에서 Tiny와 Small 전 블록 비교](fig_deit_tiny_small.png)", ""]
    if not small.empty:
        lines += ["## DeiT-Small 체크포인트 비교", ""]
        lines += fmt_table(small, ("bit", "seed", "split", "images", "source_quant", "calibration", "source", "both", "cls_only", "patch_only"),
                           ("비트", "보정 seed", "분할", "장수", "양자화한 항목", "보정 방식", "오차 시작 단위", "둘 다", "CLS만", "패치만"))
        lines += [""]
    middle_paths = (("deit_tiny", root / "w5a5_seed0_rank2000"), ("deit_small", root / "small_matched_pilot"))
    if all((p / "run.json").is_file() for _, p in middle_paths):
        frames = []
        for model, folder in middle_paths:
            d = pd.read_csv(folder / "per_image.csv")
            key = "image_index" if "image_index" in d.columns else "rank_index"
            d = d[d[key].lt(512) & d.source.eq("block4") & d.condition.isin(("patch_only", "matched_patches"))]
            means = d.groupby("condition")[["input_l2", "logit_nmse"]].mean().reset_index()
            frames.append(means.assign(model=model, images=512))
        lines += ["## 중간 블록 시작 오차 크기 비교 (두 모델에 동일한 rank 이미지 512장)", ""]
        lines += fmt_table(pd.concat(frames), ("model", "images", "condition", "input_l2", "logit_nmse"),
                           ("모델", "장수", "조건", "시작 패치 L2", "최종 logit NMSE"))
        lines += [""]
    weight_activation = table[
        table.model.eq("deit_tiny")
        & table.job.str.startswith(("source_w_", "source_a_"))
        & table.condition.isin(("both", "cls_only", "patch_only"))
    ]
    if not weight_activation.empty:
        keys = ["bit", "seed", "source", "condition"]
        source_types = weight_activation.pivot(index=keys, columns="source_quant", values="logit_nmse").reset_index()
        source_types.to_csv(out / "weight_activation_paths.csv", index=False)
        if {"a", "w"}.issubset(source_types.columns):
            overview = source_types[(source_types.condition == "both")
                                    & source_types.source.isin(("block0", "block4", "block8", "block11"))].dropna(subset=["a", "w"])
            if not overview.empty:
                lines += ["## 가중치와 활성값 중 어떤 양자화가 오차를 만드는가 (DeiT-Tiny)", ""]
                lines += fmt_table(overview, ("bit", "seed", "source", "w", "a"),
                                   ("비트", "보정 seed", "시작 블록", "가중치만 양자화", "활성값만 양자화"))
                lines += ["", "표의 값은 두 별도 개입에서의 최종 logit NMSE다. 같은 조건에서 CLS와 패치로 나눈 수치는 CSV에 있다.", "",
                          "[W/A 분리와 토큰 경로](weight_activation_paths.csv)", ""]
    dose = table[table.job.str.startswith(("matched_", "general_vit_tiny_late_patch_")) & table.matched_norm.notna()]
    if not dose.empty:
        keys = ["job", "model", "bit", "seed", "split", "images", "image_offset", "matched_norm", "source"]
        records = dose.pivot(index=keys, columns="condition", values="logit_nmse").reset_index()
        records.to_csv(out / "dose_response.csv", index=False)
        compared = records.dropna(subset=["matched_cls", "matched_patches"])
        cls_larger = int((compared.matched_cls > compared.matched_patches).sum())
        norms = ", ".join(f"{norm:g}" for norm in sorted(compared.matched_norm.unique()))
        lines += ["## 오차 크기를 다르게 맞춘 대조", "",
                  f"완료된 짝 비교 {len(compared)}개 중 {cls_larger}개에서 같은 시작 L2의 CLS 오차가 패치 오차보다 최종 점수를 더 많이 바꿨다.",
                  f"시험한 시작 L2는 {norms}다. 실제 오차 방향의 비교와 동일한 무작위 방향을 CLS 또는 한 패치에 넣은 비교를 함께 기록했다.", "",
                  "[오차 크기와 토큰별 최종 NMSE](dose_response.csv)", ""]
    if not allocation.empty:
        heldout = allocation[(allocation.split == "test") & (allocation.condition != "fp32")]
        if not heldout.empty:
            mean = heldout.groupby(["bit", "condition"]).agg(seeds=("top1_pct", "size"), mean_top1=("top1_pct", "mean"),
                                                             mean_gain=("gain_over_uniform_pp", "mean")).reset_index()
            lines += ["## 같은 수의 토큰을 8비트로 올렸을 때 (test)", ""]
            lines += fmt_table(mean, ("bit", "condition", "seeds", "mean_top1", "mean_gain"),
                               ("기본 비트", "비교", "보정 반복 수", "평균 Top-1 (%)", "균일 양자화 대비 (%p)"))
            lines += [""]

    lines += ["## 범위와 파일", "",
              "최초 오차 주입, attention K/V 복원, 전체 모델의 비트 배분은 각각 다른 실험이다. 한 부위의 개입 효과를 전체 오차의 가산적 몫으로 해석할 수 없다. 같은 이미지로 여러 조건을 비교했으며, 이미지 bootstrap은 고정 보정에서의 비교를 나타낸다. 모의 양자화 결과다.", "",
              "- [토큰별 오차 전달 그림](fig_deit_token_paths.png)",
              "- [토큰 경로 비교](token_path_comparison.csv) · [attention 개입](attention_interventions.csv) · [토큰 비트 배분](allocation_results.csv)",
              "- [이미지별 paired 비교](paired_nmse.csv)", ""]
    if (out / "small_bits_seeds_matched.csv").is_file():
        lines += ["- [Small 비트·보정 교차 비교](small_bits_seeds_matched.csv)"]
    if not paired_small_ranges(root, out).empty:
        lines += ["- [Small 중간층의 보정 방식 test 비교와 신뢰구간](small_calibration_test_paired.csv)", "",
                  "Small의 보정 개입은 한 번에 block4 또는 block5 출력 활성값 한 곳에서 수행했다. 모델 전체에 같은 방식으로 보정한 성능과는 비교 범위가 다르다.", ""]
    lines += ["## 재현 명령", "",
              "ImageNet seed 0–4의 보정 캐시와 DeiT용 rank·test 캐시, timm의 공개 Tiny·Small 체크포인트를 준비한다.", "",
              "```powershell",
              "python -m src.exp_deit_token_causality --n 2000 --batch 48 --matched-norm 1 --out results/deit_token_causality/w5a5_seed0_rank2000",
              "python -m src.exp_deit_causality_suite --small --budget-min 380",
              "python -m src.deit_token_causality_summary",
              "python -m src.deit_token_causality_report",
              "```", "",
              "Small block4의 별도 test에서는 아래 패치만 백분위 조건과, 백분위 옵션을 모두 제거한 min-max 조건, --patch-percentile-only만 뺀 공유 백분위 조건을 비교한다. 각 실행의 출력 경로를 구분한다.", "",
              "```powershell",
              "python -m src.exp_deit_token_causality --model deit_small --split test --n 1000 --batch 48 --sources block4 --source-quant a --out results/deit_token_causality/small_block4_test_patch_pctl --act-percentile 99.99 --patch-percentile-only",
              "```", ""]
    policy_rows = []
    for file in sorted(root.rglob("policy_summary.csv")):
        marker = file.with_name("run.json")
        if not marker.is_file():
            continue
        meta = json.loads(marker.read_text(encoding="utf-8"))
        policy_rows.append(pd.read_csv(file).assign(job=file.parent.name, image_offset=meta.get("image_offset", 0),
                                                    rounding=meta.get("rounding", "round")))
    range_observations = []
    for file in sorted(root.rglob("quantized_input_ranges.csv")):
        marker = file.with_name("run.json")
        if marker.is_file():
            meta = json.loads(marker.read_text(encoding="utf-8"))
            range_observations.append(pd.read_csv(file).assign(
                job=file.parent.name, bit=meta["bit"], seed=meta["calib_seed"],
                calibration_images=meta["calibration_images"],
            ))
    if range_observations:
        pd.concat(range_observations, ignore_index=True).to_csv(out / "small_quantized_input_ranges.csv", index=False)
        lines += ["[앞 블록 양자화 후 관측한 활성값 범위와 범위 초과율](small_quantized_input_ranges.csv)", ""]
    if policy_rows:
        policies = pd.concat(policy_rows, ignore_index=True)
        policies.to_csv(out / "small_full_model_policies.csv", index=False)
        heldout = policies.query("split == 'test'")
        if not heldout.empty:
            summary = heldout.groupby(["model", "bit", "rounding", "images", "image_offset", "condition"]).agg(
                seeds=("seed", "nunique"), mean_top1=("top1_pct", "mean")
            ).reset_index()
            lines += ["## ViT를 전부 양자화한 상태에서의 보정 정책 (test)", ""]
            lines += fmt_table(summary, ("model", "bit", "rounding", "images", "image_offset", "condition", "seeds", "mean_top1"),
                               ("모델", "비트", "정수화 규칙", "이미지 수", "시작 이미지 인덱스", "정책", "보정 seed 수", "평균 Top-1 (%)"))
            lines += [""]
        lines += ["[전체 모형의 조건별 정확도와 logit 오차](small_full_model_policies.csv)", ""]
        recovered = policies.job.str.startswith("small_act6_regions_") & policies.logit_nmse.isna()
        if recovered.any():
            lines += ["초기 구간별 활성값 6비트 시험의 일부 NMSE·KL 값이 저장되지 않았다. 해당 조건의 Top-1은 이미지별 예측 파일에서 복구했다.", ""]
        collision = policies.job.eq("policy_small_w5a5_s1_test_p99.99") & policies.logit_nmse.isna()
        if collision.any():
            lines += ["W5 test seed 1의 일부 NMSE·KL은 실행 충돌로 누락되었으며 Top-1은 이미지별 예측에서 복구했다. 같은 조건으로 지표를 재측정 중이다.", ""]
        small_paired = paired_small_policies(root)
        if not small_paired.empty:
            small_paired.to_csv(out / "small_full_model_paired.csv", index=False)
            lines += ["[전체 모형의 이미지별 정확도 차이와 신뢰구간](small_full_model_paired.csv)", ""]

    combined_ranges = combined_range_effects(root)
    if not combined_ranges.empty:
        combined_ranges.to_csv(out / "small_combined_range_effects.csv", index=False)
        lines += ["## 같은 비트에서 CLS와 패치의 보정 범위를 함께 바꾼 효과", "",
                  "공유 범위를 기준으로 CLS 범위만 분리, 패치 백분위만 적용, 두 보정을 결합한 조건을 같은 이미지에서 비교했다. 두 단독 정확도 증가분의 합과 결합 증가분의 차이도 계산했다.", "",
                  "[보정 결합 효과와 이미지별 차이](small_combined_range_effects.csv)", ""]

        if combined_range_figure(combined_ranges, out):
            lines += ["[8,000장 시험의 6비트 보정 방식별 정확도 그림](fig_small_w6a6_range_holdout.png)", ""]
        matched_checkpoints = matched_range_checkpoints(root)
        if len(matched_checkpoints) > 1:
            matched_checkpoints.to_csv(out / "checkpoint_w6a6_range_calibration.csv", index=False)
            lines += ["같은 시험 이미지 2,000장과 보정 seed 0에서 네 체크포인트의 6비트를 비교했다.", ""]
            lines += fmt_table(matched_checkpoints, ("model", "fp32", "shared", "cls_only", "patch_only", "combined"),
                               ("체크포인트", "FP32", "공유 범위", "CLS 범위만 분리", "패치 백분위만", "두 보정 결합"))
            lines += ["", "[체크포인트별 6비트 정확도와 이미지별 신뢰구간](checkpoint_w6a6_range_calibration.csv)", ""]

    joint_failures = joint_small_failures(root)
    if not joint_failures.empty:
        joint_failures.to_csv(out / "small_joint_quantization_failures.csv", index=False)
        lines += ["## DeiT-Small의 구간별 양자화와 결합 양자화", "",
                  "FP32와 각 구간의 단독 양자화에서 모두 정답이었던 이미지를 골라, 같은 구간을 함께 양자화했을 때 틀린 이미지의 수를 셌다.", "",
                  "[개별 조건에서 맞았지만 결합 조건에서 틀린 이미지](small_joint_quantization_failures.csv)", ""]

    expansion = comparisons[comparisons.job.str.startswith(("general_", "rounding_"))]
    if not expansion.empty:
        expansion.to_csv(out / "other_models_and_rounding.csv", index=False)
        lines += ["## 체크포인트와 정수화 규칙 확장", "",
                  "[규칙별·체크포인트별 CLS/패치 오차 기여](other_models_and_rounding.csv)", ""]
        profiles = checkpoint_profiles(root, out)
        if not profiles.empty:
            lines += ["같은 rank 이미지 1,000장과 보정 seed 0에서 층별 결과를 비교했다. 입력은 각 체크포인트의 정규화 설정을 사용했다.", ""]
            lines += fmt_table(profiles, ("model", "bit", "minimum", "maximum", "accuracy_drop_maximum", "accuracy_drop_pp", "patch_dominant"),
                               ("체크포인트", "비트", "최소 점수 오차 블록", "최대 점수 오차 블록",
                                "정확도 최대 하락 블록", "하락 폭 (%p)", "패치 오차 영향이 더 큰 출발 블록"))
            lines += ["", "[체크포인트별 층별 오차 그림](fig_checkpoint_layer_profiles.png)", "",
                      "[같은 1,000장의 층별 수치](checkpoint_profiles_rank1000.csv)", ""]

    rounding_pairs = rounding_path_comparisons(table)
    if not rounding_pairs.empty:
        rounding_pairs.to_csv(out / "rounding_path_comparisons.csv", index=False)
        coverage = rounding_pairs.groupby(["model", "bit", "rounding"]).agg(
            seeds=("seed", "nunique"), comparisons=("source", "size"), changes=("dominant_token_changed", "sum")
        ).reset_index()
        lines += ["같은 보정 seed·이미지·출발 블록에서 반올림과 다른 방식을 비교했다. 패치와 CLS 중 점수 오차가 컸던 쪽이 바뀐 조건의 수를 기록했다.", ""]
        lines += fmt_table(coverage, ("model", "bit", "rounding", "seeds", "comparisons", "changes"),
                           ("모델", "비트", "비교 방식", "seed 수", "짝 비교 수", "영향이 큰 토큰이 바뀐 수"))
        lines += ["", "[정수화 규칙별 출발 오차·최종 점수·정확도 비교](rounding_path_comparisons.csv)", ""]

    if not attention.empty:
        subset = attention[attention.repair.str.contains(r"_(?:high|low|random|energy)\d+(?:_matched)?$", regex=True)]
        if not subset.empty:
            subset.to_csv(out / "selected_patch_attention.csv", index=False)
            lines += ["## 같은 패치 수로 attention 경로 비교", "",
                      "CLS가 참조하는 정도가 큰 패치, 작은 패치, 무작위 패치, 초기 K/V 오차가 큰 패치를 비교했다.",
                      "다른 패치 선택 기준은 복원한 전체 K/V 오차 에너지가 다를 수 있으며, 에너지도 원본 CSV에 기록했다.", "",
                      "[패치 선택 규칙별 개입 결과](selected_patch_attention.csv)", ""]
    if not routing.empty:
        lines += ["## 이미지별 attention 경로 대조", "",
                  "CLS 입력 복원은 뒤쪽 블록에 도달하기 전부터 CLS에 있던 오차를 제거한다. 패치 K/V 복원은 해당 블록의 CLS 쿼리가 읽는 패치의 키와 값을 FP32 기준으로 바꾼다. 단독 효과와 동시 효과를 같은 이미지에서 비교했다.",
                  "일부 조건에서는 패치 선택 기준끼리 주입한 K/V 보정 에너지를 이미지마다 맞추고, 무작위 선택 대비 최종 NMSE 차이를 구했다. 양수는 무작위 선택 대비 개선을 뜻한다.", "",
                  "Head별 조건은 한 번에 한 head에서만 패치 K/V를 바꿨다. Head 사이의 복원 에너지를 맞춘 결과를 같은 이미지에서 짝 비교했다.", "",
                  "[복원 경로·패치·head 선택의 이미지별 차이와 신뢰구간](paired_attention_routing.csv)", ""]
    if not stages.empty:
        lines += ["## 인코더·최종 LayerNorm·분류기의 오차 전달", "",
                  "이미지별 L2 오차의 RMS를 시작 활성값, 인코더 마지막 CLS, 최종 LayerNorm 이후 CLS, 분류 점수에서 각각 구했다. 같은 이미지 집합의 인접 단계 RMS 비율로 인코더의 전달 효과와 최종 정규화·분류의 효과를 비교했다. 입력 오차가 0인 비율은 비워 뒀다.", "",
                  "[모델·비트·출발 블록별 단계별 오차 비율](representation_stage_gains.csv)", ""]
        gains = stages[
            stages.job.str.fullmatch(r"layer_sweep_w[56]a[56]_s[0-4]")
            & stages.source.isin(("block0", "block4", "block8"))
            & stages.condition.isin(("cls_only", "patch_only"))
        ]
        if not gains.empty:
            overview = gains.groupby(["bit", "source", "condition"], sort=True).agg(
                seeds=("seed", "nunique"), encoder=("encoder_gain", "mean"),
                norm=("norm_gain", "mean"), classifier=("classifier_gain", "mean")
            ).reset_index()
            lines += ["DeiT-Tiny의 2,000장 반복 결과에서 인코더 전달 비율은 시작 블록에 따라 크게 달라졌다. 같은 세 블록에서 최종 LayerNorm과 분류기의 변화는 작았다.", ""]
            lines += fmt_table(overview, ("bit", "source", "condition", "seeds", "encoder", "norm", "classifier"),
                               ("비트", "출발 블록", "입력 오차", "반복 수", "인코더", "LayerNorm", "분류기"))
            lines += [""]
    components = logit_component_table(paths)
    if not components.empty:
        components.to_csv(out / "logit_score_components.csv", index=False)
        lines += ["## 점수 오차와 분류 정확도의 관계", "",
                  "최종 점수 변화에서 공통 이동, 중심화된 원본 점수의 스케일 변화, 나머지 오차를 분리했다. 공통 이동과 양수 스케일만 있는 경우 점수 순위는 유지된다. 정확도 변화가 생긴 이미지의 원래 정답 점수 여유도 함께 기록했다.", "",
                  "일부 조건에서는 FP32 점수 방향을 이용해 스케일만 원래대로 되돌리거나, 남은 오차만 제거했을 때의 정확도도 비교했다.", "",
                  "[점수 오차 성분과 분류 변화](logit_score_components.csv)", ""]
    if agreements:
        lines += ["[FP32와 오차 주입 후 CLS가 읽는 패치의 겹침과 분포 차이](attention_selection_agreement.csv)", ""]
    cls_minmax = paired_cls_minmax(paths)
    if not cls_minmax.empty:
        cls_minmax.to_csv(out / "cls_minmax_calibration_paired.csv", index=False)
        lines += ["## 마지막 블록의 CLS 범위 분리 비교", "",
                  "동일한 비트와 이미지에서 CLS 보정 범위만 바꿨다. 패치의 보정 범위와 뒤쪽 계산 방식은 동일하다.", "",
                  "[공유 범위와 CLS 독립 범위의 이미지별 차이](cls_minmax_calibration_paired.csv)", ""]
    trajectories = []
    for file in sorted(root.rglob("activation_trace_summary.csv")):
        marker = file.with_name("run.json")
        if marker.is_file():
            meta = json.loads(marker.read_text(encoding="utf-8"))
            trajectories.append(pd.read_csv(file).assign(
                job=file.parent.name, seed=meta["calib_seed"], images=meta["images"], image_offset=meta["image_offset"],
            ))
    if trajectories:
        trace = pd.concat(trajectories, ignore_index=True)
        trace.to_csv(out / "small_full_activation_trajectory.csv", index=False)
        full_activation_figure(trace, out)
        lines += ["## 전체 양자화에서 활성값 오차가 누적되는 경로", "",
                  "각 블록에서 양자화 직전의 오차, 그 블록의 활성값 양자화가 추가한 변화, 양자화 직후의 오차를 같은 FP32 정규화 기준으로 구했다. 패치와 CLS에 대해 각각 기록했다.", "",
                  "[6·7비트 블록별 활성값 오차 그림](fig_small_full_activation_path.png)", "",
                  "[전체 모델의 블록별 오차와 0이 된 활성값 비율](small_full_activation_trajectory.csv)", ""]
    validation_files = [(5, "augreg_w5_percentile_validation.csv"),
                        (6, "augreg_percentile_validation.csv")]
    validation_rows = []
    for bit, filename in validation_files:
        file = out / filename
        if file.is_file():
            validation_rows.append(pd.read_csv(file).assign(bit=bit))
    if validation_rows:
        validation = pd.concat(validation_rows, ignore_index=True)
        lines += ["## ViT-Tiny AugReg의 보정 범위 선택과 독립 test", "",
                  "패치 분위수는 rank 앞 1,000장과 보정 seed 0·1의 평균 정확도로 선택했다. 선택한 99.8과 기존 99.99를 같은 test 이미지에서 비교했다. 6비트는 보정 seed 0~4, 5비트는 0~1을 반복했다. 95% 구간은 이미지별 짝지은 부트스트랩이다.", ""]
        lines += fmt_table(validation, ("bit", "seed", "images", "selected_pct", "baseline_pct",
                                        "gain_pp", "ci_low_pp", "ci_high_pp"),
                           ("비트", "보정 seed", "test 장수", "99.8 정확도", "99.99 정확도",
                            "이득 (%p)", "95% 하한", "95% 상한"))
        lines += ["", "![두 seed의 5·6비트 패치 분위수별 rank 정확도](fig_augreg_percentile_curve.png)", "",
                  "[6비트 이미지별 검증](augreg_percentile_validation.csv) · [5비트 이미지별 검증](augreg_w5_percentile_validation.csv)", ""]
    rounding_rank_file = out / "augreg_rounding_percentile_rank.csv"
    if rounding_rank_file.is_file():
        rounding_rank = pd.read_csv(rounding_rank_file)
        focus = rounding_rank[rounding_rank.percentile.isin([99.5, 99.8, 99.9])]
        lines += ["## AugReg의 정수화 방식별 보정 범위 탐색", "",
                  "W6의 rank 앞 1,000장에서 반올림, 내림, 0방향 절삭과 패치 분위수를 교차했다. 아래는 탐색 결과이며 독립 test 검증은 아니다. 모든 분위수·보정 seed 결과는 CSV에 있다.", ""]
        lines += fmt_table(focus, ("rounding", "seed", "percentile", "uniform_pct", "corrected_pct"),
                           ("정수화", "보정 seed", "패치 분위수", "공통 범위 정확도", "분리 범위 정확도"))
        lines += ["", "두 보정 seed에서 반올림 99.8, 내림 99.9, 0방향 절삭 99.5가 비교한 후보 중 각각 높았다. 아래 독립 test에서 이 선택을 같은 이미지로 검증했다.", "",
                  "[전체 rank 탐색 결과](augreg_rounding_percentile_rank.csv)", ""]
    rounding_files = ("rounding_model_heldout_accuracy.csv", "rounding_model_heldout_interaction.csv",
                      "rounding_model_heldout_range_pairs.csv", "rounding_model_heldout_floor_trunc_interaction.csv")
    if all((out / name).is_file() for name in rounding_files):
        mode_accuracy = pd.read_csv(out / rounding_files[0])
        mode_accuracy = mode_accuracy[mode_accuracy.percentile == 99.8]
        mode_interaction = pd.read_csv(out / rounding_files[1])
        range_pairs = pd.read_csv(out / rounding_files[2])
        floor_trunc = pd.read_csv(out / rounding_files[3])
        lines += ["## 정수화 규칙과 ViT 체크포인트의 독립 test 상호작용", "",
                  "두 체크포인트에 같은 W6, 보정 seed 0·1, ImageNet test 2,000장(인덱스 7,000~8,999)을 사용했다. 규칙별 직접 비교는 패치 분위수를 99.8로 고정했다. 아래 정확도는 CLS 독립 min-max와 패치 분위수를 함께 적용한 결과다.", ""]
        lines += fmt_table(mode_accuracy, ("model", "rounding", "seed", "uniform_pct", "corrected_pct"),
                           ("체크포인트", "정수화", "보정 seed", "공통 범위", "토큰별 범위"))
        lines += ["", "![두 ViT 모델의 방식별 독립 test 정확도](fig_rounding_model_heldout.png)", ""]
        lines += ["", "모델 상호작용은 각 모델의 (반올림 정확도 - 다른 규칙 정확도)를 구하고 두 모델 간 차이를 낸 값이다. 같은 이미지의 짝지은 부트스트랩 95% 구간을 제시한다.", ""]
        lines += fmt_table(mode_interaction, ("seed", "alternative", "augreg_round_minus_alternative_pp",
                                                "deit3_round_minus_alternative_pp", "interaction_pp",
                                                "ci_low_pp", "ci_high_pp"),
                           ("보정 seed", "비교 규칙", "AugReg 반올림 이득", "DeiT-III 반올림 이득",
                            "모델 간 차이", "95% 하한", "95% 상한"))
        lines += ["", "내림과 0방향 절삭의 정확도 순위는 두 모델에서 반대였다. 같은 99.8 분위수에서 (내림 - 절삭) 차이의 모델 간 차이를 이미지별 짝 부트스트랩으로 검증했다.", ""]
        lines += fmt_table(floor_trunc, ("seed", "augreg_floor_minus_trunc_pp", "deit3_floor_minus_trunc_pp",
                                           "model_interaction_pp", "ci_low_pp", "ci_high_pp"),
                           ("보정 seed", "AugReg 내림-절삭", "DeiT-III 내림-절삭", "모델 간 차이",
                            "95% 하한", "95% 상한"))
        lines += ["", "분위수 비교에서 AugReg의 내림 99.9와 절삭 99.5는 rank에서 정한 선택이다. DeiT-III의 99.8·99.99 비교는 사전에 고정한 두 범위의 차이이며 각 규칙의 최적 범위를 찾은 결과는 아니다.", ""]
        lines += fmt_table(range_pairs, ("model", "rounding", "seed", "a_percentile", "b_percentile",
                                         "a_pct", "b_pct", "delta_pp", "ci_low_pp", "ci_high_pp"),
                           ("체크포인트", "정수화", "보정 seed", "범위 A", "범위 B",
                            "A 정확도", "B 정확도", "차이", "95% 하한", "95% 상한"))
        lines += ["", "실험은 모의 양자화로 수행했다. 이미지 부트스트랩 구간은 고정된 두 보정 seed에서의 이미지 표본 불확실성만 나타내며, 모든 ViT나 하드웨어 성능으로 일반화하지 않는다.", "",
                  "[조건별 정확도](rounding_model_heldout_accuracy.csv) · [같은 모델 내 규칙별 짝 비교](rounding_model_heldout_mode_pairs.csv) · [반올림 대비 모델 상호작용](rounding_model_heldout_interaction.csv) · [내림·절삭 역전](rounding_model_heldout_floor_trunc_interaction.csv) · [분위수별 짝 비교](rounding_model_heldout_range_pairs.csv)", ""]
    deit3_file = out / "deit3_percentile_validation.csv"
    if deit3_file.is_file():
        deit3 = pd.read_csv(deit3_file)
        lines += ["## AugReg 보정 선택의 DeiT-III 외부 모델 검증", "",
                  "AugReg rank에서 선택한 패치 99.8 분위수를 DeiT-III Small 6비트에 그대로 적용했다. 동일한 test 2,000장(인덱스 7,000~8,999)에서 99.99와 비교한 결과다. 95% 구간은 이미지별 짝지은 부트스트랩이다.", ""]
        lines += fmt_table(deit3, ("seed", "selected_pct", "baseline_pct", "gain_pp", "ci_low_pp", "ci_high_pp"),
                           ("보정 seed", "99.8 정확도", "99.99 정확도", "이득 (%p)", "95% 하한", "95% 상한"))
        lines += ["", "AugReg의 큰 개선폭이 다른 ViT에 그대로 적용되지는 않았다. 이 비교는 두 체크포인트의 보정 범위 민감도가 다름을 보여주며, 아키텍처 전체에 대한 일반화는 뜻하지 않는다.", "",
                  "[동일 이미지 검증과 discordant count](deit3_percentile_validation.csv)", ""]
    interaction_file = out / "augreg_token_group_interaction.csv"
    if interaction_file.is_file():
        interaction = pd.read_csv(interaction_file)
        lines += ["## AugReg 뒤쪽 블록의 CLS·패치 결합 효과", "",
                  "99.8 분위수로 보정한 6비트에서 CLS 범위 분리와 패치 범위 보정을 각각, 그리고 함께 적용했다. test 1,000장(인덱스 1,000~1,999), 두 보정 seed의 짝 비교다.", ""]
        lines += fmt_table(interaction, ("seed", "shared_pct", "cls_only_pct", "patch_only_pct",
                                          "combined_pct", "interaction_pp"),
                           ("보정 seed", "공통 범위", "CLS만", "패치만", "결합", "상호작용 (%p)"))
        lines += ["", "[이미지별 결합 효과와 95% 구간](augreg_token_group_interaction.csv)", ""]
    leave_file = out / "augreg_late_block_leave_one_out.csv"
    if leave_file.is_file():
        leave = pd.read_csv(leave_file)
        lines += ["## AugReg block7~11 중 한 블록씩 보정 제외", "",
                  "6비트, 99.8 분위수의 동일한 test 1,000장에서 block7~11 보정을 모두 적용한 경우와 하나씩 제외한 경우를 비교했다. 이 조건에서의 필요성을 나타내며 실제 정수 연산 비용은 측정하지 않았다.", ""]
        lines += fmt_table(leave, ("seed", "omitted_block", "full_late5_pct", "omitted_pct", "loss_pp"),
                           ("보정 seed", "제외 블록", "다섯 블록", "하나 제외", "하락 (%p)"))
        lines += ["", "[블록 제거 이미지별 차이와 95% 구간](augreg_late_block_leave_one_out.csv)", "",
                  "[block7~11의 공통 범위와 토큰별 범위 비율](augreg_late_range_widths.csv)", ""]
    diagnostic_file = out / "augreg_local_quant_diagnostic_detailed.csv"
    if diagnostic_file.is_file():
        diagnostic = pd.read_csv(diagnostic_file)
        diagnostic_summary = diagnostic.groupby(["seed", "group", "policy"], as_index=False)[
            ["zero_fraction", "clipped_fraction", "local_nmse", "clipped_error_share", "in_range_nmse"]
        ].mean()
        diagnostic_summary.to_csv(out / "augreg_local_quant_diagnostic_summary.csv", index=False)
        lines += ["## AugReg의 국소 활성값 양자화와 NMSE 역전", "",
                  "독립 test 512장의 FP32 block7~11 출력에 저장된 6비트 보정 범위를 국소 적용했다. 이 출력은 다음 블록으로 전달하지 않으므로 전체 모형 정확도와 구분해야 한다. 아래 값은 다섯 블록의 평균이다.", ""]
        lines += fmt_table(diagnostic_summary, ("seed", "group", "policy", "zero_fraction",
                                                "clipped_fraction", "local_nmse", "clipped_error_share",
                                                "in_range_nmse"),
                           ("보정 seed", "토큰", "범위", "0 비율", "클리핑 비율", "전체 NMSE",
                            "제곱오차 중 클리핑 몫", "범위 안 NMSE"))
        lines += ["", "패치 전용 범위는 일부 극단값을 잘라 전체 제곱오차가 커질 수 있지만, 범위 안의 일반적인 값은 더 세밀하게 표현한다. 이 때문에 국소 NMSE와 분류 정확도의 변화 방향이 다를 수 있다.", "",
                  "[블록별 원자료](augreg_local_quant_diagnostic_detailed.csv) · [다섯 블록 평균](augreg_local_quant_diagnostic_summary.csv)", ""]
    status_file = root / "suite" / "status.jsonl"
    if status_file.is_file():
        events = [json.loads(line) for line in status_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        latest = events[-1] if events else {}
        counts = {}
        for event in events:
            counts[event["job"]] = event["status"]
        completed = sum(state in ("complete", "skipped_complete") for state in counts.values())
        failed = sum(state == "failed" for state in counts.values())
        state_text = "종료" if latest.get("job") == "suite" else "진행 중"
        lines += ["## 장시간 실행 상태", "",
                  f"- 집계 시점 {state_text}. 완료 {completed}건, 실패 {failed}건.",
                  "- [조건별 실행 이력](../suite/status.jsonl)", ""]
        cutoff = next((event for event in reversed(events)
                       if event.get("status", "").startswith("budget_reached")), None)
        if cutoff is not None:
            lines += [f"최초 실행 시간 제한에 도달한 조건은 `{cutoff['job']}`이다. 이후 재개해 완료한 결과도 집계에 포함했다.", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"{len(paths)} mechanism runs, {len(allocation)} bit-allocation rows; {out / 'report.md'}")


if __name__ == "__main__":
    main()
