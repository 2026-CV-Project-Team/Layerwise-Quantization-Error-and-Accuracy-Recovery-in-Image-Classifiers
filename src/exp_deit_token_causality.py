"""Trace DeiT quantization error by replacing CLS and patch activations separately."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import pandas as pd
import torch
import torch.nn.functional as F

from .exp_deit_token_allocation import token_group_params
from . import imagenet_data as imagenet_data_mod
from .exp_imagenet import ROOT, pick_device
from .imagenet_data import load_split, set_calib_seed, to_input
from .imagenet_models import deit_units, load_model
from .quant import units as units_mod
from .quant.quantizer import act_qparams
from .quant.units import UnitQuantizer
from .exp_imagenet_propagation_rounding import quant_fns

TIMM_MODELS = {
    "deit_small": "deit_small_patch16_224",
    "vit_tiny": "vit_tiny_patch16_224",
    "deit3_small": "deit3_small_patch16_224",
}
MODELS = ("deit_tiny", *TIMM_MODELS)
CACHE_MODEL = "deit_tiny"
GROUPS = {"early": tuple(range(4)), "middle": tuple(range(4, 8)), "late": tuple(range(8, 12)), "all": tuple(range(12))}
SOURCES = ("patch_embed", "block0", "block4", "block8", "block11")
EPS = 1e-12


def load_vit_checkpoint(name, device):
    if name == "deit_tiny":
        model, units = load_model(name)
    else:
        import timm
        model = timm.create_model(TIMM_MODELS[name], pretrained=True).eval()
        units = deit_units(model)
    model.to(device)
    if model.num_prefix_tokens != 1 or model.global_pool != "token":
        raise ValueError("Expected a single CLS token as input to the classifier")
    return model, units


def checkpoint_input(batch, device, name):
    if name == "vit_tiny":
        # Same cached bicubic crop, with this checkpoint's 0.5 mean and std.
        return batch.to(device=device, dtype=torch.float32) / 127.5 - 1
    return to_input(batch, device)


def patch_to_tokens(model, patches):
    return model.norm_pre(model.patch_drop(model._pos_embed(patches)))


def cls_patch_attention(attention, qkv):
    batch, tokens, _ = qkv.shape
    qkv = qkv.reshape(batch, tokens, 3, attention.num_heads, attention.head_dim)
    query, key, _ = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)
    query, key = attention.q_norm(query), attention.k_norm(key)
    scores = (query[:, :, :1] * attention.scale) @ key.transpose(-1, -2)
    return scores.softmax(-1)[:, :, 0, 1:].mean(dim=1)


def selected_patch_mask(attention, clean_qkv, altered_qkv, method, count):
    batch, tokens, width3 = clean_qkv.shape
    width = width3 // 3
    if method == "energy":
        score = (clean_qkv[:, 1:, width:] - altered_qkv[:, 1:, width:]).float().square().sum(-1)
    elif method == "random":
        rng = torch.Generator().manual_seed(3625)
        score = torch.rand((batch, tokens - 1), generator=rng).to(clean_qkv.device)
    else:
        ranked_qkv = altered_qkv if method == "observed_high" else clean_qkv
        score = cls_patch_attention(attention, ranked_qkv)
    indices = 1 + score.topk(count, dim=1, largest=(method != "low")).indices
    return torch.zeros((batch, tokens), device=score.device, dtype=torch.bool).scatter_(1, indices, True)


def patch_attention_agreement(block, clean, changed, count):
    clean_mass, altered_mass = (cls_patch_attention(block.attn, block.attn.qkv(block.norm1(state)))
                                for state in (clean, changed))
    clean_top = clean_mass.topk(count, dim=1).indices
    altered_top = altered_mass.topk(count, dim=1).indices
    includes = clean_top.unsqueeze(2).eq(altered_top.unsqueeze(1)).any(dim=2)
    clean_dist = clean_mass / clean_mass.sum(dim=1, keepdim=True).clamp_min(EPS)
    altered_dist = altered_mass / altered_mass.sum(dim=1, keepdim=True).clamp_min(EPS)
    mixed_dist = (clean_dist + altered_dist) * 0.5
    divergence = sum(
        (dist * (dist.clamp_min(EPS).log() - mixed_dist.clamp_min(EPS).log())).sum(dim=1)
        for dist in (clean_dist, altered_dist)
    ) * 0.5
    return {
        "top_patch_overlap": includes.float().mean(dim=1),
        "clean_patch_mass": clean_mass.sum(dim=1),
        "altered_patch_mass": altered_mass.sum(dim=1),
        "clean_mass_of_clean_top": clean_mass.gather(1, clean_top).sum(dim=1),
        "clean_mass_of_altered_top": clean_mass.gather(1, altered_top).sum(dim=1),
        "patch_attention_js_divergence": divergence.clamp_min(0),
    }


def restore_patch_kv(block, changed, clean, mode, selection, count, energies, match_energy=False, head=None):
    """Use clean patch K/V for the CLS query, retaining the changed patch outputs."""
    attention = block.attn
    normed = block.norm1(changed)
    native = attention(normed)
    clean_qkv = attention.qkv(block.norm1(clean))
    width = clean_qkv.shape[-1] // 3

    def replace_qkv(_module, _inputs, output):
        result = output.clone()
        if selection == "all":
            mask = torch.ones(output.shape[:2], device=output.device, dtype=torch.bool)
            mask[:, 0] = False
        else:
            mask = selected_patch_mask(attention, clean_qkv, output, selection, count)
        delta = clean_qkv - output
        changes = (("k", slice(width, 2 * width)), ("v", slice(2 * width, None)))
        factor = 1
        if match_energy:
            if head is None:
                position_energy = sum(delta[:, :, sl].float().square().sum(-1)
                                      for label, sl in changes if label in mode)
                candidates = [
                    selected_patch_mask(attention, clean_qkv, output, method, count)
                    for method in ("high", "low", "random", "energy", "observed_high")
                ]
                target = torch.stack([(position_energy * chosen).sum(-1) for chosen in candidates]).amin(dim=0)
                own = (position_energy * mask).sum(-1)
            else:
                head_energy = sum(
                    delta[:, 1:, sl].float().unflatten(-1, (attention.num_heads, attention.head_dim)).square().sum((1, 3))
                    for label, sl in changes if label in mode
                )
                target, own = head_energy.amin(dim=1), head_energy[:, head]
            factor = (target / own.clamp_min(EPS)).sqrt().clamp_max(1).view(-1, 1, 1)
        selected = mask.unsqueeze(-1)
        if head is not None:
            channel = torch.arange(width, device=selected.device)
            selected = selected & (channel // attention.head_dim == head)
        disturbance = 0
        for label, sl in changes:
            if label in mode:
                original, restored = output[:, :, sl], clean_qkv[:, :, sl]
                if match_energy:
                    adjustment = torch.where(selected, delta[:, :, sl] * factor, 0.0)
                    result[:, :, sl] = original + adjustment
                else:
                    result[:, :, sl] = torch.where(selected, restored, original)
                    adjustment = result[:, :, sl] - original
                disturbance = disturbance + error_energy(adjustment)
        energies.append(disturbance)
        return result

    handle = attention.qkv.register_forward_hook(replace_qkv)
    try:
        corrected = attention(normed)
    finally:
        handle.remove()
    merged = torch.cat((corrected[:, :1], native[:, 1:]), dim=1)
    handle = attention.register_forward_hook(lambda _module, _inputs, _output: merged)
    try:
        return block(changed)
    finally:
        handle.remove()


def tail(model, tokens, next_block, clean_inputs=None, kv_blocks=(), mode=None,
         selection="all", count=32, energies=None, match_energy=False, head=None):
    states = {}
    for index in range(next_block, len(model.blocks)):
        block = model.blocks[index]
        if index not in kv_blocks:
            tokens = block(tokens)
        else:
            clean = clean_inputs[index]
            if mode in ("cls", "cls_kv"):
                tokens = torch.cat((clean[:, :1], tokens[:, 1:]), dim=1)
            if mode == "cls":
                tokens = block(tokens)
            else:
                tokens = restore_patch_kv(block, tokens, clean, mode.removeprefix("cls_"),
                                          selection, count, energies, match_energy, head)
        states[f"block{index}"] = tokens
    return states, model.forward_head(model.norm(tokens))

def error_energy(delta):
    return delta.float().flatten(1).square().sum(dim=1)


def nmse(clean, changed):
    return error_energy(changed - clean) / error_energy(clean).clamp_min(EPS)


def logit_error_parts(clean, changed):
    """Separate common shift, scaling of centered logits, and the remaining error."""
    delta = changed - clean
    offset = delta.mean(dim=1, keepdim=True)
    clean_centered = clean - clean.mean(dim=1, keepdim=True)
    delta_centered = delta - offset
    centered_energy = error_energy(clean_centered).clamp_min(EPS)
    scale_change = (delta_centered * clean_centered).sum(dim=1) / centered_energy
    rest = delta_centered - scale_change[:, None] * clean_centered
    return {
        "logit_offset_energy": offset.flatten().square() * clean.shape[1],
        "logit_scale_energy": scale_change.square() * centered_energy,
        "logit_affine_residual_energy": error_energy(rest),
        "logit_scale": 1.0 + scale_change,
    }


def margin(logits, labels):
    correct = logits.gather(1, labels[:, None]).squeeze(1)
    competitors = logits.masked_fill(F.one_hot(labels, logits.shape[1]).bool(), float("-inf"))
    return correct - competitors.max(dim=1).values


def scaled(delta, magnitude):
    norm = error_energy(delta).sqrt()
    return delta * (magnitude / norm.clamp_min(EPS)).view(-1, 1, 1)


def interventions(clean, quantized, is_patch_embed, matched_norm, rng):
    if is_patch_embed:
        return {"both": quantized, "patch_only": quantized}
    cls_only = torch.cat((quantized[:, :1], clean[:, 1:]), dim=1)
    patch_only = torch.cat((clean[:, :1], quantized[:, 1:]), dim=1)
    cases = {"both": quantized, "cls_only": cls_only, "patch_only": patch_only}
    if matched_norm is not None:
        n, tokens, channels = clean.shape
        direction = torch.randn((n, 1, channels), generator=rng).to(clean)
        direction = scaled(direction, matched_norm)
        patch_index = torch.randint(1, tokens, (n,), generator=rng).to(clean.device)
        image_index = torch.arange(n, device=clean.device)
        random_cls, random_patch = clean.clone(), clean.clone()
        random_cls[:, :1] += direction
        random_patch[image_index, patch_index] += direction[:, 0]
        cases.update({
            "matched_cls": clean + scaled(cls_only - clean, matched_norm),
            "matched_patches": clean + scaled(patch_only - clean, matched_norm),
            "random_cls": random_cls,
            "random_one_patch": random_patch,
        })
    return cases


def summarize(per_image, traces, out_dir):
    samples = pd.concat(per_image, ignore_index=True)
    samples.to_csv(out_dir / "per_image.csv", index=False)
    metrics = ["input_l2", "input_nmse", "final_cls_l2", "post_norm_cls_l2", "logit_delta_l2", "logit_nmse",
               "repair_kv_energy",
               "accuracy", "ref_accuracy", "margin_delta", "flip"]
    table = samples.groupby(["source", "condition"], sort=False)[metrics].mean().reset_index()
    table["accuracy_drop_pp"] = 100 * (table.ref_accuracy - table.accuracy)
    table["accuracy_pct"] = 100 * table.accuracy
    table["relative_error_ratio"] = table.logit_nmse / table.input_nmse.where(table.input_nmse > 0)
    table.to_csv(out_dir / "summary.csv", index=False)
    pd.DataFrame([
        {"source": k[0], "condition": k[1], "at": k[2], "token": k[3],
         "nmse": values[0] / values[2], "delta_l2": values[1] / values[2]}
        for k, values in traces.items()
    ]).to_csv(out_dir / "trajectory.csv", index=False)
    return table


def trace(traces, source, condition, states, reference):
    for name, observed in states.items():
        clean = reference[name]
        groups = (("patch", slice(None)),) if name == "patch_embed" else (
            ("cls", slice(0, 1)), ("patch", slice(1, None))
        )
        for token, sl in groups:
            dst = traces.setdefault((source, condition, name, token), [0.0, 0.0, 0])
            actual, fp = observed[:, sl], clean[:, sl]
            dst[0] += float(nmse(fp, actual).sum())
            dst[1] += float(error_energy(actual - fp).sqrt().sum())
            dst[2] += len(actual)


@torch.inference_mode()
def run(args):
    t0 = time.perf_counter()
    set_calib_seed(args.calib_seed)
    device = pick_device()
    model, units = load_vit_checkpoint(args.model, device)

    def normalize(batch):
        return checkpoint_input(batch, device, args.model)

    q = UnitQuantizer(model, units, bits=(args.bit,))
    off = [None] * len(units)
    calib, _ = load_split(CACHE_MODEL, "calib")
    images, labels = load_split(CACHE_MODEL, args.split)
    if args.offset < 0 or args.offset + args.n > len(images):
        raise ValueError(f"Requested interval [{args.offset}, {args.offset + args.n}) is outside the {args.split} split ({len(images)} images)")
    images = images[args.offset:args.offset + args.n]
    labels = labels[args.offset:args.offset + args.n]
    rng = torch.Generator().manual_seed(2026)
    row_parts, interaction_parts, attention_interactions, attention_agreement, traces = [], [], [], [], {}
    ids = {u.name: i for i, u in enumerate(units)}

    try:
        print(f"{device}: calibrating W{args.bit}A{args.bit}, seed {args.calib_seed}, {len(calib)} images", flush=True)
        def batches():
            return (normalize(calib[i:i + args.batch]) for i in range(0, len(calib), args.batch))

        token_ranges = {}

        def token_observer(name):
            def observe(_module, _inputs, output):
                groups = (("patch", output),) if name == "patch_embed" else (
                    ("cls", output[:, :1]), ("patch", output[:, 1:])
                )
                for group, values in groups:
                    bounds = torch.stack(torch.aminmax(values.float()))
                    previous = token_ranges.get((name, group))
                    if previous is not None:
                        bounds = torch.stack((torch.minimum(previous[0], bounds[0]),
                                              torch.maximum(previous[1], bounds[1])))
                    token_ranges[(name, group)] = bounds
            return observe

        handles = [units[ids[name]].out.register_forward_hook(token_observer(name)) for name in args.sources]
        try:
            minmax = q.calibrate(batches()) if args.act_percentile is None or args.patch_percentile_only else None
        finally:
            for handle in handles:
                handle.remove()
        token_minmax = {}
        for (name, group), bounds in token_ranges.items():
            token_minmax.setdefault(name, {})[group] = bounds.cpu().tolist()
        percentile = None
        if args.act_percentile is not None:
            percentile = q.calibrate_percentile(batches(), args.act_percentile, n_per_batch=12000)
        if args.patch_percentile_only:
            percentile_table = q.a_table[args.bit].copy()
            q.set_ranges(minmax)
            for name in args.sources:
                if name == "patch_embed":
                    q.a_table[args.bit][ids[name]] = percentile_table[ids[name]]
                    continue
                idx = ids[name]
                q.a_table[args.bit][idx] = token_group_params(
                    q.a_table[args.bit][idx], percentile_table[idx], model.patch_embed.num_patches
                )
        if args.cls_minmax_only:
            for name in args.sources:
                if name != "patch_embed":
                    idx = ids[name]
                    cls_params = act_qparams(*token_ranges[(name, "cls")], args.bit)
                    q.a_table[args.bit][idx] = token_group_params(
                        cls_params, q.a_table[args.bit][idx], model.patch_embed.num_patches
                    )
        if args.policy_range_json is not None:
            policy = json.loads(args.policy_range_json.read_text(encoding="utf-8"))
            if (policy["model"] != args.model or policy["bit"] != args.bit
                    or policy["calib_seed"] != args.calib_seed):
                raise ValueError("Policy range model, bit, and calibration seed must match this run")
            for name in args.sources:
                if name == "patch_embed":
                    continue
                cls_bounds = torch.tensor(policy["group_ranges_cls_patch"][name][0], device=device)
                patch_bounds = torch.tensor(policy["patch_percentile_ranges"][name], device=device)
                cls_params = act_qparams(*cls_bounds, args.bit)
                patch_params = act_qparams(*patch_bounds, args.bit)
                q.a_table[args.bit][ids[name]] = token_group_params(
                    cls_params, patch_params, model.patch_embed.num_patches
                )
        calibration_ranges = {name: q.ranges[ids[name]].float().cpu().tolist() for name in args.sources}
        patch_calibration_ranges = None if percentile is None else {
            name: percentile[ids[name]].float().cpu().tolist() for name in args.sources
        }
        for start in range(0, args.n, args.batch):
            end = min(start + args.batch, args.n)
            x, y = normalize(images[start:end]), labels[start:end].to(device)
            patches = model.patch_embed(x)
            first_input = patch_to_tokens(model, patches)
            clean_states, clean_logits = tail(model, first_input, 0)
            clean_states["patch_embed"] = patches
            clean_inputs = [first_input, *(clean_states[f"block{i}"] for i in range(11))]
            clean_last_cls = clean_states["block11"][:, :1]
            clean_normalized_cls = model.norm(clean_last_cls)
            clean_prediction = clean_logits.argmax(dim=1)
            clean_margin = margin(clean_logits, y)
            if start == 0:
                torch.testing.assert_close(clean_logits, model(x), atol=1e-6, rtol=1e-5)

            for source in args.sources:
                is_embed = source == "patch_embed"
                next_block = 0 if is_embed else int(source.removeprefix("block")) + 1
                source_input = x if is_embed else (
                    first_input if next_block == 1 else clean_states[f"block{next_block - 2}"]
                )
                bits = off.copy()
                bits[ids[source]] = args.bit
                w = off if args.source_quant == "a" else bits
                a = off if args.source_quant == "w" else bits
                q.apply(w, a)
                quantized = units[ids[source]].out(source_input)
                q.apply(off, off)
                clean = clean_states[source]
                cases = interventions(clean, quantized, is_embed, args.matched_norm, rng)
                runs = [(condition, state, (), None, "all", None) for condition, state in cases.items()]
                for location, blocks in [(f"block{x}", (x,)) for x in args.kv_blocks] + [
                    (group, GROUPS[group]) for group in args.kv_groups
                ]:
                    valid = tuple(index for index in blocks if index >= next_block)
                    if valid:
                        for mode in args.kv_modes:
                            for selection in args.kv_selection:
                                label = f"patch_only_clean_{mode}_{location}"
                                if selection != "all":
                                    label += f"_{selection}{args.kv_count}"
                                if args.kv_match_energy and not args.kv_head_study:
                                    label += "_matched"
                                runs.append((label, cases["patch_only"], valid, mode, selection, None))
                                if args.kv_head_study:
                                    for head in range(model.blocks[valid[0]].attn.num_heads):
                                        suffix = "_matched" if args.kv_match_energy else ""
                                        runs.append((f"{label}_head{head}{suffix}", cases["patch_only"],
                                                     valid, mode, selection, head))
                natural_logits, attention_logits = {}, {}
                measured_blocks = set()
                patch_trajectory = {}
                for condition, state, target, mode, selection, head in runs:
                    if is_embed and condition == "patch_only":
                        continue  # patch_embed has no CLS output, so both is patch_only
                    replay_from = target[0] if target and target[0] > next_block else next_block
                    if replay_from > next_block:
                        # Before the first K/V change the trajectory is exactly the patch-only run.
                        suffix_input = patch_trajectory[f"block{replay_from - 1}"]
                        prefix = {f"block{i}": patch_trajectory[f"block{i}"] for i in range(next_block, replay_from)}
                    else:
                        suffix_input = patch_to_tokens(model, state) if is_embed else state
                        prefix = {}
                    if len(target) == 1 and "observed_high" in args.kv_selection and target[0] not in measured_blocks:
                        block = target[0]
                        agreement = patch_attention_agreement(model.blocks[block], clean_inputs[block], suffix_input,
                                                             args.kv_count)
                        attention_agreement.append(pd.DataFrame({
                            "source": source, "repair_block": block,
                            "image_index": range(args.offset + start, args.offset + end),
                            **{key: values.cpu().numpy() for key, values in agreement.items()},
                        }))
                        measured_blocks.add(block)
                    repaired_energy = []
                    match_energy = args.kv_match_energy and (not args.kv_head_study or head is not None)
                    states, logits = tail(model, suffix_input, replay_from, clean_inputs, target, mode,
                                          selection, args.kv_count, repaired_energy, match_energy, head)
                    states = prefix | states
                    states[source] = state
                    if condition == "patch_only" or (is_embed and condition == "both"):
                        patch_trajectory = states
                    if condition == "both":
                        if start == 0:
                            q.apply(w, a)
                            torch.testing.assert_close(logits, model(x), atol=1e-6, rtol=1e-5)
                            q.apply(off, off)
                    if target == (11,) and mode == "cls_kv" and start == 0:
                        # The final CLS sees a clean residual, query, and all keys and values.
                        torch.testing.assert_close(logits, clean_logits, atol=1e-6, rtol=1e-5)
                    if source == "block11" and condition == "patch_only" and start == 0:
                        torch.testing.assert_close(logits, clean_logits, atol=1e-6, rtol=1e-5)
                    if condition in ("both", "cls_only", "patch_only"):
                        natural_logits[condition] = logits
                    elif target and head is None and not match_energy:
                        # K, V and K/V use different intervention scales when matching the repair energy.
                        attention_logits.setdefault((target, selection), {})[mode] = logits
                    prediction = logits.argmax(dim=1)
                    final_cls = states["block11"][:, :1]
                    normalized_cls = model.norm(final_cls)
                    row = {
                        "source": source,
                        "condition": condition,
                        "image_index": range(args.offset + start, args.offset + end),
                        "input_l2": error_energy(state - clean).sqrt().cpu().numpy(),
                        "input_nmse": nmse(clean, state).cpu().numpy(),
                        "final_cls_l2": error_energy(final_cls - clean_last_cls).sqrt().cpu().numpy(),
                        "post_norm_cls_l2": error_energy(normalized_cls - clean_normalized_cls).sqrt().cpu().numpy(),
                        "logit_delta_l2": error_energy(logits - clean_logits).sqrt().cpu().numpy(),
                        "logit_nmse": nmse(clean_logits, logits).cpu().numpy(),
                        "repair_kv_energy": sum(repaired_energy).cpu().numpy() if repaired_energy else float("nan"),
                        "accuracy": (prediction == y).cpu().numpy(),
                        "ref_accuracy": (clean_prediction == y).cpu().numpy(),
                        "margin_delta": (margin(logits, y) - clean_margin).cpu().numpy(),
                        "flip": (prediction != clean_prediction).cpu().numpy(),
                    }
                    if args.logit_components:
                        parts = logit_error_parts(clean_logits, logits)
                        if start == 0:
                            energy = parts["logit_offset_energy"] + parts["logit_scale_energy"] + parts["logit_affine_residual_energy"]
                            torch.testing.assert_close(energy, error_energy(logits - clean_logits), rtol=1e-5, atol=1e-5)
                        row.update({key: values.cpu().numpy() for key, values in parts.items()})
                        row["reference_margin"] = clean_margin.cpu().numpy()
                        centered_reference = clean_logits - clean_logits.mean(dim=1, keepdim=True)
                        scale = parts["logit_scale"][:, None]
                        restored_scale = logits + (1.0 - scale) * centered_reference
                        removed_residual = scale * centered_reference
                        row["logit_scale_restored_correct"] = restored_scale.argmax(dim=1).eq(y).cpu().numpy()
                        row["logit_residual_removed_correct"] = removed_residual.argmax(dim=1).eq(y).cpu().numpy()
                        if not is_embed:
                            cls = state[:, 0]
                            cls_norm, ref_norm = cls.norm(dim=1), clean[:, 0].norm(dim=1)
                            row["source_cls_zero_fraction"] = cls.eq(0).float().mean(dim=1).cpu().numpy()
                            row["source_cls_norm_ratio"] = (cls_norm / ref_norm.clamp_min(EPS)).cpu().numpy()
                    row_parts.append(pd.DataFrame(row))
                    trace(traces, source, condition, states, clean_states)
                baseline = natural_logits["both" if is_embed else "patch_only"]
                denom = error_energy(clean_logits).clamp_min(EPS)
                for (blocks, selection), scores in attention_logits.items():
                    if not {"k", "v", "kv"}.issubset(scores):
                        continue
                    additive = scores["k"] + scores["v"] - baseline
                    attention_interactions.append(pd.DataFrame({
                        "source": source,
                        "repair_blocks": ",".join(map(str, blocks)),
                        "patch_selection": selection,
                        "image_index": range(args.offset + start, args.offset + end),
                        "nonadditive_nmse": (error_energy(scores["kv"] - additive) / denom).cpu().numpy(),
                        "additive_prediction_nmse": nmse(clean_logits, additive).cpu().numpy(),
                        "actual_joint_nmse": nmse(clean_logits, scores["kv"]).cpu().numpy(),
                    }))
                if not is_embed:
                    cls_delta = natural_logits["cls_only"] - clean_logits
                    patch_delta = natural_logits["patch_only"] - clean_logits
                    joint_delta = natural_logits["both"] - clean_logits
                    interaction_parts.append(pd.DataFrame({
                        "source": source,
                        "image_index": range(args.offset + start, args.offset + end),
                        "nonadditive_nmse": (error_energy(joint_delta - cls_delta - patch_delta) / denom).cpu().numpy(),
                        "additive_prediction_nmse": (error_energy(cls_delta + patch_delta) / denom).cpu().numpy(),
                        "actual_joint_nmse": (error_energy(joint_delta) / denom).cpu().numpy(),
                    }))
            if start == 0 or (start // args.batch + 1) % 5 == 0 or end == args.n:
                print(f"{args.split} {end}/{args.n}, {time.perf_counter() - t0:.0f}s", flush=True)

        table = summarize(row_parts, traces, args.out)
        if interaction_parts:
            interaction = pd.concat(interaction_parts, ignore_index=True)
            interaction.drop(columns="image_index").groupby("source", sort=False).mean().to_csv(args.out / "interaction.csv")
        if attention_interactions:
            interaction = pd.concat(attention_interactions, ignore_index=True).drop(columns="image_index")
            interaction.groupby(["source", "repair_blocks", "patch_selection"], sort=False).mean().to_csv(args.out / "attention_interaction.csv")
        if attention_agreement:
            pd.concat(attention_agreement, ignore_index=True).to_csv(args.out / "attention_selection_agreement.csv", index=False)
        (args.out / "run.json").write_text(json.dumps({
            "model": args.model, "bit": args.bit, "rounding": args.rounding, "source_quantization": args.source_quant, "calib_seed": args.calib_seed, "calib_images": len(calib),
            "activation_percentile": args.act_percentile, "patch_percentile_only": args.patch_percentile_only,
            "cls_minmax_only": args.cls_minmax_only,
            "policy_range_json": None if args.policy_range_json is None else str(args.policy_range_json),
            "source_activation_ranges": calibration_ranges, "source_patch_activation_ranges": patch_calibration_ranges,
            "calibration_token_minmax": token_minmax,
            "split": args.split, "images": args.n, "image_offset": args.offset, "sources": args.sources, "matched_norm": args.matched_norm,
            "attention_repair_blocks": args.kv_blocks, "attention_repair_groups": args.kv_groups,
            "attention_repair_modes": args.kv_modes, "attention_patch_selection": args.kv_selection,
            "attention_patches_selected": args.kv_count, "attention_matches_repair_energy": args.kv_match_energy,
            "attention_per_head_repairs": args.kv_head_study,
            "logit_error_components": args.logit_components,
            "torch": torch.__version__, "device": str(device), "seconds": time.perf_counter() - t0,
        }, indent=2), encoding="utf-8")
        print(table[["source", "condition", "input_l2", "logit_nmse", "accuracy_drop_pp"]].round(4).to_string(index=False))
    finally:
        q.remove()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="deit_tiny")
    parser.add_argument("--split", choices=("rank", "test"), default="rank")
    parser.add_argument("--source-quant", choices=("wa", "w", "a"), default="wa")
    parser.add_argument("--n", type=int, default=256)
    parser.add_argument("--offset", type=int, default=0, help="First image index within the chosen split")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--bit", type=int, choices=(4, 5, 6, 8), default=5)
    parser.add_argument("--rounding", choices=("round", "trunc_zero", "floor"), default="round")
    parser.add_argument("--calib-seed", type=int, default=0)
    parser.add_argument("--act-percentile", type=float)
    parser.add_argument("--patch-percentile-only", action="store_true")
    parser.add_argument("--cls-minmax-only", action="store_true",
                        help="Use an independent CLS activation range at the same bit width")
    parser.add_argument("--image-cache-dir", type=Path,
                        help="Use an existing preprocessed ImageNet cache outside this checkout")
    parser.add_argument("--policy-range-json", type=Path,
                        help="Use CLS min-max and patch percentile bounds from a full-model policy run")
    parser.add_argument("--sources", nargs="+", choices=("patch_embed", *(f"block{i}" for i in range(12))), default=SOURCES)
    parser.add_argument("--matched-norm", type=float)
    parser.add_argument("--logit-components", action="store_true",
                        help="Record score-shift, scaling, residual error, and reference classification margin")
    parser.add_argument("--kv-blocks", nargs="+", type=int, choices=range(12), default=[])
    parser.add_argument("--kv-groups", nargs="+", choices=GROUPS, default=[])
    parser.add_argument("--kv-modes", nargs="+", choices=("k", "v", "kv", "cls", "cls_kv"), default=("kv",),
                        help="CLS modes restore the incoming CLS activation, optionally along with clean patch K/V")
    parser.add_argument("--kv-selection", nargs="+", choices=("all", "high", "low", "random", "energy", "observed_high"), default=("all",))
    parser.add_argument("--kv-match-energy", action="store_true")
    parser.add_argument("--kv-head-study", action="store_true",
                        help="Restore patch K/V for one attention head at a time alongside the all-head control")
    parser.add_argument("--kv-count", type=int, choices=range(1, 197), default=32)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "deit_token_causality" / "pilot")
    args = parser.parse_args()
    if args.n < 1 or args.batch < 1 or (args.matched_norm is not None and args.matched_norm <= 0):
        parser.error("image count, batch size and matched norm must be positive")
    if args.act_percentile is not None and not 50 < args.act_percentile < 100:
        parser.error("activation percentile must be between 50 and 100")
    if args.patch_percentile_only and args.act_percentile is None:
        parser.error("--patch-percentile-only requires --act-percentile")
    if args.cls_minmax_only and (args.act_percentile is not None or args.source_quant == "w"):
        parser.error("Independent CLS min-max requires activation quantization and min-max calibration")
    if args.policy_range_json is not None and (args.source_quant == "w" or args.act_percentile is not None
                                                or args.patch_percentile_only or args.cls_minmax_only):
        parser.error("Policy ranges require activation quantization without another range override")
    if args.kv_match_energy and not args.kv_head_study and (
        args.kv_groups or not args.kv_blocks or "all" in args.kv_selection
    ):
        parser.error("energy matching requires single-block interventions and a subset selection")
    if {"cls", "cls_kv"}.intersection(args.kv_modes) and (args.kv_groups or tuple(args.kv_selection) != ("all",)):
        parser.error("CLS restoration requires individual blocks and all patches")
    if args.kv_head_study and (not args.kv_blocks or args.kv_groups
                               or tuple(args.kv_modes) != ("kv",) or tuple(args.kv_selection) != ("all",)):
        parser.error("per-head restoration requires single-block, all-patch K/V interventions")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.image_cache_dir is not None:
        imagenet_data_mod.CACHE = args.image_cache_dir.resolve()
    default_weight, default_activation = units_mod.fake_quant_weight, units_mod.fake_quant_act
    units_mod.fake_quant_weight, units_mod.fake_quant_act = quant_fns(args.rounding)
    try:
        run(args)
    finally:
        units_mod.fake_quant_weight, units_mod.fake_quant_act = default_weight, default_activation


if __name__ == "__main__":
    main()
