"""Run reproducible DeiT quantization interventions within a wall-clock budget."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
SWEEP = ("patch_embed", *(f"block{i}" for i in range(12)))
FRONT = ("patch_embed", "block0")
MILESTONES = ("patch_embed", "block0", "block4", "block8", "block11")


@dataclass(frozen=True)
class Job:
    name: str
    module: str
    flags: tuple[str, ...]
    marker: str = "run.json"


def token_job(name, bit=5, seed=0, n=2000, sources=MILESTONES, extra=(), model="deit_tiny", split="rank", source_quant="wa"):
    flags = ("--model", model, "--bit", str(bit), "--calib-seed", str(seed), "--split", split,
             "--n", str(n), "--batch", "48", "--source-quant", source_quant, "--sources", *sources, *extra)
    return Job(name, "exp_deit_token_causality", flags)


def allocation_job(bit, seed, split):
    flags = ("--split", split, "--bit", str(bit), "--calib-seed", str(seed), "--batch", "80")
    if split == "rank":
        flags += ("--n", "2000")
    return Job(f"allocation_w{bit}a{bit}_s{seed}_{split}", "exp_deit_token_allocation", flags, f"{split}_w{bit}a{bit}_seed{seed}.csv")


def jobs(include_small):
    yield token_job("attention_w5a5_s0", sources=FRONT,
                    extra=("--kv-blocks", "4", "8", "9", "10", "11", "--kv-groups", "early", "middle", "late", "all", "--kv-modes", "kv"))
    yield token_job("attention_heldout_w5a5_s0", sources=FRONT, split="test",
                    extra=("--kv-blocks", "4", "10", "11", "--kv-groups", "late", "--kv-modes", "k", "v", "kv"))
    yield allocation_job(5, 0, "test")
    yield allocation_job(5, 1, "test")
    yield token_job("allocation_mechanism_w6a6_s0", bit=6, sources=FRONT,
                    extra=("--kv-blocks", "4", "10", "11", "--kv-groups", "late", "--kv-modes", "k", "v", "kv"))
    for seed in range(5):
        for bit in (5, 6):
            yield token_job(f"layer_sweep_w{bit}a{bit}_s{seed}", bit=bit, seed=seed, sources=SWEEP)
    for bit, seed in ((5, 1), (6, 1)):
        yield token_job(f"attention_w{bit}a{bit}_s{seed}", bit=bit, seed=seed, sources=FRONT,
                        extra=("--kv-blocks", "4", "10", "11", "--kv-groups", "late", "--kv-modes", "k", "v", "kv"))
    if include_small:
        yield token_job("small_w5a5_s0", model="deit_small", n=1000, sources=SWEEP)
        yield token_job("small_attention_w5a5_s0", model="deit_small", n=1000, sources=FRONT,
                        extra=("--kv-blocks", "4", "10", "11", "--kv-groups", "late", "--kv-modes", "kv"))
        yield token_job("small_w6a6_s1", model="deit_small", bit=6, seed=1, n=1000, sources=SWEEP)
    for bit in (5, 6):
        for seed in (0, 1):
            for quant in ("w", "a"):
                yield token_job(f"source_{quant}_w{bit}a{bit}_s{seed}", bit=bit, seed=seed, source_quant=quant)
    for bit, seed in ((5, 1), (6, 0)):
        for magnitude in (0.5, 1.0, 2.0, 4.0):
            yield token_job(f"matched_w{bit}a{bit}_s{seed}_l2_{magnitude:g}", bit=bit, seed=seed, n=1000,
                            extra=("--matched-norm", str(magnitude)))
    for bit in (5, 6):
        for seed in range(5):
            if bit == 5 and seed < 2:
                continue
            yield allocation_job(bit, seed, "test")
    yield token_job("layer_sweep_w5a5_s0_rank5000", n=5000, sources=SWEEP)
    yield token_job("layer_sweep_w6a6_s0_rank5000", bit=6, n=5000, sources=SWEEP)


def policy_job(bit, seed, split, *, percentile=99.99, variants=(), n=None):
    flags = ("--split", split, "--bit", str(bit), "--calib-seed", str(seed), "--batch", "80",
             "--percentile", str(percentile))
    if n is not None:
        flags += ("--n", str(n))
    if variants:
        flags += ("--variants", *variants)
    return Job(f"policy_small_w{bit}a{bit}_s{seed}_{split}_p{percentile:g}", "exp_deit_small_policy", flags)


def extended_jobs():
    focus = ("uniform", "middle45_shared", "middle45_patch", "late_cls8", "middle45_patch_late_cls8")
    for seed in (0, 1):
        yield policy_job(5, seed, "rank", n=2000)
    yield policy_job(5, 0, "test", variants=focus)

    for bit in (5, 6):
        for seed in (0, 1):
            yield Job(f"policy_small_scope_w{bit}a{bit}_s{seed}", "exp_deit_small_policy",
                      ("--bit", str(bit), "--calib-seed", str(seed), "--split", "rank",
                       "--n", "2000", "--batch", "80", "--variants", "uniform", "--scope-study"))

    for bit, seed in ((5, 0), (6, 0), (5, 1), (6, 1)):
        yield Job(f"policy_small_group_ranges_w{bit}a{bit}_s{seed}", "exp_deit_small_policy",
                  ("--bit", str(bit), "--calib-seed", str(seed), "--split", "test", "--n", "2000",
                   "--batch", "80", "--variants", "uniform", "late_cls8", "all_cls8", "--group-study"))

    for bit, seed in ((5, 0), (6, 0), (5, 1), (6, 1)):
        yield Job(f"policy_small_cascade_w{bit}a{bit}_s{seed}", "exp_deit_small_policy",
                  ("--bit", str(bit), "--calib-seed", str(seed), "--split", "test", "--n", "2000",
                   "--batch", "80", "--variants", "uniform", "--cascade-study"))

    for model in ("vit_tiny", "deit3_small"):
        for bit in (5, 6):
            yield token_job(f"general_{model}_w{bit}a{bit}_s0", model=model, bit=bit, n=1000, sources=SWEEP)
        yield token_job(f"general_{model}_attention_w5a5_s0", model=model, n=1000, sources=FRONT, split="test",
                        extra=("--kv-blocks", "4", "11", "--kv-groups", "late", "--kv-modes", "kv"))

    for model in ("deit_tiny", "deit_small"):
        source_names = ("block0", "block5") if model == "deit_small" else FRONT
        for bit, seed in ((5, 0), (5, 1), (6, 0)):
            yield token_job(f"cls_kv_factorial_{model}_w{bit}a{bit}_s{seed}", model=model, bit=bit, seed=seed,
                            n=1000, sources=source_names, split="test",
                            extra=("--kv-blocks", "8", "10", "11", "--kv-modes", "kv", "cls", "cls_kv"))

    for bit in (5, 6):
        for mode in ("trunc_zero", "floor"):
            for model in ("deit_tiny", "deit_small"):
                for seed in (0, 1, 2):
                    n = 2000 if model == "deit_tiny" else 1000
                    if seed == 0 or bit == 6:
                        sources = SWEEP
                    else:
                        sources = MILESTONES
                    yield token_job(f"rounding_{model}_{mode}_w{bit}a{bit}_s{seed}", model=model, bit=bit,
                                    seed=seed, n=n, sources=sources, extra=("--rounding", mode))

    for model, bit, mode in (("deit_tiny", 6, "floor"), ("deit_tiny", 6, "trunc_zero"),
                              ("deit_small", 5, "floor"), ("deit_small", 6, "trunc_zero")):
        yield token_job(f"rounding_attention_{model}_{mode}_w{bit}a{bit}_s0", model=model, bit=bit, n=1000,
                        sources=FRONT, split="test",
                        extra=("--rounding", mode, "--kv-blocks", "4", "11", "--kv-groups", "late"))

    for model, bit, seed in (("deit_tiny", 5, 0), ("deit_tiny", 5, 1),
                              ("deit_tiny", 6, 0), ("deit_small", 5, 0), ("deit_small", 5, 1)):
        source_names = ("block0", "block5") if model == "deit_small" else FRONT
        for count in (8, 32, 64):
            if bit == 6 and count != 32:
                continue
            yield token_job(f"selective_{model}_w{bit}a{bit}_s{seed}_n{count}", model=model, bit=bit, seed=seed,
                            n=1000, sources=source_names, split="test",
                            extra=("--kv-blocks", "10", "11", "--kv-modes", "kv",
                                   "--kv-selection", "all", "high", "low", "random", "energy",
                                   "--kv-count", str(count)))

    for model, bit, seed in (("deit_tiny", 5, 0), ("deit_tiny", 6, 0), ("deit_small", 5, 0)):
        source_names = ("block0", "block5") if model == "deit_small" else FRONT
        for count in (16, 32):
            yield token_job(f"selective_matched_{model}_w{bit}a{bit}_s{seed}_n{count}", model=model,
                            bit=bit, seed=seed, n=1000, split="test", sources=source_names,
                            extra=("--kv-blocks", "10", "11", "--kv-selection", "high", "low", "random",
                                   "energy", "observed_high", "--kv-count", str(count), "--kv-match-energy"))

    yield policy_job(5, 1, "test", variants=focus)
    for seed in (0, 1):
        yield policy_job(6, seed, "rank", n=2000)
        yield policy_job(6, seed, "test", variants=focus)

    for seed in (0, 1, 2):
        for percentile in (99.9, 99.999):
            yield policy_job(5, seed, "rank", percentile=percentile, n=2000,
                             variants=("uniform", "middle45_shared", "middle45_patch", "middle456_patch"))

    for model in ("deit_tiny", "deit_small", "vit_tiny", "deit3_small"):
        for bit in (4, 8):
            yield token_job(f"general_{model}_w{bit}a{bit}_s0", model=model, bit=bit, n=1000, sources=MILESTONES)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--budget-min", type=float, default=380)
    p.add_argument("--no-budget", action="store_true")
    p.add_argument("--extended", action="store_true")
    p.add_argument("--small", action="store_true")
    p.add_argument("--preview", action="store_true")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "deit_token_causality" / "suite")
    p.add_argument("--wait-for", type=Path)
    args = p.parse_args()
    if args.budget_min <= 0:
        p.error("--budget-min must be positive")
    queue = list(jobs(args.small)) + (list(extended_jobs()) if args.extended else [])
    if args.preview:
        print("\n".join(job.name for job in queue))
        return

    deadline = None if args.no_budget else time.monotonic() + args.budget_min * 60
    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / "status.jsonl"
    stop_file = args.out / "stop.requested"
    child_env = dict(os.environ, HF_HUB_OFFLINE="1")

    def record(job, status, **details):
        entry = {"job": job, "status": status, "time_unix": time.time(), **details}
        with log_path.open("a", encoding="utf-8") as log:
            log.write(json.dumps(entry) + "\n")
        print(job, status, details, flush=True)

    if args.wait_for is not None:
        print(f"Waiting for {args.wait_for} (up to 10 minutes)", flush=True)
        wait_end = min(deadline or float("inf"), time.monotonic() + 600)
        while not args.wait_for.exists() and time.monotonic() < wait_end:
            time.sleep(5)

    for job in queue:
        if stop_file.is_file():
            record(job.name, "stopped_before_job")
            break
        output = args.out / job.name
        marker = output / job.marker
        if marker.is_file() and (output / "suite_complete.json").is_file():
            record(job.name, "skipped_complete")
            continue
        remaining = None if deadline is None else deadline - time.monotonic()
        if remaining is not None and remaining < 60:
            record(job.name, "budget_reached")
            break
        output.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        cmd = (sys.executable, "-u", "-m", f"src.{job.module}", *job.flags, "--out", str(output))
        record(job.name, "running", remaining_min=None if remaining is None else round(remaining / 60, 1))
        with (output / "stdout.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(cmd, cwd=ROOT, env=child_env, stdout=log, stderr=subprocess.STDOUT)
            interruption = None
            while process.poll() is None:
                if stop_file.is_file():
                    interruption = "stopped_during_job"
                elif deadline is not None and time.monotonic() >= deadline:
                    interruption = "budget_reached_during_job"
                if interruption is not None:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                    break
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        if interruption is not None:
            record(job.name, interruption)
            break
        seconds = round(time.monotonic() - started, 1)
        if process.returncode == 0 and marker.is_file():
            (output / "suite_complete.json").write_text(json.dumps({"seconds": seconds}), encoding="utf-8")
            record(job.name, "complete", seconds=seconds)
        else:
            record(job.name, "failed", seconds=seconds, exit_code=process.returncode, log=str(output / "stdout.log"))
    record("suite", "finished")


if __name__ == "__main__":
    main()
