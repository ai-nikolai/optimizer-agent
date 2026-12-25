#!/usr/bin/env python3
"""Build interactive-viewer CSVs for the benchmark result rows.

Unlike ``collect_results.py`` (which assumes one experiment tree with a
metadata-driven method name), the benchmark results live in several family
directories.  This script maps each reported row to its source tree and writes
the same CSV set the Dash viewer (``interactive.py``) expects, using the row
label as ``method_name``:

  optimizer-agent rows -> <family>/<task>/summary.json
  OpenEvolve rows      -> <task>/openevolve_output/checkpoints/*
                          + <task>/token_usage.jsonl

Example:
    python analysis/collect_benchmark_runs.py \
        --logs /home/nr1713/logs \
        --output-dir /home/nr1713/logs/analysis \
        --version benchmark
    python analysis/interactive.py \
        --data-dir /home/nr1713/logs/analysis --version benchmark
"""

import argparse
import glob
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import collect_results as cr  # noqa: E402

REPO = HERE.parent

# optimizer-agent rows: label -> family directory globs (each holds task dirs
# with summary.json).
OA_ROWS = [
    ("AlgoTune · recursive no-debug",
     ["at_full/full_algotune_recursive_1702_shard*"]),
    ("AlgoTune · recursive + debug",
     ["at_full/full_algotune_recursive_debug_1822_shard*"]),
    ("AlgoTune · advanced no-debug",
     ["at_full/advanced_resume_shard*"]),
    ("AlgoTune · advanced + debug",
     ["at_full/full_algotune_advanced_debug_1853_shard*"]),
    ("KernelBench · recursive no-debug",
     ["kb_full/kb_full_recursive_s*"]),
    ("KernelBench · recursive + debug",
     ["kb_full/kb_full_recursive_debug_s*"]),
    ("KernelBench · advanced no-debug",
     ["kb_full/kb_full_advanced_s*"]),
    ("KernelBench · advanced + debug",
     ["kb_full/kb_full_advanced_debug_s*"]),
    ("KernelBench · Best-of-N (no context)",
     ["kb_full/kb_full_bestone_s*"]),
]

# OpenEvolve rows: label -> (task dir glob, pid mode)
OE_ROWS = [
    ("AlgoTune · OpenEvolve",
     "benchmarking/agents/openevolve/algotune/tasks_full_ported/*", "name"),
    ("KernelBench · OpenEvolve (CUDA)",
     "benchmarking/agents/openevolve/kernelbench/tasks/level_1/pid_*", "pid"),
]


def _scores_from(metrics):
    return {
        "compiled": metrics.get("compiled"),
        "loading_success": metrics.get("loading_success"),
        "correctness": metrics.get("correctness"),
        "runtime_custom_ms": metrics.get("runtime_custom_ms"),
        "runtime_original_ms": metrics.get("runtime_original_ms"),
        "combined_score": metrics.get("combined_score"),
    }


def _row(label, pid, iteration, scores, usage, sample=None):
    return {
        "method_name": label,
        "problem_id": str(pid),
        "iteration": iteration,
        "island": None,
        "sample": sample,
        "compiled": scores.get("compiled"),
        "loading_success": scores.get("loading_success"),
        "correctness": scores.get("correctness"),
        "runtime_custom_ms": scores.get("runtime_custom_ms"),
        "runtime_original_ms": scores.get("runtime_original_ms"),
        "combined_score": scores.get("combined_score"),
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "total_tokens": int(usage.get("total_tokens") or 0),
        "llm_calls": int(usage.get("calls") or 0),
    }


def collect_optimizer_agent(logs):
    rows = []
    for label, globs in OA_ROWS:
        for family_glob in globs:
            for family in sorted(glob.glob(str(Path(logs) / family_glob))):
                for summary_path in sorted(glob.glob(family + "/*/summary.json")):
                    try:
                        summary = json.loads(Path(summary_path).read_text())
                    except (OSError, ValueError):
                        continue
                    pid = cr.problem_id(Path(summary_path))
                    for entry in summary.get("history") or []:
                        rows.append(
                            _row(
                                label,
                                pid,
                                entry.get("iteration"),
                                entry.get("scores") or {},
                                entry.get("token_usage") or {},
                                sample=entry.get("sample"),
                            )
                        )
    return rows


def _ckpt_number(path):
    match = re.search(r"(\d+)$", path.name)
    return int(match.group(1)) if match else None


def collect_openevolve(repo):
    rows = []
    for label, task_glob, pid_mode in OE_ROWS:
        for task_dir in sorted(glob.glob(str(Path(repo) / task_glob))):
            task_dir = Path(task_dir)
            ckpt_root = task_dir / "openevolve_output" / "checkpoints"
            token_file = task_dir / "token_usage.jsonl"
            if not ckpt_root.is_dir() or not token_file.exists():
                continue
            pid = task_dir.name
            if pid_mode == "pid":
                match = re.search(r"(\d+)$", task_dir.name)
                pid = match.group(1) if match else task_dir.name
            try:
                tokens = [
                    int(json.loads(line).get("total_tokens") or 0)
                    for line in token_file.read_text().splitlines()
                    if line.strip()
                ]
            except (OSError, ValueError):
                continue
            prev = 0
            checkpoints = []
            for ckpt in ckpt_root.iterdir():
                number = _ckpt_number(ckpt)
                if number is not None and (ckpt / "best_program_info.json").exists():
                    checkpoints.append((number, ckpt))
            for number, ckpt in sorted(checkpoints):
                try:
                    info = json.loads((ckpt / "best_program_info.json").read_text())
                except (OSError, ValueError):
                    continue
                upper = min(number, len(tokens))
                usage = {
                    "total_tokens": sum(tokens[prev:upper]),
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "calls": max(0, upper - prev),
                }
                prev = max(prev, upper)
                rows.append(
                    _row(label, pid, number, info.get("metrics") or {}, usage)
                )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", default="/home/nr1713/logs")
    parser.add_argument("--repo", default=str(REPO))
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--version", default="benchmark")
    args = parser.parse_args()

    output_dir = Path(args.output_dir or Path(args.logs) / "analysis").resolve()
    rows = collect_optimizer_agent(args.logs) + collect_openevolve(args.repo)
    if not rows:
        raise SystemExit("no rows collected")
    n_rows, n_methods = cr.build_tables(rows, args.version, output_dir)
    print(
        f"Wrote {n_rows} rows for {n_methods} method(s) to {output_dir} "
        f"(version={args.version})"
    )


if __name__ == "__main__":
    main()
