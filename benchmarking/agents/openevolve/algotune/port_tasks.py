#!/usr/bin/env python3
"""Build OpenEvolve AlgoTune task dirs for the full public manifest.

Upstream OpenEvolve ships only eight AlgoTune examples. This script creates a
task directory for every row in ``tasks_full.json`` from the official reference
source in ``dataset_full``:

    initial_program.py  the reference class plus a ``run_solver()`` entry point
    evaluator.py        the shared AlgoTune evaluator adapter
    config.yaml         OpenEvolve config pointed at the local server
    meta.json           task / n / seeds / category

The eight tasks that already have a curated OpenEvolve example are copied from
``tasks_curated`` unchanged.

The generated initial program deliberately contains no ``AlgoTuneTasks`` or
``TaskFactory`` references, so it passes ``ALGOTUNE_ROBUST=1``. It is a real
implementation (the reference algorithm), which gives OpenEvolve a valid
starting point at roughly 1x.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
DATASET = REPO / "benchmarking" / "tasks" / "algotune" / "dataset_full"
MANIFEST = REPO / "benchmarking" / "tasks" / "algotune" / "tasks_full.json"
CURATED = HERE / "tasks_curated"
TEMPLATE_CONFIG = CURATED / "affine_transform_2d" / "config.yaml"
EVALUATOR = HERE / "evaluator_template.py"

MARKER = "## Official reference implementation source"


def extract_source(name: str) -> str:
    reference = DATASET / "tasks" / name / "reference.txt"
    text = reference.read_text(errors="replace")
    if MARKER in text:
        return text.split(MARKER, 1)[1].lstrip("\n")
    return (DATASET / "tasks" / name / "task_source.py").read_text(errors="replace")


def strip_algotune(source: str) -> str:
    """Remove the AlgoTune base import/decorator and provide a tiny Task stub."""
    lines: list[str] = []
    for line in source.splitlines():
        if re.match(r"^from AlgoTuneTasks\.base import\b", line):
            lines.extend(
                [
                    "class Task:",
                    "    def __init__(self, **kwargs):",
                    "        pass",
                ]
            )
            continue
        if re.match(r"^(from|import) AlgoTuneTasks\b", line):
            continue
        if re.match(r"^@register_task\(", line):
            continue
        if "AlgoTuneTasks" in line or "TaskFactory" in line:
            # Robust AlgoTune forbids these substrings even in comments.
            continue
        lines.append(line)
    return "\n".join(lines)


def find_task_class(source: str) -> str:
    match = re.search(r"^class\s+(\w+)\(Task\)", source, re.MULTILINE)
    if not match:
        raise ValueError("no class ...(Task) found in reference source")
    return match.group(1)


def build_initial_program(name: str, source: str) -> str:
    cleaned = strip_algotune(source)
    cls = find_task_class(cleaned)
    if "AlgoTuneTasks" in cleaned or "TaskFactory" in cleaned:
        raise ValueError(f"{name}: forbidden AlgoTune reference remains")
    return (
        "# EVOLVE-BLOCK-START\n"
        f'"""OpenEvolve initial program for {name}.\n\n'
        "This is the official reference algorithm with a run_solver entry point.\n"
        '"""\n'
        f"{cleaned.rstrip()}\n\n\n"
        "def run_solver(problem):\n"
        f"    return {cls}().solve(problem)\n"
        "# EVOLVE-BLOCK-END\n"
    )


def build_config(name: str, n: int, description: str) -> str:
    import yaml

    config = yaml.safe_load(TEMPLATE_CONFIG.read_text())
    config["max_code_length"] = max(int(config.get("max_code_length", 20000)), 40000)
    config["checkpoint_interval"] = 1
    config["max_iterations"] = 100
    algotune = config.setdefault("algotune", {})
    algotune["data_size"] = n
    algotune["timeout"] = max(int(algotune.get("timeout", 300)), 600)
    algotune["num_trials"] = 5
    algotune["num_runs"] = 3
    algotune["warmup_runs"] = 1
    prompt = (
        "You are an expert algorithm engineer. Optimize the `solve` method of "
        "the program while preserving the `run_solver(problem)` entry point and "
        "returning exactly the same structure as the reference. Correctness "
        "comes first; faster is better.\n\n"
        f"Task: {name}\n\n{description[:6000]}\n"
    )
    prompt_cfg = config.setdefault("prompt", {})
    prompt_cfg["system_message"] = prompt
    prompt_cfg.setdefault("num_top_programs", 3)
    prompt_cfg.setdefault("num_diverse_programs", 2)
    prompt_cfg["include_artifacts"] = True
    return yaml.safe_dump(config, sort_keys=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(HERE / "tasks_full_ported"))
    parser.add_argument("--tasks", default=None, help="Comma-separated subset")
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST.read_text())
    if args.tasks:
        wanted = {item.strip() for item in args.tasks.split(",") if item.strip()}
        manifest = [row for row in manifest if row["name"] in wanted]
    output = Path(args.output)
    if args.clean and output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    generated = 0
    curated = 0
    for row in manifest:
        name = row["name"]
        target = output / name
        if (CURATED / name / "initial_program.py").exists():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(
                CURATED / name,
                target,
                ignore=shutil.ignore_patterns("__pycache__", "openevolve_output"),
            )
            curated += 1
            print(f"curated   {name}")
            continue

        source = extract_source(name)
        description = (DATASET / "tasks" / name / "description.txt").read_text(
            errors="replace"
        )
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True)
        (target / "initial_program.py").write_text(
            build_initial_program(name, source)
        )
        (target / "config.yaml").write_text(
            build_config(name, int(row.get("n", 100)), description)
        )
        shutil.copyfile(EVALUATOR, target / "evaluator.py")
        (target / "meta.json").write_text(
            json.dumps(
                {
                    "task": name,
                    "n": row.get("n"),
                    "seeds": row.get("seeds", [1, 2]),
                    "category": row.get("category", ""),
                    "source": "generated",
                },
                indent=2,
            )
            + "\n"
        )
        generated += 1
        print(f"generated {name} n={row.get('n')}")

    print(f"wrote {len(manifest)} tasks: {curated} curated, {generated} generated -> {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
