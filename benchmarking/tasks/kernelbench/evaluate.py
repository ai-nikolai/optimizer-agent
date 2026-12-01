#!/usr/bin/env python3
"""KernelBench evaluator adapter for optimizer-agent.

This is the task-specific evaluator (allowed and expected): it calls
``robust_kernelbench``'s evaluator and maps its result to the generic contract
used by optimizer-agent.

It accepts the same ``--solution`` / ``--reference`` interface as every other
evaluator. Both files contain KernelBench problem code; the reference defines
``Model``, ``get_inputs`` and ``get_init_inputs``, and the candidate should
define ``ModelNew``.

Runtime knobs (all optional, as environment variables so the generic agent does
not need evaluator-specific flags):
    KB_NUM_CORRECT_TRIALS=5
    KB_NUM_PERF_TRIALS=3
    KB_ATOL=...
    KB_RTOL=...
    KB_FLUSH_L2=1
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

MARKER = "=== Evaluation Result ==="

# The evaluator is robust_kernelbench's own; point ROBUST_KERNELBENCH_ROOT at
# that checkout (the launchers export it).
ROBUST_KB_ROOT = Path(
    os.environ.get("ROBUST_KERNELBENCH_ROOT", str(Path.home() / "robust_kernelbench"))
)
if str(ROBUST_KB_ROOT) not in sys.path:
    sys.path.insert(0, str(ROBUST_KB_ROOT))


def _env_int(name, default):
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_float(name, default=None):
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _error_from(result, metadata):
    for key in ("main_error", "main_traceback"):
        if result.get(key):
            return str(result[key])
    for key in ("compilation_error", "runtime_error", "execution_error"):
        if metadata.get(key):
            return str(metadata[key])
    for key in ("compilation_output", "runtime_output"):
        if metadata.get(key):
            return str(metadata[key])
    return ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--solution", required=True)
    parser.add_argument("--reference", required=True)
    args = parser.parse_args()

    solution_path = Path(args.solution).resolve()
    reference_path = Path(args.reference).resolve()
    workdir = solution_path.parent
    build_root = os.environ.get("KB_BUILD_ROOT") or os.environ.get("KERNEL_BUILD_ROOT")
    if build_root:
        key = hashlib.sha1(str(solution_path).encode("utf-8")).hexdigest()[:12]
        build_root = Path(build_root) / key
        build_root.mkdir(parents=True, exist_ok=True)
    else:
        build_root = workdir

    result = {
        "combined_score": float("-inf"),
        "valid": False,
        "compiled": False,
        "loading_success": False,
        "correctness_success": False,
        "correctness": False,
        "timing_success": False,
        "runtime_custom_ms": None,
        "runtime_original_ms": None,
        "runtime": None,
        "runtime_original": None,
        "correctness_status": None,
        "is_reference_copy": None,
        "source_similarity": None,
        "improved": False,
        "error_kind": "",
        "error": "",
    }

    try:
        import torch
        from robust_kernelbench.evaluate_single import eval_kernel_against_ref

        if not torch.cuda.is_available():
            result["error"] = "CUDA is not available in the evaluator environment"
        else:
            kernel_result = eval_kernel_against_ref(
                original_model_src=reference_path.read_text(),
                custom_model_src=solution_path.read_text(),
                seed_num=42,
                num_correct_trials=_env_int("KB_NUM_CORRECT_TRIALS", 5),
                num_perf_trials=_env_int("KB_NUM_PERF_TRIALS", 3),
                verbose=False,
                measure_performance=True,
                build_dir=str(build_root / "kb_build_ref"),
                build_dir_new=str(build_root / "kb_build_new"),
                device=torch.device("cuda:0"),
                atol=_env_float("KB_ATOL"),
                rtol=_env_float("KB_RTOL"),
                flush_l2=os.environ.get("KB_FLUSH_L2", "1") not in ("0", "false", "False"),
                timeout_s=_env_float("KB_EVAL_TIMEOUT"),
                improvement_epsilon=_env_float("KB_IMPROVEMENT_EPSILON", 0.0),
            )
            data = (
                kernel_result.model_dump()
                if hasattr(kernel_result, "model_dump")
                else vars(kernel_result)
            )
            metadata = data.get("metadata") or {}
            runtime = data.get("runtime")
            runtime_original = data.get("runtime_original")
            correctness = bool(data.get("correctness"))
            timing_success = bool(data.get("timing_success"))
            score = (
                float(runtime_original) / float(runtime)
                if correctness
                and timing_success
                and runtime
                and runtime_original
                and float(runtime) > 0
                else float("-inf")
            )
            result.update(
                {
                    "combined_score": score,
                    "valid": correctness,
                    "compiled": bool(data.get("compiled")),
                    "loading_success": bool(data.get("loading_success")),
                    "correctness_success": bool(data.get("correctness_success")),
                    "correctness": correctness,
                    "timing_success": timing_success,
                    "runtime_custom_ms": runtime,
                    "runtime_original_ms": runtime_original,
                    "runtime": runtime,
                    "runtime_original": runtime_original,
                    "correctness_status": data.get("correctness_status"),
                    "is_reference_copy": data.get("is_reference_copy"),
                    "source_similarity": data.get("source_similarity"),
                    "improved": bool(data.get("improved")),
                    "error_kind": metadata.get("error_kind", ""),
                    "error": _error_from(data, metadata),
                }
            )
    except ModuleNotFoundError as exc:  # explicit remediation for the one required checkout
        if "robust_kernelbench" in str(exc):
            result["error"] = (
                "robust_kernelbench is not importable. Clone "
                "https://github.com/ai-nikolai/robust_kernelbench, "
                "export ROBUST_KERNELBENCH_ROOT, and `pip install -e` it "
                "(see benchmarking/AGENTS.md section 2)."
            )
        else:
            result["error"] = f"{type(exc).__name__}: {exc}"
    except Exception as exc:  # noqa: BLE001 - always emit a parseable result
        result["error"] = f"{type(exc).__name__}: {exc}"

    print(MARKER)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
