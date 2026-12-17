import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# The shared evaluator CLI. Every KernelBench agent (recursive, optimizer-agent,
# OpenEvolve) evaluates through this file so scores are identical.
# Generated task dirs live at .../benchmarking/agents/openevolve/kernelbench/
# tasks/level_<L>/pid_<N>/evaluator.py; five levels up is benchmarking/.
EVALUATOR = Path(
    os.environ.get(
        "KERNELBENCH_EVALUATOR",
        str(HERE.parents[5] / "tasks" / "kernelbench" / "evaluate.py"),
    )
)


def _env_int(name, default):
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def detect_cuda_implementation(source: str) -> dict:
    """Heuristic: does this candidate define and launch a CUDA kernel?

    The KernelBench task is a CUDA-kernel benchmark. A pure-PyTorch solution,
    a Triton kernel, or the reference-wrapper seed is not an implementation of
    the task. We require a CUDA ``__global__`` kernel plus an explicit launch
    (``<<<...>>>`` or ``cudaLaunch*``). ``KERNELBENCH_REQUIRE_CUDA=0`` disables
    the gate if a non-CUDA comparison is ever wanted.
    """
    text = source or ""
    has_global = "__global__" in text
    has_launch = "<<<" in text or "cudaLaunch" in text
    has_load_inline = "load_inline" in text or "cpp_extension.load" in text
    has_cuda_header = any(
        header in text
        for header in (
            "cuda_runtime.h",
            "cublas_v2.h",
            "cuda.h",
            "cooperative_groups.h",
            "cuda_fp16.h",
        )
    )
    has_cuda_api = any(
        api in text
        for api in ("cudaMalloc", "cudaMemcpy", "cudaFree", "cudaStream")
    )
    has_triton = "@triton.jit" in text or "triton.jit" in text

    evidence = []
    if has_global:
        evidence.append("__global__")
    if has_launch:
        evidence.append("kernel_launch")
    if has_load_inline:
        evidence.append("load_inline")
    if has_cuda_header:
        evidence.append("cuda_header")
    if has_cuda_api:
        evidence.append("cuda_api")
    if has_triton:
        evidence.append("triton")
    return {
        "has_cuda": bool(has_global and has_launch),
        "evidence": ",".join(evidence) or "none",
        "has_global": has_global,
        "has_launch": has_launch,
        "has_load_inline": has_load_inline,
        "has_triton": has_triton,
    }


def _cuda_gate_enabled() -> bool:
    value = os.environ.get("KERNELBENCH_REQUIRE_CUDA", "1").strip().lower()
    return value not in ("0", "false", "no", "off")


def evaluate(program_path: str) -> dict:
    """Evaluate ``program_path`` with the shared KernelBench evaluator."""
    try:
        source = Path(program_path).read_text(errors="replace")
    except OSError as exc:
        return {
            "combined_score": 0.0,
            "valid": False,
            "compiled": False,
            "correctness": False,
            "cuda_implementation": False,
            "cuda_evidence": "unreadable",
            "error": f"could not read candidate: {exc}",
        }

    heuristic = detect_cuda_implementation(source)
    if _cuda_gate_enabled() and not heuristic["has_cuda"]:
        return {
            "combined_score": 0.0,
            "valid": False,
            "compiled": False,
            "correctness": False,
            "cuda_implementation": False,
            "cuda_evidence": heuristic["evidence"],
            "error": (
                "CUDA heuristic: no CUDA kernel implementation detected "
                "(need a __global__ kernel plus a <<<>>> or cudaLaunch launch). "
                f"evidence={heuristic['evidence']}"
            ),
        }

    reference = HERE / "reference.py"
    env = os.environ.copy()
    env.setdefault("PYTHONPATH", os.pathsep.join([str(EVALUATOR.parent), os.environ.get("PYTHONPATH", "")]))
    proc = subprocess.run(
        [sys.executable, str(EVALUATOR), "--solution", str(program_path), "--reference", str(reference)],
        capture_output=True,
        text=True,
        env=env,
        timeout=float(os.environ.get("KERNELBENCH_EVAL_TIMEOUT", 3600)),
    )
    marker = "=== Evaluation Result ==="
    for line in reversed((proc.stdout or "").splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            result = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "combined_score" in result:
            result["cuda_implementation"] = heuristic["has_cuda"]
            result["cuda_evidence"] = heuristic["evidence"]
            return result
    return {
        "combined_score": 0.0,
        "valid": False,
        "compiled": False,
        "correctness": False,
        "cuda_implementation": heuristic["has_cuda"],
        "cuda_evidence": heuristic["evidence"],
        "error": (proc.stderr or proc.stdout or "evaluator produced no result")[-1000:],
    }
