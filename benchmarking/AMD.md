# Running the benchmarks on AMD (ROCm / MI300X)

This page covers the `optimizer-agent` side of the AMD port. The KernelBench
**evaluator** lives in a separate repository; its contract and hand-off are in
`benchmarking/ROBUST_KERNELBENCH_AMD_HANDOFF.md`.

The goal is that the same launchers work on both NVIDIA (conda + CUDA) and AMD
(venv + ROCm) without editing them per site. The shared logic is in
`benchmarking/scripts/slurm_env.sh`.

---

## 1. Verified environment (MI300X cluster)

| Item | Value |
|---|---|
| Scheduler | Slurm; only partition `gpu`; one node `hx6-a05-01` with 8× MI300X |
| Node resources | 128 CPUs, ~2.3 TB RAM, `gres/gpu:mi300x=8` |
| Scratch | **no `scratch` GRES** — use `$TMPDIR` |
| ROCm | 7.2.4 at `/opt/rocm-7.2.4`, `hipcc` 7.2.53211 |
| Python | `/home/nr1713/.venvs/env_kb2` (uv venv, **no `pip` module**) |
| torch | `2.12.1+rocm7.2`, `IS_HIP=True`, `gfx942`, 192 GB per GPU |
| Triton | 3.7.1 |
| vLLM / SGLang | **not installed** |
| Login node | cannot `import torch` (missing `libatomic.so.1`); run GPU work via `sbatch` |
| `srun` | interactive jobs are rejected; use `sbatch` |

What was verified end-to-end:

- CUDA-style `torch.utils.cpp_extension.load_inline` compiles (hipifies) and
  runs correctly on MI300X.
- `robust_kernelbench.evaluate_single` compiled a solution, passed 3/3
  correctness trials, and timed it — when build dirs were absolute.
- `HIP_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` both isolate a single GPU.

---

## 2. Quick start

Run from the repository root (importing from `$HOME` shadows the
`robust_kernelbench` package; see §7).

```bash
cd /home/nr1713/optimizer-agent

# Agent + evaluator environment. The launchers activate it themselves when
# AGENT_VENV is set; otherwise they fall back to conda env_kb2.
export AGENT_VENV=/home/nr1713/.venvs/env_kb2
# The finished AMD port lives in the v2 worktree; the venv's editable install
# still maps to the legacy checkout, so point ROBUST_KERNELBENCH_ROOT here.
export ROBUST_KERNELBENCH_ROOT=/home/nr1713/robust_kernelbench-v2

# Either install a ROCm vLLM, or use an existing OpenAI-compatible endpoint:
export EXTERNAL_SERVER=1
export MODEL_URL=http://<host>:<port>
export MODEL_NAME=<served-model-name>
export MODEL_API_KEY=<token-if-needed>

# Smoke: 1 AlgoTune task, 1 round (CPU side; needs only numpy/scipy).
LIMIT=1 ROUNDS=1 sbatch --time=00:30:00 \
  benchmarking/agents/optimizer-agent/algotune/run_slurm.sh

# Smoke: 2 KernelBench problems, 1 round (server + evaluator; 2 GPUs).
PROBLEM_START=1 PROBLEM_END=2 ROUNDS=1 \
  EXPERIMENT_NAME=amd_smoke \
  sbatch --time=01:00:00 benchmarking/agents/recursive/run_slurm.sh
```

Check status and logs:

```bash
squeue -u $USER -o "%.10i %.28j %.10T %.11M %R"
tail -f logs/<job-name>_<jobid>.out
```

---

## 3. Environment variables

All are optional; the defaults reproduce the NVIDIA behaviour.

| Variable | Meaning |
|---|---|
| `OA_BACKEND=amd\|nvidia` | force platform detection instead of probing |
| `AGENT_VENV=/path/venv` | agent + evaluator env (else conda `env_kb2`) |
| `SERVER_VENV=/path/venv` | model-server env (else conda `env_vllm30`) |
| `AGENT_CONDA_ENV` / `SERVER_CONDA_ENV` | conda fallbacks |
| `AGENT_GPU=1` | GPU index for the agent (relative to the allocation) |
| `SERVER_GPU=0` | GPU index for vLLM |
| `EXTERNAL_SERVER=1` | do not start vLLM; use `MODEL_URL` |
| `MODEL_URL` | base URL of a running OpenAI-compatible server |
| `MODEL_API_KEY` | bearer token for the server |
| `PYTORCH_ROCM_ARCH=gfx942` | ROCm target architecture |
| `SERVER_WAIT_SECONDS=1800` | how long to wait for the server |
| `TENSOR_PARALLEL_SIZE=1` | vLLM tensor parallel size |

On AMD the helper unsets `CUDA_HOME`/`CUDA_PATH`, sets
`ROCM_HOME=/opt/rocm-7.2.4` (or the newest `/opt/rocm-*`), adds `$ROCM_HOME/bin`
to `PATH`, and sets `PYTORCH_ROCM_ARCH`. On NVIDIA it restores
`CUDA_HOME=/usr/local/cuda`.

---

## 4. No vLLM? Use an external server

The agent only needs an OpenAI-compatible `/v1/chat/completions` endpoint.
With `EXTERNAL_SERVER=1` (or any non-empty `MODEL_URL`) the launchers skip the
vLLM process and only wait for the endpoint:

```bash
export EXTERNAL_SERVER=1
export MODEL_URL=http://gpu-host:30000     # base URL, without /v1
export MODEL_NAME=Qwen/Qwen3-Coder-30B-A3B-Instruct
```

`MODEL_URL` must be the base URL; the launchers append `/v1/...` where needed
(and accept a trailing `/v1` too). For OpenEvolve the endpoint is baked into the
task configs at prepare time, so re-run `prepare_tasks.py` with the new
`MODEL_URL` when switching servers (or `PREPARE=1`). The launchers export
`OPENAI_API_KEY` from `MODEL_API_KEY`.

### Local vLLM on ROCm (verified)

This cluster has a working ROCm vLLM Apptainer image:

```text
/projects/nr1713/rkb/containers/vllm-rocm7.0.0-0.11.1.sif
```

`oa_start_model_server` uses it when `SERVER_IMAGE` is set; the launcher then
runs `apptainer exec --rocm ... python -m vllm.entrypoints.openai.api_server`
with the same flags as the NVIDIA path. On this node `VLLM_ROCM_USE_AITER=0`
is required (aiter's JIT MoE build fails during engine init), and
`--enforce-eager` is already set.

```bash
export SERVER_IMAGE=/projects/nr1713/rkb/containers/vllm-rocm7.0.0-0.11.1.sif
export HF_HOME=/projects/nr1713/rkb/hf
export VLLM_ROCM_USE_AITER=0
export MODEL_NAME=Qwen/Qwen3-Coder-30B-A3B-Instruct
```

Qwen3-Coder-30B-A3B serves on one MI300X (ready ~120 s, ~19 tok/s single
stream). The helper sets `HIP_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` to
the same index because vLLM's ROCm platform asserts they match.

To keep a server running for many experiments:

```bash
SERVER_IMAGE=... HF_HOME=... sbatch benchmarking/scripts/serve_vllm_amd.sh
# then, from other jobs:
EXTERNAL_SERVER=1 MODEL_URL=http://<server-node>:30000 ...
```

`serve_vllm_amd.sh` requests one GPU. For TP=2, submit it with
`--gres=gpu:2` and `TENSOR_PARALLEL_SIZE=2`, and leave a third GPU for the
evaluator.

For a venv instead, install a ROCm vLLM into `SERVER_VENV`; the launcher falls
back to it when `SERVER_IMAGE` is unset.

---

## 5. What changed in the launchers

- `#SBATCH --gres=...,scratch:...` → `--gres=gpu:N` (no `scratch` GRES).
- conda activation → `oa_activate_agent_env` / `oa_activate_server_env`.
- `CUDA_VISIBLE_DEVICES` + `CUDA_HOME` → `oa_export_gpu_env <index>`.
- vLLM startup/wait → `oa_start_model_server` / `oa_stop_model_server`.
- `--model-url http://localhost:${PORT}` → `${MODEL_URL}` (external servers).
- `--model-api-key ${MODEL_API_KEY:-<no_key>}` passed through.
- OpenEvolve respects `OPENEVOLVE_ROOT` instead of hardcoding `$HOME/openevolve`.
- The OpenEvolve AlgoTune launcher now defaults `TASKS_DIR` and
  `CHECKPOINT_INTERVAL` so it can run without the `run_full_slurm.sh` wrapper.

The baseline launcher (`benchmarking/tasks/algotune/run_baseline_slurm.sh`) is
CPU-only, defaults to partition `gpu`, requests no GPU, and hides GPUs from the
evaluator. Override with `sbatch --partition=...` if your site has a CPU queue.

---

## 6. Scheduling on 8 GPUs

`run_final_matrix.sh` submits the whole five-row matrix. On this node it will
queue in waves rather than run everything at once:

| Job family | GPUs per job | Notes |
|---|---|---|
| KernelBench recursive / advanced | 2 | one for the server, one for the evaluator |
| KernelBench OpenEvolve | 2 | same |
| AlgoTune optimizer-agent / OpenEvolve | 1 per array shard | agent + evaluator are CPU-side; the GPU is only the server |
| AlgoTune baseline | 0 | CPU-only |

With `EXTERNAL_SERVER=1` you can submit KernelBench jobs with
`--gres=gpu:1` (or `GRES=gpu:1` to `run_final_matrix.sh`) because no second GPU
is used.

Slurm will hold the excess jobs until GPUs free up; this is expected, not an
error. Monitor with `squeue`.

---

## 7. Gotchas

1. **Do not import from `$HOME`.** The checkout root and the package are both
   named `robust_kernelbench`; from `$HOME` Python imports the checkout root as
   a namespace package and shadows the editable install. Run from the
   `optimizer-agent` root or `/tmp`.
2. **No `scratch` GRES.** All launchers put caches under
   `${TMPDIR:-/tmp}/...`. Do not add `scratch` back.
3. **Login node cannot import torch.** Preflight checks that only import
   `optimizer_agent` / `robust_kernelbench` work; anything that touches torch
   must run on a compute node.
4. **Use `sbatch`, not `srun`.** Interactive jobs must use partitions that do
   not exist here.
5. **`ROCR_VISIBLE_DEVICES` alone is unreliable.** Slurm sets
   `GPU_DEVICE_ORDINAL`; prefer `HIP_VISIBLE_DEVICES` (the helper sets both
   `HIP_` and `CUDA_VISIBLE_DEVICES`).
6. **The `agent.cpp` visibility warnings are cosmetic** (`Conflicting visibility
   of agent-N ... Assuming CUDA_VISIBLE_DEVICES supersedes GPU_DEVICE_ORDINAL`).
7. **AlgoTune full manifest needs extra packages.** `env_kb2` has
   numpy/scipy/pandas/networkx/sympy but not `cvxpy`, `scikit-learn`, `numba`,
   `ortools`, `pysat`, `faiss`, `jax`. The 8 curated tasks only need
   numpy/scipy; the 154-task manifest needs the rest.

---

## 8. Tests

```bash
cd /home/nr1713/optimizer-agent
/home/nr1713/.venvs/env_kb2/bin/python -m pytest tests -q

# shell syntax for every launcher
for f in $(find benchmarking -name '*.sh'); do bash -n "$f" || echo "FAIL $f"; done

# dependency report (from the repo root)
/home/nr1713/.venvs/env_kb2/bin/python benchmarking/scripts/check_deps.py
```

The unit tests include prompt rendering (literal JSON braces must survive) and
launcher syntax plus the platform helpers in `slurm_env.sh`.
