# robust_kernelbench on AMD — hand-off

This is the contract between `optimizer-agent` and the separate
`robust_kernelbench` checkout. It records what the evaluator must provide, how
it is installed, and what was already verified on the MI300X cluster.

`optimizer-agent` does **not** vendor or patch `robust_kernelbench`. The two
repositories are coupled only through the Python import path and the CLI
contract described below.

---

## 0. TL;DR

- **The AMD port is complete and pushed**: `origin/amd-port`, commit
  `8aeae0c`, in the worktree `/home/nr1713/robust_kernelbench-v2` (based on
  `v2` `50d802c`).
- Point `ROBUST_KERNELBENCH_ROOT` at that worktree and keep it on `PYTHONPATH`.
  The shared venv's editable install still maps to the legacy `main` checkout,
  so `PYTHONPATH` is what selects the port. The launchers do this for you.
- **Do not use the legacy `main` checkout (`1497dbb`).** It has no
  `robust_kernelbench/inference_common.py`, no `pyproject.toml`, and lacks the
  v2 metadata (`error_kind`, `is_reference_copy`, `improved`).
- The interface contract below is unchanged. AMD adds ROCm metadata and
  normalises build directories to absolute paths.

---

## 1. Current state on this machine (verified 2026-12-01)

| Item | Value |
|---|---|
| Port checkout | `/home/nr1713/robust_kernelbench-v2` |
| Branch / commit | `amd-port` / `8aeae0c` (pushed as `origin/amd-port`; base `v2` / `50d802c`) |
| Legacy checkout | `/home/nr1713/robust_kernelbench` (`main` / `1497dbb`) — **not used** |
| Port docs | `/home/nr1713/robust_kernelbench-v2/AMD_PORT.md` |
| Install | editable `robust_kernelbench-0.2.0` in env_kb2 still maps to the **legacy** checkout; the worktree wins through `PYTHONPATH` |
| Agent env | `/home/nr1713/.venvs/env_kb2` (uv venv; **no `pip` module**) |
| torch | `2.12.1+rocm7.2`, `ROCM_HOME=/opt/rocm-7.2.4`, `IS_HIP=True` |
| GPU | AMD Instinct MI300X, `gfx942`, 8 per node |
| Verification | smoke matrix **7/7**, full test suite and sharded `evaluate_all` pass, and an `optimizer-agent` KernelBench round completed (**0.95x, rc=0**) |

### Gotcha: do not import from `$HOME`

The worktree root is `/home/nr1713/robust_kernelbench-v2` and the package is
`/home/nr1713/robust_kernelbench-v2/robust_kernelbench`. From `$HOME`, Python
sees the legacy checkout root `/home/nr1713/robust_kernelbench` as a namespace
package named `robust_kernelbench` and shadows the install (`__file__ is None`).
Run checks from the `optimizer-agent` repo root or from `/tmp`, never `$HOME`.

---

## 2. Install and select the port

The port lives in the worktree; the venv's editable install still maps to the
legacy checkout. Select the port in one of two ways:

1. **`PYTHONPATH` (what the launchers do).** Set
   `ROBUST_KERNELBENCH_ROOT=/home/nr1713/robust_kernelbench-v2`; the launchers
   put it on `PYTHONPATH`, which takes precedence over the editable finder.
2. **Repoint the editable install** (persistent):

   ```bash
   uv pip install -e /home/nr1713/robust_kernelbench-v2 \
     --python /home/nr1713/.venvs/env_kb2/bin/python
   ```

   In a normal pip env: `cd /home/nr1713/robust_kernelbench-v2 && pip install -e .`.

Do **not** run `pip install -e .` from the legacy `main` checkout: it has no
`pyproject.toml`. `v2`/`amd-port` do (`robust-kernelbench` 0.2.0).

Verify from a neutral directory:

```bash
cd /tmp
ROBUST_KERNELBENCH_ROOT=/home/nr1713/robust_kernelbench-v2 \
PYTHONPATH=/home/nr1713/robust_kernelbench-v2 \
/home/nr1713/.venvs/env_kb2/bin/python - <<'PY'
import robust_kernelbench
import robust_kernelbench.inference_common as ic
from robust_kernelbench.evaluate_single import eval_kernel_against_ref
print(robust_kernelbench.__file__)
print(ic.__file__)
print(eval_kernel_against_ref)
PY
```

`inference_common` imports on the login node; `evaluate_single` imports torch
and therefore needs a GPU node.

`optimizer-agent`'s `benchmarking/scripts/check_deps.py` now reads the checkout
source directly (no torch import), so it validates the feature set on the login
node. It defaults to `$HOME/robust_kernelbench`; set `ROBUST_KERNELBENCH_ROOT`
to the port worktree.

---

## 3. Branch and commit requirements

| Ref | Commit | Status |
|---|---|---|
| `amd-port` (worktree) | `8aeae0c` | **the finished AMD port (pushed)** |
| `origin/v2` | `50d802c` | required base |
| `origin/v2.2-datasets` | `50d802c` | also acceptable |
| `main` | `1497dbb` | **not acceptable** |

`main` is not a descendant of `v2`. In particular it does not contain:

- `pyproject.toml` (so `pip install -e .` from `main` fails)
- the v2 `eval_kernel_against_ref` keyword arguments (`atol`, `rtol`,
  `flush_l2`, `timeout_s`, `improvement_epsilon`)
- `robust_kernelbench/agent/inference_common.py`
- the top-level `robust_kernelbench/inference_common.py` compatibility shim
- `error_kind`, `is_reference_copy`, `improved`
- the structured correctness-failure fixes from `1139ebc`

Do **not** add a shim to `main` as a workaround; check out `v2` instead.

---

## 4. Interface contract with optimizer_agent

### Imports

```python
from robust_kernelbench.inference_common import load_dataset_for_level
from robust_kernelbench.evaluate_single import eval_kernel_against_ref
```

- `benchmarking/agents/optimizer-agent/kernelbench/run_level.py` uses
  `load_dataset_for_level(level, use_filter=...)` unless `--dataset-dir` is
  given (the in-repo dataset path avoids the HuggingFace download).
- `benchmarking/tasks/kernelbench/evaluate.py` calls
  `eval_kernel_against_ref`.

### Dataset rows

`load_dataset_for_level` must return rows with at least:

```python
{
    "problem_id": int,
    "name": str,
    "code": str,          # the reference PyTorch source
}
```

`optimizer-agent` also accepts `--dataset-dir`, in which case it reads
`<pid>_baseline.py` and `<pid>_reference.py` directly and does not import
`inference_common`.

### Evaluator metadata

`optimizer-agent` reads these fields when present:

```text
error, error_kind, max_abs_diff, max_rel_diff, mismatch_index,
trial, seed, correctness_status, trial_results, timeout_s
```

and these result attributes:

```text
improved, is_reference_copy
```

They are what makes repair feedback specific instead of guessing.

### CLI surface already used

```text
--original_path --new_path --experiment --trial --problem_id --sample_id
--level --build_dir --build_dir_new --num_correct_trials --num_perf_trials
```

`--build_dir` and `--build_dir_new` must accept absolute paths.

### Function signature already used

`benchmarking/tasks/kernelbench/evaluate.py` calls the function directly, so
the v2 signature is required:

```python
eval_kernel_against_ref(
    original_model_src=..., custom_model_src=..., seed_num=42,
    num_correct_trials=..., num_perf_trials=..., verbose=False,
    measure_performance=True, build_dir=..., build_dir_new=...,
    device=torch.device("cuda:0"),
    atol=..., rtol=..., flush_l2=True,
    timeout_s=..., improvement_epsilon=0.0,
)
```

`main` (`1497dbb`) does **not** accept `atol`, `rtol`, `flush_l2`,
`timeout_s`, or `improvement_epsilon`, so the adapter raises `TypeError` there.
That is another reason the checkout must be `v2`.

---

## 5. AMD / ROCm findings (already verified)

| Finding | Detail |
|---|---|
| hipify works | A CUDA-style `torch.utils.cpp_extension.load_inline` kernel compiled and returned `allclose == True` on MI300X |
| `evaluate_single` works | Compiled the hipified extension, passed **3/3** correctness trials, and produced timings |
| Absolute build dirs required | A relative `--build_dir` produced a doubled path (`.../experiments/.../experiments/.../main.cpp`) and a false compile failure. Resolve build dirs to absolute paths; this is a path bug, not AMD |
| GPU selection | `CUDA_VISIBLE_DEVICES` **or** `HIP_VISIBLE_DEVICES` isolates correctly. `ROCR_VISIBLE_DEVICES` alone is unreliable because Slurm also sets `GPU_DEVICE_ORDINAL` (HSA visibility warning) |
| Compiler env | `ROCM_HOME=/opt/rocm-7.2.4`, `IS_HIP=True`, `CUDA_HOME` unset, `PYTORCH_ROCM_ARCH=gfx942` |
| Caches | `TORCH_EXTENSIONS_DIR`, `TRITON_CACHE_DIR`, `KB_BUILD_ROOT` must point into `$TMPDIR`; this cluster has **no `scratch` GRES** |
| Triton | `triton 3.7.1` is installed and functional (the earlier `@jit` probe only failed because it was defined in stdin) |

Do not hardcode `/usr/local/cuda` or require a CUDA toolkit.

---

## 6. Smoke matrix to run on MI300X

From `/home/nr1713/robust_kernelbench-v2` (absolute build dirs):

```bash
PY=/home/nr1713/.venvs/env_kb2/bin/python
ROOT=/home/nr1713/robust_kernelbench-v2
BASE="$ROOT/experiments/amd_handoff/trial_1"

$PY robust_kernelbench/evaluate_single.py \
  --original_path "$ROOT/robust_kernelbench/kb_prompts/model_ex_add.py" \
  --new_path "$ROOT/robust_kernelbench/kb_prompts/model_new_ex_add.py" \
  --experiment amd_handoff --trial 1 --problem_id 1 --sample_id 0 \
  --build_dir "$BASE/kernel/1__sample__ref_kernel" \
  --build_dir_new "$BASE/kernel/1__sample_0_solution_kernel" \
  --num_correct_trials 3 --num_perf_trials 3
```

Cover, at minimum:

1. `model_ex_add.py` (plain PyTorch)
2. `model_new_ex_add.py` (CUDA source → hipified inline extension)
3. one Triton kernel
4. one `torch.compile` kernel
5. `evaluate_single` with both relative and absolute build dirs

Expected: `compiled=True`, `correctness=True`, a finite runtime, and
`runtime_original` set.

---

## 7. Coordination rules

- `optimizer-agent` will **not** edit `robust_kernelbench`; the reverse should
  also hold. Report changes through the branch/commit, not local patches.
- Keep the checkout at a stable path. `optimizer-agent` uses
  `ROBUST_KERNELBENCH_ROOT` (launchers export it and add it to `PYTHONPATH`).
- Final branch/commit: **`amd-port` / `8aeae0c`** in
  `/home/nr1713/robust_kernelbench-v2`.
- If the AMD port needs a different torch/Triton version, raise it before
  changing `/home/nr1713/.venvs/env_kb2`; the agent and the AlgoTune evaluator
  share that environment.
- The 3 h per-task cap and the evaluator timeout live on the `optimizer-agent`
  side; keep `evaluate_single` interruptible.

---

## 8. Quick verification checklist

```bash
# 1. correct worktree/branch
git -C /home/nr1713/robust_kernelbench-v2 log --oneline -1     # amd-port / 8aeae0c

# 2. the port resolves from a neutral cwd
cd /tmp
ROBUST_KERNELBENCH_ROOT=/home/nr1713/robust_kernelbench-v2 \
PYTHONPATH=/home/nr1713/robust_kernelbench-v2 \
/home/nr1713/.venvs/env_kb2/bin/python -c \
  "import robust_kernelbench, robust_kernelbench.inference_common; print(robust_kernelbench.__file__)"

# 3. dependency checker (from the optimizer-agent repo root)
cd /home/nr1713/optimizer-agent
ROBUST_KERNELBENCH_ROOT=/home/nr1713/robust_kernelbench-v2 \
/home/nr1713/.venvs/env_kb2/bin/python benchmarking/scripts/check_deps.py

# 4. evaluator smoke: run the section 6 command on a compute node via sbatch
```
