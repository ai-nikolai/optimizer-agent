# robust_kernelbench on AMD — hand-off

This is the contract between `optimizer-agent` and the separate
`robust_kernelbench` checkout. It records what the evaluator must provide, how
it is installed, and what was already verified on the MI300X cluster.

`optimizer-agent` does **not** vendor or patch `robust_kernelbench`. The two
repositories are coupled only through the Python import path and the CLI
contract described below.

---

## 0. TL;DR

- Work from **`origin/v2`** (or `v2.2-datasets`); both are `50d802c`.
- **Do not use `main` (`1497dbb`).** It has no
  `robust_kernelbench/inference_common.py` and lacks the v2 metadata
  (`error_kind`, `is_reference_copy`, `improved`).
- Install it **editable** (`pip install -e .`). The checkout is the source of
  truth, so switching to `v2` needs no reinstall.
- Keep the checkout path stable; `optimizer-agent` reads it through
  `ROBUST_KERNELBENCH_ROOT`.

---

## 1. Current state on this machine (verified 2026-12-01)

| Item | Value |
|---|---|
| Checkout | `/home/nr1713/robust_kernelbench` |
| Branch / commit | `main` / `1497dbb` **— wrong branch, must become `v2`** |
| Install | editable: `robust_kernelbench-0.2.0.dist-info`, `direct_url.json` → `{"url": "file:///home/nr1713/robust_kernelbench", "dir_info": {"editable": true}}` (0.2.0 is the version in v2's `pyproject.toml`) |
| Agent env | `/home/nr1713/.venvs/env_kb2` (uv venv; **no `pip` module**) |
| `import robust_kernelbench` from `/tmp` | resolves to `/home/nr1713/robust_kernelbench/robust_kernelbench/__init__.py` |
| `import robust_kernelbench.inference_common` | **fails** on `main` (module does not exist) |
| torch | `2.12.1+rocm7.2`, `ROCM_HOME=/opt/rocm-7.2.4`, `IS_HIP=True` |
| GPU | AMD Instinct MI300X, `gfx942`, 8 per node |
| `evaluate_single` on MI300X | compiles the hipified extension, passes 3/3 correctness trials, and times the kernel **when build dirs are absolute** |

### Gotcha: do not import from `$HOME`

The repo root is `/home/nr1713/robust_kernelbench` and the package is
`/home/nr1713/robust_kernelbench/robust_kernelbench`. From `$HOME`, Python sees
the **repo root** as a namespace package named `robust_kernelbench` and shadows
the editable install (`__file__ is None`). Run checks from the
`optimizer-agent` repo root or from `/tmp`, never from `$HOME`.

---

## 2. Install (keep it editable)

`pip install -e .` is the right model: the checkout remains the source of
truth, and a branch switch changes the code the agent imports.

`v2` has a `pyproject.toml` (`robust-kernelbench` 0.2.0); `main` does **not**.
The existing editable install is already the v2 build, so switching the
checkout to `v2` is sufficient and `pip install -e .` is not needed again.

On this machine the venv is uv-managed and has no `pip` module, so use `uv`:

```bash
uv pip install -e /home/nr1713/robust_kernelbench \
  --python /home/nr1713/.venvs/env_kb2/bin/python
```

On a normal pip environment the same thing is:

```bash
cd /home/nr1713/robust_kernelbench
pip install -e .
```

Then move the checkout to the required branch:

```bash
git -C /home/nr1713/robust_kernelbench fetch origin
git -C /home/nr1713/robust_kernelbench checkout v2
git -C /home/nr1713/robust_kernelbench log --oneline -1   # expect 50d802c or newer
```

**No reinstall is needed after the checkout** — the editable install points at
the working tree.

Verify from a neutral directory:

```bash
cd /tmp
/home/nr1713/.venvs/env_kb2/bin/python - <<'PY'
import robust_kernelbench
import robust_kernelbench.inference_common as ic
from robust_kernelbench.evaluate_single import eval_kernel_against_ref
print(robust_kernelbench.__file__)
print(ic.__file__)
print(eval_kernel_against_ref)
PY
```

`optimizer-agent`'s `benchmarking/scripts/check_deps.py` now falls back to
`$HOME/robust_kernelbench` when `ROBUST_KERNELBENCH_ROOT` is unset, so the
default checkout is discovered without exporting anything.

---

## 3. Branch and commit requirements

| Ref | Commit | Status |
|---|---|---|
| `origin/v2` | `50d802c` | required minimum |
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

From `/home/nr1713/robust_kernelbench` (absolute build dirs):

```bash
PY=/home/nr1713/.venvs/env_kb2/bin/python
ROOT=/home/nr1713/robust_kernelbench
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
- Tell us the final branch and commit hash when the AMD port is ready.
- If the AMD port needs a different torch/Triton version, raise it before
  changing `/home/nr1713/.venvs/env_kb2`; the agent and the AlgoTune evaluator
  share that environment.
- The 3 h per-task cap and the evaluator timeout live on the `optimizer-agent`
  side; keep `evaluate_single` interruptible.

---

## 8. Quick verification checklist

```bash
# 1. correct branch
git -C /home/nr1713/robust_kernelbench log --oneline -1        # v2 / 50d802c+

# 2. editable install resolves from a neutral cwd
cd /tmp && /home/nr1713/.venvs/env_kb2/bin/python -c \
  "import robust_kernelbench, robust_kernelbench.inference_common; print(robust_kernelbench.__file__)"

# 3. dependency checker (from the optimizer-agent repo root)
cd /home/nr1713/optimizer-agent
/home/nr1713/.venvs/env_kb2/bin/python benchmarking/scripts/check_deps.py

# 4. evaluator smoke
#    (run the section 6 command on a compute node via sbatch)
```
