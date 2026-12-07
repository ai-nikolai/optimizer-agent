# Handover — final benchmark matrix

Everything needed to produce the final five-row comparison on a fresh cluster.
Read this with `AGENTS.md` (bootstrap and conventions) and `COMPARISON.md`
(protocol and rationale).

Status at handover: code is complete and pushed inside `feat/benchmarking`;
the old cluster's Slurm controller went down before the final batch was
submitted, so the matrix must be run on the new cluster.

---

## 1. What to run

**Five rows per benchmark, two benchmarks.**

| Row | Search | Samples | Debug | Rounds |
|---|---|---|---|---|
| recursive + debug | `bestN_last` | 1 | on | 5 |
| recursive, no debug | `bestN_last` | 1 | off | 5 |
| advanced + debug | `map_elites` dynamic ×3 + strategy | 3 | on | 4 |
| advanced, no debug | `map_elites` dynamic ×3 + strategy | 3 | off | 4 |
| OpenEvolve | its native MAP-Elites | native | — | 20 iters (AlgoTune) / 50 (KernelBench) |

| Benchmark | Tasks | Layout | Wall limit per job |
|---|---|---|---|
| AlgoTune | 154 | 3 shards × 1 GPU | 12 h (OE: 18 h) |
| KernelBench | 100 | 2 jobs × 2 GPUs (P1–50, P51–100) | 24 h |

Everything is scored by the hardened evaluators:

- **AlgoTune**: `ALGOTUNE_ROBUST=1`, seeds 1–5, fresh interpreter per timing
  sample, official `task.is_solution`, 3 timing samples, 120 s solve timeout.
- **KernelBench**: `robust_kernelbench` (`evaluate_single`), 5 correctness
  trials, 3 timing trials, L2 flush, **3 h per-task cap for every row**.

---

## 2. What already exists (reuse, do not re-run)

| Row | Location in `$RESULTS_ROOT` | Result so far |
|---|---|---|
| AlgoTune recursive, no debug | `nodebug_algotune_recursive_1855718_*` | 154/154, 112 valid, median 0.98×, 47 fast@1, 6.38M tokens |
| AlgoTune advanced, no debug | `nodebug_algotune_advanced_1855719_*` | shards 0–1 done (104 tasks, 80 valid, median 1.007×); shard 2 pending |
| KernelBench OpenEvolve | `clean_openevolve_kernelbench_1772608_*` | 100/100, 99 valid, median 1.000×, 32 fast@1, 23.4M tokens |

These are already on the hardened evaluators and independent of the prompt
change. `run_final_matrix.sh` checks for each of them and submits the row when
it is absent, so on a fresh cluster everything is produced from scratch. The
aggregator tries the `final_` name first and falls back to the November names.

**Do not reuse** the KernelBench `+debug` rows from the old `clean_` batch: they
predate the prompt A/B and used the retired "hybrid implementation" sentence.

---

## 3. New-cluster bootstrap

Two repositories are required; everything else is third-party.

```bash
git clone https://github.com/ai-nikolai/optimizer-agent.git
cd optimizer-agent && git checkout feat/benchmarking

# required evaluator (imported, not vendored)
git clone https://github.com/ai-nikolai/robust_kernelbench.git ../robust_kernelbench
pip install -e ../robust_kernelbench
git -C ../robust_kernelbench log --oneline -1     # v2 (50d802c) or newer
# uv venv (no pip): uv pip install -e ../robust_kernelbench --python <venv>/bin/python
# AMD/ROCm install + evaluator contract: benchmarking/ROBUST_KERNELBENCH_AMD_HANDOFF.md

# third-party, per benchmark
git clone https://github.com/oripress/AlgoTune.git ../AlgoTune
git clone https://github.com/ai-nikolai/openevolve.git ../openevolve

pip install -e .
export ALGOTUNE_ROOT=$PWD/../AlgoTune
export ROBUST_KERNELBENCH_ROOT=$PWD/../robust_kernelbench
export OPENEVOLVE_ROOT=$PWD/../openevolve
export RESULTS_ROOT=$PWD/../optimizer-agent-results

python benchmarking/scripts/check_deps.py     # fails loudly if a checkout is missing/old
python -m pytest tests -q        # 75 tests
```

Cluster assumptions and overrides:

| Thing | Default | Override |
|---|---|---|
| partition | `gpu` | `PARTITION=... bash benchmarking/run_final_matrix.sh` |
| account | none | `ACCOUNT=...` |
| GPU request | `gpu:2` / `gpu:1` per job | `GRES="gpu:2"` (omit `scratch` on ROCm) |
| wall limits | 24 h / 12 h / 18 h | `KB_TIME`, `AT_TIME`, `OE_TIME` |
| conda | `$HOME/miniconda3` | `CONDA_SH=/path/to/conda.sh` |
| venv (no conda) | conda envs | `AGENT_VENV`, `SERVER_VENV` |
| model server | start vLLM | `EXTERNAL_SERVER=1 MODEL_URL=...`; on ROCm `SERVER_IMAGE=.../vllm-rocm*.sif` |

Conda environments: `env_kb2` (agent + evaluators: torch, numpy, scipy, numba)
and `env_vllm30` (vLLM server). Both launchers activate them by name; without
conda they fall back to `AGENT_VENV` / `SERVER_VENV`. On AMD/ROCm see
`benchmarking/AMD.md`.

Submit **from the repository root**; the launchers resolve `REPO` from
`$SLURM_SUBMIT_DIR` and write logs via relative paths.

---

## 4. Submit

```bash
bash benchmarking/run_final_matrix.sh
```

It runs a preflight (Slurm reachable; `optimizer_agent` and `robust_kernelbench`
importable; AlgoTune and OpenEvolve checkouts present) and refuses to submit
anything if a check fails. Then it submits:

| Job name prefix | Row | Jobs |
|---|---|---|
| `final_recursive_debug_*` | KB recursive + debug | 2 |
| `final_recursive_nodebug_*` | KB recursive, no debug | 2 |
| `final_advanced_debug_*` | KB advanced + debug | 2 |
| `final_advanced_nodebug_*` | KB advanced, no debug | 2 |
| `final_algotune_recursive_debug` | AT recursive + debug | 3 shards |
| `final_algotune_advanced_debug` | AT advanced + debug | 3 shards |
| `nodebug_algotune_advanced_1855719_shard2` | AT advanced no-debug shard 2 | 1 |
| `final_openevolve_algotune` | AT OpenEvolve | 8 shards |
| `final_algotune_recursive_nodebug` | AT recursive, no debug | only if absent |
| `final_algotune_advanced_nodebug` | AT advanced, no debug | only if absent |
| `final_openevolve_kernelbench` | KB OpenEvolve | only if absent |

~31 GPUs if everything starts at once, ~23–26 jobs. Rows whose November results
are present are skipped, so a rerun on the same results directory is cheap.

Monitor:

```bash
squeue -u $USER -o "%.10i %.28j %.10T %.11M %.20S %R"
for d in "$RESULTS_ROOT"/final_*; do echo -n "$d: "; wc -l < "$d/results.csv"; done
```

Aggregate (produces both tables from `$RESULTS_ROOT`):

```bash
python benchmarking/aggregate_results.py --tag final_
```

---

## 5. Evaluation contract (why the numbers are comparable)

- **Same CLI per task family.** `tasks/kernelbench/evaluate.py` and
  `tasks/algotune/evaluate.py`; OpenEvolve's per-task evaluator is a thin
  subprocess wrapper around the same CLI.
- **AlgoTune robust mode** (`ALGOTUNE_ROBUST=1`, default in the launchers):
  every candidate call runs in a fresh interpreter, problem is deep-copied,
  candidates importing the official task are rejected, background threads are
  rejected. Without it a cache/import cheat scored **19,781×** on
  `affine_transform_2d` (real ≈0.93×).
- **KernelBench 3 h cap** is applied to every row, so a task that cannot finish
  is a timeout for all agents.
- **Rounding caveat**: `robust_kernelbench` stores timings at 3 significant
  digits, so near-parity results collapse to exactly `1.000`. Report the
  improved share (`speedup > 1.02`) next to the median; see
  `ROBUST_KERNELBENCH_COPY_AND_PRECISION.md`.
- **Prompt**: `agents/prompts/kernelbench.json` is canonical. It is the
  "no-hybrid" variant chosen after the A/B — do not restore the sentence
  "keep the reference architecture and move only the hot loop into the kernel".

---

## 6. Reporting

Two tables per batch:

1. **Native** — each row with its own settings.
2. **Token-matched** — cut each row at the same total token budget.

Per row report: tasks, valid, median speedup, improved share/fast@1, tokens
(in/out/total, per task), calls. Add copy rate if the evaluator exposes it.

Sanity anchors from the hardened runs:

```text
AlgoTune recursive no-debug: 112/154 valid, median 0.98x, 47 fast@1, 6.4M tokens
KernelBench OpenEvolve:      99/100 valid, median 1.000x, 32 fast@1, 23.4M tokens
```

If a new row lands far outside these (e.g. AlgoTune median > 1.2 on 154 tasks),
check the evaluator mode before trusting it.

---

## 7. Known issues and gotchas

| Symptom | Cause / fix |
|---|---|
| `FileNotFoundError ... prompt_config.json` | old bug; fixed — the driver takes `--prompt-config` |
| `REPO` becomes `/` under sbatch | fixed — resolve from `$SLURM_SUBMIT_DIR`; submit from repo root |
| Launcher stuck at "waiting for vLLM" | `curl` had no timeout; fixed with `--max-time 5`. If it recurs, check `logs/vllm_*` |
| Each job re-downloads the 83 GB model | `HF_HOME` now defaults to the shared `$HOME/.cache/huggingface` |
| `squeue`: `DNS SRV lookup failed` | cluster controller outage (the old cluster's blocker); retry later |
| AlgoTune timeouts | 10 tasks need >3 h at 20 OpenEvolve iterations; kept as timeouts for fairness |
| Old AKD checkout referenced | never required; `git grep automatic_knowledge_discovery -- '*.py' '*.sh'` must be empty |
| Results inside the repo | not allowed; `$RESULTS_ROOT` defaults outside the checkout |

---

## 8. After the runs

1. `python benchmarking/aggregate_results.py --tag final_` → native table.
2. Token-matched cut (still to implement; truncate each row at the same token
   budget using per-task `total_tokens`).
3. Update `COMPARISON.md` with the finished matrix (no historical tables).
4. Use the results to prioritise `IMPROVEMENT_PLAN.md`:
   - format gate + one-shot re-ask,
   - structured failure payload,
   - debug routing by failure class (compile 31%, load 0%, mismatch 3.5%),
   - mechanical `attribute already exists` fixer (+12–15 valid tasks),
   - adaptive stopping and per-category budgets.
5. Re-run the A/B protocol on 8 AlgoTune / 10 KernelBench tasks before any
   optimisation change is called an improvement.

---

## 9. Repository state at handover

```text
branches:   feat/clean-agent   agent + analysis + mini example
            feat/benchmarking  clean-agent + benchmarking/** only
            main               default branch, intentionally kept, not used for this work
required:   optimizer-agent + robust_kernelbench (v2, 50d802c or newer)
third-party: AlgoTune, OpenEvolve
not required: automatic_knowledge_discovery (archival only)
```

Push before moving clusters:

```bash
git -C optimizer-agent push origin feat/clean-agent
git -C optimizer-agent push origin feat/benchmarking
git -C ../robust_kernelbench push origin v2   # already up to date at 50d802c
```
