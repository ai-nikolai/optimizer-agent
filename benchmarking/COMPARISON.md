# Benchmark comparison matrix

Fair comparison between optimizer-agent settings and OpenEvolve-only
competitors. All runs use the same local model
(`Qwen/Qwen3-Coder-30B-A3B-Instruct`) served by vLLM.

## AlgoTune

| Setting | Search | Rounds / iterations | Samples per round | Feedback / strategy | Notes |
|---|---|---|---|---|---|
| **optimizer-agent** | `bestN_last` | 10 | 1 | `rules_llm`, generic, no strategy/debug | sequential repair chain |
| **optimizer-agent: advanced** | `map_elites`, dynamic, 3 cells | 4 | 1 | `rules_llm`, generic, strategy + debug | quality-diversity search |
| **OpenEvolve** | OpenEvolve MAP-Elites, 4 islands, population 1000 | 100 iterations | OpenEvolve native | OpenEvolve native prompts | OpenEvolve only, 5 correctness trials |

Task set for the first comparison: the 8 curated AlgoTune tasks in
`benchmarking/tasks/algotune/tasks.json`, with the same `n` per task. The full
154-task manifests are available; scale the same commands with
`MANIFEST=... DATASET_ROOT=...`.

Commands:

```bash
# optimizer-agent, sequential
ROUNDS=5 sbatch benchmarking/agents/optimizer-agent/algotune/run_slurm.sh

# optimizer-agent, advanced
ROUNDS=5 SELECTION=map_elites MAP_ELITES_METHOD=dynamic NUM_MAP_ELITES=3 \
  USE_STRATEGY=1 USE_DEBUG=1 sbatch benchmarking/agents/optimizer-agent/algotune/run_slurm.sh

# OpenEvolve
sbatch benchmarking/agents/openevolve/algotune/run_slurm.sh
```

## KernelBench

| Setting | Search | Rounds / iterations | Samples per round | Feedback / strategy | Notes |
|---|---|---|---|---|---|
| **recursive** | `bestN_last` | 5 | 1 | kernel `rules_llm`, debug | `benchmarking/agents/recursive` |
| **recursive: advanced** | `map_elites`, dynamic, 3 cells | 5 | 1 | kernel `rules_llm`, strategy + debug | `agents/recursive`, AKD newsettings profile |
| **OpenEvolve** | OpenEvolve MAP-Elites, 4 islands, population 1000 | 50–100 iterations | OpenEvolve native | OpenEvolve native prompts | OpenEvolve only, robust evaluator |

The KernelBench recursive/advanced runs are the AKD `kernel_eng2` loop over the
100-problem dataset in `benchmarking/tasks/kernelbench/dataset`, reproduced by
`benchmarking/agents/recursive`. The OpenEvolve KernelBench baseline uses the same
KernelBench level-1 problem family with the robust evaluator. Start with a
subset and scale:

```bash
# smoke
PROBLEM_LIMIT=1 ITERATIONS=1 sbatch benchmarking/agents/openevolve/kernelbench/run_slurm.sh

# baseline
PROBLEM_LIMIT=10 ITERATIONS=50 sbatch benchmarking/agents/openevolve/kernelbench/run_slurm.sh
```

## Running the final matrix

```bash
bash benchmarking/run_final_matrix.sh      # refuses to run if Slurm is down
python benchmarking/aggregate_results.py --tag final_
```

The script submits every missing row and reuses three already-hardened runs:

| Reused | Path in `$RESULTS_ROOT` |
|---|---|
| AlgoTune recursive, no debug | `nodebug_algotune_recursive_1855718_*` |
| AlgoTune advanced, no debug | `nodebug_algotune_advanced_1855719_*` (shard 2 still to run) |
| KernelBench OpenEvolve | `clean_openevolve_kernelbench_1772608_*` |

Everything else is submitted with the `final_` prefix. The KernelBench +debug
rows from the earlier `clean_` batch are **not** reused: they predate the prompt
A/B and used the retired "hybrid implementation" sentence.

## Evaluation alignment

All agents are scored by the same code per task family, so a score difference
comes from search and prompts, not from a different grader.

| Task | Shared evaluator | Used by |
|---|---|---|
| KernelBench | `tasks/kernelbench/evaluate.py` → `robust_kernelbench.evaluate_single` | recursive, optimizer-agent, OpenEvolve |
| AlgoTune | `tasks/algotune/evaluate.py` (official `task.is_solution`, manifest seeds) | optimizer-agent, OpenEvolve |

- OpenEvolve's per-task `evaluator.py` is a thin subprocess wrapper around the
  same CLI; it no longer validates with the evolved program's own
  `is_solution`, and no longer uses a different trial count or weighting.
- Feedback is shared: `agents/feedback_config.json` (generic profile,
  `rules_llm`, speedup metric) and `agents/prompts/{kernelbench,algotune}.json`.
- Debug is enabled everywhere in the optimizer-agent family
  (`USE_DEBUG=1`, one debug iteration per round). OpenEvolve has no debug stage;
  it uses its own mutation loop.

Historical runs (`algotune_full_1655164/1670751`, `openevolve_algotune_*` before
this change) predate the alignment: their OpenEvolve rows used the upstream
self-validating evaluator, so treat those rows as historical.

## Fairness notes

- Same model and vLLM serving settings across methods.
- Same task sizes / problem IDs where possible.
- Same hardened KernelBench evaluator policy (5 correctness trials, 3 timing
  trials, L2 flush, dtype-aware tolerances).
- OpenEvolve keeps its native search/prompt configuration; it is not reduced to
  a one-shot or repair-only loop.
- OpenEvolve AlgoTune uses its native 5-trial correctness check, which is
  stronger than the optimizer-agent 2-seed AlgoTune check. This favours
  OpenEvolve, not the other way around.

## Token accounting

- **optimizer-agent runs**: each `history` entry now carries
  `token_usage` (`prompt_tokens`, `completion_tokens`, `total_tokens`,
  `calls`); `summary.json` carries the run total; the AlgoTune/KernelBench
  driver CSVs expose the same four columns.
- **OpenEvolve runs**: each task writes `token_usage.jsonl` from the
  OpenAI-compatible response usage; the driver CSV exposes the summed
  `prompt_tokens`, `completion_tokens`, `total_tokens`, `llm_calls`.
- **robust_kernelbench**: already writes `in_tokens` and `out_tokens` in each
  `generations.csv`.
- **Reference-solver baseline**: no LLM calls, so token counts are zero.

Runs that completed before the tracking patch do not have exact token counts;
the vLLM logs only report aggregate throughput, not per-request usage.

### De-duplicating repeated attempts

`token_usage.jsonl` is appended by every attempt on a task, so an OpenEvolve
driver row holds the **cumulative** total for that task, not that attempt's
spend. Summing rows across shards therefore over-counts (run `1689375`
reported 87.0M this way; the true spend was 20.3M).

`benchmarking/aggregate_results.py` produces the canonical table. Its rules:

- **optimizer-agent** runs are one row per task, so totals are summed directly.
- **OpenEvolve** runs count one attempt per task: the first attempt with a
  measurable speedup, and tokens = cumulative total / number of attempts.
  The total actually spent across every attempt is printed separately.
- A task counts as valid when its measured speedup is finite and positive.

## Agents compared

Five rows per benchmark:

| Row | Search | Samples | Debug |
|---|---|---|---|
| **recursive + debug** | `bestN_last` repair chain | 1 | on |
| **recursive, no debug** | `bestN_last` repair chain | 1 | off |
| **advanced + debug** | `map_elites` dynamic x3 + strategy | 3 | on |
| **advanced, no debug** | `map_elites` dynamic x3 + strategy | 3 | off |
| **OpenEvolve** | its native MAP-Elites | its native | none |

Rounds: recursive 5, advanced 4 (both benchmarks). The debug/no-debug pair
isolates what the repair stage contributes, which matters because OpenEvolve has
no debug stage.

All rows are scored by the same evaluator per task family (see above).

## Evaluation protocol

- **AlgoTune**: 5 seeds (`1..5`) with fresh problem instances per seed, 3 timing
  samples, 1 warmup, 120 s solve timeout, **robust mode on**
  (`ALGOTUNE_ROBUST=1`), which runs every candidate call in a fresh interpreter
  and rejects candidates that import the official task.
  Robust mode exists because the previous evaluator was exploitable: a solver
  that cached results keyed on `id(problem)` scored **19,781x** on
  `affine_transform_2d` (real speed ~0.9x). See "Why the historical outliers
  were fake" below.
- **KernelBench**: `robust_kernelbench` (5 correctness trials, 3 timing trials,
  L2 flush), 3 h per-task cap. Note that the evaluator stores timings at 3
  significant digits, so results within ~0.5% collapse to exactly `1.000`;
  report the improved share alongside the median
  (`ROBUST_KERNELBENCH_COPY_AND_PRECISION.md`). The cap is deliberately the same for every agent,
  so a task that cannot finish in 3 h is recorded as a timeout for all of them.
- **Debug**: both benchmarks are run with and without the debug stage; the
  no-debug arm is the fair comparison because OpenEvolve has no debug stage.

## Reporting

Two tables are produced for any batch:

1. **Native** — each agent with its own settings (what you get if you run it).
2. **Token-matched** — every agent cut at the same total token budget, so the
   comparison is spend-for-spend.

Results are **not stored in this repository** — the launchers write to
`$RESULTS_ROOT` (default `../optimizer-agent-results`) and the docs keep only
the protocol. Aggregate a batch with:

```bash
python benchmarking/aggregate_results.py --tag <tag>
```

## Why the historical outliers were fake

Earlier runs reported 100–500x speedups on tasks such as `communicability` and
`count_riemann_zeta_zeros`. Replaying the evaluator showed the measurement was
exploitable in two ways: the candidate could **import the official task** and
delegate to the reference implementation, and it could **cache results keyed on
`id(problem)`**, because the same problem object was reused for correctness and
all timing samples. Both are now blocked in robust mode; on
`affine_transform_2d` the same exploit falls from 19,781x to 0.93x. Large
speedups that survive robust mode (e.g. FFT-based convolution, SciPy MST) are
genuine algorithmic wins.
