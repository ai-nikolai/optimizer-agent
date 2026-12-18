# Prompts

This directory keeps both the optimizer-agent prompts and the OpenEvolve
baseline prompts used by the benchmark, so the comparison is reproducible from
the branch rather than from generated (git-ignored) task directories.

## Optimizer-agent

| File | Role |
|---|---|
| `kernelbench.json` | optimizer-agent KernelBench prompt bundle |
| `algotune.json` | optimizer-agent AlgoTune prompt bundle |
| `ab/current.json` | KernelBench prompt A/B: current shared prompt |
| `ab/no_hybrid.json` | KernelBench prompt A/B: current minus the hybrid-implementation sentence |
| `ab/old_akd.json` | KernelBench prompt A/B: pre-rewrite AKD prompt |

## OpenEvolve baselines

These are the prompts used by the OpenEvolve competitor. The code reads the
files directly where applicable, so the reference and the run cannot drift.

| File | Role |
|---|---|
| `openevolve_kernelbench.txt` | OpenEvolve KernelBench system prompt, CUDA-required (current) |
| `openevolve_kernelbench_legacy.txt` | original seed-inclusive KernelBench prompt, used before the CUDA heuristic |
| `openevolve_algotune_generic.txt` | template for the 146 generated AlgoTune tasks (`{task_name}`, `{task_description}`) |
| `openevolve_algotune_examples/<task>.txt` | upstream OpenEvolve AlgoTune prompts for the 8 curated tasks |

`benchmarking/agents/openevolve/kernelbench/prepare_tasks.py` reads
`openevolve_kernelbench.txt`; `benchmarking/agents/openevolve/algotune/port_tasks.py`
reads `openevolve_algotune_generic.txt`. The eight curated AlgoTune task dirs
come from the upstream OpenEvolve examples and keep their task-specific prompts
(the copies here are for reference and diffing).

The OpenEvolve KernelBench prompt requires a real CUDA kernel (a `__global__`
kernel plus an explicit `<<<>>>` or `cudaLaunch` launch). The evaluator
invalidates pure-PyTorch, Triton-only, and reference-wrapper candidates; see
`benchmarking/agents/openevolve/kernelbench/evaluator_template.py`.
