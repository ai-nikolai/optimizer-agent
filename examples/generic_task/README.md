# Generic example — optimize a tagline

This is the smallest end-to-end `optimizer-agent` task. It needs **no GPU**,
imports nothing from `benchmarking/`, and works the same on an NVIDIA or AMD
machine: the agent only talks to an OpenAI-compatible HTTP endpoint and shells
out to a normal Python evaluator.

The artifact is a one-sentence tagline. The evaluator checks that it contains
`fast`, `reliable` and `secure`, keeps it under 20 words, and returns a score
plus natural-language feedback. The agent iterates until it finds a better
tagline.

---

## 1. Install

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

If you already have an environment with `optimizer-agent` installed, use it
instead. The only runtime dependencies are `requests` and `textdistance`.

---

## 2. Smoke test — no model server

```bash
TEST=1 bash examples/generic_task/run.sh
```

This runs the full search loop with a deterministic stub model. It is the
fastest way to check that the installation and evaluator wiring work. Results
go to `experiments/generic_task/`.

---

## 3. Run against a real model

`optimizer-agent` needs an **OpenAI-compatible** `/v1/chat/completions`
endpoint. Use whatever you already have — vLLM, SGLang, or a hosted API.

### NVIDIA (CUDA)

```bash
vllm serve Qwen/Qwen3-Coder-30B-A3B-Instruct \
  --port 30000 --tensor-parallel-size 1 \
  --max-model-len 32768 --gpu-memory-utilization 0.85
```

Then, in another shell:

```bash
MODEL_URL=http://localhost:30000 \
MODEL_NAME=Qwen/Qwen3-Coder-30B-A3B-Instruct \
bash examples/generic_task/run.sh
```

### AMD (ROCm)

Use a ROCm build of vLLM or SGLang. The OpenAI API is identical:

```bash
HIP_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen3-Coder-30B-A3B-Instruct \
  --port 30000 --tensor-parallel-size 1 \
  --max-model-len 32768 --gpu-memory-utilization 0.85
```

If your server runs on another host or uses a token:

```bash
MODEL_URL=http://gpu-host:30000 \
MODEL_NAME=Qwen/Qwen3-Coder-30B-A3B-Instruct \
MODEL_API_KEY=... \
bash examples/generic_task/run.sh
```

`MODEL_URL` is the base URL (with or without a trailing `/v1`). The model name
must match the name your server advertises.

---

## 4. What you get

```text
experiments/generic_task/
  summary.json                  best candidate, scores, token usage, history
  solutions/iteration_*/*.txt   every candidate artifact
  logs/                         evaluator stdout/stderr per attempt
```

The console prints the best score and the path to the winning artifact.

---

## 5. Files

| File | Purpose |
|---|---|
| `baseline.txt` | starting artifact the agent improves |
| `evaluate.py` | scores a candidate and returns JSON feedback |
| `prompt_config.json` | task prompt, score key, response format |
| `run.sh` | launch script (model URL, iterations, experiment dir) |

---

## 6. Make it your own

The evaluator is the only task-specific part. The contract is:

```bash
python evaluate.py --solution <candidate> [--reference <reference>]
```

It must print:

```text
=== Evaluation Result ===
{"quality": 3.0, "valid": true, "feedback": "..."}
```

- The agent runs the evaluator with **its own interpreter** (`sys.executable`),
  so the evaluator can import anything installed in the same environment.
- `score_key` in `prompt_config.json` selects the scalar to optimize
  (`quality` here; the default is `combined_score`).
- `valid` / `success` / `passed` (bool) is optional metadata. If present, the
  agent uses it to decide whether a candidate is worth keeping.
- `feedback` is optional. It is shown to the model by the `evaluator` feedback
  strategy used in this example.
- Higher is better by default; add `"minimize": true` to the config or pass
  `--minimize` for a loss.

Swap `baseline.txt` and `evaluate.py` and the same loop works for text,
configuration, code, schedules, or anything else you can score.

---

## 7. Feedback strategies

This example uses `evaluator` (the evaluator's own `feedback` string). To
compare alternatives, point `FEEDBACK_CONFIG` at one of:

```bash
FEEDBACK_CONFIG=examples/feedback/generic_rules.json       bash examples/generic_task/run.sh
FEEDBACK_CONFIG=examples/feedback/evaluator_supplied.json  bash examples/generic_task/run.sh
```

or pass `--feedback-strategy none|prompt|rules|rules_llm|llm|evaluator` on the
CLI. `rules` is deterministic; `rules_llm` and `llm` add a reviewer call.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Connection refused` | Start the model server first, or set `MODEL_URL` to the right host/port. |
| `404` / model not found | `MODEL_NAME` must equal the server's served model name. |
| `401` | Set `MODEL_API_KEY`. |
| Slow first call | The server may still be loading the model; wait for `/v1/models`. |
| No GPU | Nothing here needs one. Use `TEST=1` or any remote endpoint. |
