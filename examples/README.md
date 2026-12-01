# Examples

One small, self-contained example of launching `optimizer-agent`:

```bash
# from the repository root
python3 -m venv .venv && source .venv/bin/activate
pip install -e .

# offline smoke test (no model server)
TEST=1 bash examples/generic_task/run.sh

# against any OpenAI-compatible server on NVIDIA or AMD
MODEL_URL=http://localhost:30000 \
MODEL_NAME=Qwen/Qwen3-Coder-30B-A3B-Instruct \
bash examples/generic_task/run.sh
```

See [`generic_task/README.md`](generic_task/README.md) for the full guide,
including NVIDIA and AMD (ROCm) server commands, the evaluator contract, and
how to adapt the example to your own task.

`examples/generic_task/` contains:

| File | Purpose |
|---|---|
| `baseline.txt` | the starting artifact the agent improves |
| `evaluate.py` | a script that returns a JSON score for a candidate artifact |
| `prompt_config.json` | task prompt, score key, response format |
| `run.sh` | the launch command (3 iterations, 2 samples) |
| `README.md` | step-by-step guide |

The evaluator contract is simply:

```bash
python evaluate.py --solution <artifact> [--reference <artifact>]
```

It prints `=== Evaluation Result ===` followed by a JSON object. The object
should contain the scalar named by `score_key` in `prompt_config.json`
(`quality` in this example; `combined_score` by default). Higher is better
unless `minimize` is set. Swap `baseline.txt` and `evaluate.py` for your own
task and the rest works unchanged.

Feedback strategies can be compared by swapping the config:

```bash
FEEDBACK_CONFIG=examples/feedback/generic_rules.json \
  bash examples/generic_task/run.sh
FEEDBACK_CONFIG=examples/feedback/evaluator_supplied.json \
  bash examples/generic_task/run.sh
```

The generic example has no GPU dependency and imports nothing from
`benchmarking/`; the benchmark harness is a separate layer.
