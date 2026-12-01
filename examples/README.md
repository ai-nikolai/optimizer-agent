# Examples

One small, self-contained example of launching optimizer-agent:

```bash
# from the repository root
conda activate <your env>          # needs only optimizer-agent + the model endpoint
bash examples/generic_task/run.sh
```

`examples/generic_task/` contains:

| File | Purpose |
|---|---|
| `baseline.txt` | the starting artifact the agent improves |
| `evaluate.py` | a script that returns a JSON score for a candidate artifact |
| `prompt_config.json` | task prompt and feedback wording |
| `run.sh` | the launch command (3 iterations, 2 samples) |

The evaluator contract is simply: `python evaluate.py <artifact> ...` prints a
JSON object containing `combined_score` (higher is better). Swap `baseline.txt`
and `evaluate.py` for your own task and the rest works unchanged.

Feedback strategies can be compared by swapping the config, e.g.
`examples/feedback/generic_rules.json` or `examples/feedback/evaluator_supplied.json`.

A smoke test without a model server:

```bash
optimizer-agent --baseline examples/generic_task/baseline.txt \
  --evaluate examples/generic_task/evaluate.py \
  --prompt-config-file examples/generic_task/prompt_config.json \
  --test
```
