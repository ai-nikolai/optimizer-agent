# Feedback for `robust_kernelbench`: timing precision and reference-copy detection

> **Status: implemented in `v2`.** `e4d3304` keeps raw timings, adds
> `is_reference_copy` / `source_similarity` and detects exact/semantic copies;
> `50d802c` exposes `improvement_epsilon`. The notes below are the original
> report and remain the specification.

Two related items. The first is a measurement bug we hit while comparing agents;
the second is the guard you asked about, which we recommend adding as a **flag**,
not an error.

---

## 1. Timings are rounded to 3 significant digits *before* the speedup is computed

**Location:** `robust_kernelbench/evaluate_single.py:236-240`

```python
stats = {
    "mean": float(f"{np.mean(elapsed_times):.3g}"),
    "std":  float(f"{np.std(elapsed_times):.3g}"),
    "min":  float(f"{np.min(elapsed_times):.3g}"),
    "max":  float(f"{np.max(elapsed_times):.3g}"),
    ...
}
```

`runtime` and `runtime_original` are assigned from `runtime_stats["mean"]`
(lines 1020 and 1086), so the speedup is

```text
speedup = round(original_ms, 3 s.f.) / round(custom_ms, 3 s.f.)
```

Any two timings within ~0.5% of each other produce **exactly `1.000`**.

### Evidence

Across three 20-problem runs and one 100-problem run:

| Run | Valid | Exactly 1.000 | Share |
|---|---|---|---|
| 100-problem recursive | 57 | 18 | **32%** |
| 20-problem A/B, old prompt | 19 | 5 | 26% |
| 20-problem A/B, current prompt | 18 | 0 | 0% |
| 20-problem A/B, no-hybrid | 17 | 1 | 6% |

Those candidates are **not copies of the reference** — their source similarity
to the reference is 0.21–0.47 (median 0.31), and no valid candidate in 54 was
whitespace-identical to the reference. Example from a real result:

```json
{"combined_score": 1.0, "runtime_custom_ms": 2.69, "runtime_original_ms": 2.69}
```

Two independent measurements both rounded to `2.69`; the true ratio is unknown.

### Impact

- Differences below ~0.5% are erased, so genuine small wins and small losses
  both become `1.000`.
- Medians are biased upward at the parity boundary: in our A/B, the median of
  the old prompt was 0.627 including those ties and 0.164 excluding them.
- Stored numbers cannot reproduce the score (`2.69/2.69 = 1.0` exactly).

### Suggested fix

Keep the raw floats, compute the ratio from them, round only for display:

```python
mean_ms = float(np.mean(elapsed_times))
stats = {
    "mean": mean_ms,                      # raw, used for the ratio
    "mean_display": float(f"{mean_ms:.3g}"),
    "std": float(np.std(elapsed_times)),
    ...
}
```

If the 3 s.f. precision is intentional for readability, add a `mean_raw` field
and document that the score must use it.

### Regression test

Two timings of `2.687 ms` and `2.692 ms` must give a speedup of `0.9981`, not
`1.000`, and the stored `runtime` must not equal the stored `runtime_original`
unless the raw floats are identical.

---

## 2. Reference-copy detection — recommend a flag, not an error

You asked whether to add a test for exact copies and invalidate them. Our
recommendation: **detect and flag, keep correctness intact, and expose an
`improved` boolean.** Do not turn a copy into an error.

### Why flag instead of invalidate

- A copy **is correct**. Setting `correctness=False` conflates correctness with
  effort and will confuse consumers who use the harness for plain correctness
  regression.
- Invalidating breaks legitimate uses: smoke tests, baseline sanity checks, and
  measuring "did the model correctly do nothing".
- A flag composes: a benchmark can exclude copies, count them, or ignore them
  without changing the harness contract.

### Why it still matters

An agent that cannot improve a kernel can echo the reference and collect a
guaranteed ~1.000×. That is a valid result but not an optimisation; if copies
are treated as ordinary results, a median over all tasks rewards non-effort. We
have not observed copies in our runs (max source similarity 0.476), but the
guard is cheap and prevents the failure mode before it appears.

### Suggested API

```python
class KernelExecResult(BaseModel):
    ...
    is_reference_copy: Literal["exact", "semantic", None] = None
    source_similarity: float | None = None   # 0..1, normalised diff ratio
    improved: bool = False                   # speedup >= 1 + improvement_epsilon
```

- `improvement_epsilon` in the config, default `0.02` (2%, above timing noise).
- `metadata["copy_kind"]` mirrors `is_reference_copy` for consumers that read
  metadata only.

### Detection levels

1. **Exact (`"exact"`)** — whitespace/comment-normalised source equality with
   the reference.
2. **Semantic (`"semantic"`)** — AST-level: `ModelNew` is an alias of `Model`,
   a subclass with no overridden `forward`, or `forward` returns
   `Model(...)(x)` without a kernel. This catches `ModelNew = Model` and
   `class ModelNew(Model): pass`.
3. **Near-copy (optional)** — normalised similarity above a threshold (e.g.
   0.9) reported as `metadata["source_similarity"]` but **not** flagged; genuine
   kernels legitimately share imports and helper code.

Do not flag behavioural equality alone: a correct CUDA kernel produces the same
outputs as the reference by definition.

### Downstream convention we will use

Report three numbers per agent instead of one median:

```text
median speedup (all valid) | improved share (speedup >= 1.02) | copy rate
```

Example: `median 0.63x, improved 30%, copies 0/20`.

This makes a no-op strategy visible instead of profitable.

---

## Reproduction snippets

Counting tie results and their similarity to the reference (works on any run
directory that keeps `summary.json` and the reference sources):

```python
import json, difflib
from pathlib import Path

ties = total = 0
for summary in Path(run).glob("*/summary.json"):
    data = json.loads(summary.read_text())
    best = data.get("best") or {}
    score = best.get("score")
    if score is None or score <= 0:
        continue
    total += 1
    if abs(score - 1.0) < 1e-9:
        ties += 1
        print(summary.parent.name, "tie",
              difflib.SequenceMatcher(
                  None,
                  Path(best["path"]).read_text(),
                  reference_for(summary.parent.name).read_text(),
              ).ratio())
print(f"{ties}/{total} exact 1.000")
```

Timing check: `runtime_custom_ms == runtime_original_ms` in the saved result is
the observable symptom of the rounding.

---

## Context

These findings came from comparing optimizer-agent, a recursive baseline and
OpenEvolve on KernelBench level 1 with the hardened evaluator (5 correctness
trials, 3 timing trials, L2 flush). The evaluator bug that turned correctness
mismatches into `TypeError` was fixed in `1139ebc`; the items above are what we
found afterwards.
