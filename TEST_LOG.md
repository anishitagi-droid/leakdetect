# Test log: label benchmark and hardening pass (2026-12-26)

> Written by Claude (Anthropic), which also wrote the benchmarks and fixes. Commissioned by Anish.

Environment: Python 3.12, one CPU. Latest dependencies (numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0) and the
CI minimum versions.

## Read this first
The "after" scores on `label_benchmark.py` and `script_benchmark.py` are **tuned-set scores**: the failures they exposed
are what got fixed. They show those failures are gone, not how accurate the tool is on unseen data. The planted leaks
are mostly strong and synthetic. The held-out script set is the less biased number, and it is small and by the same author.

## Layer 4: planted leaks across 14 label scenarios
Per table: 7 planted leaks, 6 legitimate columns, 2 hard cases, 800 rows, CSV round trip.

| label scenario | before (3 seeds) | after (5 seeds) | false flags after |
|---|---|---|---|
| 0/1 int, 0.0/1.0, bool, yes/no, -1/1 | 15/21 each | 35/35 each | 0/30 each |
| -1 or 0 as the positive class, unicode with spaces | 15/21 each | 35/35 each | 0/30 each |
| 3 classes (one vs rest), 50% / 10% / 90% positive | 15/21 each | 35/35 each | 0/30 each |
| 3% positive | 18/21 | 35/35 | 0/30 |
| shuffled labels (control) | 0 flags | - | 0/75 |

Total: before 198/273 (73%), after 455/455. Feature false flags: 0 before and after.

Not reliable:
* A copy of the label with 10% of rows flipped (AUC about 0.90): flagged in 34/65 runs. Below the thresholds by design.
* A leak encoded inside a unique ID string: 0/65. High-cardinality text is dropped; only presence/absence is checked.
* At 3% positive the split check also raised an informational "train-test-shift" (severity 2) on a random split.
* Multiclass targets are checked one class against the rest. Regression targets are rejected.

Real data: Titanic and AER credit cards, each with 6 label encodings, gave identical findings for every encoding.

## Layer 1: scripts with a known answer
| set | before | after |
|---|---|---|
| `script_benchmark.py`, leaky (19) | 13 | 19 |
| `script_benchmark.py`, clean (11) | 10 | 11 |
| `script_holdout.py`, leaky (10), not tuned against | not run | 7 |
| `script_holdout.py`, clean (6), not tuned against | not run | 6 |

Held-out misses (still open): a split made by slicing (`Z[:800]`), so no split is seen; selection with pandas
`corrwith`; tuning hyper-parameters against the test set.

## Layers 2 and 3 (ad hoc probes, not committed)
* Layer 2: 10/10 (float, int, float32, NaN and duplicated rows, each leaky and clean).
* Layer 3: 8/8 (future and same-instant values, timezones, string ids, bool and string labels). A value computed at
  exactly the event time is found but rated only severity 2.

## Defects fixed
1. Date and free-text columns were dropped, including the fact that they were only filled in for one class.
2. With few distinct values, "missing" became the one-hot baseline and was never tested on its own.
3. Static check ignored calls in annotated assignments, walrus expressions, `if` tests and `async` functions.
4. Static check missed `transform("mean")` and `sklearn.preprocessing.scale`-style functions.
5. Static check flagged row-wise `mean(axis=1)`.
6. Labels differing only by case or spaces were silently counted as negative (now a warning).
7. Multiclass targets were silently collapsed (now a warning); continuous targets now raise.
8. Bad input exited 1 with a traceback, indistinguishable from "leak found" (now exits 2).

## Reproduce
```
pytest -q                                   # 121 passed
python benchmarks/label_benchmark.py        # several minutes on one CPU
python benchmarks/script_benchmark.py
python benchmarks/script_holdout.py
bash data/fetch.sh && python demo/run_examples.py report/examples
```

## Second pass: stress tests on real data and dirty labels

The first pass's "0 false flags" was misleading: its legitimate columns were mostly weak. Untouched real datasets were
flagged at severity 4+ (breast cancer 5 of 30 features, wine 1 of 13, digits 1 of 64).

Changes: severity 4+ now needs AUC >= 0.99 or a pure rule covering >= 90% of a class (a tiny p-value alone no longer
counts); label spaces are trimmed; a target with more than two values is rejected unless `--one-vs-rest` /
`one_vs_rest=True` (**breaking change** for multiclass callers).

Old vs new on iris, wine classes 1-2 and digits 1/3/5/8, not used to pick the thresholds:

| | before | after |
|---|---|---|
| clean datasets that fail CI | 4/9 (8 columns) | 2/9 (4 columns, iris) |
| fails CI: exact copy, noise sd 0.15 / 0.25, post-outcome amount | 5/5 each | 5/5 each |
| fails CI: label with 2% flipped | 5/5 | 4/5 |
| fails CI: label with 5% flipped | 5/5 | **1/5** (still reported at severity 3: 5/5) |

That last row is the cost of fewer false alarms. `--fail-severity 3` restores strict gating.

Still failing: leaks that need two columns together (XOR, sum: 0/6 each), 15%-noisy label copies (0/6), genuinely
separable classes such as iris (indistinguishable from a leak by statistics alone). Those stress scripts are not
committed.
