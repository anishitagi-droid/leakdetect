# leakdetect

[![CI](https://github.com/anishitagi-droid/leakdetect/actions/workflows/ci.yml/badge.svg)](https://github.com/anishitagi-droid/leakdetect/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

**Project lead and maintainer:** [Anish Itagi](https://github.com/anishitagi-droid) · **Implementation:** Claude (Anthropic) · see [How this was built](#how-this-was-built)

A data-leakage detector for tabular machine learning. Leakage makes a model look better than it is: a feature that
secretly encodes the answer, a scaler fitted before the train/test split, an entity that appears on both sides of a
split. `leakdetect` looks for it from four angles, and reports **evidence with severities and measured impact** instead
of a verdict.

```
$ leakdetect data/titanic_seaborn.csv --target survived --positive 1
# Leakage report
**2 finding(s)** after de-duplication (4 raw), max severity **5/5**. Layers run: [4].

## [5/5] alive_yes — single-feature-predictive-power + high-mutual-information + perfect-separation-rule
**Evidence:** 'alive_yes' alone reaches CV AUC 1.000 (monotone 1.000, depth-2 tree 1.000); full 5-fold random forest AUC is 1.000. …
**Fix:** Check whether 'alive_yes' is observable before the label exists. Drop it, or refit and report metrics without it.

## [3/5] rows — duplicate-rows
…
```
(`alive` in this copy of the Titanic data is a literal copy of the target. Evidence line shortened here.)

## Install and run
```
pip install git+https://github.com/anishitagi-droid/leakdetect       # or: git clone ... && pip install -e ".[dev]"
leakdetect data.csv --target y --positive 1 --drop row_id            # dataset checks (Layer 4)
leakdetect data.csv --target y --positive 1 --group patient_id       # + entity leakage
leakdetect data.csv --target y --positive 1 --script train.py        # + static check of the modelling script (Layer 1)
leakdetect data.csv --target y --positive 1 --post-period closed_at  # + columns you know are filled in afterwards
leakdetect data.csv --target y --positive 1 --expected petal_width  # verified available: report, never fail
```
Exit status is 1 when a finding reaches `--fail-severity` (default 4), so it can gate CI. Severity 4+ is reserved for
near-deterministic evidence; merely strong features are severity 3 ("review"), so use `--fail-severity 3` to be strict
(more false alarms). A target with more than two values is rejected unless you pass `--one-vs-rest`. Layers 2 and 3 need live
Python objects or a feature store and are used through the Python API (see `demo/`).

To reproduce every number below: `bash data/fetch.sh` (downloads 7 public datasets and verifies SHA-256 checksums; the
data is not stored here), then `python demo/run_aer.py report` and `python demo/run_examples.py report/examples`.

## The four layers
| Layer | Detects | Input |
|---|---|---|
| 1 Static | fit / selection / encoding / oversampling before the split, CV leakage, fit on test data; follows local functions and methods. `analyze_steps` / `analyze_pipeline` take a step list or sklearn Pipeline | Python source, step list, sklearn Pipeline |
| 2 Runtime | contaminated fits via row-level lineage, exact and near-duplicate rows across splits | instrumented estimators inside `with ProvenanceTracker()` |
| 3 Point-in-time | wrong as-of joins, backfill leakage, online/offline skew in feature stores | label, feature and training-set tables |
| 4 Statistical | single-feature predictors, high mutual information, perfect-separation rules, two-column leaks, duplicate rows, declared post-period columns, entity leakage, and how far AUC falls without the flagged features | any CSV (NaNs and strings handled) |

## What it found (all numbers measured in this repo)
| dataset | finding | evidence |
|---|---|---|
| AER credit cards (1,319 x 11) | `expenditure`, `share` are post-outcome | RF AUC 0.994 -> 0.836 without them (10-seed mean; the tool's own single-seed estimate: 0.995 -> 0.829); `expenditure` is 0 for all 296 rejected rows. `share` alone is only severity 3 (AUC just under 0.99), so it does not fail CI by itself |
| Titanic (891 x 15, raw CSV) | `alive` is a copy of the target (sev 5/4/3) | AUC 1.000 -> 0.859 without it; the next-best feature (AUC 0.78) is correctly not flagged |
| Parkinson's speech (252 x 750) | one severity-3 review item (`std_8th_delta`, a clean tail, AUC 0.77: probably a legitimately strong feature); the static check flags selection-before-split | 14 s runtime. The flagged bug costs +1.1pp (SE 0.4) on real labels but **+10.3pp on shuffled labels** (0.592 vs 0.489 honest) |
| Orthodont, ChickWeight, VerbAgg (repeated measures) | 100% of test rows share an entity with train under a random split, yet random-vs-grouped AUC gaps are -0.024, +0.005, -0.002: nothing flagged, correctly | a synthetic memorisable-subjects control **is** flagged (random 0.899 vs grouped 0.445); 0 of 10 shuffled-id controls are |
| Stocks, real prices | forward as-of join bug (sev 5, both features) | AUC 0.505 with the correct join vs 0.959 with the bug (the bug is injected; the prices are real) |

On AER the same kind of pipeline bug costs only +0.1pp (n >> p), so a static finding is not automatically a large effect.

## Design decisions
* **Absolute, multiplicity-aware thresholds.** The first mutual-information rule ("z >= 2 above the other features")
  flagged 42 of 750 *pure-noise* features. It is now "carries >= 50% of the target's entropy": 0 flags on the same noise.
  The perfect-separation rule Bonferroni-corrects over features x thresholds, and severity depends on how much of a class
  the rule covers.
* **"Skipped" is never "clean".** Every layer returns an explicit skipped status with a reason; the report lists layers
  that did not run.
* **Evidence over assertion.** Findings come with the AUC change when the feature is removed, and each detector was run
  against controls where the right answer is known (shuffled labels, shuffled entity ids, pure noise).
* **Safe instrumentation.** Instrumented estimators are exact no-ops outside a tracker context; an early version kept state
  in a hidden global (found in review, fixed).
## Validation and limits
Tests run in CI on Python 3.11-3.13 with the latest and the oldest supported dependencies. `benchmarks/` holds label
formats and short scripts with known answers. The planted leaks are synthetic and mostly strong, and the code was fixed
against `label_benchmark.py` and `script_benchmark.py`, so their scores are not accuracy estimates.

* Findings are evidence for review, not proof. Cleanly separable data (iris petals) fails like a leak; once you have
  checked a column, declare it with `--expected`.
* A label copied with 5% noise is usually only severity 3, and one with about 15% noise is missed: statistically both
  look like good features. `--fail-severity 3` is stricter and raises more false alarms.
* Two-column leaks are searched exhaustively up to 100 columns (about 20-30 s at that width) and skipped, with a note,
  above it. Leaks needing three or more columns are not searched.
* Text and date columns are checked for presence only; values such as IDs that encode the label are not parsed.
* Static analysis is straight-line and pattern-based. On `script_holdout5.py`, written after every check and never tuned
  against, it caught 5/9 leaky scripts and passed 7/7 clean ones. It missed full-data frequency encoding, tuning by
  recursion, tuning a threshold on the test set without a model fit in the loop, and imputing from concatenated train and
  test rows. `script_holdout.py` to `script_holdout4.py` are regression tests now, not accuracy estimates.
* Entity leakage is detected only through its effect on AUC (`--group`); the only case where it fires is a synthetic
  control. Binary / one-vs-rest targets only.
* Runtime tracking needs instrumented estimators and matches identical or near-identical rows only.
* Point-in-time checks have only been run on tables built for the demos, not against Feast or Tecton.

## How this was built
Led by Anish Itagi and implemented by Claude (Anthropic): the four-layer architecture, every module and method in
`leakdetect/`, the tests and the demos were written by Claude. What Anish did, specifically:

* **Set the problem and the standard.** He brought the problem (multi-stage pipeline leakage and feature-store leakage) and
  the starting brief, and from the first request asked what had *actually been found*, not whether it was finished. That
  rule is why the project has controls (shuffled labels and ids, pure noise) and measured impact instead of claimed
  coverage.
* **Commissioned the review rounds that shaped the code**: line-by-line review, clean-install and new-dataset passes,
  fuzzing, and labelled benchmarks. The defects and fixes are in the git history.
* **Steered what was built and tested:** the dataset focus (AER first), validation on additional real datasets, and a
  requirement that new features be "simple yet technical".
* **Decided what to publish and how** (public repository, CI, packaging for interviewers and professors), and owns and
  maintains the repository.

Every number in this README was produced by running the code in this repo on the datasets listed in `data/README.md`.
The commit history groups one build into logical steps; it is not a record of calendar time, and commits carry a
`Co-authored-by: Claude` trailer.

## Layout
`leakdetect/` the package (one module per layer, plus `aggregator.py` and the CLI) · `tests/` · `demo/` runnable examples
and the leaky/clean scripts used for Layer 1 · `benchmarks/` known-answer checks · `data/` checksummed fetch script and
dataset provenance · MIT licensed.
