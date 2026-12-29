"""Ground-truth benchmark for Layer 4 across label encodings.

Every table has the same planted columns, so the right answer is known. Each table goes through a CSV round trip and
the CLI's positive-label resolver, as a real run would.

    python benchmarks/label_benchmark.py [--seeds 5] [--only NAME ...] [--out results.json]
"""

import argparse
import io
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from leakdetect.__main__ import _resolve_positive
from leakdetect.layer4_stats import run_layer4

warnings.filterwarnings("ignore")

# columns that are only knowable after the outcome: should be flagged
LEAKS = ["leak_copy", "leak_flip2", "leak_amount", "leak_status", "leak_nan_num", "leak_text", "leak_date"]
# documented blind spots / borderline strength: reported, not scored
HARD = ["hard_flip10", "hard_code"]
# legitimate columns: must not be flagged
CLEAN = ["noise_num", "noise_cat", "noise_id", "noise_nan", "noise_date", "honest"]


def table(seed, n=800, rate=0.3):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < rate).astype(int)
    days = pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 700, n), unit="D")
    date = pd.Series(days.strftime("%Y-%m-%d"))

    def flipped(p):
        return np.where(rng.random(n) < p, 1 - y, y)

    df = pd.DataFrame(
        {
            "leak_copy": y,
            "leak_flip2": flipped(0.02),
            "leak_amount": np.where(y == 1, rng.gamma(2, 50, n) + 1, 0.0),
            "leak_status": np.where(y == 1, "closed", "open"),
            "leak_nan_num": np.where(y == 1, rng.normal(size=n), np.nan),
            "leak_text": [f"ticket {i}: customer left" if v else None for i, v in enumerate(y)],
            "leak_date": date.where(y == 1, None),
            "hard_flip10": flipped(0.10),
            "hard_code": [f"REF-{v}-{i:05d}" for i, v in enumerate(y)],
            "noise_num": rng.normal(size=n),
            "noise_cat": rng.choice(list("abcde"), n),
            "noise_id": [f"cust-{i:05d}" for i in range(n)],
            "noise_nan": np.where(rng.random(n) < 0.3, np.nan, rng.normal(size=n)),
            "noise_date": date,
            "honest": y + rng.normal(scale=1.0, size=n),  # AUC about 0.76
        }
    )
    return df, y


def as_is(y, a, b):
    return np.where(y == 1, a, b)


def multiclass(y, seed):
    other = np.random.default_rng(seed + 99).choice(["a", "c"], len(y))
    return np.where(y == 1, "b", other)


# name -> (encode(y, seed), text given to --positive, positive rate)
SCENARIOS = {
    "int_0_1": (lambda y, _: y, "1", 0.3),
    "float_0_1": (lambda y, _: y.astype(float), "1", 0.3),
    "bool": (lambda y, _: y.astype(bool), "true", 0.3),
    "yes_no": (lambda y, _: as_is(y, "yes", "no"), "yes", 0.3),
    "plus_minus_1": (lambda y, _: as_is(y, 1, -1), "1", 0.3),
    "negative_is_positive": (lambda y, _: as_is(y, -1, 1), "-1", 0.3),
    "zero_is_positive": (lambda y, _: 1 - y, "0", 0.3),
    "unicode_spaces": (lambda y, _: as_is(y, "churn é", "stay put"), "churn é", 0.3),
    "multiclass_one_vs_rest": (multiclass, "b", 0.3),
    "balanced_50": (lambda y, _: y, "1", 0.5),
    "imbalanced_10": (lambda y, _: y, "1", 0.10),
    "imbalanced_3": (lambda y, _: y, "1", 0.03),
    "majority_positive_90": (lambda y, _: y, "1", 0.90),
    "shuffled_labels": (lambda y, s: np.random.default_rng(s + 7).permutation(y), "1", 0.3),
}


def run(name, seed):
    encode, positive, rate = SCENARIOS[name]
    df, y = table(seed, rate=rate)
    df["target"] = encode(y, seed)
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    df = pd.read_csv(buf)
    res = run_layer4(df, "target", _resolve_positive(df, "target", positive), seed=seed, one_vs_rest=True)
    sev = {}
    for f in res.findings:
        col = f.feature_or_step
        for base in LEAKS + HARD + CLEAN:  # map dummy / __missing columns back to the raw column
            if col == base or col.startswith(base + "_"):
                sev[base] = max(sev.get(base, 0), f.severity)
        if " + " in col or col.startswith("group:"):
            sev[col] = f.severity
    return sev, res.notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--out")
    args = ap.parse_args()
    out = {}
    for name in args.only or SCENARIOS:
        shuffled = name == "shuffled_labels"
        runs = []
        for seed in range(args.seeds):
            try:
                runs.append(run(name, seed)[0])
            except (Exception, SystemExit) as e:
                runs.append({"error": f"{type(e).__name__}: {e}"})
        ok = [r for r in runs if "error" not in r]
        hits = {c: sum(c in r for r in ok) for c in LEAKS + HARD + CLEAN}
        other = sorted({k for r in ok for k in r if " + " in k or k.startswith("group:")})
        out[name] = {
            "runs": len(ok),
            "errors": [r["error"] for r in runs if "error" in r],
            "hits": hits,
            "other": other,
        }
        n = len(ok)
        tp = 0 if shuffled else sum(hits[c] for c in LEAKS)
        pos = 0 if shuffled else len(LEAKS) * n
        neg_cols = LEAKS + HARD + CLEAN if shuffled else CLEAN
        fp = sum(hits[c] for c in neg_cols)
        missed = [f"{c}({hits[c]}/{n})" for c in LEAKS if not shuffled and hits[c] < n]
        print(
            f"{name:24} runs {n}/{args.seeds}  leaks caught {tp}/{pos}  false flags {fp}/{len(neg_cols) * n}"
            f"  hard: {','.join(f'{c}={hits[c]}' for c in HARD)}"
            + (f"  MISSED {missed}" if missed else "")
            + (f"  other findings {other}" if other else "")
            + (f"  ERR {out[name]['errors'][0]}" if out[name]["errors"] else ""),
            flush=True,
        )
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
