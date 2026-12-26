# ruff: noqa: E501
"""Ground-truth benchmark for Layer 1: short modelling scripts that are known to be leaky or clean.

python benchmarks/script_benchmark.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from leakdetect.layer1_static import analyze_source

HEAD = """
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
df = pd.read_csv("d.csv")
y = df["y"]
X = df.drop(columns=["y"])
"""

# name -> (is_leaky, body)
CASES = {
    "scaler_before_split": (True, "X = StandardScaler().fit_transform(X)\na, b, c, d = train_test_split(X, y)"),
    "selection_before_split": (True, "X = SelectKBest(k=5).fit_transform(X, y)\na, b, c, d = train_test_split(X, y)"),
    "separate_fit_call": (
        True,
        "s = StandardScaler()\ns.fit(X)\nX = s.transform(X)\na, b, c, d = train_test_split(X, y)",
    ),
    "chained_fit": (True, "s = StandardScaler().fit(X)\nX = s.transform(X)\na, b, c, d = train_test_split(X, y)"),
    "annotated_assign": (True, "Z: object = StandardScaler().fit_transform(X)\na, b, c, d = train_test_split(Z, y)"),
    "walrus": (
        True,
        "if (Z := StandardScaler().fit_transform(X)) is not None:\n    a, b, c, d = train_test_split(Z, y)",
    ),
    "fit_in_if_test": (
        True,
        "s = StandardScaler()\nif s.fit(X):\n    pass\na, b, c, d = train_test_split(s.transform(X), y)",
    ),
    "import_alias": (
        True,
        "from sklearn.preprocessing import StandardScaler as SS\nX = SS().fit_transform(X)\na, b, c, d = train_test_split(X, y)",
    ),
    "module_attribute": (
        True,
        "from sklearn import preprocessing\nX = preprocessing.StandardScaler().fit_transform(X)\na, b, c, d = train_test_split(X, y)",
    ),
    "inside_main": (
        True,
        "def main():\n    Z = StandardScaler().fit_transform(X)\n    a, b, c, d = train_test_split(Z, y)\nif __name__ == '__main__':\n    main()",
    ),
    "inside_async_main": (
        True,
        "async def main():\n    Z = StandardScaler().fit_transform(X)\n    a, b, c, d = train_test_split(Z, y)\nimport asyncio\nasyncio.run(main())",
    ),
    "inside_with": (
        True,
        "from sklearn import config_context\nwith config_context():\n    X = StandardScaler().fit_transform(X)\n    a, b, c, d = train_test_split(X, y)",
    ),
    "scale_before_cv": (True, "Z = StandardScaler().fit_transform(X)\ncross_val_score(LogisticRegression(), Z, y)"),
    "fit_in_cv_loop_on_all": (
        True,
        "for tr, te in KFold().split(X):\n    s = StandardScaler().fit(X)\n    s.transform(X.iloc[tr])",
    ),
    "fit_on_test": (True, "a, b, c, d = train_test_split(X, y)\nStandardScaler().fit_transform(b)"),
    "pandas_mean_fill": (True, "X = X.fillna(X.mean())\na, b, c, d = train_test_split(X, y)"),
    "pandas_target_mean": (
        True,
        "m = df.groupby('city')['y'].mean()\nX['city'] = X['city'].map(m)\na, b, c, d = train_test_split(X, y)",
    ),
    "pandas_transform_string": (
        True,
        "X['enc'] = df.groupby('city')['y'].transform('mean')\na, b, c, d = train_test_split(X, y)",
    ),
    "sklearn_scale_func": (
        True,
        "from sklearn.preprocessing import scale\nX = scale(X)\na, b, c, d = train_test_split(X, y)",
    ),
    "split_then_fit": (
        False,
        "a, b, c, d = train_test_split(X, y)\ns = StandardScaler().fit(a)\na = s.transform(a)\nb = s.transform(b)",
    ),
    "pipeline_cv": (False, "p = make_pipeline(StandardScaler(), LogisticRegression())\ncross_val_score(p, X, y)"),
    "pipeline_fit_train": (
        False,
        "a, b, c, d = train_test_split(X, y)\np = make_pipeline(StandardScaler(), LogisticRegression())\np.fit(a, c)",
    ),
    "fold_correct": (
        False,
        "for tr, te in KFold().split(X):\n    s = StandardScaler().fit(X.iloc[tr])\n    s.transform(X.iloc[te])",
    ),
    "print_mean_only": (False, "print(X.mean())\na, b, c, d = train_test_split(X, y)"),
    "train_mean_fill": (False, "a, b, c, d = train_test_split(X, y)\nb = b.fillna(a.mean())"),
    "rowwise_log": (False, "import numpy as np\nX = np.log1p(X)\na, b, c, d = train_test_split(X, y)"),
    "rowwise_mean_axis1": (False, "X['avg'] = X.mean(axis=1)\na, b, c, d = train_test_split(X, y)"),
    "rowwise_transform_import": (
        False,
        "X = X.clip(0, 100)\na, b, c, d = train_test_split(X, y)\ns = StandardScaler().fit(a)",
    ),
    "split_in_helper": (
        False,
        "def prep(a, b):\n    s = StandardScaler().fit(a)\n    return s.transform(a), s.transform(b)\na, b, c, d = train_test_split(X, y)\na, b = prep(a, b)",
    ),
    "annotated_clean": (False, "a, b, c, d = train_test_split(X, y)\ns: StandardScaler = StandardScaler()\ns.fit(a)"),
}


def evaluate():
    rows = []
    for name, (leaky, body) in CASES.items():
        try:
            res = analyze_source(HEAD + body)
            got = "flag" if res.findings else ("skipped" if res.status == "skipped" else "clean")
        except Exception as e:
            got = f"CRASH {type(e).__name__}"
        ok = got == "flag" if leaky else got in ("clean", "skipped")
        rows.append((name, "leaky" if leaky else "clean", got, ok))
    return rows


if __name__ == "__main__":
    rows = evaluate()
    for name, truth, got, ok in rows:
        print(f"{'ok  ' if ok else 'FAIL'} {name:28} truth={truth:6} got={got}")
    for truth in ("leaky", "clean"):
        sub = [r for r in rows if r[1] == truth]
        print(f"{truth}: {sum(r[3] for r in sub)}/{len(sub)} correct")
