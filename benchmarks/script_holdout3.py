# ruff: noqa: E501
"""Third set: written AFTER the slicing / correlation / test-reuse checks, run once, never tuned against.

python benchmarks/script_holdout3.py
"""

from script_benchmark import HEAD, analyze_source

S = "a, b, c, d = train_test_split(X, y)\n"
Z = "Z = StandardScaler().fit_transform(X)\n"
FIT = "m = LogisticRegression(C=k).fit(a, c)\n"
CASES = {
    "slice_three_way": (True, Z + "tr, va, te = Z[:600], Z[600:800], Z[800:]"),
    "boolean_mask_split": (True, Z + "mask = df['year'] < 2020\ntr, te = Z[mask], Z[~mask]"),
    "np_split": (True, Z + "import numpy as np\ntr, te = np.split(Z, [800])"),
    "slices_inside_function": (
        True,
        "def go(Z):\n    return Z[:800], Z[800:]\ntr, te = go(StandardScaler().fit_transform(X))",
    ),
    "tune_in_comprehension": (True, S + "s = [LogisticRegression(C=k).fit(a, c).score(b, d) for k in [1, 10]]"),
    "tune_via_helper": (
        True,
        S + "def ev(k):\n    " + FIT.replace("\n", "\n    ") + "return m.score(b, d)\nfor k in [1, 10]:\n    ev(k)",
    ),
    "tune_with_roc_auc": (
        True,
        S
        + "from sklearn.metrics import roc_auc_score\nfor k in [1, 10]:\n    "
        + FIT
        + "    roc_auc_score(d, m.predict_proba(b)[:, 1])",
    ),
    "tune_with_dict_results": (
        True,
        S + "res = {}\nfor k in [1, 10]:\n    " + FIT + "    res[k] = (m.predict(b) == d).mean()",
    ),
    "moving_average_window": (False, "v = X['a']\nfirst, rest = v[:10], v[10:]\nprint(first, rest)"),
    "minibatch_training": (
        False,
        S
        + "from sklearn.linear_model import SGDClassifier\nm = SGDClassifier()\nfor i in range(0, 800, 100):\n    m.partial_fit(a[i:i + 100], c[i:i + 100])\nprint(m.score(b, d))",
    ),
    "cv_loop_scoring_folds": (
        False,
        "for tr, te in KFold().split(X):\n    m = LogisticRegression().fit(X.iloc[tr], y.iloc[tr])\n    m.score(X.iloc[te], y.iloc[te])",
    ),
    "one_model_per_target": (
        False,
        "for col in ['a', 'b']:\n    a, b, c, d = train_test_split(X, df[col])\n    LogisticRegression().fit(a, c).score(b, d)",
    ),
    "train_score_curve": (
        False,
        S + "for k in [1, 10]:\n    " + FIT + "    print(m.score(a, c))\nprint(m.score(b, d))",
    ),
}

if __name__ == "__main__":
    score = {True: [0, 0], False: [0, 0]}
    for name, (leaky, body) in CASES.items():
        res = analyze_source(HEAD + body)
        got = "flag" if res.findings else res.status.replace("ok", "clean")
        ok = (got == "flag") == leaky
        score[leaky][0] += ok
        score[leaky][1] += 1
        print(f"{'ok  ' if ok else 'FAIL'} {name:28} truth={'leaky' if leaky else 'clean':6} got={got}")
    for leaky, label in ((True, "leaky"), (False, "clean")):
        print(f"{label}: {score[leaky][0]}/{score[leaky][1]} correct")
