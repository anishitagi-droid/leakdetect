# ruff: noqa: E501
"""Held-out scripts for Layer 1, written after the fixes and deliberately NOT tuned against.

Failures here are known limits, not regressions. Do not "fix" the detector to these exact cases and keep
calling the set held out.

    python benchmarks/script_holdout.py
"""

from script_benchmark import HEAD, analyze_source

S = "a, b, c, d = train_test_split(X, y)\n"
CASES = {
    "manual_slice_split": (True, "Z = StandardScaler().fit_transform(X)\ntr, te = Z[:800], Z[800:]"),
    "column_scaled_by_hand": (True, "X['a'] = (X['a'] - X['a'].mean()) / X['a'].std()\n" + S),
    "columntransformer_before_split": (
        True,
        "from sklearn.compose import ColumnTransformer\nct = ColumnTransformer([('s', StandardScaler(), ['a'])])\nX = ct.fit_transform(X)\n"
        + S,
    ),
    "pipeline_fit_before_split": (True, "p = make_pipeline(StandardScaler())\nX = p.fit_transform(X)\n" + S),
    "estimator_from_factory": (
        True,
        "def build():\n    return StandardScaler()\ns = build()\nX = s.fit_transform(X)\n" + S,
    ),
    "estimator_in_dict": (True, "t = {'s': StandardScaler()}\nX = t['s'].fit_transform(X)\n" + S),
    "comprehension_fit": (
        True,
        "Z = [StandardScaler().fit_transform(X[[c]]) for c in X.columns]\nimport numpy as np\nZ = np.hstack(Z)\na, b, c, d = train_test_split(Z, y)",
    ),
    "correlation_selection": (True, "keep = X.corrwith(y).abs().nlargest(5).index\nX = X[keep]\n" + S),
    "test_set_reused_for_tuning": (
        True,
        S + "for k in [1, 2, 3]:\n    m = LogisticRegression(C=k).fit(a, c)\n    print(m.score(b, d))",
    ),
    "quantile_clip": (True, "X = X.clip(upper=X.quantile(0.99), axis=1)\n" + S),
    "split_then_fit_in_main": (
        False,
        "def main():\n    a, b, c, d = train_test_split(X, y)\n    s = StandardScaler().fit(a)\n    s.transform(b)\nmain()",
    ),
    "pipeline_grid_search": (
        False,
        "from sklearn.model_selection import GridSearchCV\np = make_pipeline(StandardScaler(), LogisticRegression())\nGridSearchCV(p, {}).fit(X, y)",
    ),
    "groupby_on_train_only": (
        False,
        "a, b, c, d = train_test_split(df, y)\nm = a.groupby('city')['y'].transform('mean')",
    ),
    "dropna_then_split": (False, "X = X.dropna()\n" + S),
    "constant_fill": (False, "X = X.fillna(0)\n" + S),
    "max_used_for_plot_only": (False, "lim = X['a'].max()\nprint(lim)\n" + S),
}

if __name__ == "__main__":
    score = {True: [0, 0], False: [0, 0]}
    for name, (leaky, body) in CASES.items():
        res = analyze_source(HEAD + body)
        got = "flag" if res.findings else res.status.replace("ok", "clean")
        ok = (got == "flag") == leaky
        score[leaky][0] += ok
        score[leaky][1] += 1
        print(f"{'ok  ' if ok else 'FAIL'} {name:32} truth={'leaky' if leaky else 'clean':6} got={got}")
    for leaky, label in ((True, "leaky"), (False, "clean")):
        print(f"{label}: {score[leaky][0]}/{score[leaky][1]} correct")
