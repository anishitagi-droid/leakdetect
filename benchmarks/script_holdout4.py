# ruff: noqa: E501
"""Fourth set: written AFTER every script check above, run once, never tuned against. First run: 2/10 leaky, 6/6 clean.
Those misses were then fixed, so it is a regression set now. `query_split` was corrected afterwards: as first written it
never split the scaled data, so it was not actually leaky.

python benchmarks/script_holdout4.py
"""

from script_benchmark import HEAD, analyze_source

S = "a, b, c, d = train_test_split(X, y)\n"
Z = "Z = StandardScaler().fit_transform(X)\n"
CASES = {
    "sample_frac_split": (
        True,
        "X = X.fillna(X.mean())\ntr = X.sample(frac=0.8, random_state=0)\nte = X.drop(tr.index)",
    ),
    "query_split": (True, "df = df.fillna(df.mean())\ntr = df.query('year < 2020')\nte = df.query('year >= 2020')"),
    "timeseries_loop_index": (True, Z + "cut = 800\nfor cut in [700, 800]:\n    tr, te = Z[:cut], Z[cut:]"),
    "slice_stored_in_list": (True, Z + "parts = [Z[:800], Z[800:]]\ntr, te = parts"),
    "slice_in_call_args": (True, Z + "LogisticRegression().fit(Z[:800], y[:800]).score(Z[800:], y[800:])"),
    "tune_with_optuna": (
        True,
        S
        + "import optuna\ndef obj(t):\n    return LogisticRegression(C=t.suggest_float('C', 1, 9)).fit(a, c).score(b, d)\noptuna.create_study().optimize(obj, n_trials=20)",
    ),
    "tune_with_map": (True, S + "s = list(map(lambda k: LogisticRegression(C=k).fit(a, c).score(b, d), [1, 10]))"),
    "search_fit_on_test": (
        True,
        S
        + "from sklearn.model_selection import GridSearchCV\nGridSearchCV(LogisticRegression(), {'C': [1, 10]}).fit(b, d)",
    ),
    "oversample_by_concat": (
        True,
        "rare = df[df['y'] == 1]\ndf2 = pd.concat([df, rare, rare])\ntr, te = train_test_split(df2)",
    ),
    "fill_with_dict_of_means": (True, "fill = {c: X[c].mean() for c in X.columns}\nX = X.fillna(fill)\n" + S),
    "head_tail_report": (False, "print(X.head(5))\nprint(X.tail(5))\n" + S),
    "filter_outliers_by_constant": (
        False,
        "good = X[X['a'] < 100]\nbad = X[X['a'] >= 100]\nprint(len(bad))\ns = StandardScaler().fit(good)",
    ),
    "pagination": (False, "page1 = X[0:50]\npage2 = X[50:100]\nprint(page1, page2)\n" + S),
    "chronological_fit_train": (
        False,
        "tr, te = df.iloc[:800], df.iloc[800:]\ns = StandardScaler().fit(tr[['a']])\ns.transform(te[['a']])",
    ),
    "ensemble_members": (
        False,
        S + "ms = [LogisticRegression(C=k).fit(a, c) for k in [1, 10]]\nprint(ms[0].score(b, d))",
    ),
    "final_scores_per_metric": (
        False,
        S
        + "from sklearn.metrics import f1_score, accuracy_score\nm = LogisticRegression().fit(a, c)\nfor f in [f1_score, accuracy_score]:\n    print(f(d, m.predict(b)))",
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
        print(f"{'ok  ' if ok else 'FAIL'} {name:30} truth={'leaky' if leaky else 'clean':6} got={got}")
    for leaky, label in ((True, "leaky"), (False, "clean")):
        print(f"{label}: {score[leaky][0]}/{score[leaky][1]} correct")
