# ruff: noqa: E501
"""Second held-out set, written BEFORE the slicing / correlation / test-reuse checks existed. Not tuned against.

python benchmarks/script_holdout2.py
"""

from script_benchmark import HEAD, analyze_source

S = "a, b, c, d = train_test_split(X, y)\n"
Z = "Z = StandardScaler().fit_transform(X)\n"
CASES = {
    "slice_with_variable": (True, Z + "n = int(len(Z) * 0.8)\ntr = Z[:n]\nte = Z[n:]"),
    "slice_iloc": (True, "X = X.fillna(X.median())\ntr, te = X.iloc[:700], X.iloc[700:]"),
    "shuffle_index_split": (
        True,
        Z + "import numpy as np\ni = np.random.permutation(len(Z))\ntr, te = Z[i[:800]], Z[i[800:]]",
    ),
    "corr_matrix_selection": (True, "c = df.corr()['y'].abs()\nX = df[c[c > 0.1].index]\n" + S),
    "tune_with_accuracy_score": (
        True,
        "from sklearn.metrics import accuracy_score\n"
        + S
        + "best = 0\nfor k in [1, 10]:\n    m = LogisticRegression(C=k).fit(a, c)\n    best = max(best, accuracy_score(d, m.predict(b)))",
    ),
    "tune_while_loop": (
        True,
        S + "k = 1\nwhile k < 100:\n    print(LogisticRegression(C=k).fit(a, c).score(b, d))\n    k *= 10",
    ),
    "head_for_preview": (False, "print(df[:5])\nprint(df[5:10])\n" + S),
    "slice_split_then_fit": (False, "tr, te = X[:800], X[800:]\ns = StandardScaler().fit(tr)\ns.transform(te)"),
    "score_test_once": (False, S + "m = LogisticRegression().fit(a, c)\nprint(m.score(b, d))"),
    "loop_tunes_on_validation": (
        False,
        S
        + "a, v, c, w = train_test_split(a, c)\nfor k in [1, 10]:\n    print(LogisticRegression(C=k).fit(a, c).score(v, w))",
    ),
    "batched_predict_on_test": (
        False,
        S + "m = LogisticRegression().fit(a, c)\nfor i in range(0, 200, 50):\n    m.predict(b[i:i + 50])",
    ),
    "corr_for_report_only": (False, "print(df.corr())\n" + S),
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
