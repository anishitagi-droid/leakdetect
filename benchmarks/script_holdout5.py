# ruff: noqa: E501
"""Fifth set: written after every script check, run once, never tuned against. This is the unbiased number.
Do not fix the analyzer to these cases without writing a new set to replace it.

    python benchmarks/script_holdout5.py
"""

from script_benchmark import HEAD, analyze_source

S = "a, b, c, d = train_test_split(X, y)\n"
Z = "Z = StandardScaler().fit_transform(X)\n"
CASES = {
    "fill_then_time_filter": (
        True,
        "df = df.fillna(df.median())\ntr = df[df['date'] < '2024-01-01']\nte = df[df['date'] >= '2024-01-01']",
    ),
    "scale_in_apply": (True, "X = X.apply(lambda col: (col - col.mean()) / col.std())\n" + S),
    "split_by_group_ids": (
        True,
        Z + "ids = df['id'].unique()\ntr = Z[df['id'].isin(ids[:80])]\nte = Z[df['id'].isin(ids[80:])]",
    ),
    "pca_before_split": (
        True,
        "from sklearn.decomposition import PCA\nZ = PCA(2).fit_transform(X)\n" + S.replace("X,", "Z,"),
    ),
    "global_frequency_encoding": (True, "X['city_n'] = X['city'].map(X['city'].value_counts())\n" + S),
    "manual_grid_recursion": (
        True,
        S
        + "def search(k):\n    s = LogisticRegression(C=k).fit(a, c).score(b, d)\n    return s if k > 9 else max(s, search(k + 1))\nsearch(1)",
    ),
    "threshold_tuned_on_test": (
        True,
        S
        + "m = LogisticRegression().fit(a, c)\np = m.predict_proba(b)[:, 1]\nfor t in [0.3, 0.5, 0.7]:\n    print(t, ((p > t) == d).mean())",
    ),
    "early_stopping_on_test": (
        True,
        S + "from xgboost import XGBClassifier\nXGBClassifier(early_stopping_rounds=5).fit(a, c, eval_set=[(b, d)])",
    ),
    "impute_from_concat": (
        True,
        S + "both = pd.concat([a, b])\nmeans = both.mean()\na = a.fillna(means)\nb = b.fillna(means)",
    ),
    "clean_column_pick": (False, "X = X[['a', 'b']]\n" + S + "s = StandardScaler().fit(a)"),
    "constant_threshold_filter": (
        False,
        "df = df[df['age'] >= 18]\ntr, te = train_test_split(df)\ns = StandardScaler().fit(tr[['a']])",
    ),
    "stack_two_sources": (
        False,
        "import pandas as pd\nboth = pd.concat([df, pd.read_csv('e.csv')])\ntr, te = train_test_split(both)",
    ),
    "predict_in_loop_for_latency": (
        False,
        S
        + "import time\nm = LogisticRegression().fit(a, c)\nfor _ in range(10):\n    t = time.time()\n    m.predict(b)\n    print(time.time() - t)",
    ),
    "scaler_in_pipeline_tuned_by_cv": (
        False,
        S
        + "from sklearn.model_selection import GridSearchCV\nGridSearchCV(make_pipeline(StandardScaler(), LogisticRegression()), {}).fit(a, c).score(b, d)",
    ),
    "per_row_string_cleanup": (False, "X['s'] = X['s'].str.lower().str.strip()\n" + S),
    "resample_train_only": (
        False,
        "import pandas as pd\ntr, te = train_test_split(df)\nrare = tr[tr['y'] == 1]\nmore = pd.concat([tr, rare, rare])",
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
        print(f"{'ok  ' if ok else 'FAIL'} {name:32} truth={'leaky' if leaky else 'clean':6} got={got}")
    for leaky, label in ((True, "leaky"), (False, "clean")):
        print(f"{label}: {score[leaky][0]}/{score[leaky][1]} correct")
