# ruff: noqa: E501
"""Hand-written splits and tuning patterns the static check used to miss, with look-alikes it must not flag."""

import pytest

from leakdetect.layer1_static import analyze_source

HEAD = (
    "import numpy as np\nfrom sklearn.preprocessing import StandardScaler\n"
    "from sklearn.model_selection import train_test_split\nfrom sklearn.linear_model import LogisticRegression\n"
)
SPLIT = "a, b, c, d = train_test_split(X, y)\n"
FIT = "Z = StandardScaler().fit_transform(X)\n"


def kinds(body):
    return {f.leakage_type for f in analyze_source(HEAD + body).findings}


SPLITS = {
    "three_way": "tr, va, te = {z}[:600], {z}[600:800], {z}[800:]",
    "mask": "mask = year < 2020\ntr, te = {z}[mask], {z}[~mask]",
    "comparison": "tr = {z}[year < 2020]\nte = {z}[year >= 2020]",
    "np_split": "tr, te = np.split({z}, [800])",
    "helper": "def go(v):\n    return v[:800], v[800:]\ntr, te = go({z})",
}


@pytest.mark.parametrize("split", SPLITS.values(), ids=SPLITS)
def test_hand_written_split(split):
    assert "fit-before-split" in kinds(FIT + split.format(z="Z"))
    assert not kinds(split.format(z="X") + "\nStandardScaler().fit(tr)")
    assert "fit-on-test-data" in kinds(split.format(z="X") + "\nStandardScaler().fit(te)")


def test_mask_direction_follows_the_variable_names():
    assert not kinds("train, test = X[~mask], X[mask]\nStandardScaler().fit(train)")


def test_tuning_on_the_middle_slice_is_validation_not_test():
    body = "tr, va, te = X[:6], X[6:8], X[8:]\na, b, c = y[:6], y[6:8], y[8:]\nfor k in [1, 2]:\n    LogisticRegression(C=k).fit(tr, a).score(va, b)"
    assert not kinds(body)


@pytest.mark.parametrize(
    "comp",
    [
        "s = [{m}.score(b, d) for k in ks]",
        "s = {{k: {m}.score(b, d) for k in ks}}",
        "s = max({m}.score(b, d) for k in ks)",
    ],
)
def test_tuning_inside_a_comprehension(comp):
    assert kinds(SPLIT + comp.format(m="LogisticRegression(C=k).fit(a, c)")) == {"test-set-reuse"}


@pytest.mark.parametrize(
    "body",
    [
        SPLIT + "m = LogisticRegression().fit(a, c)\ns = [m.score(b[i:i + 9], d[i:i + 9]) for i in ks]",
        SPLIT + "s = [StandardScaler().fit(v) for v in [a]]",
        "left, right = np.split(X, 2, axis=1)\nStandardScaler().fit(right)",
        "parts = StandardScaler().fit(X[cols])\nrest = X[~X.duplicated()]",
    ],
)
def test_look_alikes_are_not_flagged(body):
    assert not kinds(body)


@pytest.mark.parametrize(
    "body",
    [
        "X = X.fillna(X.mean())\ntr = X.sample(frac=0.8)\nte = X.drop(tr.index)",
        "X = X.fillna(X.mean())\ntr = X.sample(frac=0.8)\nte = X.loc[~X.index.isin(tr.index)]",
        "df = df.fillna(df.mean())\ntr = df.query('year < 2020')\nte = df.query('year >= 2020')",
        FIT + "parts = [Z[:800], Z[800:]]\ntr, te = parts",
        FIT + "LogisticRegression().fit(Z[:800], y[:800]).score(Z[800:], y[800:])",
    ],
)
def test_more_hand_written_splits(body):
    assert "fit-before-split" in kinds(body)


@pytest.mark.parametrize(
    "run",
    [
        "def obj(t):\n    return LogisticRegression(C=t).fit(a, c).score(b, d)\nstudy.optimize(obj, n_trials=20)",
        "s = list(map(lambda k: LogisticRegression(C=k).fit(a, c).score(b, d), [1, 10]))",
        "def ev(k):\n    return LogisticRegression(C=k).fit(a, c).score(b, d)\ns = list(map(ev, [1, 10]))",
    ],
)
def test_tuning_through_a_higher_order_call(run):
    assert kinds(SPLIT + run) == {"test-set-reuse"}


@pytest.mark.parametrize("model", ["LogisticRegression()", "GridSearchCV(LogisticRegression(), {})"])
def test_fitting_a_model_on_the_test_set(model):
    search = "from sklearn.model_selection import GridSearchCV\n"
    assert "fit-on-test-data" in kinds(f"{search}{SPLIT}{model}.fit(b, d)")
    assert not kinds(f"{search}{SPLIT}{model}.fit(a, c)")


@pytest.mark.parametrize(
    "rows",
    ["[df, rare, rare]", "[df, rare]", "[df] + [rare] * 3"],
)
def test_oversampling_by_concatenation_before_split(rows):
    body = f"import pandas as pd\nrare = df[df['y'] == 1]\ndf2 = pd.concat({rows})\ntr, te = train_test_split(df2)"
    assert "oversampling-before-split" in kinds(body)


@pytest.mark.parametrize(
    "body",
    [
        "LogisticRegression().fit(X[:800], y[:800]).score(X[800:], y[800:])",
        "s = StandardScaler().fit(X[:800])\ns.transform(X[800:])",
        "s = list(map(lambda k: LogisticRegression(C=k).fit(a, c).score(a, c), [1, 10]))",
        "import pandas as pd\ndf2 = pd.concat([df, other])\ntr, te = train_test_split(df2)",
        "import pandas as pd\nwide = pd.concat([df, df], axis=1)\ntr, te = train_test_split(wide)",
        "import pandas as pd\ntr, te = train_test_split(df)\nrare = tr[tr['y'] == 1]\ntr = pd.concat([tr, rare])",
        "preview = X.sample(5)\nrest = X.drop(columns=['a'])\nStandardScaler().fit(rest)",
    ],
)
def test_more_look_alikes_are_not_flagged(body):
    assert not kinds(SPLIT + body if "lambda k" in body else body)
