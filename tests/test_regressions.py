"""Failures found by the ground-truth benchmarks in benchmarks/."""

import numpy as np
import pandas as pd
import pytest

from leakdetect.layer1_static import analyze_source
from leakdetect.layer4_stats import prepare_xy, run_layer4

HEAD = """
from sklearn import preprocessing
from sklearn.preprocessing import StandardScaler, scale
from sklearn.model_selection import train_test_split
"""
SPLIT = "\na, b, c, d = train_test_split(Z, y)"


@pytest.mark.parametrize(
    "body",
    [
        "Z: object = StandardScaler().fit_transform(X)",
        "if (Z := StandardScaler().fit_transform(X)) is not None:\n    pass",
        "s = StandardScaler()\nif s.fit(X):\n    Z = s.transform(X)",
        "Z = scale(X)",
        "Z = preprocessing.minmax_scale(X)",
        "Z = df.groupby('g')['y'].transform('mean')",
    ],
)
def test_static_layer_sees_leaks_it_used_to_miss(body):
    assert analyze_source(HEAD + body + SPLIT).findings


def test_static_layer_follows_an_async_entry_point():
    body = "async def main():\n    Z = scale(X)\n    a, b = train_test_split(Z)\nasyncio.run(main())"
    assert analyze_source(HEAD + body).findings


@pytest.mark.parametrize("body", ["Z = X.mean(axis=1)", "Z = scale(X, axis=1)"])
def test_row_wise_statistics_are_not_flagged(body):
    assert not analyze_source(HEAD + body + SPLIT).findings


@pytest.mark.parametrize("kind", ["free_text", "date_string", "datetime"])
def test_presence_of_a_dropped_value_is_still_checked(kind):
    y = np.arange(300) % 3 == 0
    days = pd.date_range("2025-01-01", periods=300)
    values = {
        "free_text": pd.Series([f"note {i}" for i in range(300)]),
        "date_string": pd.Series(days.strftime("%Y-%m-%d")),
        "datetime": pd.Series(days),
    }[kind]
    df = pd.DataFrame({"y": y.astype(int), "x": np.random.default_rng(0).normal(size=300), "late": values.where(y)})
    assert "late__missing" in {f.feature_or_step for f in run_layer4(df, "y", 1).findings}


@pytest.mark.parametrize("odd", ["Yes", "?", -1, "chrun"])
def test_a_third_label_value_stops_the_run_unless_one_vs_rest_is_requested(odd):
    df = pd.DataFrame({"y": ["yes", odd, "no"] * 20, "x": range(60)})
    with pytest.raises(ValueError, match="3 distinct values"):
        prepare_xy(df, "y", "yes")
    assert prepare_xy(df, "y", "yes", one_vs_rest=True)[1].sum() == 20


def test_stray_spaces_in_labels_are_trimmed_and_reported():
    df = pd.DataFrame({"y": ["yes", " yes", "yes ", "no"] * 10, "x": range(40)})
    _, y, notes = prepare_xy(df, "y", "yes")
    assert y.sum() == 30 and "trimmed" in " ".join(notes)


def test_a_strong_but_imperfect_feature_is_review_only():
    y = np.arange(1000) % 2
    x = y + np.random.default_rng(0).normal(scale=0.35, size=1000)  # AUC about 0.98
    findings = run_layer4(pd.DataFrame({"y": y, "x": x}), "y", 1).findings
    assert findings and max(f.severity for f in findings) == 3


def test_continuous_target_is_rejected():
    df = pd.DataFrame({"y": np.arange(100), "x": np.arange(100)})
    with pytest.raises(ValueError, match="continuous"):
        prepare_xy(df, "y", 5)


def test_presence_of_a_rare_category_value_is_checked():
    y = np.arange(400) % 25 == 0  # few positives: the text column has few enough levels to be one-hot encoded
    late = pd.Series([f"note {i}" for i in range(400)]).where(y)
    df = pd.DataFrame({"y": y.astype(int), "x": np.random.default_rng(0).normal(size=400), "late": late})
    assert "late__missing" in {f.feature_or_step for f in run_layer4(df, "y", 1).findings}


def test_categorical_labels_with_spaces_do_not_crash():
    df = pd.DataFrame({"y": pd.Categorical(["a", " a", "b"] * 20), "x": range(60)})
    assert prepare_xy(df, "y", "a")[1].sum() == 40
