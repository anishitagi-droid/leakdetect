"""One test per defect found in code review."""

import numpy as np
import pandas as pd
import pytest

from leakdetect.__main__ import main
from leakdetect.aggregator import aggregate
from leakdetect.layer1_static import analyze_source
from leakdetect.layer2_runtime import ProvenanceTracker, track_provenance, tracked_train_test_split
from leakdetect.layer3_pit import check_online_offline_skew, run_layer3
from leakdetect.layer4_stats import prepare_xy, run_layer4
from leakdetect.schema import Finding, LayerResult

HEAD = "from sklearn.preprocessing import StandardScaler\nfrom sklearn.model_selection import train_test_split\n"
Y = np.arange(200) % 2
Z = np.random.default_rng(0).normal(size=200)


def steps(body):
    return [f.leakage_type for f in analyze_source(HEAD + body).findings]


def test_report_keeps_columns_that_share_a_first_word():
    found = [
        Finding(4, n, "high-mutual-information", 3, "e", "f")
        for n in ("account status", "account closed", "A#1", "A#2")
    ]
    assert aggregate([LayerResult(4, "ok", findings=found)])["summary"]["findings"] == 4


def scaler_findings(fit_on):
    frame = pd.DataFrame(np.random.default_rng(0).normal(size=(200, 6)))
    scaler = track_provenance(__import__("sklearn.preprocessing").preprocessing.StandardScaler())
    with ProvenanceTracker() as tracker:
        dev, _test = tracked_train_test_split(frame, random_state=0)
        train, _val = tracked_train_test_split(dev, random_state=1)
        scaler.fit({"dev": dev, "train": train}[fit_on])
    return tracker.result().findings


def test_fit_that_includes_validation_rows_is_reported_for_review():
    assert [f.severity for f in scaler_findings("dev")] == [3]
    assert scaler_findings("train") == []


def test_sibling_folds_do_not_contaminate_each_other():
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler

    frame = pd.DataFrame(np.random.default_rng(0).normal(size=(200, 6)))
    for outer in (False, True):
        with ProvenanceTracker() as tracker:
            data = tracked_train_test_split(frame, random_state=0)[0] if outer else frame
            for tr, va in KFold(4).split(data):
                tracker.register_split(train=data.iloc[tr], val=data.iloc[va])
                track_provenance(StandardScaler()).fit(data.iloc[tr])
        assert tracker.result().findings == []


@pytest.mark.parametrize("other", ["Yes", "   "])
def test_a_second_spelling_or_blank_label_is_an_error(other):
    with pytest.raises(ValueError, match=r"spelled|missing"):
        prepare_xy(pd.DataFrame({"y": ["yes", other] * 30, "x": range(60)}), "y", "yes")


def test_duplicate_rows_are_reported_and_no_split_is_invented():
    frame = pd.DataFrame(np.random.default_rng(0).normal(size=(100, 10)))
    doubled = pd.concat([frame, frame], ignore_index=True).assign(y=np.tile(Y[:100], 2))
    types = {f.leakage_type for f in run_layer4(doubled, "y", 1).findings}
    assert "duplicate-rows" in types and not {t for t in types if t.startswith("train-test")}


def test_unparseable_script_is_an_error(tmp_path):
    pd.DataFrame({"y": Y, "x": Z}).to_csv(tmp_path / "d.csv", index=False)
    (tmp_path / "bad.py").write_text("def broken(:\n")
    argv = [str(tmp_path / "d.csv"), "--target", "y", "--positive", "1", "--script", str(tmp_path / "bad.py")]
    assert main(argv) == 2


def test_post_period_columns_can_be_declared_on_the_command_line(tmp_path):
    pd.DataFrame({"y": Y, "x": Z}).to_csv(tmp_path / "d.csv", index=False)
    argv = [str(tmp_path / "d.csv"), "--target", "y", "--positive", "1", "--post-period"]
    assert main([*argv, "x"]) == 1
    assert main([*argv, "nope"]) == 2


def test_training_rows_without_a_label_are_reported():
    t = pd.Timestamp("2025-03-01")
    labels = pd.DataFrame({"entity_id": [1], "event_timestamp": [t], "label": [1]})
    records = pd.DataFrame(
        {"entity_id": [1], "feature_name": "f", "value": [1.0], "computed_at": [t - pd.Timedelta("1D")]}
    )
    training = pd.DataFrame({"entity_id": [1, 2], "event_timestamp": [t, t], "f": [1.0, 999.0]})
    assert "unverified-training-rows" in {f.leakage_type for f in run_layer3(labels, records, training, "30D").findings}


def test_skew_check_handles_text_features():
    row = pd.DataFrame({"entity_id": [1], "event_timestamp": ["2025-01-01"], "feature_name": "c", "value": ["red"]})
    assert check_online_offline_skew(row, row.assign(value="blue"))[0]


@pytest.mark.parametrize(
    "extra", [{"a": np.where(Z > 1, np.nan, Z), "a__missing": Z}, {"c": np.where(Y, "b", "a"), "c_b": Z}]
)
def test_generated_column_names_never_collide(extra):
    features = prepare_xy(pd.DataFrame({"y": Y, **extra}), "y", 1)[0]
    assert features.columns.is_unique


def test_misspelled_drop_column_is_an_error():
    with pytest.raises(ValueError, match="nope"):
        prepare_xy(pd.DataFrame({"y": Y, "x": Z}), "y", 1, drop_cols=("nope",))


def test_builtin_max_is_not_a_data_statistic():
    assert steps("n = max(10, k)\nZ = X.head(n)\na, b = train_test_split(Z)") == []
    assert steps("Z = X - X.max()\na, b = train_test_split(Z)")


def test_leak_inside_a_self_method_is_seen():
    body = (
        "class P:\n    def sc(self, d):\n        return StandardScaler().fit_transform(d)\n"
        "    def run(self, X):\n        Z = self.sc(X)\n        a, b = train_test_split(Z)\nP().run(X)"
    )
    assert "fit-before-split" in steps(body)


@pytest.mark.parametrize(
    "helper",
    [
        "def sp(X):\n    return train_test_split(X)\n",
        "def sp(X):\n    a, b = train_test_split(X)\n    return a, b\n",
    ],
)
def test_train_and_test_stay_distinct_through_a_helper(helper):
    assert "fit-on-test-data" in steps(helper + "a, b = sp(X)\nStandardScaler().fit(b)")
    assert steps(helper + "a, b = sp(X)\nStandardScaler().fit(a)") == []
