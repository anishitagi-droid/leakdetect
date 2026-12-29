"""Manual splits, test-set reuse, two-column leaks, declared columns and pipe handling."""

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from leakdetect.layer1_static import analyze_source
from leakdetect.layer4_stats import run_layer4

HEAD = (
    "from sklearn.preprocessing import StandardScaler\nfrom sklearn.model_selection import train_test_split\n"
    "from sklearn.linear_model import LogisticRegression\n"
)
SPLIT = "a, b, c, d = train_test_split(X, y)\n"
FIT = "Z = StandardScaler().fit_transform(X)\n"


def kinds(body):
    return {f.leakage_type for f in analyze_source(HEAD + body).findings}


@pytest.mark.parametrize(
    "split",
    ["tr, te = Z[:800], Z[800:]", "tr = Z.iloc[:n]\nte = Z.iloc[n:]", "tr, te = Z[i[:800]], Z[i[800:]]"],
)
def test_slicing_counts_as_a_split(split):
    assert "fit-before-split" in kinds(FIT + split)
    assert not kinds("tr, te = X[:800], X[800:]\ns = StandardScaler().fit(tr)")
    assert "fit-on-test-data" in kinds("tr, te = X[:800], X[800:]\ns = StandardScaler().fit(te)")


@pytest.mark.parametrize("loop", ["for k in [1, 2]:", "while k < 9:"])
def test_scoring_the_test_set_inside_a_fitting_loop_is_reported(loop):
    assert kinds(f"{SPLIT}{loop}\n    LogisticRegression(C=k).fit(a, c).score(b, d)") == {"test-set-reuse"}


@pytest.mark.parametrize(
    "body",
    [
        SPLIT + "m = LogisticRegression().fit(a, c)\nfor i in [0, 1]:\n    m.predict(b)",
        SPLIT
        + "a, v, c, w = train_test_split(a, c)\nfor k in [1, 2]:\n    LogisticRegression(C=k).fit(a, c).score(v, w)",
        "for s in range(9):\n    a, b, c, d = train_test_split(X, y)\n    LogisticRegression().fit(a, c).score(b, d)",
    ],
)
def test_legitimate_loops_are_not_test_set_reuse(body):
    assert not kinds(body)


def test_correlation_based_selection_before_split_is_reported():
    assert "fit-before-split" in kinds("keep = X.corrwith(y).abs().nlargest(5).index\nX = X[keep]\n" + SPLIT)
    assert not kinds("print(df.corr())\n" + SPLIT)


def pair_frame(kind):
    rng = np.random.default_rng(0)
    y, a, u = rng.integers(0, 2, 600), rng.integers(0, 2, 600), rng.normal(size=600)
    left, right = (a, a ^ y) if kind == "xor" else (5 * u + y, -5 * u)
    return pd.DataFrame({"y": y, "noise": rng.normal(size=600), "left": left, "right": right})


@pytest.mark.parametrize("kind", ["xor", "sum"])
def test_a_leak_that_needs_two_columns_is_found(kind):
    found = [f for f in run_layer4(pair_frame(kind), "y", 1).findings if f.leakage_type == "two-column-leak"]
    assert [(f.feature_or_step, f.severity) for f in found] == [("left + right", 4)]


def test_declared_columns_are_reported_but_do_not_fail():
    frame = pair_frame("xor").assign(known=lambda d: d.y)
    res = run_layer4(frame, "y", 1, expected=("known", "left", "right"))
    assert res.findings and max(f.severity for f in res.findings) == 2
    with pytest.raises(ValueError, match="nope"):
        run_layer4(frame, "y", 1, expected=("nope",))


def test_closing_the_output_pipe_is_not_a_traceback(tmp_path):
    pd.DataFrame({f"x{i}": np.arange(200) % 2 for i in range(300)} | {"y": np.arange(200) % 2}).to_csv(
        tmp_path / "d.csv", index=False
    )
    cmd = [sys.executable, "-m", "leakdetect", str(tmp_path / "d.csv"), "--target", "y", "--positive", "1"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    proc.stdout.close()
    assert b"Traceback" not in proc.stderr.read() and proc.wait() == 1


def test_impact_removes_redundant_suspects_together():
    y = np.arange(1000) % 2
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {"y": y, "exact": y, "noisy": y + rng.normal(scale=0.35, size=1000), "z": rng.normal(size=1000)}
    )
    impact = run_layer4(frame, "y", 1).extras["impact"]
    assert impact["features"] == ["exact", "noisy"] and impact["without"] < 0.6
