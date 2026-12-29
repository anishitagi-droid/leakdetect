"""Layer 4 - statistical / empirical detection.

Works on any static tabular dataset. Sub-checks:
  1. single-feature predictive power: CV AUC of a monotone scorer and of a depth-2 tree, per feature
  2. high mutual information: a feature carrying >= `mi_ratio` of the target's entropy
  3. perfect-separation rule: depth-1 stump with a large, 100%-pure side that chance cannot explain
  4. duplicate rows, which a random split would put on both sides
  5. post-period feature check (needs caller-supplied metadata; otherwise skipped)
  6. entity leakage (needs a group column): AUC under random vs entity-grouped folds

Honest limitations (also surfaced in `notes`):
  * Findings are target-proxy EVIDENCE for human review, not proof of leakage: some strong predictors are legitimate.
  * Thresholds are heuristics. Checks 2 and 3 use absolute / multiplicity-corrected criteria on purpose: a
    "z >= 2 above the other features" rule flags ~2% of any feature set, which measured 42 false flags on pure noise.
  * Descriptive checks run on a median-imputed copy of the FULL data (missingness is kept as `<col>__missing`
    indicator columns). This is a diagnostic, not an evaluation, so fitting on all rows is intentional here.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import combinations

import numpy as np
import pandas as pd
from pandas.api.types import is_datetime64_any_dtype, is_timedelta64_dtype
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier

from .schema import Finding, LayerResult

LAYER = 4
LOW_DIM_COLS = 8  # at or below this width, identical rows are weak evidence of repeated entities
MAX_PAIR_COLUMNS = 100  # every pair is screened, so cost grows with the square of this (4950 pairs)
SCREEN_ROWS = 2000
MAX_LEVELS = 50  # categorical columns with more levels are dropped (IDs, free text, names)
MIN_ROWS = 20  # below this, cross-validation and nearest-neighbour MI estimates are meaningless
MAX_TARGET_VALUES = 20  # a numeric target with more distinct values is a regression target, not a class label


def _strip(v):
    return v.strip() if isinstance(v, str) else v


def _binary_target(labels, positive, one_vs_rest):
    """(0/1 array, notes). Raises on anything that would silently turn a dirty label into a negative."""
    name = labels.name
    raw = labels.astype(object)  # categoricals with different category sets cannot be compared
    labels, positive = raw.map(_strip), _strip(positive)
    if labels.isna().any() or labels.eq("").any():
        raise ValueError(f"target '{name}' contains missing values; drop or fill those rows first")
    values = labels.unique()
    if positive not in set(values):
        raise ValueError(f"positive label {positive!r} not in target values {sorted(map(str, values))}")
    norm = str(positive).casefold()
    near = sorted(repr(v) for v in values if v != positive and str(v).casefold() == norm)
    if near:
        raise ValueError(f"the positive label {positive!r} is also spelled {near} in '{name}'; make it consistent")
    numeric = labels.infer_objects()
    continuous = pd.api.types.is_numeric_dtype(numeric) and not pd.api.types.is_bool_dtype(numeric)
    if len(values) > MAX_TARGET_VALUES and continuous:
        raise ValueError(
            f"target '{name}' has {len(values)} distinct numeric values and looks continuous; "
            "only binary / one-vs-rest targets are supported, so threshold it into classes first"
        )
    if len(values) > 2 and not one_vs_rest:
        counts = labels.value_counts().head(10)
        shown = ", ".join(f"{k!r}: {v}" for k, v in zip(counts.index.tolist(), counts.tolist(), strict=True))
        raise ValueError(
            f"target '{name}' has {len(values)} distinct values ({shown}). Clean typos / unknown markers / mixed "
            "spellings, or pass one_vs_rest=True (--one-vs-rest) if these really are separate classes"
        )
    y = (labels == positive).astype(int).to_numpy()
    if y.min() == y.max():
        raise ValueError("target has a single class; nothing to predict")
    if np.bincount(y).min() < 2:
        raise ValueError("the smaller class has fewer than 2 rows; it cannot be cross-validated")
    stripped = int((labels != raw).sum())
    return y, [f"WARNING: trimmed leading/trailing spaces from {stripped} target value(s)"] if stripped else []


def _unique_names(columns):
    """Generated names (dummies, `__missing` flags) can equal a real column name: suffix the later ones."""
    taken, out = set(), []
    for name in map(str, columns):
        new, k = name, 2
        while new in taken:
            new, k = f"{name}_{k}", k + 1
        taken.add(new)
        out.append(new)
    return out


def _numeric(X, notes):
    num = X.select_dtypes(include=["number", "bool"]).astype(float)
    if n_inf := int(np.isinf(num).sum().sum()):
        num = num.replace([np.inf, -np.inf], np.nan)
        notes.append(f"treated {n_inf} infinite value(s) as missing")
    return num


def _note_dropped(notes, cols, why):
    if cols:
        notes.append(f"dropped {len(cols)} column(s), {why}: {cols[:8]}")


def _presence_flags(X, columns, notes):
    """WHETHER a text / date value is present can leak the label, even when the value itself is unusable."""
    absent = X[columns].isna()
    absent = absent.loc[:, absent.any() & ~absent.all()].astype(float).add_suffix("__missing")
    if absent.shape[1]:
        notes.append(f"added missing-value indicators for text / date column(s): {list(absent.columns)[:8]}")
    return absent


def _encode(X, max_levels):
    """(NaN-free float matrix, notes): a note for every column dropped, imputed or flagged."""
    notes = []
    num = _numeric(X, notes)
    when = [c for c in X.columns if is_datetime64_any_dtype(X[c]) or is_timedelta64_dtype(X[c])]
    cat = X.drop(columns=[*num.columns, *when]).astype("object")
    wide = [c for c in cat if cat[c].nunique() > max_levels]
    all_nan = [c for c in num if num[c].isna().all()]
    _note_dropped(notes, when, "datetime/timedelta (convert to numeric features first)")
    _note_dropped(notes, wide, f"more than {max_levels} distinct categories (ID / free text?)")
    _note_dropped(notes, all_nan, "entirely missing")
    num, cat = num.drop(columns=all_nan), cat.drop(columns=wide)
    # With two or more levels "missing" has no column of its own (get_dummies may even make it the baseline)
    gappy = [c for c in cat if X[c].isna().any() and X[c].nunique() > 1]
    cat = cat.fillna("__missing__")
    absent = _presence_flags(X, [*when, *wide, *gappy], notes)
    missing = [c for c in num if num[c].isna().any()]
    if missing:
        notes.append(
            f"median-imputed {len(missing)} numeric column(s) and added `<col>__missing` indicators: {missing[:8]}"
        )
    parts = [
        num.fillna(num.median()),
        num[missing].isna().astype(float).add_suffix("__missing"),
        absent,
        pd.get_dummies(cat, drop_first=True, dtype=float) if cat.shape[1] else cat,
    ]
    features = pd.concat(parts, axis=1).reset_index(drop=True)
    features.columns = _unique_names(features.columns)
    if features.shape[1] == 0:
        raise ValueError("no usable feature columns left" + (f": {'; '.join(notes)}" if notes else ""))
    return features, notes


def prepare_xy(df: pd.DataFrame, target: str, positive, drop_cols=(), max_levels=MAX_LEVELS, one_vs_rest=False):
    """Returns (X, y, notes): a NaN-free float matrix, a 0/1 target, and a note for every transformation applied."""
    if df.columns.duplicated().any():
        raise ValueError(f"duplicate column names: {sorted(set(df.columns[df.columns.duplicated()]))}")
    if unknown := [c for c in (target, *drop_cols) if c not in df.columns]:
        raise ValueError(f"column(s) not in the data: {unknown}")
    y, target_notes = _binary_target(df[target], positive, one_vs_rest)
    features, notes = _encode(df.drop(columns=[target, *drop_cols]), max_levels)
    return features, y, target_notes + notes


def _folds(y, seed):
    n_splits = min(5, int(np.bincount(y).min()))  # a class with 3 rows cannot be split 5 ways
    return list(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


def _rank_auc(M, y):
    """ROC AUC of every column of M against y (ties averaged), vectorised."""
    n1 = int(y.sum())
    ranks = rankdata(M, axis=0)
    return (ranks[y == 1].sum(axis=0) - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def _monotone_cv_auc(A, y, folds):
    """CV AUC of the best monotone scorer per column, direction chosen on the training fold. This is the ranking a
    one-feature logistic regression produces, without fitting 5 x n_features models."""
    out = np.zeros(A.shape[1])
    for tr, te in folds:
        auc_te = _rank_auc(A[te], y[te])
        out += np.where(_rank_auc(A[tr], y[tr]) >= 0.5, auc_te, 1 - auc_te)
    return out / len(folds)


def _tree_cv_auc(A, y, folds, seed):
    out = np.zeros(A.shape[1])
    for j in range(A.shape[1]):
        col = A[:, [j]]
        for tr, te in folds:
            tree = DecisionTreeClassifier(max_depth=2, random_state=seed).fit(col[tr], y[tr])
            out[j] += roc_auc_score(y[te], tree.predict_proba(col[te])[:, 1])
    return out / len(folds)


def _forest_auc(X, y, folds, seed):
    return cross_val_score(
        RandomForestClassifier(200, random_state=seed, n_jobs=-1), X, y, cv=folds, scoring="roc_auc"
    ).mean()


def drop_impact(X, y, findings, full_auc, seed=0, min_severity=3):
    """Re-fit without the features flagged at `min_severity`+ and report how far the cross-validated AUC falls.
    Returns {"features", "with", "without"} or None when nothing qualifies / nothing would be left to fit."""
    # review-level suspects are removed too: two columns carrying the same leak hide each other if only one goes
    named = {name for f in findings if f.severity >= min_severity for name in f.feature_or_step.split(" + ")}
    flagged = sorted(named & set(X.columns))
    if not flagged or len(flagged) == X.shape[1]:
        return None
    return {
        "features": flagged,
        "with": full_auc,
        "without": _forest_auc(X.drop(columns=flagged), y, _folds(y, seed), seed),
    }


def single_feature_power(X, y, auc_threshold=0.95, seed=0):
    A, folds = X.to_numpy(), _folds(y, seed)
    table = pd.DataFrame(
        {
            "feature": X.columns,
            "auc_monotone": _monotone_cv_auc(A, y, folds),
            "auc_tree": _tree_cv_auc(A, y, folds, seed),
        }
    )
    table["auc"] = table[["auc_monotone", "auc_tree"]].max(axis=1)
    table = table.sort_values("auc", ascending=False).reset_index(drop=True)
    full = _forest_auc(X, y, folds, seed)
    findings = [
        Finding(
            LAYER,
            r.feature,
            "single-feature-predictive-power",
            5 if r.auc >= 0.999 else 4 if r.auc >= 0.99 else 3,
            f"'{r.feature}' alone reaches CV AUC {r.auc:.3f} (monotone {r.auc_monotone:.3f}, "
            f"depth-2 tree {r.auc_tree:.3f}); full 5-fold random forest AUC is {full:.3f}. "
            f"Strong predictors can be legitimate; near-perfect ones (0.99+) rarely are.",
            f"Check whether '{r.feature}' is observable before the label exists. "
            f"Drop it, or refit and report metrics without it.",
        )
        for r in table.itertuples()
        if r.auc >= auc_threshold
    ]
    return findings, table, full


def high_mutual_information(X, y, ratio_threshold=0.5, seed=0):
    """Flag features whose mutual information with the target is >= `ratio_threshold` of the target's entropy.
    Absolute criterion: unlike 'z-score above the other features', it does not flag a fixed share of any feature set."""
    discrete = np.array([X[c].nunique() <= 10 for c in X.columns])
    mi = pd.Series(mutual_info_classif(X, y, discrete_features=discrete, random_state=seed), index=X.columns)
    p = y.mean()
    entropy = -(p * np.log(p) + (1 - p) * np.log(1 - p))  # nats, same unit as sklearn's MI
    ratio = mi / entropy
    table = pd.DataFrame({"mi": mi, "ratio_of_target_entropy": ratio}).sort_values("mi", ascending=False)
    findings = [
        Finding(
            LAYER,
            f,
            "high-mutual-information",
            3,
            f"'{f}' shares {mi[f]:.3f} nats with the target = {ratio[f]:.0%} of the target's entropy "
            f"({entropy:.3f}); the median feature shares {ratio.median():.1%}.",
            "Manual review: is this feature a consequence of the outcome?",
        )
        for f in table.index
        if ratio[f] >= ratio_threshold
    ]
    return findings, table


def perfect_separation(X, y, min_support=0.10, alpha=0.01, strong_coverage=0.9):
    """Depth-1 stump per feature. Flags a side that is 100% one class, holds >= min_support of the rows and whose
    chance probability (class prior ** rows, Bonferroni-corrected over features x thresholds) is below alpha.
    Severity 4 only when the rule classifies >= `strong_coverage` of its class perfectly; otherwise 3. A tiny chance
    probability shows the pattern is real, not that it is a leak, so it never raises the severity."""
    n, d = len(y), X.shape[1]
    prior = {0: 1 - y.mean(), 1: y.mean()}
    findings = []
    for c in X.columns:
        stump = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X[[c]], y)
        if stump.tree_.node_count < 3:
            continue
        thr = stump.tree_.threshold[0]
        low = X[c].to_numpy() <= thr
        rules, strong = [], False
        for op, mask in (("<=", low), (">", ~low)):
            k = int(mask.sum())
            if k < min_support * n or y[mask].min() != y[mask].max():
                continue
            cls = int(y[mask][0])
            p = min(1.0, prior[cls] ** k * d * n)
            if p >= alpha:
                continue
            coverage = k / int((y == cls).sum())
            strong |= coverage >= strong_coverage
            rules.append(
                f"'{c} {op} {thr:.4g}' covers {k} rows ({k / n:.0%}), all class {cls} = {coverage:.0%} of "
                f"that class (chance probability {p:.1e} after correcting for {d} features x {n} thresholds)"
            )
        if rules:
            tail = (
                " Real-world features rarely give a perfect rule this complete."
                if strong
                else " Partial rule: this can also be a legitimately strong feature; review how it is measured."
            )
            findings.append(
                Finding(
                    LAYER,
                    c,
                    "perfect-separation-rule",
                    4 if strong else 3,
                    "; ".join(rules) + "." + tail,
                    f"Investigate how '{c}' is constructed; a value that exists only for one outcome "
                    f"is usually produced after the outcome.",
                )
            )
    return findings


def _linear_scores(train, labels, test):
    """Fisher discriminant with a tiny ridge: finds exact sums / differences of collinear columns and, unlike
    sklearn's eigen solver, cannot fail on a column that is constant within a fold."""
    centre, scale = train.mean(axis=0), train.std(axis=0)
    scale[scale == 0] = 1.0
    a, b = (train - centre) / scale, (test - centre) / scale
    means = [a[labels == k].mean(axis=0) for k in (0, 1)]
    within = sum(np.cov(a[labels == k], rowvar=False, bias=True) * (labels == k).mean() for k in (0, 1))
    return b @ np.linalg.solve(within + 1e-6 * np.eye(a.shape[1]), means[1] - means[0])


def _tree_scores(train, labels, test):
    """A shallow tree: finds XOR-like pairs, which no weighted sum can."""
    return DecisionTreeClassifier(max_depth=4, random_state=0).fit(train, labels).predict_proba(test)[:, 1]


def two_column_leaks(X, y, single_auc, seed=0, threshold=0.995):
    """(findings, notes) for pairs that are near-perfect together although neither column is alone.

    Every pair is screened in-sample (cheap, optimistic); only survivors are cross-validated."""
    weak = [c for c in X.columns if single_auc[c] < 0.95]
    if len(weak) > MAX_PAIR_COLUMNS:
        return [], [f"two-column search skipped: {len(weak)} candidate columns (limit {MAX_PAIR_COLUMNS})"]
    rows = np.random.default_rng(seed).permutation(len(y))[:SCREEN_ROWS]
    values, folds = {c: X[c].to_numpy(float) for c in weak}, _folds(y, seed)
    findings, used = [], set()
    for a, b in combinations(weak, 2):
        if {a, b} & used:
            continue
        pair = np.column_stack([values[a], values[b]])
        for score in (_tree_scores, _linear_scores):
            if roc_auc_score(y[rows], score(pair[rows], y[rows], pair[rows])) < threshold:
                continue
            auc = np.mean([roc_auc_score(y[te], score(pair[tr], y[tr], pair[te])) for tr, te in folds])
            if auc < threshold:
                continue
            used |= {a, b}
            findings.append(
                Finding(
                    LAYER,
                    f"{a} + {b}",
                    "two-column-leak",
                    4,
                    f"'{a}' and '{b}' together reach CV AUC {auc:.3f}, but alone only {single_auc[a]:.3f} and "
                    f"{single_auc[b]:.3f}. Features that jointly reconstruct the label are a common leak.",
                    "Check how both columns are produced and whether either one is written after the outcome.",
                )
            )
            break
    return findings, []


def declare_expected(findings, expected):
    """Cap findings on columns the user has verified are available at prediction time: still shown, never failing."""
    names = {name for c in expected for name in (c, f"{c}__missing")}

    def known(feature):
        return all(p in names or any(p.startswith(f"{c}_") for c in expected) for p in feature.split(" + "))

    return [
        replace(f, severity=min(f.severity, 2), evidence=f"{f.evidence} (Declared as expected.)")
        if known(f.feature_or_step)
        else f
        for f in findings
    ]


def duplicate_rows(df):
    """Identical rows (features and target) land on both sides of almost any random split."""
    copies = int(df.duplicated(keep=False).sum())
    if not copies:
        return []
    share = copies / len(df)
    return [
        Finding(
            LAYER,
            "rows",
            "duplicate-rows",
            3 if share > 0.05 and df.shape[1] > LOW_DIM_COLS else 2,
            f"{copies} of {len(df)} rows ({share:.1%}) are identical to another row on {df.shape[1]} columns. With "
            f"few or coarse columns, different entities can look identical.",
            "Deduplicate before splitting, or split by entity.",
        )
    ]


def _material_gap(gap, se, min_gap):
    """A random-vs-grouped AUC gap is material only if it is practically large AND statistically clear."""
    return gap >= min_gap and gap > 3 * se


def group_leakage(X, y, groups, name="groups", seed=0, repeats=5, min_gap=0.03):
    """Does a random split overstate performance because rows of one entity land on both sides?
    Compares 5-fold AUC under random vs entity-grouped folds (same model, same seeds, `repeats` times) and reports
    the share of test rows that have a same-entity row in train under a random 75/25 split.
    Flags only a material gap (>= min_gap and > 3 SE): overlap alone is common and often harmless, because it
    only inflates metrics when the features can identify the entity AND the target is entity-specific."""
    groups = np.asarray(groups)
    n_groups = len(np.unique(groups))
    if n_groups < 10:
        raise ValueError(f"need at least 10 distinct groups to compare grouped and random folds, got {n_groups}")
    if n_groups == len(groups):
        return [], {"skipped": "every row is its own group; there is no entity structure to test"}
    n_splits = min(5, n_groups, int(np.bincount(y).min()))
    gaps, random_auc, grouped_auc = [], [], []
    for s in range(repeats):
        forest = RandomForestClassifier(100, random_state=s, n_jobs=-1)
        r = cross_val_score(
            forest, X, y, scoring="roc_auc", cv=StratifiedKFold(n_splits, shuffle=True, random_state=s)
        ).mean()
        g = cross_val_score(
            forest,
            X,
            y,
            scoring="roc_auc",
            groups=groups,
            cv=StratifiedGroupKFold(n_splits, shuffle=True, random_state=s),
        ).mean()
        random_auc.append(r), grouped_auc.append(g), gaps.append(r - g)
    gap, se = float(np.mean(gaps)), float(np.std(gaps, ddof=1) / np.sqrt(repeats))
    train, test = train_test_split(np.arange(len(y)), test_size=0.25, random_state=seed, stratify=y)
    shared = float(np.isin(groups[test], groups[train]).mean())
    info = {
        "n_groups": n_groups,
        "median_rows_per_group": float(np.median(np.unique(groups, return_counts=True)[1])),
        "same_group_share": shared,
        "random_auc": float(np.mean(random_auc)),
        "grouped_auc": float(np.mean(grouped_auc)),
        "gap": gap,
        "se": se,
    }
    if not _material_gap(gap, se, min_gap):
        return [], info
    return [
        Finding(
            LAYER,
            f"group:{name}",
            "group-leakage",
            4 if gap >= 0.10 else 3,
            f"AUC is {info['random_auc']:.3f} under random folds but {info['grouped_auc']:.3f} "
            f"when whole '{name}' groups "
            f"are held out (gap {gap:+.3f}, SE {se:.3f}, {repeats} repeats); {shared:.0%} of test rows have a same-"
            f"'{name}' row in train under a random split ({n_groups} groups).",
            f"Split by '{name}' (GroupKFold / GroupShuffleSplit) so no entity appears on both sides.",
        )
    ], info


def post_period_features(feature_metadata):
    """Metadata-driven: {feature: 'application' | 'post_application' | 'unknown'}."""
    return [
        Finding(
            LAYER,
            f,
            "post-period-feature",
            5,
            f"'{f}' is declared as computed from information after the prediction point.",
            "Remove it or recompute using only pre-prediction data.",
        )
        for f, when in feature_metadata.items()
        if when == "post_application"
    ]


def run_layer4(
    df,
    target,
    positive,
    drop_cols=(),
    feature_metadata=None,
    seed=0,
    auc_threshold=0.95,
    mi_ratio=0.5,
    groups=None,
    one_vs_rest=False,
    expected=(),
):
    if unknown := [c for c in expected if c not in df.columns]:
        raise ValueError(f"expected column(s) not in the data: {unknown}")
    if len(df) < MIN_ROWS:
        raise ValueError(f"{len(df)} rows is too few for these statistics (minimum {MIN_ROWS})")
    if groups is not None:
        if groups not in df.columns:
            raise ValueError(f"group column {groups!r} not in the data")
        if df[groups].isna().any():
            raise ValueError(f"group column {groups!r} contains missing values")
    ignored = (*drop_cols, *([groups] if groups is not None else []))
    X, y, notes = prepare_xy(df, target, positive, ignored, one_vs_rest=one_vs_rest)
    res = LayerResult(LAYER, "ok", notes=notes)
    f1, tbl, full = single_feature_power(X, y, auc_threshold, seed)
    f2, mi_tbl = high_mutual_information(X, y, mi_ratio, seed)
    res.findings += f1 + f2 + perfect_separation(X, y) + duplicate_rows(df.drop(columns=[*ignored]))
    pairs, pair_notes = two_column_leaks(X, y, tbl.set_index("feature").auc, seed)
    res.findings += pairs
    res.notes += pair_notes
    res.extras = {"single_feature": tbl, "mutual_information": mi_tbl, "full_model_auc": full}
    if feature_metadata is None:
        res.notes.append(
            "post-period feature check SKIPPED: no feature_metadata supplied "
            "(the dataset itself does not say when each feature is measured)."
        )
    else:
        res.findings += post_period_features(feature_metadata)
    res.notes.append(
        "Single-feature AUC / MI / stump findings are target-proxy EVIDENCE for human review, not proof of leakage."
    )
    res.findings = declare_expected(res.findings, expected)
    if groups is not None:
        found, info = group_leakage(X, y, df[groups].to_numpy(), groups, seed)
        res.findings += found
        res.extras["group"] = info
        if "skipped" in info:
            res.notes.append(f"group check SKIPPED: {info['skipped']}.")
        elif not found:
            res.notes.append(
                f"group check: {info['same_group_share']:.0%} of test rows share a '{groups}' with training rows "
                f"under a random split, and AUC is {info['random_auc']:.3f} random vs {info['grouped_auc']:.3f} "
                f"grouped (gap {info['gap']:+.3f}): no measurable inflation."
            )
    impact = drop_impact(X, y, res.findings, full, seed)
    if impact:
        res.extras["impact"] = impact
        res.notes.append(
            f"Removing {impact['features']} changes 5-fold random-forest AUC from {impact['with']:.3f} to "
            f"{impact['without']:.3f} ({impact['without'] - impact['with']:+.3f}). A large drop means the model "
            f"leaned on those columns; it does not by itself prove they leak."
        )
    return res
