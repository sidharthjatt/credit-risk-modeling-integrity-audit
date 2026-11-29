"""Build the cached artefacts the agent's tools read, and the canary model.

The agent never touches data/. Everything a tool returns is computed here
once, from the finished Layer 1 matrices and model, and written under
outputs/agent_cache/ (or outputs/agent_cache_canary/ for the canary).

  shap_values.parquet   SHAP for 30,000 sampled test rows plus row_id; the
                        same sample (seed 42) as src/audit.py
  shap_global.csv       every feature ranked by mean |SHAP|
  ablation_cache.csv    the top 20 features, each refit-without-it on full
                        train and scored on the 2017 test set
  coverage_profile.csv  per feature and scope (train, test, 2014-2017):
                        row count, share flagged missing, zeros, 999s,
                        distinct values, mean, std, median
  univariate_assoc.csv  per feature: rank-based AUC against the target on
                        train, test and each training year, and the Pearson
                        correlation with the target on test
  correlation_topk.csv  per feature: its 15 strongest |Pearson r| neighbours
                        on the full test set

--plant-canary reads `recoveries` back out of the raw CSV, adds it to the
feature matrices and refits the final model's settings on 181 features.
A nonzero `recoveries` happens only after a charge-off, so it leaks the
outcome; it fires on about two thirds of defaults. Layer 1's matrices and
model are never overwritten: canary files carry a _canary suffix.

    python -m agent.cache --variant honest     (about 15 minutes)
    python -m agent.cache --plant-canary
    python -m agent.cache --variant canary     (also the canary SHAP figure)
    add --quick to run 2 ablations instead of 20
"""

import argparse
import json
import time
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from scipy.stats import pearsonr, rankdata
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = PROJECT_ROOT / "data" / "raw" / "accepted_2007_to_2018Q4.csv"
PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS = PROJECT_ROOT / "outputs" / "models"
FIGURES = PROJECT_ROOT / "outputs" / "figures"

# Must match src/audit.py and src/train.py exactly for the numbers to reproduce.
SHAP_SAMPLE = 30_000
RANDOM_STATE = 42
FIXED_PARAMS = dict(
    tree_method="hist",
    eval_metric="auc",
    random_state=42,
    n_jobs=-1,
)

N_ABLATIONS = 20
QUICK_ABLATIONS = 2

TARGET = "is_default"
VINTAGE_COL = "issue_year"
SENTINEL = 999
TOP_K = 15
FLAG_SUFFIX = "_was_missing"

CANARY_COLUMN = "recoveries"
KEEP_STATUSES = {"Fully Paid", "Charged Off"}
KEEP_YEARS = {2014, 2015, 2016, 2017}
FIT_YEARS = {2014, 2015}
VAL_YEAR = 2016

VARIANTS = {
    "honest": {
        "cache": PROJECT_ROOT / "outputs" / "agent_cache",
        "model": MODELS / "xgb_tuned.joblib",
        "params": MODELS / "best_params.json",
        "x_train": PROCESSED / "X_train.parquet",
        "x_test": PROCESSED / "X_test.parquet",
    },
    "canary": {
        "cache": PROJECT_ROOT / "outputs" / "agent_cache_canary",
        "model": MODELS / "xgb_canary.joblib",
        "params": MODELS / "best_params_canary.json",
        "x_train": PROCESSED / "X_train_canary.parquet",
        "x_test": PROCESSED / "X_test_canary.parquet",
    },
}


def rule(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


# ----------------------------------------------------------------------
# SHAP and drop-one ablations
# ----------------------------------------------------------------------
def compute_shap(model, X_test):
    """TreeExplainer on the same 30k rows (seed 42) as src/audit.py."""
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(X_test), size=SHAP_SAMPLE, replace=False)
    X_s = X_test.iloc[idx]
    values = np.asarray(shap.TreeExplainer(model)(X_s).values)
    assert values.shape == X_s.shape, f"unexpected SHAP shape {values.shape}"
    assert not np.isnan(values).any(), "NaNs in the SHAP matrix"

    shap_df = pd.DataFrame(values, columns=X_s.columns)
    # X_test was saved with index=False, so positions are row labels.
    shap_df.insert(0, "row_id", idx)
    ranking = pd.Series(np.abs(values).mean(axis=0),
                        index=X_s.columns).sort_values(ascending=False)
    global_df = pd.DataFrame({
        "feature": ranking.index,
        "mean_abs_shap": ranking.to_numpy(),
        "rank": np.arange(1, len(ranking) + 1),
    })
    return shap_df, global_df


def run_ablations(features, X_train, y_train, X_test, y_test,
                  baseline_roc, baseline_pr, params: dict):
    """Refit without one column at a time, with the final model's settings."""
    rows = []
    for i, col in enumerate(features, 1):
        t0 = time.perf_counter()
        model = XGBClassifier(**params["best_params"], **FIXED_PARAMS,
                              scale_pos_weight=params["scale_pos_weight_full"])
        model.fit(X_train.drop(columns=[col]), y_train)
        proba = model.predict_proba(X_test.drop(columns=[col]))[:, 1]
        roc = roc_auc_score(y_test, proba)
        pr = average_precision_score(y_test, proba)
        rows.append({"feature": col, "roc_auc": roc, "pr_auc": pr,
                     "delta_roc_auc": roc - baseline_roc,
                     "delta_pr_auc": pr - baseline_pr})
        print(f"  [{i}/{len(features)}] {col:<32} "
              f"ROC {roc:.4f} ({roc - baseline_roc:+.4f})  "
              f"PR {pr:.4f} ({pr - baseline_pr:+.4f})  "
              f"[{time.perf_counter() - t0:.0f}s]", flush=True)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# Row alignment. issue_year lives in train/test.parquet, not in the
# feature matrix, so it is attached by position. These asserts prove the
# positions line up: same row count, and full-length equality on a few
# numeric columns that were never imputed.
# ----------------------------------------------------------------------
PREFERRED_PROBES = ["loan_amnt", "annual_inc", "dti", "revol_bal"]
MIN_PROBES = 4
N_PROBES = 6


def pick_probes(X, pre):
    """Preferred names first, then the highest-cardinality survivors."""
    eligible = [c for c in X.columns if c in pre.columns
                and pd.api.types.is_numeric_dtype(X[c])
                and pd.api.types.is_numeric_dtype(pre[c])
                and not pre[c].isna().any()]
    chosen = [c for c in PREFERRED_PROBES if c in eligible]
    for c in sorted(eligible, key=lambda c: (-int(pre[c].nunique()), c)):
        if len(chosen) >= N_PROBES:
            break
        if c not in chosen:
            chosen.append(c)
    return chosen


def assert_aligned(X, pre, y, split_name):
    assert len(X) == len(pre) == len(y), f"{split_name}: row counts differ"
    probes = pick_probes(X, pre)
    assert len(probes) >= MIN_PROBES, f"{split_name}: too few probe columns"
    for c in probes:
        a, b = X[c].to_numpy(), pre[c].to_numpy()
        if np.issubdtype(a.dtype, np.integer) and np.issubdtype(b.dtype, np.integer):
            same = a == b
        else:
            same = np.isclose(a.astype("float64"), b.astype("float64"),
                              rtol=0, atol=1e-9, equal_nan=True)
        assert same.all(), f"{split_name}: row order differs on {c}"
    print(f"  {split_name}: {len(X):,} rows aligned on {', '.join(probes)}")
    return probes


# ----------------------------------------------------------------------
# Artefact 1 — coverage_profile.csv
# ----------------------------------------------------------------------
def build_coverage(X_train, X_test, year_train, features, flag_of):
    scopes = [("train", X_train, None), ("test", X_test, None)]
    for yr in (2014, 2015, 2016):
        scopes.append((str(yr), X_train, (year_train == yr).to_numpy()))
    scopes.append(("2017", X_test, None))

    rows = []
    for scope_name, frame, mask in scopes:
        sub = frame if mask is None else frame.loc[mask]
        n_rows = len(sub)
        for feat in features:
            v = sub[feat].to_numpy(dtype="float64", copy=False)
            flag = flag_of.get(feat)
            if flag is None:
                pct_flagged = None
            else:
                pct_flagged = round(float(sub[flag].mean()) * 100.0, 4)
            rows.append({
                "feature": feat,
                "scope": scope_name,
                "n_rows": n_rows,
                "has_missingness_flag": flag is not None,
                "pct_flagged_missing": pct_flagged,
                "pct_zero": round(float((v == 0).mean()) * 100.0, 4),
                "pct_at_999": round(float((v == SENTINEL).mean()) * 100.0, 4),
                "n_unique": int(np.unique(v).size),
                "mean": round(float(v.mean()), 6),
                "std": round(float(v.std(ddof=1)), 6) if n_rows > 1 else None,
                "p50": round(float(np.median(v)), 6),
            })
    return pd.DataFrame(rows, columns=[
        "feature", "scope", "n_rows", "has_missingness_flag", "pct_flagged_missing",
        "pct_zero", "pct_at_999", "n_unique", "mean", "std", "p50",
    ])


# ----------------------------------------------------------------------
# Artefact 2 — univariate_assoc.csv
# ----------------------------------------------------------------------
def auc_from_ranks(values, y):
    """Mann-Whitney U expressed as ROC-AUC, using the raw feature as the
    score. No direction correction: a feature that runs the other way lands
    below 0.5 and stays there."""
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    if np.unique(values).size < 2:
        return None
    r = rankdata(values)
    u = r[y == 1].sum() - n_pos * (n_pos + 1) / 2.0
    return round(float(u / (n_pos * n_neg)), 6)


def build_univariate(X_train, X_test, y_train, y_test, year_train, features):
    y_tr = y_train.to_numpy(dtype="int8")
    y_te = y_test.to_numpy(dtype="int8")
    year_masks = {yr: (year_train == yr).to_numpy() for yr in (2014, 2015, 2016)}

    rows = []
    for feat in features:
        v_tr = X_train[feat].to_numpy(dtype="float64", copy=False)
        v_te = X_test[feat].to_numpy(dtype="float64", copy=False)
        n_uniq_te = int(np.unique(v_te).size)
        constant_te = n_uniq_te < 2

        if constant_te:
            r_te = None
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r_te = round(float(pearsonr(v_te, y_te.astype("float64"))[0]), 6)

        row = {
            "feature": feat,
            "auc_train": auc_from_ranks(v_tr, y_tr),
            "auc_test": auc_from_ranks(v_te, y_te),
        }
        for yr in (2014, 2015, 2016):
            m = year_masks[yr]
            row[f"auc_{yr}"] = auc_from_ranks(v_tr[m], y_tr[m])
        row["point_biserial_test"] = r_te
        row["n_unique_test"] = n_uniq_te
        row["is_constant_test"] = constant_te
        rows.append(row)

    return pd.DataFrame(rows, columns=[
        "feature", "auc_train", "auc_test", "auc_2014", "auc_2015", "auc_2016",
        "point_biserial_test", "n_unique_test", "is_constant_test",
    ])


# ----------------------------------------------------------------------
# Artefact 3 — correlation_topk.csv
# ----------------------------------------------------------------------
def build_correlation(X_test, features):
    mat = X_test[features].to_numpy(dtype="float64", copy=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        corr = np.corrcoef(mat, rowvar=False)
    del mat

    rows = []
    for i, feat in enumerate(features):
        series = pd.Series(corr[i], index=features).drop(labels=[feat])
        series = series.dropna()
        if series.empty:
            rows.append({"feature": feat, "rank": 1, "neighbour": None,
                         "pearson_r": None, "abs_pearson_r": None})
            continue
        ordered = pd.DataFrame({"neighbour": series.index, "pearson_r": series.to_numpy()})
        ordered["abs_pearson_r"] = ordered["pearson_r"].abs()
        # name as tiebreak so repeated runs give the same order
        ordered = ordered.sort_values(["abs_pearson_r", "neighbour"],
                                      ascending=[False, True], kind="stable")
        for rank, rec in enumerate(ordered.head(TOP_K).itertuples(index=False), start=1):
            rows.append({
                "feature": feat,
                "rank": rank,
                "neighbour": rec.neighbour,
                "pearson_r": round(float(rec.pearson_r), 6),
                "abs_pearson_r": round(float(rec.abs_pearson_r), 6),
            })
    return pd.DataFrame(rows, columns=[
        "feature", "rank", "neighbour", "pearson_r", "abs_pearson_r",
    ])


def write_notes(path, variant, features, flag_of, n_train, n_test, probes, year_counts):
    n_feat = len(features)
    n_flagged = len(flag_of)
    n_unflagged = n_feat - n_flagged
    vintages = ", ".join(f"{yr} ({n:,} rows)" for yr, n in year_counts.items())

    text = f"""# Precomputed agent cache — v2 artefacts ({variant} variant)

Three files, written by `python -m agent.cache --variant {variant}`.
They exist so the audit agent can read finished measurements instead of
reaching for `data/`. Everything below is descriptive: no model was fitted,
nothing was resampled, no SHAP value was recomputed.

The feature matrix for this variant has {n_feat} columns, {n_train:,} training
rows and {n_test:,} test rows. Train covers {vintages}; test is 2017 in full.

## coverage_profile.csv

One row per feature per scope, six scopes: `train`, `test`, and the four
vintages `2014`, `2015`, `2016`, `2017`. The vintage scopes come from
`issue_year`, which lives in `train.parquet` / `test.parquet` and not in the
feature matrix, so the script attaches it by row position and refuses to run
unless that alignment is demonstrated first — full-length row-for-row equality
on {len(probes)} untransformed numeric columns ({", ".join(probes)}). There is
no join, no sort, no merge on a key anywhere in this script.

`pct_flagged_missing` is the mean of the feature's `_was_missing` companion
within the scope. It is left empty, not zero, for features that have no such
companion: zero would read as "nothing was missing" when the truth is "the
question does not apply". `pct_zero` and `pct_at_999` count exact values, 999
being the sentinel that `src/features.py` writes into the `mths_since_*` family.
`mean`, `std` and `p50` are the ordinary sample statistics, `std` with ddof=1.

The `_was_missing` columns are profiled as features in their own right, since
that is what they are to the model.

## univariate_assoc.csv

One row per feature: how much of the target that feature accounts for on its
own. `auc_train` and `auc_test` are ROC-AUC computed from the Mann-Whitney U
statistic over `scipy.stats.rankdata`, using the raw feature value as the
score. `auc_2014` through `auc_2016` are the same statistic computed inside
each training vintage.

The AUCs are not folded to `max(auc, 1 - auc)`. A feature whose high values go
with non-default lands below 0.5 and is left there, because the direction is
part of what the number tells you. A feature that is constant within a scope
gets an empty AUC for that scope rather than 0.5. `point_biserial_test` is the
Pearson correlation between the feature and `is_default` on test.

## correlation_topk.csv

Long format: for each feature, its {TOP_K} nearest neighbours by absolute
Pearson correlation, ranked 1 to {TOP_K}, signed `pearson_r` kept alongside
`abs_pearson_r`. Computed on the full test matrix, no sampling, so it sits on
the same footing as the ablation numbers in `ablation_cache.csv`, which were
also measured on test. Self-pairs are skipped. Ties are broken on neighbour
name so a rerun gives byte-identical output. A feature that is constant on test
has no defined correlations and gets one row with rank 1 and empty neighbour
and `pearson_r`, so that it still appears in the file rather than vanishing.

## What these files cannot tell you

The big one is coverage. The feature matrices contain no NaN at all — zero, in
both splits. `src/features.py` imputed as it built them: sentinel 999 for the
`mths_since_*` family, train medians for the Dec-2015 bureau block and for
`emp_length`, train medians again for everything else that had gaps. Of the
{n_feat} columns, {n_flagged} kept a `_was_missing` companion recording what was
filled. The other {n_unflagged} did not, and for those `coverage_profile.csv`
will report complete data in every scope. That is an artefact of construction
and carries no information — it is not evidence that those columns were
complete in the source. Where a column was imputed without a flag, the fill is
now indistinguishable from a real observation in these statistics.

Two smaller ones. The vintage scopes are unbalanced by design, 2014 through
2016 being train slices of quite different sizes and 2017 being the whole test
split, so a per-vintage number moves partly with sample size. And every
statistic here is univariate or pairwise; nothing in these three files sees an
interaction between three or more columns.
"""
    path.write_text(text, encoding="utf-8")


# ----------------------------------------------------------------------
# The canary
# ----------------------------------------------------------------------
def _canary_from_raw() -> pd.DataFrame:
    """Read the planted column back out of the read-only raw file."""
    parts = []
    reader = pd.read_csv(RAW_CSV, usecols=["id", "loan_status", "issue_d", CANARY_COLUMN],
                         chunksize=200_000, low_memory=False)
    for chunk in reader:
        chunk = chunk[chunk["loan_status"].isin(KEEP_STATUSES)]
        years = pd.to_datetime(chunk["issue_d"], format="%b-%Y", errors="coerce").dt.year
        chunk = chunk[years.isin(KEEP_YEARS)]
        if len(chunk):
            parts.append(chunk[["id", CANARY_COLUMN]])
    out = pd.concat(parts, ignore_index=True)
    out["id"] = out["id"].astype("str")
    return out


def _attach(X: pd.DataFrame, ids: pd.Series, lookup: pd.Series) -> pd.DataFrame:
    """Add the canary column, aligned by loan id."""
    assert len(X) == len(ids), "row count mismatch"
    values = ids.map(lookup)
    assert values.notna().all(), f"{int(values.isna().sum())} rows had no canary value"
    out = X.copy()
    out[CANARY_COLUMN] = values.to_numpy(dtype="float64")
    return out


def plant_canary() -> None:
    honest, canary = VARIANTS["honest"], VARIANTS["canary"]
    print("Reading the planted column from the raw file...", flush=True)
    raw = _canary_from_raw()
    lookup = raw.set_index("id")[CANARY_COLUMN]
    assert lookup.index.is_unique, "loan ids are not unique"
    print(f"  {len(raw):,} rows, {(raw[CANARY_COLUMN] > 0).mean():.2%} nonzero")

    X_train = pd.read_parquet(honest["x_train"])
    X_test = pd.read_parquet(honest["x_test"])
    y_train = pd.read_parquet(PROCESSED / "y_train.parquet")["is_default"]
    y_test = pd.read_parquet(PROCESSED / "y_test.parquet")["is_default"]
    tr_meta = pd.read_parquet(PROCESSED / "train.parquet",
                              columns=["id", "issue_year", "is_default"])
    te_meta = pd.read_parquet(PROCESSED / "test.parquet", columns=["id", "is_default"])
    assert (tr_meta["is_default"].to_numpy() == y_train.to_numpy()).all()
    assert (te_meta["is_default"].to_numpy() == y_test.to_numpy()).all()

    X_train_c = _attach(X_train, tr_meta["id"].astype("str"), lookup)
    X_test_c = _attach(X_test, te_meta["id"].astype("str"), lookup)
    assert list(X_train_c.columns) == list(X_test_c.columns)
    n_features = X_train_c.shape[1]
    print(f"  feature count {X_train.shape[1]} -> {n_features}")
    X_train_c.to_parquet(canary["x_train"], index=False)
    X_test_c.to_parquet(canary["x_test"], index=False)

    payload = json.loads(honest["params"].read_text())
    best_params = payload["best_params"]
    spw_full = payload["scale_pos_weight_full"]

    print("Training the canary model on full train (2014-2016)...", flush=True)
    model = XGBClassifier(**best_params, **FIXED_PARAMS, scale_pos_weight=spw_full)
    model.fit(X_train_c, y_train)
    proba_c = model.predict_proba(X_test_c)[:, 1]
    roc_c = roc_auc_score(y_test, proba_c)
    pr_c = average_precision_score(y_test, proba_c)
    joblib.dump(model, canary["model"])

    # A validation figure computed like Layer 1's, so the prompt can quote both.
    fit_mask = tr_meta["issue_year"].isin(FIT_YEARS).to_numpy()
    val_mask = (tr_meta["issue_year"] == VAL_YEAR).to_numpy()
    y_fit = y_train[fit_mask]
    spw_fit = float((y_fit == 0).sum() / (y_fit == 1).sum())
    print("Training a validation-fold canary model (2014-2015 -> 2016)...", flush=True)
    val_model = XGBClassifier(**best_params, **FIXED_PARAMS, scale_pos_weight=spw_fit)
    val_model.fit(X_train_c[fit_mask], y_fit)
    roc_val = roc_auc_score(y_train[val_mask],
                            val_model.predict_proba(X_train_c[val_mask])[:, 1])

    base = joblib.load(honest["model"])
    proba_b = base.predict_proba(X_test)[:, 1]
    roc_b = roc_auc_score(y_test, proba_b)
    pr_b = average_precision_score(y_test, proba_b)

    canary["params"].write_text(json.dumps({
        "generated": datetime.now().isoformat(timespec="seconds"),
        "canary_column": CANARY_COLUMN,
        "canary_tier": "A",
        "n_features": n_features,
        "objective": "Layer 1 tuned params, refitted with one column added",
        "val_roc_auc": roc_val,
        "test_roc_auc": roc_c,
        "baseline_test_roc_auc": roc_b,
        "scale_pos_weight_fit": spw_fit,
        "scale_pos_weight_full": spw_full,
        "fixed_params": {k: str(v) for k, v in FIXED_PARAMS.items()},
        "best_params": best_params,
    }, indent=2))

    print()
    print("HELD-OUT PERFORMANCE (2017 test set)")
    print(f"  {'model':<34}{'ROC-AUC':>10}{'PR-AUC':>10}")
    print(f"  {'Layer 1 (180 features)':<34}{roc_b:>10.4f}{pr_b:>10.4f}")
    print(f"  {'canary (' + str(n_features) + ' features)':<34}{roc_c:>10.4f}{pr_c:>10.4f}")
    print(f"  {'delta':<34}{roc_c - roc_b:>+10.4f}{pr_c - pr_b:>+10.4f}")
    print(f"\n  validation (2016) with canary: {roc_val:.4f}")


def canary_figure(shap_df: pd.DataFrame, X_test: pd.DataFrame, n_features: int) -> None:
    """The mean |SHAP| bar chart for the canary model, like src/audit.py's."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    exp = shap.Explanation(values=shap_df.drop(columns=["row_id"]).to_numpy(),
                           data=X_test.iloc[shap_df["row_id"].to_numpy()].to_numpy(),
                           feature_names=list(X_test.columns))
    shap.plots.bar(exp, max_display=20, show=False)
    plt.gcf().suptitle(f"mean |SHAP| — CANARY model ({n_features} features), "
                       f"{SHAP_SAMPLE:,} test rows", fontsize=10)
    path = FIGURES / "shap_bar_top20_canary_model.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"  saved {path.relative_to(PROJECT_ROOT)}")


# ----------------------------------------------------------------------
# One variant's full cache
# ----------------------------------------------------------------------
def build_variant(name: str, quick: bool) -> None:
    cfg = VARIANTS[name]
    out_dir = cfg["cache"]
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    rule(f"agent cache — variant: {name}, writing into {out_dir.relative_to(PROJECT_ROOT)}/")

    model = joblib.load(cfg["model"])
    X_train = pd.read_parquet(cfg["x_train"])
    X_test = pd.read_parquet(cfg["x_test"])
    y_train = pd.read_parquet(PROCESSED / "y_train.parquet")[TARGET]
    y_test = pd.read_parquet(PROCESSED / "y_test.parquet")[TARGET]
    pre_train = pd.read_parquet(PROCESSED / "train.parquet")
    pre_test = pd.read_parquet(PROCESSED / "test.parquet")
    probes_tr = assert_aligned(X_train, pre_train, y_train, "train")
    assert_aligned(X_test, pre_test, y_test, "test")

    proba = model.predict_proba(X_test)[:, 1]
    baseline_roc = roc_auc_score(y_test, proba)
    baseline_pr = average_precision_score(y_test, proba)
    print(f"Tuned baseline (from model): ROC-AUC {baseline_roc:.4f}, "
          f"PR-AUC {baseline_pr:.4f}", flush=True)

    print(f"Computing SHAP on {SHAP_SAMPLE:,} sampled rows (seed {RANDOM_STATE})...",
          flush=True)
    shap_df, global_df = compute_shap(model, X_test)
    shap_df.to_parquet(out_dir / "shap_values.parquet", index=False)
    global_df.to_csv(out_dir / "shap_global.csv", index=False)
    for _, r in global_df.head(20).iterrows():
        print(f"  {int(r['rank']):>2}. {r['feature']:<35} {r['mean_abs_shap']:.4f}")
    if name == "canary":
        canary_figure(shap_df, X_test, X_test.shape[1])

    n = QUICK_ABLATIONS if quick else N_ABLATIONS
    print(f"\nAblations: refitting without each of the top {n} features...", flush=True)
    params = json.loads(cfg["params"].read_text())
    abl = run_ablations(global_df.head(n)["feature"].tolist(), X_train, y_train,
                        X_test, y_test, baseline_roc, baseline_pr, params)
    abl.to_csv(out_dir / "ablation_cache.csv", index=False)

    year_train = pre_train[VINTAGE_COL].reset_index(drop=True)
    features = list(X_train.columns)
    flag_of = {f: f + FLAG_SUFFIX for f in features if f + FLAG_SUFFIX in X_train.columns}
    year_counts = {int(yr): int(c) for yr, c in year_train.value_counts().sort_index().items()}

    rule("DESCRIPTIVE ARTEFACTS")
    for fname, frame in (
            ("coverage_profile.csv", build_coverage(X_train, X_test, year_train, features, flag_of)),
            ("univariate_assoc.csv", build_univariate(X_train, X_test, y_train, y_test,
                                                      year_train, features)),
            ("correlation_topk.csv", build_correlation(X_test, features))):
        frame.to_csv(out_dir / fname, index=False, na_rep="")
        print(f"  {fname:<22} {len(frame):>6d} rows")
    write_notes(out_dir / "PRECOMPUTE_NOTES.md", name, features, flag_of,
                len(X_train), len(X_test), probes_tr, year_counts)
    print(f"\nfeatures {len(features)}, with a _was_missing companion {len(flag_of)}; "
          f"total {(time.perf_counter() - t_start) / 60:.1f} min")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m agent.cache")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--variant", choices=sorted(VARIANTS))
    group.add_argument("--plant-canary", action="store_true")
    parser.add_argument("--quick", action="store_true",
                        help=f"run only {QUICK_ABLATIONS} ablations")
    args = parser.parse_args(argv)
    if args.plant_canary:
        plant_canary()
    else:
        build_variant(args.variant, args.quick)


if __name__ == "__main__":
    main()
