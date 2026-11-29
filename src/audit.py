"""Layer 1, steps 7-8: audit the final model, then the fairness ablation.

shap_audit: SHAP on 30,000 sampled test rows (seed 42), with beeswarm, bar
and three waterfall figures; a check of which features carry the model;
and ROC-AUC on slices of the test set (2017 quarter, grade, and whether
the post-2015 bureau fields were missing).

fairness_ablation: refit the final model without emp_length_was_missing
(the "did not state employment length" flag) and measure what that costs
on the test set. The refit model is not saved.

    python -m src.audit
"""

import json
import time
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

from src.data import Tee, header

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED = PROJECT_ROOT / "data" / "processed"
FIGURES = PROJECT_ROOT / "outputs" / "figures"
AUDIT_TXT = PROJECT_ROOT / "outputs" / "audit_notes.txt"
FAIRNESS_TXT = PROJECT_ROOT / "outputs" / "fairness_ablation_notes.txt"
MODEL_PATH = PROJECT_ROOT / "outputs" / "models" / "xgb_tuned.joblib"
TUNED_MODEL = MODEL_PATH
PARAMS_JSON = PROJECT_ROOT / "outputs" / "models" / "best_params.json"

SHAP_SAMPLE = 30_000
RANDOM_STATE = 42
SLICE_AUC_DROP = 0.03   # flag slices this far below overall AUC
MIN_SLICE_N = 1_000     # below this, report but don't AUC-flag

ONE_HOT_PREFIXES = (
    "home_ownership_", "verification_status_", "purpose_",
    "initial_list_status_", "application_type_", "disbursement_method_",
    "addr_state_",
)

ABLATED_COL = "emp_length_was_missing"

FIXED_PARAMS = dict(
    tree_method="hist",
    eval_metric="auc",
    random_state=42,
    n_jobs=-1,
)


def is_artifact(col: str) -> str | None:
    """Return artifact type if the feature is a flag/dummy, else None."""
    if col.endswith("_was_missing"):
        return "was_missing flag"
    if col.startswith(ONE_HOT_PREFIXES):
        return "one-hot dummy"
    return None


def save_shap_fig(path: Path, title: str) -> None:
    plt.gcf().suptitle(title, fontsize=10)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close("all")


def slice_auc(tee: Tee, label: str, y: np.ndarray, proba: np.ndarray,
              mask: np.ndarray, overall: float, exempt: bool = False) -> None:
    n = int(mask.sum())
    if n == 0:
        tee.line(f"  {label:<28} n=0 — empty slice")
        return
    ys, ps = y[mask], proba[mask]
    rate = ys.mean() * 100
    if ys.min() == ys.max():
        tee.line(f"  {label:<28} n={n:>7,}  default {rate:5.2f}%  AUC n/a (single class)")
        return
    auc = roc_auc_score(ys, ps)
    line = f"  {label:<28} n={n:>7,}  default {rate:5.2f}%  AUC {auc:.4f}"
    if n < MIN_SLICE_N:
        line += "  (small slice — not flagged)"
    elif not exempt and auc < overall - SLICE_AUC_DROP:
        line += f"  ** AUDIT FINDING: {overall - auc:.3f} below overall **"
    tee.line(line)


def shap_audit() -> None:
    tee = Tee(AUDIT_TXT)
    tee.line("credit-risk-modeling-integrity-audit — audit notes (tuned XGBoost)")
    tee.line(f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}")

    model = joblib.load(MODEL_PATH)
    X_test = pd.read_parquet(PROCESSED / "X_test.parquet")
    y_test = pd.read_parquet(PROCESSED / "y_test.parquet")["is_default"]
    meta = pd.read_parquet(PROCESSED / "test.parquet",
                           columns=["issue_d", "is_default"])
    assert len(meta) == len(X_test)
    assert (meta["is_default"].to_numpy() == y_test.to_numpy()).all(), \
        "row order mismatch between X_test and test.parquet"

    proba_full = model.predict_proba(X_test)[:, 1]
    y_arr = y_test.to_numpy()
    overall_auc = roc_auc_score(y_arr, proba_full)
    tee.line(f"Test set: {len(X_test):,} rows, overall ROC-AUC {overall_auc:.4f}")

    # SHAP on a sample
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(X_test), size=SHAP_SAMPLE, replace=False)
    X_s = X_test.iloc[idx]
    y_s = y_arr[idx]
    proba_s = proba_full[idx]

    header(tee, f"SHAP — TreeExplainer on {SHAP_SAMPLE:,} sampled test rows (seed {RANDOM_STATE})")
    tee.line("  SHAP values are in log-odds space (XGBoost margin output).")
    explainer = shap.TreeExplainer(model)
    exp = explainer(X_s)

    FIGURES.mkdir(parents=True, exist_ok=True)
    shap.plots.beeswarm(exp, max_display=20, show=False)
    save_shap_fig(FIGURES / "shap_beeswarm_top20.png",
                  f"SHAP beeswarm — tuned XGB, {SHAP_SAMPLE:,} test rows")
    shap.plots.bar(exp, max_display=20, show=False)
    save_shap_fig(FIGURES / "shap_bar_top20.png",
                  f"mean |SHAP| — tuned XGB, {SHAP_SAMPLE:,} test rows")
    tee.line("  figures: shap_beeswarm_top20.png, shap_bar_top20.png")

    mean_abs = pd.Series(np.abs(exp.values).mean(axis=0), index=X_s.columns)
    ranking = mean_abs.sort_values(ascending=False)

    tee.line()
    tee.line("  Top 20 by mean |SHAP|:")
    for rank, (col, val) in enumerate(ranking.head(20).items(), 1):
        kind = is_artifact(col)
        tag = f"   <-- {kind}" if kind else ""
        tee.line(f"    {rank:>2}. {col:<35} {val:.4f}{tag}")

    # Sanity check — audit findings
    header(tee, "SANITY CHECK — who is carrying the model?")
    core = ["grade", "sub_grade", "int_rate", "term", "dti",
            "credit_history_months", "fico_range_low", "fico_range_high",
            "annual_inc", "loan_amnt", "installment"]
    top10 = list(ranking.head(10).index)
    core_in_top10 = [c for c in core if c in top10]
    tee.line(f"  Expected core features in top 10: {len(core_in_top10)}/10 slots")
    tee.line(f"    present: {core_in_top10}")

    findings: list[str] = []
    for rank, col in enumerate(top10, 1):
        kind = is_artifact(col)
        if kind:
            findings.append(
                f"rank {rank}: '{col}' is a {kind} (mean |SHAP| {ranking[col]:.4f}) "
                f"— the model is leaning on a data-collection artifact, not borrower behavior")
    for rank, col in enumerate(ranking.head(20).index, 1):
        if rank > 10 and is_artifact(col):
            findings.append(
                f"rank {rank}: '{col}' ({is_artifact(col)}) in top 20 "
                f"(mean |SHAP| {ranking[col]:.4f}) — worth watching, below top-10 severity")

    if findings:
        tee.line()
        tee.line("  " + "*" * 64)
        tee.line("  ** AUDIT FINDINGS — unexpected features with high attribution **")
        tee.line("  " + "*" * 64)
        for f in findings:
            tee.line(f"    - {f}")
    else:
        tee.line("  No missing-flags or dummies in the top 20 — attribution mass sits")
        tee.line("  on real application/bureau variables. No findings here.")

    # Local waterfalls — 3 cases from the SHAP sample
    header(tee, "LOCAL EXPLANATIONS — 3 cases (probas inflated by class weighting;")
    tee.line("'borderline' means score space, not calibrated risk)")

    cases = {
        "confident_correct": int(np.argmax(np.where(y_s == 1, proba_s, -1))),
        "confident_wrong":   int(np.argmax(np.where(y_s == 0, proba_s, -1))),
        "borderline":        int(np.argmin(np.abs(proba_s - 0.5))),
    }
    for name, i in cases.items():
        shap.plots.waterfall(exp[i], max_display=15, show=False)
        fname = f"shap_waterfall_{name}.png"
        save_shap_fig(FIGURES / fname, f"{name} — proba {proba_s[i]:.3f}, actual {y_s[i]}")
        row_contrib = pd.Series(exp.values[i], index=X_s.columns)
        top3 = row_contrib.abs().sort_values(ascending=False).head(3)
        tee.line(f"  {name}: proba {proba_s[i]:.3f}, actual is_default={y_s[i]}  -> {fname}")
        for col in top3.index:
            tee.line(f"      {col:<35} shap {row_contrib[col]:+.3f}  (value {X_s.iloc[i][col]:g})")

    # Slice analysis — full test set
    header(tee, f"SLICE AUCs (overall {overall_auc:.4f}; flag if > {SLICE_AUC_DROP} below)")

    tee.line("  By 2017 quarter (later quarters = less time to resolve —")
    tee.line("  survivorship bias from split_notes.txt applies most there):")
    quarter = pd.to_datetime(meta["issue_d"], format="%b-%Y").dt.quarter.to_numpy()
    for q in (1, 2, 3, 4):
        slice_auc(tee, f"2017 Q{q}", y_arr, proba_full, quarter == q, overall_auc)

    tee.line()
    tee.line("  By grade (NOTE: within-grade AUC is expected to be far below overall —")
    tee.line("  grade itself does much of the ranking; compare grades to each other):")
    grades = X_test["grade"].to_numpy()
    for g, letter in enumerate("ABCDEFG", start=1):
        slice_auc(tee, f"grade {letter}", y_arr, proba_full, grades == g,
                  overall_auc, exempt=True)

    tee.line()
    tee.line("  Bureau was-missing cohort (open_acc_6m_was_missing):")
    miss_mask = X_test["open_acc_6m_was_missing"].to_numpy() == 1
    slice_auc(tee, "bureau fields missing", y_arr, proba_full, miss_mask, overall_auc)
    slice_auc(tee, "bureau fields present", y_arr, proba_full, ~miss_mask, overall_auc)
    if miss_mask.sum() == 0:
        # Counted from the matrix, never written in by hand.
        wm_cols = [c for c in X_test.columns if c.endswith("_was_missing")]
        dead = sorted(c for c in wm_cols if (X_test[c] == 0).all())
        live = sorted(c for c in wm_cols if c not in dead)
        tee.line("    -> cohort is EMPTY in 2017: LC collected these fields for all test-era")
        tee.line(f"       loans. Of the {len(wm_cols)} was_missing flag columns, "
                 f"{len(dead)} are constant zero")
        tee.line("       across the 2017 test set and can never fire there; those are")
        tee.line("       train-era artifacts. Noted as an audit observation.")
        tee.line(f"       The remaining {len(live)} do fire in 2017 and are NOT dead weight:")
        for c in live:
            tee.line(f"         {c:<44} {X_test[c].mean() * 100:6.3f}% of test rows")

    header(tee, "OUTPUT")
    tee.line("  figures: shap_beeswarm_top20.png, shap_bar_top20.png,")
    tee.line("           shap_waterfall_{confident_correct,confident_wrong,borderline}.png")
    tee.line(f"Notes saved to {AUDIT_TXT.relative_to(PROJECT_ROOT)}")
    tee.close()


def fairness_ablation() -> None:
    tee = Tee(FAIRNESS_TXT)
    tee.line("credit-risk-modeling-integrity-audit — fairness ablation notes")
    tee.line(f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}")
    tee.line(f"Question: how much does the model rely on '{ABLATED_COL}'")
    tee.line("(the 'declined to state employment' marker) for its performance?")

    payload = json.loads(PARAMS_JSON.read_text())
    best_params = payload["best_params"]
    spw_full = payload["scale_pos_weight_full"]

    X_train = pd.read_parquet(PROCESSED / "X_train.parquet")
    X_test = pd.read_parquet(PROCESSED / "X_test.parquet")
    y_train = pd.read_parquet(PROCESSED / "y_train.parquet")["is_default"]
    y_test = pd.read_parquet(PROCESSED / "y_test.parquet")["is_default"]

    header(tee, "SETUP")
    tee.line(f"  params: best_params.json (trial #{payload['best_trial']}), "
             f"scale_pos_weight {spw_full:.3f} — identical to xgb_tuned")
    tee.line(f"  only difference: '{ABLATED_COL}' dropped "
             f"({X_train.shape[1]} -> {X_train.shape[1] - 1} features)")
    flag_rate = X_train[ABLATED_COL].mean() * 100
    tee.line(f"  cohort size: flag=1 on {flag_rate:.2f}% of train rows")

    X_train_abl = X_train.drop(columns=[ABLATED_COL])
    X_test_abl = X_test.drop(columns=[ABLATED_COL])

    # Retrain without the flag
    model = XGBClassifier(**best_params, **FIXED_PARAMS, scale_pos_weight=spw_full)
    t0 = time.perf_counter()
    model.fit(X_train_abl, y_train)
    tee.line(f"  retrain time: {time.perf_counter() - t0:.1f}s")

    proba_abl = model.predict_proba(X_test_abl)[:, 1]
    roc_abl = roc_auc_score(y_test, proba_abl)
    pr_abl = average_precision_score(y_test, proba_abl)

    # Re-score the saved tuned model so the delta is exact, not quoted.
    tuned = joblib.load(TUNED_MODEL)
    proba_tuned = tuned.predict_proba(X_test)[:, 1]
    roc_tuned = roc_auc_score(y_test, proba_tuned)
    pr_tuned = average_precision_score(y_test, proba_tuned)

    # Comparison
    header(tee, "RESULTS — temporal 2017 test set")
    tee.line(f"  {'model':<30} {'ROC-AUC':>8} {'PR-AUC':>8}")
    tee.line(f"  {'tuned (with flag)':<30} {roc_tuned:>8.4f} {pr_tuned:>8.4f}")
    tee.line(f"  {'ablated (flag dropped)':<30} {roc_abl:>8.4f} {pr_abl:>8.4f}")
    tee.line(f"  {'delta (ablated - tuned)':<30} {roc_abl - roc_tuned:>+8.4f} {pr_abl - pr_tuned:>+8.4f}")

    header(tee, "CAVEAT")
    tee.line("  This removes the EXPLICIT 'declined to state employment' marker only.")
    tee.line("  Rows that had missing emp_length keep their median-imputed value (6),")
    tee.line("  and correlated features may let the model partially reconstruct the")
    tee.line("  cohort. This is a remove-the-explicit-signal test, not full")
    tee.line("  information removal.")

    header(tee, "SUMMARY")
    droc = roc_tuned - roc_abl
    tee.line(f"  Dropping the flag costs {droc:+.4f} ROC-AUC and "
             f"{pr_tuned - pr_abl:+.4f} PR-AUC on the 2017 test set.")
    if abs(droc) < 0.002:
        tee.line("  The cost is negligible: the model's performance does not depend on")
        tee.line("  penalizing applicants for not stating employment length. Removing")
        tee.line("  the marker on fairness grounds would be essentially free.")
    elif abs(droc) < 0.005:
        tee.line("  The cost is small but real. Removing the marker on fairness grounds")
        tee.line("  is affordable; document the trade-off.")
    else:
        tee.line("  The cost is material — the model extracts real ranking power from")
        tee.line("  the 'declined to answer' signal. A fairness-driven removal needs an")
        tee.line("  explicit decision weighing that loss.")
    tee.line("  (Ablated model not saved — experiment only.)")

    tee.line()
    tee.line(f"Notes saved to {FAIRNESS_TXT.relative_to(PROJECT_ROOT)}")
    tee.close()


def main() -> None:
    shap_audit()
    fairness_ablation()


if __name__ == "__main__":
    main()
