"""Layer 1, steps 5-6: baselines, then the final XGBoost model.

Baselines: logistic regression (scaled inside a pipeline, so the scaler is
fit on train only) and XGBoost with near-default settings. No tuning.

Final model: by default the hyperparameters are read from
outputs/models/best_params.json and the model is refit on full train
(2014-2016), then scored once on the 2017 test set. Nothing about tuning
is rewritten.

--tune reruns the Optuna search that produced best_params.json: 50 TPE
trials (seed 42) maximising ROC-AUC on a validation year inside train
(fit on 2014-2015, validate on 2016). The 2017 test set is not loaded
until the search is over. It rewrites tuning_notes.txt, optuna_trials.csv
and best_params.json.

    python -m src.train          baselines + final model from saved params
    python -m src.train --tune   baselines + full Optuna search
"""

import argparse
import json
import time
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import optuna
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.data import Tee, header

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "outputs" / "models"
BASELINE_TXT = PROJECT_ROOT / "outputs" / "baseline_notes.txt"
FIG_PNG = PROJECT_ROOT / "outputs" / "figures" / "roc_pr_curves.png"
TUNING_TXT = PROJECT_ROOT / "outputs" / "tuning_notes.txt"
TRIALS_CSV = PROJECT_ROOT / "outputs" / "optuna_trials.csv"
PARAMS_JSON = MODELS_DIR / "best_params.json"
MODEL_PATH = MODELS_DIR / "xgb_tuned.joblib"

RANDOM_STATE = 42
THRESHOLD = 0.5  # default threshold, not tuned
N_TRIALS = 50
FIT_YEARS = {2014, 2015}
VAL_YEAR = 2016

FIXED_PARAMS = dict(
    tree_method="hist",
    eval_metric="auc",
    random_state=RANDOM_STATE,
    n_jobs=-1,
)


def evaluate_baseline(tee: Tee, name: str, y_true, proba) -> dict:
    """Print + return honest metrics for one model."""
    roc = roc_auc_score(y_true, proba)
    pr = average_precision_score(y_true, proba)
    brier = brier_score_loss(y_true, proba)

    pred = (proba >= THRESHOLD).astype(int)
    cm = confusion_matrix(y_true, pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, pred, average="binary", zero_division=0
    )

    header(tee, f"METRICS — {name} (temporal 2017 test set)")
    tee.line(f"  ROC-AUC:      {roc:.4f}")
    tee.line(f"  PR-AUC (AP):  {pr:.4f}   (prevalence baseline: {y_true.mean():.4f})")
    tee.line(f"  Brier score:  {brier:.4f}   (inflated by class weighting — see caveat)")
    tee.line()
    tee.line(f"  At threshold {THRESHOLD} (default threshold — will tune later):")
    tee.line(f"    confusion matrix [rows=actual 0/1, cols=predicted 0/1]:")
    tee.line(f"      TN {cm[0, 0]:>8,}   FP {cm[0, 1]:>8,}")
    tee.line(f"      FN {cm[1, 0]:>8,}   TP {cm[1, 1]:>8,}")
    tee.line(f"    precision: {prec:.4f}   recall: {rec:.4f}   F1: {f1:.4f}")
    return {"roc": roc, "pr": pr}


def evaluate_tuned(tee: Tee, name: str, y_true, proba) -> dict:
    """The same metric block as the baselines, for comparability."""
    roc = roc_auc_score(y_true, proba)
    pr = average_precision_score(y_true, proba)
    brier = brier_score_loss(y_true, proba)
    pred = (proba >= THRESHOLD).astype(int)
    cm = confusion_matrix(y_true, pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, pred, average="binary", zero_division=0
    )
    header(tee, f"METRICS — {name} (temporal 2017 test set)")
    tee.line(f"  ROC-AUC:      {roc:.4f}")
    tee.line(f"  PR-AUC (AP):  {pr:.4f}")
    tee.line(f"  Brier score:  {brier:.4f}   (class weighting caveat still applies)")
    tee.line(f"  At threshold {THRESHOLD} (default threshold — untuned):")
    tee.line(f"      TN {cm[0, 0]:>8,}   FP {cm[0, 1]:>8,}")
    tee.line(f"      FN {cm[1, 0]:>8,}   TP {cm[1, 1]:>8,}")
    tee.line(f"    precision: {prec:.4f}   recall: {rec:.4f}   F1: {f1:.4f}")
    return {"roc": roc, "pr": pr, "brier": brier, "f1": f1}


def baselines() -> None:
    tee = Tee(BASELINE_TXT)
    tee.line("credit-risk-modeling-integrity-audit — baseline notes")
    tee.line(f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}")
    tee.line("No tuning, no feature selection, no threshold optimization — this is the bar.")

    X_train = pd.read_parquet(PROCESSED / "X_train.parquet")
    X_test = pd.read_parquet(PROCESSED / "X_test.parquet")
    y_train = pd.read_parquet(PROCESSED / "y_train.parquet")["is_default"]
    y_test = pd.read_parquet(PROCESSED / "y_test.parquet")["is_default"]

    n_neg, n_pos = int((y_train == 0).sum()), int((y_train == 1).sum())
    spw = n_neg / n_pos
    tee.line(f"Loaded X_train {X_train.shape}, X_test {X_test.shape}")
    tee.line(f"scale_pos_weight (train neg/pos): {n_neg:,}/{n_pos:,} = {spw:.3f}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Model A: logistic regression (scaler inside pipeline: fit on train only)
    logreg = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ])

    header(tee, "MODEL A — LogisticRegression (scaled, class_weight='balanced')")
    tee.line("  StandardScaler lives INSIDE the pipeline -> fit on train only.")
    tee.line("  (Trees below get no scaler — they don't need one.)")
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        logreg.fit(X_train, y_train)
    t_logreg = time.perf_counter() - t0
    tee.line(f"  train time: {t_logreg:.1f}s")
    conv = [w for w in caught if "onverge" in str(w.message)]
    if conv:
        tee.line(f"  ** CONVERGENCE WARNING ({len(conv)}): {conv[0].message}")
    else:
        tee.line("  converged: yes (no convergence warnings)")

    proba_logreg = logreg.predict_proba(X_test)[:, 1]
    m_logreg = evaluate_baseline(tee, "LogisticRegression", y_test, proba_logreg)

    # Model B: XGBoost, defaults except the agreed handful
    xgb = XGBClassifier(
        n_estimators=300,
        tree_method="hist",
        eval_metric="auc",
        scale_pos_weight=spw,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    header(tee, "MODEL B — XGBClassifier (defaults + agreed overrides)")
    tee.line(f"  n_estimators=300, tree_method='hist', eval_metric='auc',")
    tee.line(f"  scale_pos_weight={spw:.3f}, random_state={RANDOM_STATE}, n_jobs=-1")
    t0 = time.perf_counter()
    xgb.fit(X_train, y_train)
    t_xgb = time.perf_counter() - t0
    tee.line(f"  train time: {t_xgb:.1f}s")

    proba_xgb = xgb.predict_proba(X_test)[:, 1]
    m_xgb = evaluate_baseline(tee, "XGBoost", y_test, proba_xgb)

    # Caveat
    header(tee, "CAVEAT — Brier scores are inflated by construction")
    tee.line("  Both models use class weighting (class_weight='balanced' /")
    tee.line("  scale_pos_weight), which deliberately shifts predicted probabilities")
    tee.line("  upward to favor recall on the minority class. Brier score punishes")
    tee.line("  that distortion. Do NOT compare these Brier values against future")
    tee.line("  unweighted or calibrated models without re-reading this note.")
    tee.line("  Ranking metrics (ROC-AUC, PR-AUC) are unaffected by the weighting.")

    # Figure: ROC + PR, both models
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(12, 5))

    for name, proba, m in (
        ("LogReg", proba_logreg, m_logreg),
        ("XGBoost", proba_xgb, m_xgb),
    ):
        fpr, tpr, _ = roc_curve(y_test, proba)
        ax_roc.plot(fpr, tpr, label=f"{name} (AUC = {m['roc']:.4f})")
        prec, rec, _ = precision_recall_curve(y_test, proba)
        ax_pr.plot(rec, prec, label=f"{name} (AP = {m['pr']:.4f})")

    ax_roc.plot([0, 1], [0, 1], "k--", lw=1, label="chance")
    ax_roc.set_xlabel("False positive rate")
    ax_roc.set_ylabel("True positive rate")
    ax_roc.set_title("ROC — temporal 2017 test set")
    ax_roc.legend()

    ax_pr.axhline(y_test.mean(), color="k", ls="--", lw=1,
                  label=f"prevalence ({y_test.mean():.3f})")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("Precision-Recall — temporal 2017 test set")
    ax_pr.legend()

    fig.suptitle("credit-risk-modeling-integrity-audit — baseline models (untuned)")
    fig.tight_layout()
    FIG_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PNG, dpi=150)
    plt.close(fig)

    # Save models
    logreg_path = MODELS_DIR / "baseline_logreg.joblib"
    xgb_path = MODELS_DIR / "baseline_xgb.joblib"
    joblib.dump(logreg, logreg_path)
    joblib.dump(xgb, xgb_path)

    header(tee, "OUTPUT")
    tee.line(f"  figure:  {FIG_PNG.relative_to(PROJECT_ROOT)}")
    tee.line(f"  models:  {logreg_path.relative_to(PROJECT_ROOT)}")
    tee.line(f"           {xgb_path.relative_to(PROJECT_ROOT)}")
    tee.line(f"Notes saved to {BASELINE_TXT.relative_to(PROJECT_ROOT)}")
    tee.close()


def tune() -> None:
    tee = Tee(TUNING_TXT)
    tee.line("credit-risk-modeling-integrity-audit — tuning notes")
    tee.line(f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}")

    # Load train side only; the 2017 test set stays untouched during tuning
    X_train = pd.read_parquet(PROCESSED / "X_train.parquet")
    y_train = pd.read_parquet(PROCESSED / "y_train.parquet")["is_default"]
    meta = pd.read_parquet(PROCESSED / "train.parquet",
                           columns=["issue_year", "is_default"])

    # X_train has no issue_year (by design), so align positionally with
    # train.parquet and PROVE the alignment via the target column.
    assert len(meta) == len(X_train), "row count mismatch vs train.parquet"
    assert (meta["is_default"].to_numpy() == y_train.to_numpy()).all(), \
        "row order mismatch between X_train and train.parquet"
    issue_year = meta["issue_year"]

    fit_mask = issue_year.isin(FIT_YEARS).to_numpy()
    val_mask = (issue_year == VAL_YEAR).to_numpy()
    assert (fit_mask | val_mask).all()

    X_fit, y_fit = X_train[fit_mask], y_train[fit_mask]
    X_val, y_val = X_train[val_mask], y_train[val_mask]

    spw_fit = float((y_fit == 0).sum() / (y_fit == 1).sum())
    spw_full = float((y_train == 0).sum() / (y_train == 1).sum())

    header(tee, "TEMPORAL VALIDATION SPLIT (inside train — 2017 never touched)")
    tee.line(f"  fit  (2014-2015): {len(X_fit):>8,} rows, default rate {y_fit.mean() * 100:.2f}%")
    tee.line(f"  val  (2016):      {len(X_val):>8,} rows, default rate {y_val.mean() * 100:.2f}%")
    tee.line(f"  scale_pos_weight fixed for all trials (fit-years ratio): {spw_fit:.3f}")

    # Optuna study
    def objective(trial: optuna.Trial) -> float:
        params = dict(
            max_depth=trial.suggest_int("max_depth", 3, 10),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            n_estimators=trial.suggest_int("n_estimators", 100, 1000, step=50),
            min_child_weight=trial.suggest_int("min_child_weight", 1, 20),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            gamma=trial.suggest_float("gamma", 1e-8, 10.0, log=True),
        )
        model = XGBClassifier(**params, **FIXED_PARAMS, scale_pos_weight=spw_fit)
        model.fit(X_fit, y_fit)
        proba = model.predict_proba(X_val)[:, 1]
        return roc_auc_score(y_val, proba)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
        study_name="xgb_temporal_2016val",
    )

    def progress(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        print(f"  trial {trial.number + 1:>3}/{N_TRIALS}  "
              f"val AUC {trial.value:.5f}  best {study.best_value:.5f}", flush=True)

    header(tee, f"OPTUNA STUDY — {N_TRIALS} trials, TPE(seed={RANDOM_STATE}), maximize val ROC-AUC")
    t0 = time.perf_counter()
    study.optimize(objective, n_trials=N_TRIALS, callbacks=[progress])
    study_time = time.perf_counter() - t0

    trials_df = study.trials_dataframe()
    trials_df.to_csv(TRIALS_CSV, index=False)

    tee.line(f"  total study time: {study_time / 60:.1f} min "
             f"({study_time / N_TRIALS:.1f}s / trial avg)")
    tee.line(f"  best trial: #{study.best_trial.number}  val ROC-AUC {study.best_value:.5f}")
    tee.line("  best params:")
    for k, v in study.best_params.items():
        tee.line(f"    {k:<18} {v}")
    tee.line(f"  full trial log: {TRIALS_CSV.relative_to(PROJECT_ROOT)}")

    # Retrain best params on FULL train (2014-2016)
    header(tee, "FINAL RETRAIN on full train (2014-2016)")
    tee.line(f"  scale_pos_weight recomputed on full train: {spw_full:.3f} "
             f"(tuning used fit-years {spw_fit:.3f})")
    final = XGBClassifier(**study.best_params, **FIXED_PARAMS,
                          scale_pos_weight=spw_full)
    t0 = time.perf_counter()
    final.fit(X_train, y_train)
    tee.line(f"  train time: {time.perf_counter() - t0:.1f}s")

    # Single evaluation on 2017 test + baseline comparison
    X_test = pd.read_parquet(PROCESSED / "X_test.parquet")
    y_test = pd.read_parquet(PROCESSED / "y_test.parquet")["is_default"]

    proba_tuned = final.predict_proba(X_test)[:, 1]
    m_tuned = evaluate_tuned(tee, "XGBoost TUNED", y_test, proba_tuned)

    # Re-score the saved baselines (predict only, no retraining).
    baselines = {}
    for name, fname in (("LogReg (reference)", "baseline_logreg.joblib"),
                        ("XGBoost baseline", "baseline_xgb.joblib")):
        model = joblib.load(MODELS_DIR / fname)
        proba = model.predict_proba(X_test)[:, 1]
        baselines[name] = {
            "roc": roc_auc_score(y_test, proba),
            "pr": average_precision_score(y_test, proba),
            "brier": brier_score_loss(y_test, proba),
        }

    header(tee, "COMPARISON — temporal 2017 test set")
    tee.line(f"  {'model':<22} {'ROC-AUC':>8} {'PR-AUC':>8} {'Brier':>8}")
    for name, m in baselines.items():
        tee.line(f"  {name:<22} {m['roc']:>8.4f} {m['pr']:>8.4f} {m['brier']:>8.4f}")
    tee.line(f"  {'XGBoost TUNED':<22} {m_tuned['roc']:>8.4f} {m_tuned['pr']:>8.4f} {m_tuned['brier']:>8.4f}")
    tee.line()
    gap = study.best_value - m_tuned["roc"]
    tee.line(f"  Generalization check: val(2016) AUC {study.best_value:.4f} -> "
             f"test(2017) AUC {m_tuned['roc']:.4f}  (gap {gap:+.4f})")
    tee.line("  A positive gap is expected drift; a large one would suggest the")
    tee.line("  tuning overfit the 2016 vintage.")

    # Save artifacts
    payload = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "objective": "maximize val(2016) ROC-AUC",
        "n_trials": N_TRIALS,
        "best_trial": study.best_trial.number,
        "val_roc_auc": study.best_value,
        "test_roc_auc": m_tuned["roc"],
        "scale_pos_weight_fit": spw_fit,
        "scale_pos_weight_full": spw_full,
        "fixed_params": {k: str(v) for k, v in FIXED_PARAMS.items()},
        "best_params": study.best_params,
    }
    PARAMS_JSON.parent.mkdir(parents=True, exist_ok=True)
    PARAMS_JSON.write_text(json.dumps(payload, indent=2))
    joblib.dump(final, MODEL_PATH)

    header(tee, "OUTPUT")
    tee.line(f"  trials:      {TRIALS_CSV.relative_to(PROJECT_ROOT)}")
    tee.line(f"  best params: {PARAMS_JSON.relative_to(PROJECT_ROOT)}")
    tee.line(f"  model:       {MODEL_PATH.relative_to(PROJECT_ROOT)}")
    tee.line(f"Notes saved to {TUNING_TXT.relative_to(PROJECT_ROOT)}")
    tee.close()


class _Stdout:
    """Tee-like, but prints only: the default path writes no notes file."""

    def line(self, text: str = "") -> None:
        print(text, flush=True)


def final_from_params() -> None:
    """Refit the final model from best_params.json and score it once."""
    out = _Stdout()
    payload = json.loads(PARAMS_JSON.read_text())
    X_train = pd.read_parquet(PROCESSED / "X_train.parquet")
    y_train = pd.read_parquet(PROCESSED / "y_train.parquet")["is_default"]
    spw_full = float((y_train == 0).sum() / (y_train == 1).sum())
    assert spw_full == payload["scale_pos_weight_full"], \
        "scale_pos_weight differs from the saved record"

    header(out, f"FINAL MODEL from {PARAMS_JSON.relative_to(PROJECT_ROOT)} "
                f"(trial #{payload['best_trial']})")
    for k, v in payload["best_params"].items():
        out.line(f"    {k:<18} {v}")
    final = XGBClassifier(**payload["best_params"], **FIXED_PARAMS,
                          scale_pos_weight=spw_full)
    t0 = time.perf_counter()
    final.fit(X_train, y_train)
    out.line(f"  train time: {time.perf_counter() - t0:.1f}s")

    X_test = pd.read_parquet(PROCESSED / "X_test.parquet")
    y_test = pd.read_parquet(PROCESSED / "y_test.parquet")["is_default"]
    m = evaluate_tuned(out, "XGBoost TUNED", y_test,
                       final.predict_proba(X_test)[:, 1])
    out.line()
    out.line(f"  validation (2016) ROC-AUC from the tuning record: "
             f"{payload['val_roc_auc']:.5f}")
    out.line(f"  test ROC-AUC matches the tuning record: "
             f"{m['roc'] == payload['test_roc_auc']}")
    joblib.dump(final, MODEL_PATH)
    out.line(f"  model: {MODEL_PATH.relative_to(PROJECT_ROOT)}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m src.train")
    parser.add_argument("--tune", action="store_true",
                        help="rerun the 50-trial Optuna search (about 20 minutes)")
    args = parser.parse_args(argv)
    baselines()
    if args.tune:
        tune()
    else:
        final_from_params()


if __name__ == "__main__":
    main()
