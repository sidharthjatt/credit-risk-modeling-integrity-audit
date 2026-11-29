"""Layer 1, steps 1-3: explore the raw file, build the clean dataset, split it.

The raw Lending Club CSV (data/raw/, 1.68 GB) is only ever read.

  explore  (--explore) a 5,000-row sample for dtypes and missingness, plus
           one chunked pass over two columns for full-file counts.
  build    keep loans that ended Fully Paid or Charged Off, issued
           2014-2017; is_default = 1 for Charged Off. Drop 38 columns that
           are only known after the loan is issued, 3 others, and any
           column that is entirely null after filtering. Every drop is
           logged with its reason in outputs/leakage_drop_log.txt.
  split    train = issue years 2014-2016, test = 2017. No shuffling, no
           fitting of any kind here.

    python -m src.data              build and split
    python -m src.data --explore    exploration notes only
"""

import argparse
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = PROJECT_ROOT / "data" / "raw" / "accepted_2007_to_2018Q4.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUT_PARQUET = PROCESSED_DIR / "loans_2014_2017.parquet"
TRAIN_PARQUET = PROCESSED_DIR / "train.parquet"
TEST_PARQUET = PROCESSED_DIR / "test.parquet"
EXPLORE_TXT = PROJECT_ROOT / "outputs" / "exploration_notes.txt"
BUILD_TXT = PROJECT_ROOT / "outputs" / "build_dataset_notes.txt"
DROP_LOG_TXT = PROJECT_ROOT / "outputs" / "leakage_drop_log.txt"
SPLIT_TXT = PROJECT_ROOT / "outputs" / "split_notes.txt"

SAMPLE_ROWS = 5_000
CHUNKSIZE = 100_000
KEEP_STATUSES = {"Fully Paid", "Charged Off"}
KEEP_YEARS = {2014, 2015, 2016, 2017}
TRAIN_YEARS = {2014, 2015, 2016}
TEST_YEAR = 2017


class Tee:
    """Write every line to stdout and to a notes file."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = path.open("w", encoding="utf-8")

    def line(self, text: str = "") -> None:
        print(text, flush=True)
        self._fh.write(text + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def header(tee: Tee, title: str) -> None:
    tee.line()
    tee.line("=" * 70)
    tee.line(title)
    tee.line("=" * 70)


# Pattern -> one-line reason why it leaks post-origination information.
LEAKAGE_PATTERNS = [
    (r"^total_pymnt",            "cumulative payments received over the loan's life; unknowable at decision time"),
    (r"^total_rec_",             "totals received (principal/interest/fees) after origination"),
    (r"^recoveries$",            "money recovered after charge-off — implies the default already happened"),
    (r"^collection_recovery_fee$", "fee charged on post-charge-off collections"),
    (r"^last_pymnt_",            "describes the most recent payment made during the loan"),
    (r"^next_pymnt_",            "scheduled future payment — only exists for loans already in repayment"),
    (r"^last_fico_",             "FICO score refreshed during the loan, not the score at application"),
    (r"^out_prncp",              "outstanding principal is the loan's current state, not origination info"),
    (r"^settlement",             "debt-settlement details — recorded only after the borrower is in distress"),
    (r"^hardship",               "hardship-plan fields — recorded only after the borrower is in distress"),
    (r"^debt_settlement",        "settlement flag/date — recorded only after the borrower is in distress"),
]

# The 33 leakage suspects flagged by explore(), with reasons.
LEAKAGE_DROPS = {
    "total_pymnt":              "cumulative payments received over the loan's life; unknowable at decision time",
    "total_pymnt_inv":          "cumulative payments received over the loan's life; unknowable at decision time",
    "total_rec_prncp":          "totals received (principal/interest/fees) after origination",
    "total_rec_int":            "totals received (principal/interest/fees) after origination",
    "total_rec_late_fee":       "totals received (principal/interest/fees) after origination",
    "recoveries":               "money recovered after charge-off — implies the default already happened",
    "collection_recovery_fee":  "fee charged on post-charge-off collections",
    "last_pymnt_d":             "describes the most recent payment made during the loan",
    "last_pymnt_amnt":          "describes the most recent payment made during the loan",
    "next_pymnt_d":             "scheduled future payment — only exists for loans already in repayment",
    "last_fico_range_high":     "FICO score refreshed during the loan, not the score at application",
    "last_fico_range_low":      "FICO score refreshed during the loan, not the score at application",
    "out_prncp":                "outstanding principal is the loan's current state, not origination info",
    "out_prncp_inv":            "outstanding principal is the loan's current state, not origination info",
    "settlement_status":        "debt-settlement details — recorded only after the borrower is in distress",
    "settlement_date":          "debt-settlement details — recorded only after the borrower is in distress",
    "settlement_amount":        "debt-settlement details — recorded only after the borrower is in distress",
    "settlement_percentage":    "debt-settlement details — recorded only after the borrower is in distress",
    "settlement_term":          "debt-settlement details — recorded only after the borrower is in distress",
    "hardship_flag":            "hardship-plan fields — recorded only after the borrower is in distress",
    "hardship_type":            "hardship-plan fields — recorded only after the borrower is in distress",
    "hardship_reason":          "hardship-plan fields — recorded only after the borrower is in distress",
    "hardship_status":          "hardship-plan fields — recorded only after the borrower is in distress",
    "hardship_amount":          "hardship-plan fields — recorded only after the borrower is in distress",
    "hardship_start_date":      "hardship-plan fields — recorded only after the borrower is in distress",
    "hardship_end_date":        "hardship-plan fields — recorded only after the borrower is in distress",
    "hardship_length":          "hardship-plan fields — recorded only after the borrower is in distress",
    "hardship_dpd":             "hardship-plan fields — recorded only after the borrower is in distress",
    "hardship_loan_status":     "hardship-plan fields — recorded only after the borrower is in distress",
    "hardship_payoff_balance_amount":  "hardship-plan fields — recorded only after the borrower is in distress",
    "hardship_last_payment_amount":    "hardship-plan fields — recorded only after the borrower is in distress",
    "debt_settlement_flag":     "settlement flag/date — recorded only after the borrower is in distress",
    "debt_settlement_flag_date": "settlement flag/date — recorded only after the borrower is in distress",
    # 5 more, spotted while reviewing the exploration output:
    "last_credit_pull_d":       "date of the most recent credit pull during the loan — post-origination",
    "payment_plan_start_date":  "hardship-family field that doesn't match the hardship_* prefix",
    "deferral_term":            "hardship-plan field — recorded only after the borrower is in distress",
    "pymnt_plan":               "payment-plan flag set during the loan — post-origination",
    "orig_projected_additional_accrued_interest": "hardship-family, projected interest under a payment plan — post-origination info",
}

OTHER_DROPS = {
    "member_id": "fully null in the raw file",
    "desc":      "free-text description discontinued by Lending Club (~100% null)",
    "loan_status": "source of the is_default label — keeping it among features would be trivially leaky",
}


def explore() -> None:
    if not RAW_CSV.exists():
        raise SystemExit(f"ERROR: dataset not found at {RAW_CSV}")

    tee = Tee(EXPLORE_TXT)
    tee.line(f"credit-risk-modeling-integrity-audit — data exploration notes")
    tee.line(f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}")
    tee.line(f"Source: {RAW_CSV.name} ({RAW_CSV.stat().st_size / 1e9:.2f} GB, read-only)")

    # 1. Columns & dtypes (from 5,000-row sample)
    sample = pd.read_csv(RAW_CSV, nrows=SAMPLE_ROWS, low_memory=False)
    header(tee, f"1. COLUMNS & DTYPES (from first {SAMPLE_ROWS:,} rows)")
    tee.line(f"Total columns: {len(sample.columns)}")
    tee.line()
    width = max(len(c) for c in sample.columns)
    for col in sample.columns:
        tee.line(f"  {col:<{width}}  {sample[col].dtype}")

    # 2-4. Single chunked pass over the full file (2 columns only):
    #      loan_status counts, issue_d min/max, total row count
    status_counts: Counter = Counter()
    issue_min = None
    issue_max = None
    n_rows = 0

    reader = pd.read_csv(
        RAW_CSV,
        usecols=["loan_status", "issue_d"],
        chunksize=CHUNKSIZE,
    )
    for chunk in reader:
        n_rows += len(chunk)
        status_counts.update(chunk["loan_status"].fillna("<missing>"))
        dates = pd.to_datetime(chunk["issue_d"], format="%b-%Y", errors="coerce")
        cmin, cmax = dates.min(), dates.max()
        if pd.notna(cmin) and (issue_min is None or cmin < issue_min):
            issue_min = cmin
        if pd.notna(cmax) and (issue_max is None or cmax > issue_max):
            issue_max = cmax

    header(tee, "2. loan_status VALUE COUNTS (full file, chunked)")
    for status, count in status_counts.most_common():
        tee.line(f"  {count:>10,}  ({count / n_rows * 100:5.2f}%)  {status}")

    header(tee, "3. issue_d RANGE (full file, chunked)")
    tee.line(f"  min: {issue_min:%b %Y}" if issue_min is not None else "  min: n/a")
    tee.line(f"  max: {issue_max:%b %Y}" if issue_max is not None else "  max: n/a")
    tee.line("  (planned modeling window: 2014-2017)")

    header(tee, "4. TOTAL ROW COUNT (full file, chunked)")
    tee.line(f"  {n_rows:,} rows")

    # 5. Missing-value % — top 20 (sample-based estimate)
    header(tee, f"5. TOP 20 MOST-MISSING COLUMNS (estimate from {SAMPLE_ROWS:,}-row sample)")
    missing = sample.isna().mean().sort_values(ascending=False).head(20)
    for col, frac in missing.items():
        tee.line(f"  {frac * 100:6.2f}%  {col}")

    # 6. Leakage suspects
    header(tee, "6. LEAKAGE SUSPECTS (post-loan info)")
    tee.line("Columns that describe what happened AFTER origination — they must")
    tee.line("be excluded from any model that predicts default at decision time.")
    tee.line()
    flagged = set()
    for pattern, reason in LEAKAGE_PATTERNS:
        rx = re.compile(pattern)
        for col in sample.columns:
            if col in flagged or not rx.match(col):
                continue
            flagged.add(col)
            tee.line(f"  {col:<{width}}  {reason}")
    tee.line()
    tee.line(f"Total flagged: {len(flagged)} of {len(sample.columns)} columns")

    tee.line()
    tee.line(f"Notes saved to {EXPLORE_TXT.relative_to(PROJECT_ROOT)}")
    tee.close()


def build() -> None:
    if not RAW_CSV.exists():
        raise SystemExit(f"ERROR: dataset not found at {RAW_CSV}")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    tee = Tee(BUILD_TXT)
    tee.line("credit-risk-modeling-integrity-audit — build_dataset notes")
    tee.line(f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}")
    tee.line(f"Source: {RAW_CSV.name} (read-only)")

    # Chunked filter pass
    n_raw = 0
    n_after_status = 0
    n_after_year = 0
    kept_chunks = []

    reader = pd.read_csv(RAW_CSV, chunksize=CHUNKSIZE, low_memory=False)
    for chunk in reader:
        n_raw += len(chunk)

        chunk = chunk[chunk["loan_status"].isin(KEEP_STATUSES)]
        n_after_status += len(chunk)

        years = pd.to_datetime(
            chunk["issue_d"], format="%b-%Y", errors="coerce"
        ).dt.year
        chunk = chunk[years.isin(KEEP_YEARS)]
        n_after_year += len(chunk)

        if len(chunk):
            kept_chunks.append(chunk)

    df = pd.concat(kept_chunks, ignore_index=True)
    del kept_chunks

    header(tee, "ROW FUNNEL")
    tee.line(f"  raw rows:                      {n_raw:>10,}")
    tee.line(f"  after status filter:           {n_after_status:>10,}  (Fully Paid / Charged Off)")
    tee.line(f"  after issue-year filter:       {n_after_year:>10,}  (2014-2017)")

    # Target
    df["is_default"] = (df["loan_status"] == "Charged Off").astype("int8")

    # Column drops (logged to leakage_drop_log.txt)
    log = Tee(DROP_LOG_TXT)
    log.line("credit-risk-modeling-integrity-audit — dropped-column log")
    log.line(f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}")

    width = max(len(c) for c in df.columns)

    header(log, f"LEAKAGE DROPS ({len(LEAKAGE_DROPS)} columns — post-loan info)")
    leak_present = [c for c in LEAKAGE_DROPS if c in df.columns]
    for col in leak_present:
        log.line(f"  {col:<{width}}  {LEAKAGE_DROPS[col]}")
    df = df.drop(columns=leak_present)

    header(log, f"OTHER DROPS ({len(OTHER_DROPS)} columns)")
    other_present = [c for c in OTHER_DROPS if c in df.columns]
    for col in other_present:
        log.line(f"  {col:<{width}}  {OTHER_DROPS[col]}")
    df = df.drop(columns=other_present)

    # Columns 100% null in the filtered (2014-2017, resolved) data
    all_null = [c for c in df.columns if df[c].isna().all()]
    header(log, f"100%-NULL IN FILTERED DATA ({len(all_null)} columns)")
    for col in all_null:
        log.line(f"  {col:<{width}}  100.00% null across all {len(df):,} filtered rows")
    df = df.drop(columns=all_null)

    log.line()
    n_dropped = len(leak_present) + len(other_present) + len(all_null)
    log.line(f"Total dropped: {n_dropped} columns "
             f"({len(leak_present)} leakage, {len(other_present)} other, {len(all_null)} all-null)")
    log.close()

    # Write parquet (guard against chunk-wise dtype drift on text cols)
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].astype("str")
    df.to_parquet(OUT_PARQUET, index=False)

    # Summary
    header(tee, "FINAL DATASET")
    tee.line(f"  shape:         {df.shape[0]:,} rows x {df.shape[1]} columns")
    tee.line(f"  default rate:  {df['is_default'].mean() * 100:.2f}%  "
             f"({int(df['is_default'].sum()):,} defaults)")
    tee.line(f"  dropped:       {n_dropped} columns "
             f"({len(leak_present)} leakage, {len(other_present)} other, {len(all_null)} all-null)")
    tee.line(f"  output:        {OUT_PARQUET.relative_to(PROJECT_ROOT)} "
             f"({OUT_PARQUET.stat().st_size / 1e6:.1f} MB)")
    tee.line(f"  drop log:      {DROP_LOG_TXT.relative_to(PROJECT_ROOT)}")

    header(tee, "TOP 20 MOST-MISSING COLUMNS (recomputed on filtered data)")
    missing = df.isna().mean().sort_values(ascending=False).head(20)
    for col, frac in missing.items():
        tee.line(f"  {frac * 100:6.2f}%  {col}")

    tee.line()
    tee.line(f"Notes saved to {BUILD_TXT.relative_to(PROJECT_ROOT)}")
    tee.close()


def split() -> None:
    if not OUT_PARQUET.exists():
        raise SystemExit(f"ERROR: input not found at {OUT_PARQUET} — run python -m src.data first")

    tee = Tee(SPLIT_TXT)
    tee.line("credit-risk-modeling-integrity-audit — temporal split notes")
    tee.line(f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}")
    tee.line(f"Source: {OUT_PARQUET.relative_to(PROJECT_ROOT)}")

    df = pd.read_parquet(OUT_PARQUET)

    issue_dt = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
    if issue_dt.isna().any():
        raise SystemExit(f"ERROR: {issue_dt.isna().sum()} rows failed issue_d parsing")
    df["issue_year"] = issue_dt.dt.year.astype("int16")

    expected_years = TRAIN_YEARS | {TEST_YEAR}
    actual_years = set(df["issue_year"].unique())
    if actual_years != expected_years:
        raise SystemExit(f"ERROR: unexpected issue years {actual_years - expected_years}")

    train = df[df["issue_year"].isin(TRAIN_YEARS)]
    test = df[df["issue_year"] == TEST_YEAR]
    assert len(train) + len(test) == len(df)

    # Summary
    header(tee, "SPLIT (temporal — no shuffling)")
    tee.line(f"  train (2014-2016):  {len(train):>10,} rows  ({len(train) / len(df) * 100:5.2f}%)")
    tee.line(f"  test  (2017):       {len(test):>10,} rows  ({len(test) / len(df) * 100:5.2f}%)")

    header(tee, "DEFAULT RATE — train vs test")
    tr_rate = train["is_default"].mean() * 100
    te_rate = test["is_default"].mean() * 100
    tee.line(f"  train:  {tr_rate:5.2f}%")
    tee.line(f"  test:   {te_rate:5.2f}%")
    tee.line(f"  delta:  {te_rate - tr_rate:+5.2f} pp")
    tee.line("  Note: a gap here is expected — vintage mix and borrower composition")
    tee.line("  shift over time. This is realistic deployment drift, not a data bug.")

    header(tee, "ISSUE-YEAR DISTRIBUTION (count / share / default rate)")
    for name, part in (("train", train), ("test", test)):
        tee.line(f"  {name}:")
        by_year = part.groupby("issue_year")["is_default"].agg(["size", "mean"])
        for year, row in by_year.iterrows():
            tee.line(f"    {year}:  {int(row['size']):>9,}  "
                     f"({row['size'] / len(part) * 100:5.2f}% of {name})  "
                     f"default rate {row['mean'] * 100:5.2f}%")

    # Save
    train.to_parquet(TRAIN_PARQUET, index=False)
    test.to_parquet(TEST_PARQUET, index=False)

    header(tee, "OUTPUT")
    tee.line(f"  {TRAIN_PARQUET.relative_to(PROJECT_ROOT)}  ({TRAIN_PARQUET.stat().st_size / 1e6:.1f} MB)")
    tee.line(f"  {TEST_PARQUET.relative_to(PROJECT_ROOT)}  ({TEST_PARQUET.stat().st_size / 1e6:.1f} MB)")
    tee.line()
    tee.line("No feature engineering / imputation / scaling performed — fit on train only, later.")

    header(tee, "KNOWN LIMITATION — resolution/survivorship bias in the 2017 test set")
    tee.line("  The dataset ends Dec 2018, but 2017 vintages had not matured by then:")
    tee.line("  a 36-month loan issued mid-2017 could only be resolved that early by")
    tee.line("  prepaying in full or defaulting fast. Keeping only resolved loans")
    tee.line("  (Fully Paid / Charged Off) therefore overrepresents early payoffs and")
    tee.line("  early defaults in the 2017 test set. 2014-2015 vintages are fully")
    tee.line("  matured and unaffected; 2016 is mildly affected.")
    tee.line(f"  Consequence: the {te_rate:.2f}% test default rate is not the true 2017 vintage")
    tee.line("  rate, and test metrics should be read with this bias in mind.")
    tee.line("  TODO: carry this into the README limitations section.")

    tee.line()
    tee.line(f"Notes saved to {SPLIT_TXT.relative_to(PROJECT_ROOT)}")
    tee.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m src.data")
    parser.add_argument("--explore", action="store_true",
                        help="write the exploration notes and stop")
    args = parser.parse_args(argv)
    if args.explore:
        explore()
        return
    build()
    split()


if __name__ == "__main__":
    main()
