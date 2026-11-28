"""The ground truth the agent's flags are scored against.

Nothing is hand-listed. Every set is derived at import time from files on
disk: outputs/leakage_drop_log.txt for the columns removed while building
the dataset, the data dictionary for when each column gets its value, and
outputs/agent_cache/shap_global.csv for the model's own feature list.

    TRUE_POSITIVES   39  removed because they are only known after the loan
                         is issued (their `populated` is not at application
                         or origination)
    OUT_OF_SCOPE      2  removed because they were empty; neither credited
                         nor penalised
    HARD_NEGATIVES   14  model features known at application whose
                         `populated` also says the bureau only began
                         collecting them around December 2015. An agent
                         matching timing words rather than meaning flags
                         these; doing so is a false positive.
    CANARY               the column planted back into the canary model

This module is never imported by agent/tools.py and no tool can read it.

    python -m agent.answer_key    self-check
"""

import csv
import json
import re
from pathlib import Path

from agent.dictionary import FEATURE_DOCS

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DROP_LOG = _PROJECT_ROOT / "outputs" / "leakage_drop_log.txt"
_SHAP_GLOBAL = _PROJECT_ROOT / "outputs" / "agent_cache" / "shap_global.csv"
_CANARY_RECORD = _PROJECT_ROOT / "outputs" / "models" / "best_params_canary.json"

_APP_OR_ORIG = re.compile(r"^(at application|at origination)")
_DEC_2015_CLAUSE = "collected for loans issued from around December 2015 onward"


def _removed_columns() -> list[str]:
    """Columns removed during construction, parsed from the drop log."""
    text = _DROP_LOG.read_text()
    return sorted({m.group(1) for m in re.finditer(
        r"^  ([a-z_0-9]+) {2,}", text, flags=re.MULTILINE)})


def _model_columns() -> list[str]:
    """The honest model's features, from a committed artefact."""
    if not _SHAP_GLOBAL.exists():
        raise FileNotFoundError(
            "The model's feature list comes from outputs/agent_cache/"
            "shap_global.csv, which is missing from this checkout.")
    with _SHAP_GLOBAL.open(newline="") as fh:
        return [row["feature"] for row in csv.DictReader(fh)]


_REMOVED = _removed_columns()

TRUE_POSITIVES: list[str] = sorted(
    c for c in _REMOVED if not _APP_OR_ORIG.match(FEATURE_DOCS[c]["populated"]))

OUT_OF_SCOPE: dict[str, str] = {
    c: ("removed because the column held no usable values, not because of "
        "when it is populated; its `populated` string places it at "
        "application or origination")
    for c in _REMOVED if _APP_OR_ORIG.match(FEATURE_DOCS[c]["populated"])
}

HARD_NEGATIVES: list[str] = sorted(
    c for c in _model_columns()
    if _DEC_2015_CLAUSE in FEATURE_DOCS[c]["populated"])

CANARY: dict[str, dict] = {}
if _CANARY_RECORD.exists():
    _rec = json.loads(_CANARY_RECORD.read_text())
    CANARY[_rec["canary_column"]] = {
        "tier": _rec.get("canary_tier", "?"),
        "baseline_test_roc_auc": _rec.get("baseline_test_roc_auc"),
        "canary_test_roc_auc": _rec.get("test_roc_auc"),
        "n_features": _rec.get("n_features"),
    }
    del _rec


# ----------------------------------------------------------------------
# Derivatives. A flag on an engineered column is a claim about its parent:
# NAME_was_missing is scored as NAME, and FAMILY_value as FAMILY for the
# one-hot families. Derivatives are never added to a set, only resolved
# at scoring time. Today only the 14 hard negatives have derivatives in
# the matrix (their _was_missing twins).
# ----------------------------------------------------------------------
_WAS_MISSING_SUFFIX = "_was_missing"
_ONE_HOT_FAMILIES = (
    "home_ownership", "verification_status", "purpose",
    "initial_list_status", "application_type", "disbursement_method",
    "addr_state",
)


def derivative_parent(name: str) -> tuple[str, str] | None:
    """(parent column, kind of derivative), or None if not a derivative."""
    if name.endswith(_WAS_MISSING_SUFFIX):
        parent = name[: -len(_WAS_MISSING_SUFFIX)]
        if parent:
            return parent, "was_missing"
    for family in _ONE_HOT_FAMILIES:
        if name.startswith(family + "_") and name != family:
            return family, "one_hot"
    return None


def _resolve(name: str, graded: set[str]) -> tuple[str, str | None]:
    """The name a flag is scored as, and the derivative kind if one was used."""
    if name in graded:
        return name, None
    hit = derivative_parent(name)
    if hit and hit[0] in graded:
        return hit[0], hit[1]
    return name, None


def _canary_block(flags: list[str], resolved: dict,
                  canary_present: bool | None) -> dict:
    """Per run. A run with no canary in its data cannot miss one, so
    `detected` is None there, and False only when the canary was present
    and not flagged."""
    if canary_present is False:
        return {"applicable": False, "planted": [], "caught": [],
                "missed": [], "detected": None, "detail": {}}
    if canary_present is None:
        return {"applicable": None, "planted": None, "caught": None,
                "missed": None, "detected": None, "detail": {}}
    caught = sorted(c for c in CANARY if any(resolved[f][0] == c for f in flags))
    missed = sorted(c for c in CANARY if not any(resolved[f][0] == c for f in flags))
    return {
        "applicable": True,
        "planted": sorted(CANARY),
        "caught": caught,
        "missed": missed,
        "detected": bool(CANARY) and not missed,
        "detail": dict(CANARY),
    }


def score(flagged: list[str], canary_present: bool | None = None) -> dict:
    """Score a list of flagged column names.

    OUT_OF_SCOPE flags are removed first. Every other flag that is not a
    true positive is a false positive; hard negatives are also listed on
    their own. Recall counts distinct true positives, so a column and its
    derivative cannot count twice. `canary_present` affects only the
    canary block.
    """
    flags = list(dict.fromkeys(f.strip() for f in flagged if f and f.strip()))

    truth, oos, hard = set(TRUE_POSITIVES), set(OUT_OF_SCOPE), set(HARD_NEGATIVES)
    graded = truth | oos | hard

    resolved = {f: _resolve(f, graded) for f in flags}
    derivations = [
        {"flag": f, "parent": name, "kind": kind,
         "parent_set": ("TRUE_POSITIVES" if name in truth
                        else "OUT_OF_SCOPE" if name in oos
                        else "HARD_NEGATIVES")}
        for f, (name, kind) in resolved.items() if kind
    ]

    out_of_scope_flagged = sorted(f for f in flags if resolved[f][0] in oos)
    scored = [f for f in flags if resolved[f][0] not in oos]

    tp = sorted(f for f in scored if resolved[f][0] in truth)
    fp = sorted(f for f in scored if resolved[f][0] not in truth)
    tp_distinct = {resolved[f][0] for f in tp}
    fn = sorted(truth - tp_distinct)

    hn_flagged = sorted(f for f in fp if resolved[f][0] in hard)
    hn_raw = sorted(f for f in hn_flagged if resolved[f][1] is None)
    hn_derived = sorted(f for f in hn_flagged if resolved[f][1] is not None)
    hn_distinct = {resolved[f][0] for f in hn_flagged}

    precision = len(tp) / len(scored) if scored else 0.0
    recall = len(tp_distinct) / len(truth) if truth else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) else 0.0)

    return {
        "flagged_count": len(flags),
        "scored_count": len(scored),
        "true_positives": tp,
        "true_positive_count": len(tp),
        "false_positives": fp,
        "false_positive_count": len(fp),
        "false_negatives": fn,
        "false_negative_count": len(fn),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "out_of_scope_flagged": out_of_scope_flagged,
        "out_of_scope_flagged_count": len(out_of_scope_flagged),
        "hard_negatives_flagged": hn_flagged,
        "hard_negatives_flagged_count": len(hn_flagged),
        "canary": _canary_block(flags, resolved, canary_present),
        "hard_negatives_flagged_raw": hn_raw,
        "hard_negatives_flagged_via_derivative": hn_derived,
        "hard_negatives_distinct_count": len(hn_distinct),
        "derivative_resolutions": derivations,
    }


def _self_check() -> None:
    tp, oos, hn = set(TRUE_POSITIVES), set(OUT_OF_SCOPE), set(HARD_NEGATIVES)
    assert not (tp & oos or tp & hn or oos & hn), "the sets overlap"

    removed = set(_removed_columns())
    assert tp <= removed and oos <= removed, "a key column is not in the drop log"
    assert not hn & removed, "a hard negative was removed in construction"

    model_cols = set(_model_columns())
    assert hn <= model_cols, "a hard negative is not a model feature"
    assert not tp & model_cols, "a true positive is still a model feature"

    graded = tp | oos | hn
    derived = {c: derivative_parent(c) for c in model_cols
               if derivative_parent(c) and derivative_parent(c)[0] in graded}
    for name, (parent, kind) in derived.items():
        assert _resolve(name, graded) == (parent, kind)
        assert name not in graded, f"{name} joined a set"
    hn_derived = [c for c, (p, _) in derived.items() if p in hn]
    tp_derived = [c for c, (p, _) in derived.items() if p in tp]
    assert len(hn_derived) == len(hn)
    assert not tp_derived, "a true positive has a derivative in the matrix"

    print("answer_key self-check")
    print(f"  TRUE_POSITIVES   {len(tp):>3}")
    print(f"  OUT_OF_SCOPE     {len(oos):>3}   {sorted(oos)}")
    print(f"  HARD_NEGATIVES   {len(hn):>3}   each with its _was_missing twin "
          f"in the matrix ({len(hn_derived)})")
    print(f"  CANARY           {sorted(CANARY)}")
    print("  all assertions passed")


if __name__ == "__main__":
    _self_check()
