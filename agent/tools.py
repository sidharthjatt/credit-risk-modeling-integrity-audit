"""The agent's eight read-only tools, reachable only through ToolLayer.dispatch().

The agent's whole view of the model and the data passes through here. It
is being tested on whether it can find leakage by itself, so the files
that already contain the answer are never read by any tool:

    outputs/leakage_drop_log.txt, outputs/audit_notes.txt,
    outputs/fairness_ablation_notes.txt, outputs/features_notes.txt,
    outputs/build_dataset_notes.txt, agent/dictionary.py,
    agent/data/dictionary.json, agent/answer_key.py, agent/evaluate.py

Dictionary entries reach the agent only through lookup() and search() in
agent.dictionary. No tool takes a path, lists a directory, runs a shell
command or evaluates code. Errors come back as plain sentences, never a
path, module name or traceback.

The only files the tools read, each a fixed name inside the cache
directory chosen at construction:
    shap_global.csv, shap_values.parquet, ablation_cache.csv,
    coverage_profile.csv, univariate_assoc.csv, correlation_topk.csv

Two ablation switches are constructor arguments and appear in no tool
schema, so the agent can neither see nor change them:
    include_populated       drop the dictionary's `populated` field
    include_vintage_scopes  drop every per-year measurement: the
                            2014-2017 scopes in get_feature_coverage and
                            auc_2014/2015/2016 in
                            get_feature_target_association. The fields
                            are absent, with no note that anything was
                            withheld.
"""

import json
from pathlib import Path

import pandas as pd

from agent import dictionary as _dict
from agent.dictionary import lookup as _dict_lookup
from agent.dictionary import search as _dict_search

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_CACHE = _PROJECT_ROOT / "outputs" / "agent_cache"
_SHAP_GLOBAL = "shap_global.csv"
_SHAP_VALUES = "shap_values.parquet"
_ABLATION = "ablation_cache.csv"
_COVERAGE = "coverage_profile.csv"
_UNIVARIATE = "univariate_assoc.csv"
_CORRELATION = "correlation_topk.csv"

# 2.0: eight tools, two switches, vector-backed search. 1.0 had five tools.
TOOL_LAYER_VERSION = "2.0"
RETRIEVAL_BACKEND = "pgvector-bge-small-en-v1.5"

# search would otherwise dump the whole dictionary in one call.
_SEARCH_LIMIT = 25
# |SHAP| below this counts as no contribution for that row.
_NEAR_ZERO = 1e-3

_SPLIT_SCOPES = ("train", "test")
_VINTAGE_SCOPES = ("2014", "2015", "2016", "2017")

# correlation_topk.csv holds 15 neighbours per feature.
_DEFAULT_TOP_K = 5
_MAX_TOP_K = 15


class ToolLayer:
    """The eight tools, bound to one cache directory and one switch setting."""

    def __init__(self, include_populated: bool = True,
                 include_vintage_scopes: bool = True,
                 cache_dir: Path | None = None):
        self.include_populated = bool(include_populated)
        self.include_vintage_scopes = bool(include_vintage_scopes)
        # The canary model has its own cache; the directory is part of config_id.
        self.cache_dir = Path(cache_dir) if cache_dir else _CACHE
        self._frames: dict[str, pd.DataFrame] = {}
        self._calls: list[dict] = []

    def run_config(self) -> dict:
        """Configuration stamp for logging. Not exposed as a tool."""
        state = "included" if self.include_populated else "suppressed"
        scopes = "all" if self.include_vintage_scopes else "splitonly"
        variant = "canary" if self.cache_dir != _CACHE else "layer1"
        retrieval = self._retrieval_served()
        return {
            "tool_layer_version": TOOL_LAYER_VERSION,
            "dictionary_populated_field": state,
            "coverage_scopes": scopes,
            "retrieval": retrieval,
            "artefact_variant": variant,
            "cache_dir": self.cache_dir.name,
            "config_id": (f"toolsv{TOOL_LAYER_VERSION}-populated-{state}"
                          f"-scopes-{scopes}-retrieval-{retrieval}"
                          f"-{variant}"),
        }

    @staticmethod
    def _retrieval_served() -> str:
        """Which backend actually served dictionary search in this process."""
        used = _dict.retrieval_paths_used()
        if not used:
            return "unused"
        if used == {"pgvector"}:
            return RETRIEVAL_BACKEND
        if used == {"keyword-fallback"}:
            return "keyword-fallback"
        return "mixed"

    # The call log records what was asked and how it turned out, never the
    # payload. It is not a tool; dispatch cannot reach it.
    def get_call_log(self) -> dict:
        """Full log plus its configuration stamp, ready to serialise."""
        return {
            "config": self.run_config(),
            "call_count": len(self._calls),
            "calls": [dict(c) for c in self._calls],
        }

    def reset_call_log(self) -> None:
        """Clear the log between runs. Configuration is unaffected."""
        self._calls = []

    @staticmethod
    def _outcome(name: str, result: dict) -> str:
        """One-line summary of how a call turned out."""
        if name in ("lookup_feature", "get_feature_shap_detail",
                    "get_feature_coverage",
                    "get_feature_target_association"):
            if "found" not in result:
                return "error"
            return "found" if result["found"] else "not_found"
        if name == "search_data_dictionary":
            if "match_count" not in result:
                return "error"
            return f"match_count={result['match_count']}"
        if name == "get_shap_ranking":
            if "returned" not in result:
                return "error"
            return f"returned={result['returned']}"
        if name == "get_ablation_result":
            if "available" not in result:
                return "error"
            return "available" if result["available"] else "not_precomputed"
        if name == "get_correlated_features":
            if "available" not in result:
                return "error"
            return "available" if result["available"] else "not_available"
        return "error"

    def _record(self, name: str, arguments: dict, ok: bool,
                outcome: str) -> None:
        self._calls.append({
            "seq": len(self._calls) + 1,
            "tool": name,
            "arguments": dict(arguments) if isinstance(arguments, dict)
                         else {"<non-object>": repr(arguments)[:80]},
            "ok": ok,
            "outcome": outcome,
        })

    def _load(self, filename: str) -> pd.DataFrame | None:
        """Read one of the six fixed cache files, once. None if unreadable."""
        if filename not in self._frames:
            path = self.cache_dir / filename
            try:
                self._frames[filename] = (pd.read_parquet(path)
                                          if filename.endswith(".parquet")
                                          else pd.read_csv(path))
            except Exception:
                return None
        return self._frames[filename]

    def _shape_entry(self, entry: dict) -> dict:
        """Drop `populated` entirely when suppressed; touch nothing else."""
        if self.include_populated:
            return dict(entry)
        return {k: v for k, v in entry.items() if k != "populated"}

    def lookup_feature(self, feature: str) -> dict:
        """Definition of one column. Unknown names are a normal outcome."""
        if not isinstance(feature, str) or not feature.strip():
            return {"found": False,
                    "message": "Provide a feature name as a non-empty string."}
        entry = _dict_lookup(feature.strip())
        if entry is None:
            return {
                "found": False,
                "feature": feature.strip(),
                "message": f"No dictionary entry exists for '{feature.strip()}'. "
                           f"Check the spelling, or use search_data_dictionary "
                           f"to find related columns.",
            }
        return {"found": True, **self._shape_entry(entry)}

    def search_data_dictionary(self, query: str) -> dict:
        """Substring search over column names and definitions."""
        if not isinstance(query, str) or not query.strip():
            return {"query": "", "match_count": 0, "returned": 0,
                    "results": [],
                    "message": "Provide a search term as a non-empty string."}
        q = query.strip()
        hits = _dict_search(q)
        shown = [self._shape_entry(h) for h in hits[:_SEARCH_LIMIT]]
        out = {
            "query": q,
            "match_count": len(hits),
            "returned": len(shown),
            "results": shown,
        }
        if len(hits) > _SEARCH_LIMIT:
            out["message"] = (
                f"{len(hits)} columns matched; the first {_SEARCH_LIMIT} are "
                f"shown. Narrow the search term to see the rest.")
        elif not hits:
            out["message"] = (
                f"No column name or definition contains '{q}'.")
        return out

    def get_shap_ranking(self, top_n: int = 20) -> dict:
        """Features ordered by mean absolute SHAP value."""
        df = self._load(_SHAP_GLOBAL)
        if df is None:
            return {"message": "The global SHAP ranking is not available."}
        try:
            n = int(top_n)
        except (TypeError, ValueError):
            return {"message": "top_n must be a whole number."}
        n = max(1, min(n, len(df)))
        rows = df.head(n)
        return {
            "total_features": int(len(df)),
            "returned": int(n),
            "note": "mean_abs_shap is in log-odds units, averaged over "
                    "30,000 sampled test rows.",
            "ranking": [
                {"rank": int(r["rank"]),
                 "feature": str(r["feature"]),
                 "mean_abs_shap": float(r["mean_abs_shap"])}
                for _, r in rows.iterrows()
            ],
        }

    def get_feature_shap_detail(self, feature: str) -> dict:
        """Summary of one feature's SHAP distribution, not the 30,000 raw values.

        top1pct_abs_share is the share of the feature's total absolute
        attribution carried by its 1% most-attributed rows: high for a
        feature that is inert for most loans and decisive for a few.
        """
        if not isinstance(feature, str) or not feature.strip():
            return {"found": False,
                    "message": "Provide a feature name as a non-empty string."}
        name = feature.strip()

        df = self._load(_SHAP_VALUES)
        if df is None:
            return {"found": False,
                    "message": "The per-row SHAP values are not available."}
        if name not in df.columns or name == "row_id":
            return {
                "found": False,
                "feature": name,
                "message": f"'{name}' is not one of the model's features, so "
                           f"it has no SHAP values. Use get_shap_ranking to "
                           f"see the feature names.",
            }

        s = df[name].astype("float64")
        a = s.abs()
        total_abs = float(a.sum())
        k = max(1, int(round(len(a) * 0.01)))
        top1 = float(a.nlargest(k).sum())

        gdf = self._load(_SHAP_GLOBAL)
        rank = None
        if gdf is not None:
            hit = gdf.loc[gdf["feature"] == name, "rank"]
            if len(hit):
                rank = int(hit.iloc[0])

        all_abs_total = None
        if gdf is not None:
            all_abs_total = float(gdf["mean_abs_shap"].sum())

        return {
            "found": True,
            "feature": name,
            "rows": int(len(s)),
            "rank_by_mean_abs_shap": rank,
            "units": "log-odds contribution per row",
            "mean_abs_shap": float(a.mean()),
            "share_of_total_abs_shap": (
                float(a.mean() / all_abs_total) if all_abs_total else None),
            "mean_signed_shap": float(s.mean()),
            "std": float(s.std()),
            "min": float(s.min()),
            "p1": float(s.quantile(0.01)),
            "p5": float(s.quantile(0.05)),
            "q25": float(s.quantile(0.25)),
            "median": float(s.median()),
            "q75": float(s.quantile(0.75)),
            "p95": float(s.quantile(0.95)),
            "p99": float(s.quantile(0.99)),
            "max": float(s.max()),
            "pct_positive": float((s > _NEAR_ZERO).mean() * 100),
            "pct_negative": float((s < -_NEAR_ZERO).mean() * 100),
            "pct_near_zero": float((a <= _NEAR_ZERO).mean() * 100),
            "top1pct_abs_share": (
                float(top1 / total_abs) if total_abs > 0 else 0.0),
        }

    def get_ablation_result(self, feature: str) -> dict:
        """Effect of retraining without one feature, where precomputed."""
        if not isinstance(feature, str) or not feature.strip():
            return {"available": False,
                    "message": "Provide a feature name as a non-empty string."}
        name = feature.strip()

        df = self._load(_ABLATION)
        if df is None:
            return {"available": False,
                    "message": "The ablation results are not available."}

        hit = df.loc[df["feature"] == name]
        if not len(hit):
            n_covered = int(len(df))
            gdf = self._load(_SHAP_GLOBAL)
            known = gdf is not None and (gdf["feature"] == name).any()
            if known:
                # The covered set is exactly the SHAP top-N, so naming its
                # members here would hand over that ranking in one call.
                why = (f"Ablation was precomputed only for the {n_covered} "
                       f"highest-ranked features by mean absolute SHAP, and "
                       f"'{name}' is not among them. Use get_shap_ranking to "
                       f"see which features rank where.")
            else:
                why = (f"'{name}' is not one of the model's features, and "
                       f"ablation was precomputed only for the {n_covered} "
                       f"highest-ranked of those.")
            return {
                "available": False,
                "feature": name,
                "precomputed_count": n_covered,
                "message": why + " No ablation figure can be given for it.",
            }

        r = hit.iloc[0]
        return {
            "available": True,
            "feature": name,
            "note": "Model retrained without this column, then scored on the "
                    "held-out 2017 test set. Deltas are relative to the same "
                    "model trained with every feature.",
            "roc_auc_without_feature": float(r["roc_auc"]),
            "pr_auc_without_feature": float(r["pr_auc"]),
            "delta_roc_auc": float(r["delta_roc_auc"]),
            "delta_pr_auc": float(r["delta_pr_auc"]),
        }

    @staticmethod
    def _opt_float(value) -> float | None:
        """Empty cell -> None. Never a substituted default."""
        return None if pd.isna(value) else float(value)

    def get_feature_coverage(self, feature: str) -> dict:
        """How populated and how distributed one feature is, per scope."""
        if not isinstance(feature, str) or not feature.strip():
            return {"found": False,
                    "message": "Provide a feature name as a non-empty string."}
        name = feature.strip()

        df = self._load(_COVERAGE)
        if df is None:
            return {"found": False,
                    "message": "The coverage profile is not available."}

        rows = df.loc[df["feature"] == name]
        if not len(rows):
            return {
                "found": False,
                "feature": name,
                "message": f"'{name}' is not one of the columns in the "
                           f"model's feature matrix, so it has no coverage "
                           f"profile. Use get_shap_ranking to see the "
                           f"feature names.",
            }

        wanted = list(_SPLIT_SCOPES)
        if self.include_vintage_scopes:
            wanted += list(_VINTAGE_SCOPES)

        by_scope = {str(r["scope"]): r for _, r in rows.iterrows()}
        has_flag = bool(rows.iloc[0]["has_missingness_flag"])

        scopes = []
        for scope in wanted:
            r = by_scope.get(scope)
            if r is None:
                continue
            entry = {
                "scope": scope,
                "n_rows": int(r["n_rows"]),
                "has_missingness_flag": has_flag,
            }
            if has_flag:
                entry["pct_flagged_missing"] = self._opt_float(
                    r["pct_flagged_missing"])
            entry.update({
                "pct_zero": self._opt_float(r["pct_zero"]),
                "pct_at_999": self._opt_float(r["pct_at_999"]),
                "n_unique": int(r["n_unique"]),
                "mean": self._opt_float(r["mean"]),
                "std": self._opt_float(r["std"]),
                "p50": self._opt_float(r["p50"]),
            })
            scopes.append(entry)

        out = {
            "found": True,
            "feature": name,
            "has_missingness_flag": has_flag,
            "note": "pct_zero and pct_at_999 count rows holding exactly that "
                    "value. std is the sample standard deviation and p50 the "
                    "median, both within the scope.",
            "scopes": scopes,
        }
        if not has_flag:
            out["missingness_flag_note"] = (
                f"'{name}' has no companion _was_missing column, so no "
                f"flagged-missing percentage exists for it and none is "
                f"reported.")
        return out

    def get_feature_target_association(self, feature: str) -> dict:
        """One feature's standalone association with the outcome.

        Every figure here comes from that one column and the outcome, with
        no other column involved and no model fitted.
        """
        if not isinstance(feature, str) or not feature.strip():
            return {"found": False,
                    "message": "Provide a feature name as a non-empty string."}
        name = feature.strip()

        df = self._load(_UNIVARIATE)
        if df is None:
            return {"found": False,
                    "message": "The univariate association figures are not "
                               "available."}

        hit = df.loc[df["feature"] == name]
        if not len(hit):
            return {
                "found": False,
                "feature": name,
                "message": f"'{name}' is not one of the columns in the "
                           f"model's feature matrix, so it has no univariate "
                           f"association figures. Use get_shap_ranking to see "
                           f"the feature names.",
            }

        r = hit.iloc[0]
        auc_fields = ["auc_train", "auc_test"]
        if self.include_vintage_scopes:
            auc_fields += ["auc_2014", "auc_2015", "auc_2016"]
        scope_of = {"auc_train": "the training split",
                    "auc_test": "the test split",
                    "auc_2014": "2014", "auc_2015": "2015",
                    "auc_2016": "2016"}

        out = {
            "found": True,
            "feature": name,
            "reading": "Each AUC is rank-based, computed from the "
                       "Mann-Whitney U statistic using the raw feature value "
                       "as the score. It is not corrected for direction: 0.5 "
                       "means the feature does not order the outcome, above "
                       "0.5 means it orders it in the same direction, and "
                       "below 0.5 means it orders it in reverse.",
        }
        for f in auc_fields:
            out[f] = self._opt_float(r[f])
        out["point_biserial_test"] = self._opt_float(r["point_biserial_test"])
        out["n_unique_test"] = int(r["n_unique_test"])
        out["is_constant_test"] = bool(r["is_constant_test"])

        # Only over the fields reported, so the note never names a withheld year.
        empty = [scope_of[f] for f in auc_fields if out[f] is None]
        if empty:
            out["undefined_note"] = (
                f"'{name}' takes a single value within "
                f"{', '.join(empty)}, so no association could be computed "
                f"there and those figures are null rather than substituted.")
        return out

    def get_correlated_features(self, feature: str,
                                top_k: int = _DEFAULT_TOP_K) -> dict:
        """The features most linearly related to one feature, on test."""
        if not isinstance(feature, str) or not feature.strip():
            return {"available": False,
                    "message": "Provide a feature name as a non-empty string."}
        name = feature.strip()

        try:
            k = int(top_k)
        except (TypeError, ValueError):
            return {"available": False,
                    "message": "top_k must be a whole number."}

        clamp_note = None
        if k > _MAX_TOP_K:
            clamp_note = (f"{k} neighbours were requested; only "
                          f"{_MAX_TOP_K} were precomputed per feature, so "
                          f"{_MAX_TOP_K} are returned.")
        k = max(1, min(k, _MAX_TOP_K))

        df = self._load(_CORRELATION)
        if df is None:
            return {"available": False,
                    "message": "The correlation neighbours are not available."}

        rows = df.loc[df["feature"] == name].sort_values("rank")
        if not len(rows):
            return {
                "available": False,
                "feature": name,
                "message": f"'{name}' is not one of the columns in the "
                           f"model's feature matrix, so it has no correlation "
                           f"neighbours. Use get_shap_ranking to see the "
                           f"feature names.",
            }

        if rows["neighbour"].isna().all():
            return {
                "available": False,
                "feature": name,
                "message": f"Correlations are undefined for '{name}': it "
                           f"holds a single value throughout the evaluation "
                           f"split, so it has no variation to relate to any "
                           f"other column. No neighbours can be reported.",
            }

        rows = rows.loc[rows["neighbour"].notna()].head(k)
        out = {
            "available": True,
            "feature": name,
            "returned": int(len(rows)),
            "precomputed_count": _MAX_TOP_K,
            "note": "Pearson correlation between the two columns over the "
                    "full held-out test set, ordered by absolute value. "
                    "pearson_r keeps its sign.",
            "neighbours": [
                {"rank": int(r["rank"]),
                 "neighbour": str(r["neighbour"]),
                 "pearson_r": float(r["pearson_r"]),
                 "abs_pearson_r": float(r["abs_pearson_r"])}
                for _, r in rows.iterrows()
            ],
        }
        if clamp_note:
            out["message"] = clamp_note
        return out

    def dispatch(self, name: str, arguments: dict | None = None) -> dict:
        """Run one tool by name. Never raises; never leaks internals."""
        handlers = {
            "lookup_feature": self.lookup_feature,
            "search_data_dictionary": self.search_data_dictionary,
            "get_shap_ranking": self.get_shap_ranking,
            "get_feature_shap_detail": self.get_feature_shap_detail,
            "get_ablation_result": self.get_ablation_result,
            "get_feature_coverage": self.get_feature_coverage,
            "get_feature_target_association":
                self.get_feature_target_association,
            "get_correlated_features": self.get_correlated_features,
        }
        fn = handlers.get(name)
        if fn is None:
            self._record(name, arguments or {}, False, "unknown_tool")
            return {"message": f"There is no tool called '{name}'. Available "
                               f"tools: {', '.join(sorted(handlers))}."}
        args = arguments or {}
        if not isinstance(args, dict):
            self._record(name, args, False, "bad_arguments")
            return {"message": "Tool arguments must be supplied as an object."}
        allowed = _SCHEMA_ARGS[name]
        unexpected = [k for k in args if k not in allowed]
        if unexpected:
            self._record(name, args, False, "unexpected_argument")
            return {"message": f"'{name}' does not accept "
                               f"{', '.join(sorted(unexpected))}. It accepts: "
                               f"{', '.join(allowed)}."}
        try:
            result = fn(**args)
        except TypeError:
            self._record(name, args, False, "bad_arguments")
            return {"message": f"'{name}' was called with the wrong arguments. "
                               f"It accepts: {', '.join(allowed)}."}
        except Exception:
            # Deliberately opaque: no traceback, no path, no module name.
            self._record(name, args, False, "failed")
            return {"message": f"'{name}' could not be completed."}
        self._record(name, args, True, self._outcome(name, result))
        return result



# The published schemas, sent to the model exactly as stored.
TOOL_SCHEMAS = json.loads(
    (Path(__file__).resolve().parent / "data" / "tool_schemas.json")
    .read_text(encoding="utf-8"))

_SCHEMA_ARGS = {
    s["name"]: tuple(s["input_schema"]["properties"].keys())
    for s in TOOL_SCHEMAS
}
