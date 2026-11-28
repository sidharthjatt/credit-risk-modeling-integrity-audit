"""Export the static data the site in docs/ reads. No network, no API key.

Writes, under docs/data/:
  bundle.json         provenance, what was stripped and why, the file list
  runs/index.json     the facts for each of the 12 real runs
  runs/<label>.json   one replayable run, each tool result joined to its call
  scoring.json        the answer key's sets and every flag from every scored
                      run, with the scorer's own verdict
  tools/              the tables the eight tools read, for the browser port

scoring.json needs data/processed/X_test.parquet, which is not committed,
so the bundle records the commit and the hash of every file it was built
from.

    python -m scripts.export_site
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import re
import subprocess
import sys
import tempfile
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import agent.answer_key as ak  # noqa: E402
import agent.evaluate as ev  # noqa: E402
from agent.agent import (ANSWER_END, ANSWER_START, CONFIDENCE_VALUES,  # noqa: E402
                         FIELD_ORDER, NO_FINDINGS_MARKER, RECORD_SEPARATOR,
                         VERBATIM_DELIMITER, build_system_prompt)
from agent.dictionary import FEATURE_DOCS  # noqa: E402
from agent.tools import TOOL_SCHEMAS, ToolLayer  # noqa: E402

RUNS_DIR = ROOT / "outputs" / "agent_runs"
LEDGER = ROOT / "outputs" / "ledger" / "spend.jsonl"
OUT = ROOT / "docs" / "data"
TOOLS_OUT = OUT / "tools"

SCORING_SOURCES = [
    "outputs/leakage_drop_log.txt",
    "agent/data/dictionary.json",
    "agent/answer_key.py",
    "agent/evaluate.py",
    "agent/agent.py",
    "outputs/models/best_params_canary.json",
    "data/processed/X_test.parquet",
]

VARIANTS = {
    "layer1": ROOT / "outputs" / "agent_cache",
    "canary": ROOT / "outputs" / "agent_cache_canary",
}
TABLES = {
    "shap_global": ("shap_global.csv", "get_shap_ranking"),
    "ablation": ("ablation_cache.csv", "get_ablation_result"),
    "coverage": ("coverage_profile.csv", "get_feature_coverage"),
    "univariate": ("univariate_assoc.csv", "get_feature_target_association"),
    "correlations": ("correlation_topk.csv", "get_correlated_features"),
}
SOURCE_PATHS = ["agent/data/dictionary.json", "agent/tools.py",
                "outputs/agent_cache", "outputs/agent_cache_canary"]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                          text=True, check=True).stdout.strip()


def _label(directory: Path) -> str:
    return directory.name.split("__")[-1]


def _write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False) + "\n")


def _canary(manifest: dict, results: list[str]) -> dict:
    if "canary" in manifest:
        return {"present": bool(manifest["canary"]),
                "established_by": "manifest field 'canary'",
                "column": next(iter(ak.CANARY)) if manifest["canary"] else None}
    counts = sorted({int(n) for s in results
                     for n in re.findall(r'"total_features"\s*:\s*(\d+)', s)})
    present = None
    if counts == [180]:
        present = False
    elif counts == [181]:
        present = True
    return {
        "present": present,
        "established_by": ("derived: this manifest has no 'canary' field, so "
                           "presence is read from the feature count the run's "
                           "own tool results report (180 without the canary, "
                           "181 with it)"),
        "feature_counts_seen_in_tool_results": counts,
        "column": next(iter(ak.CANARY)) if present else None,
    }


def _run_file(directory: Path, run11_turn_usage: list[dict] | None) -> tuple[dict, dict, int]:
    msgs = json.loads((directory / "messages.json").read_text())["messages"]
    results, errors = {}, {}
    for m in msgs:
        if isinstance(m["content"], list):
            for b in m["content"]:
                if b.get("type") == "tool_result":
                    c = b.get("content")
                    results[b["tool_use_id"]] = c if isinstance(c, str) else json.dumps(c)
                    errors[b["tool_use_id"]] = bool(b.get("is_error", False))

    stripped_bytes = 0
    messages, unexecuted = [], 0
    for i, m in enumerate(msgs):
        blocks = []
        content = m["content"]
        if isinstance(content, str):
            blocks.append({"type": "text", "text": content})
        else:
            for b in content:
                t = b.get("type")
                if t == "thinking":
                    stripped_bytes += len(b.get("signature", ""))
                    blocks.append({"type": "thinking",
                                   "summary": b.get("thinking", ""),
                                   "summary_empty": not (b.get("thinking") or "").strip()})
                elif t == "text":
                    blocks.append({"type": "text", "text": b.get("text", "")})
                elif t == "tool_use":
                    has = b["id"] in results
                    unexecuted += not has
                    blocks.append({"type": "tool_call", "id": b["id"],
                                   "tool": b["name"], "arguments": b["input"],
                                   "result": results.get(b["id"]),
                                   "result_is_error": errors.get(b["id"]) if has else None,
                                   "executed": has})
                elif t == "tool_result":
                    blocks.append({"type": "tool_result_ref",
                                   "tool_use_id": b["tool_use_id"]})
                else:
                    blocks.append({"type": t, "note": "block type not expanded by the export"})
        messages.append({"index": i, "role": m["role"], "blocks": blocks})

    manifest = json.loads((directory / "manifest.json").read_text())
    label = _label(directory)
    refusal = ev.refusal_reason(manifest)
    facts = {
        "label": label,
        "directory": directory.name,
        "model": manifest.get("model"),
        "started": manifest.get("timestamp"),
        "finished": manifest.get("finished"),
        "canary": _canary(manifest, list(results.values())),
        "tool_layer_version": manifest.get("tool_layer_version"),
        "dictionary_populated_field": manifest.get("dictionary_populated_field"),
        "coverage_scopes": manifest.get("coverage_scopes"),
        "retrieval": manifest.get("retrieval"),
        "prompt_caching": manifest.get("prompt_caching"),
        "limits": manifest.get("limits"),
        "max_tokens_per_turn": manifest.get("max_tokens_per_turn"),
        "termination": manifest.get("termination"),
        "last_stop_reason": manifest.get("last_stop_reason"),
        "scorer_accepted": refusal is None,
        "scorer_refusal_reason": refusal,
        "turns": manifest.get("turns"),
        "tool_calls": manifest.get("tool_calls"),
        "usage_totals": manifest.get("usage"),
        "system_prompt_chars": manifest.get("system_prompt_chars"),
        "fields_not_in_manifest": sorted(
            k for k in ("canary", "coverage_scopes", "retrieval", "prompt_caching")
            if k not in manifest),
    }
    run = {
        "label": label,
        "facts": facts,
        "final_answer_text": (directory / "final_answer.txt").read_text(),
        "tool_calls_without_results": unexecuted,
        "ends_on_role": msgs[-1]["role"] if msgs else None,
        "per_turn_usage": run11_turn_usage,
        "per_turn_usage_note": (
            "From the Layer 3 spend ledger, which recorded one line per request "
            "for this run." if run11_turn_usage is not None else
            "Not recorded for this run: its manifest holds usage totals only."),
        "messages": messages,
    }
    return run, facts, stripped_bytes


def export_bundle() -> int:
    if not (ROOT / "data" / "processed" / "X_test.parquet").exists():
        print("data/processed/X_test.parquet is missing. The answer key cannot "
              "be built, so nothing is exported.")
        return 2

    ledger_run11 = [json.loads(l) for l in LEDGER.read_text().splitlines()
                    if l.strip() and json.loads(l).get("label") == "run11-honest-cached"]
    run11_usage = [{"request": n, "completed_at": r["timestamp"], **r["usage"],
                    "cost_usd": r["cost_usd"]}
                   for n, r in enumerate(sorted(ledger_run11, key=lambda r: r["timestamp"]), start=1)]

    directories = sorted(d for d in RUNS_DIR.iterdir() if d.is_dir() and "__REAL__" in d.name)
    index, stripped_total, scoring_runs = [], 0, []
    unexecuted_by_run = {}
    for d in directories:
        label = _label(d)
        run, facts, stripped = _run_file(d, run11_usage if label == "run11-honest-cached" else None)
        stripped_total += stripped
        unexecuted_by_run[label] = {"tool_calls_without_results": run["tool_calls_without_results"],
                                    "ends_on_role": run["ends_on_role"]}
        _write(OUT / "runs" / f"{label}.json", run)
        index.append(facts)

        with redirect_stdout(io.StringIO()):
            result = ev.evaluate(d, quiet=True)
        if result is None:
            scoring_runs.append({"label": label, "scored": False,
                                 "reason": facts["scorer_refusal_reason"],
                                 "flags": []})
            continue
        score, parsed = result["score"], result["parsed"]
        tp, fp = set(score["true_positives"]), set(score["false_positives"])
        oos = set(score.get("out_of_scope_flagged", []))
        hard = set(score.get("hard_negatives_flagged", []))
        derivs = {x["flag"]: x for x in score["derivative_resolutions"]}
        flags = []
        for rec in parsed.records:
            name = rec["FLAG"]
            if name in tp:
                verdict = "true_positive"
            elif name in fp:
                verdict = "false_positive"
            elif name in oos:
                verdict = "out_of_scope"
            else:
                verdict = "not_classified_by_scorer"
            flags.append({"flag": name, "reason": rec.get("REASON"),
                          "evidence": rec.get("EVIDENCE"),
                          "confidence": rec.get("CONFIDENCE"),
                          "verdict": verdict,
                          "hard_negative": name in hard,
                          "scored_as_parent": derivs.get(name)})
        scoring_runs.append({"label": label, "scored": True,
                             "parse_warnings": list(parsed.warnings),
                             "score": score, "flags": flags})

    _write(OUT / "runs" / "index.json", {"runs": index})

    scoring = {
        "true_positives": [{"column": c} for c in ak.TRUE_POSITIVES],
        "out_of_scope": ak.OUT_OF_SCOPE,
        "hard_negatives": ak.HARD_NEGATIVES,
        "canary": ak.CANARY,
        "counts": {"true_positives": len(ak.TRUE_POSITIVES),
                   "out_of_scope": len(ak.OUT_OF_SCOPE),
                   "hard_negatives": len(ak.HARD_NEGATIVES)},
        # The two rules that let a flag be scored as the column it derives
        # from, so a browser port can resolve a flag the same way the Python
        # scorer does rather than guessing at the naming conventions. They
        # are read off the private names because making them public would
        # change answer_key.py, whose hash this bundle publishes, for a
        # rename that alters no behaviour.
        "derivative_rules": {
            "was_missing_suffix": ak._WAS_MISSING_SUFFIX,
            "one_hot_families": sorted(ak._ONE_HOT_FAMILIES),
            "note": ("A flag not itself in one of the three lists is scored "
                     "as its parent where it has one and the parent is "
                     "listed: NAME_was_missing resolves to NAME, and "
                     "FAMILY_value resolves to FAMILY for the families "
                     "above. Resolution never adds a column to a list."),
        },
        "runs": scoring_runs,
        "notes": [
            ("Each run's score is the scorer's own output, unchanged. Its "
             "score.canary block is per-run: 'applicable' is true only where "
             "the planted column was in that run's data. Where it is false "
             "nothing was planted, 'planted' and 'missed' are empty, and "
             "'detected' is null, because a run cannot miss a canary it was "
             "never given. 'detected' is false only where the canary was "
             "present and was not flagged. Whether the canary was present is "
             "also recorded in runs/index.json, under canary.present."),
            ("A flag's verdict is read from the scorer's lists: true_positives, "
             "false_positives and out_of_scope_flagged. hard_negative is true "
             "when the flag is in hard_negatives_flagged. scored_as_parent is "
             "the scorer's derivative_resolutions entry for that flag, or null."),
        ],
    }
    _write(OUT / "scoring.json", scoring)

    dirty = _git("status", "--porcelain", "--", "agent", "outputs/agent_runs",
                 "outputs/leakage_drop_log.txt", "outputs/models",
                 "outputs/ledger").splitlines()
    bundle = {
        "exported_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "exported_from_commit": _git("rev-parse", "HEAD"),
        "uncommitted_changes_in_source_paths": dirty,
        "export_script_sha256": _sha256(Path(__file__)),
        "scoring_sources_sha256": {p: _sha256(ROOT / p) for p in SCORING_SOURCES},
        "scoring_note": (
            "scoring.json was produced once, from local data. agent/answer_key.py "
            "reads column names from data/processed/X_test.parquet, which is not "
            "committed, so it cannot be recomputed from a fresh clone. The hashes "
            "above identify every file it was built from."),
        "stripped": {
            "fields": ["thinking[].signature"],
            "bytes_removed": stripped_total,
            "why": ("Opaque encoded blobs the API returns with each thinking "
                    "block, used when a conversation is continued on the same "
                    "model. A reader cannot use them. They were 43.6% of the "
                    "bytes of the runs' messages.json files."),
        },
        "reasoning_note": (
            "Thinking blocks hold summaries, not raw reasoning: the runner asked "
            "for summarised display (agent/llm.py, THINKING). In firstlight and "
            "run1 every thinking summary is empty in the record."),
        "cannot_carry": [
            {"what": "the system prompt text",
             "why": ("Manifests store only its length (system_prompt_chars). "
                     "Re-rendering it from the code at each run's commit would be "
                     "a reconstruction, not the record.")},
            {"what": "per-turn token usage for every run except run11-honest-cached",
             "why": ("Manifests hold totals only. The Layer 3 ledger recorded "
                     "run11's requests one by one, so only that run carries it.")},
            {"what": "tool results for calls in the final turn of stopped runs",
             "why": ("The run was stopped before those calls executed, so no "
                     "result exists."),
             "by_run": {k: v for k, v in unexecuted_by_run.items()
                        if v["tool_calls_without_results"]}},
            {"what": "a final answer turn for run9-honest-nopop",
             "why": ("It hit the turn limit after its last tool results were "
                     "returned, so no assistant turn follows them."),
             "ends_on_role": unexecuted_by_run.get("run9-honest-nopop", {}).get("ends_on_role")},
        ],
    }
    # A directory scan, so it lists everything under docs/data.
    files = sorted(p for p in OUT.rglob("*.json") if p.name != "bundle.json")
    bundle["files"] = [str(p.relative_to(OUT)) for p in files] + ["bundle.json"]
    _write(OUT / "bundle.json", bundle)

    total = sum(p.stat().st_size for p in OUT.rglob("*.json"))
    zipped = sum(len(gzip.compress(p.read_bytes(), 9)) for p in OUT.rglob("*.json"))
    print(f"wrote {len(list(OUT.rglob('*.json')))} files under {OUT.relative_to(ROOT)}; "
          f"{total:,} bytes, {zipped:,} bytes gzipped per file; "
          f"{stripped_total:,} signature bytes stripped")
    return 0



def _records(csv_path: Path) -> list[dict]:
    """A CSV as JSON records, with pandas' NaN turned into a real null.

    json.dumps writes NaN as the bare token NaN, which no JSON parser
    accepts. allow_nan=False in _write turns a missed one into an error
    rather than a file the browser cannot read.
    """
    df = pd.read_csv(csv_path)
    return [
        {k: (None if pd.isna(v) else v.item() if hasattr(v, "item") else v)
         for k, v in row.items()}
        for row in df.to_dict(orient="records")
    ]


def _shap_detail(cache_dir: Path) -> dict:
    """Every feature's SHAP summary, as the tool itself returns it."""
    tools = ToolLayer(cache_dir=cache_dir)
    ranking = tools.get_shap_ranking(top_n=10 ** 6)
    if "ranking" not in ranking:
        raise SystemExit(f"No SHAP ranking under {cache_dir}; nothing to export.")

    detail = {}
    for row in ranking["ranking"]:
        feature = row["feature"]
        result = tools.get_feature_shap_detail(feature)
        if not result.get("found"):
            raise SystemExit(
                f"{feature} is in the ranking but has no SHAP detail. "
                f"The two artefacts disagree; stopping rather than "
                f"exporting a gap.")
        result.pop("found", None)
        result.pop("feature", None)
        detail[feature] = result
    return detail


def _prompt_template() -> dict:
    """The system prompt as a template, not as one rendered instance.

    prompts.py takes the ceilings as arguments so the prompt can never
    state a limit different from the one being enforced. Exporting a
    rendered prompt would throw that away and pin one pair of ceilings
    into the data. So it is rendered once with sentinel values, each of
    which is checked to appear exactly once, and they are swapped for
    placeholders the caller fills at run time.
    """
    sentinels = {
        "max_turns": (424241, "{max_turns}"),
        "max_tool_calls": (424242, "{max_tool_calls}"),
        "n_features": (424243, "{n_features}"),
    }
    # The two AUCs are read from a tuning record and rendered to four
    # places, so they need a sentinel record rather than a sentinel
    # argument.
    sentinel_record = {"test_roc_auc": 0.4241, "val_roc_auc": 0.4242}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump(sentinel_record, fh)
        record = Path(fh.name)
    try:
        text = build_system_prompt(
            max_turns=sentinels["max_turns"][0],
            max_tool_calls=sentinels["max_tool_calls"][0],
            n_features=sentinels["n_features"][0],
            tuning_record=record,
        )
    finally:
        record.unlink()

    sentinels["test_roc_auc"] = ("0.4241", "{test_roc_auc}")
    sentinels["val_roc_auc"] = ("0.4242", "{val_roc_auc}")

    for field, (value, placeholder) in sentinels.items():
        found = text.count(str(value))
        if found != 1:
            raise SystemExit(
                f"Sentinel for {field} appears {found} times in the rendered "
                f"prompt; expected exactly once. The prompt has changed shape "
                f"and the template cannot be built safely.")
        text = text.replace(str(value), placeholder)

    figures = {}
    for variant, name in (("layer1", "best_params.json"),
                          ("canary", "best_params_canary.json")):
        path = ROOT / "outputs" / "models" / name
        if not path.is_file():
            raise SystemExit(f"Missing tuning record: {path}")
        rec = json.loads(path.read_text())
        figures[variant] = {
            "test_roc_auc": float(rec["test_roc_auc"]),
            "val_roc_auc": float(rec["val_roc_auc"]),
        }

    # The figures are rendered to four places in the prompt, so the
    # already-formatted strings ship alongside the raw values and the
    # caller never has to reimplement the formatting.
    for variant in figures:
        figures[variant]["test_roc_auc_text"] = f"{figures[variant]['test_roc_auc']:.4f}"
        figures[variant]["val_roc_auc_text"] = f"{figures[variant]['val_roc_auc']:.4f}"

    return {
        "template": text,
        "placeholders": ["{max_turns}", "{max_tool_calls}", "{n_features}",
                         "{test_roc_auc}", "{val_roc_auc}"],
        "figures_by_variant": figures,
        "note": "Rendered from agent/prompts.py with sentinel ceilings, then "
                "the sentinels swapped for placeholders. Fill all five before "
                "sending; the ceilings in the prompt must match the ones the "
                "loop enforces.",
        # The answer format as data, so a browser parser uses the same strings.
        "answer_format": {
            "start": ANSWER_START,
            "end": ANSWER_END,
            "record_separator": RECORD_SEPARATOR,
            "no_findings_marker": NO_FINDINGS_MARKER,
            "field_order": list(FIELD_ORDER),
            "confidence_values": list(CONFIDENCE_VALUES),
            # Written by the runner ahead of the model's own text. A run
            # made in a browser has no runner and no header, so a parser
            # there will never see it; it is exported because the recorded
            # final answers do carry it.
            "verbatim_delimiter": VERBATIM_DELIMITER,
        },
    }


def export_tools() -> None:
    if not FEATURE_DOCS:
        raise SystemExit("The data dictionary is empty; nothing to export.")

    for name, path in VARIANTS.items():
        if not path.is_dir():
            raise SystemExit(f"Cache for variant '{name}' is missing: {path}")

    _write(TOOLS_OUT / "dictionary.json",
           [{"feature": f, **entry} for f, entry in FEATURE_DOCS.items()])
    _write(TOOLS_OUT / "system_prompt.json", _prompt_template())
    # Exported rather than transcribed: the descriptions interpolate
    # constants from tools.py, and a hand-copy would drift from them
    # silently the first time one changed.
    _write(TOOLS_OUT / "tool_schemas.json", TOOL_SCHEMAS)

    per_variant = {}
    for variant, cache_dir in VARIANTS.items():
        for stem, (filename, _tool) in TABLES.items():
            csv_path = cache_dir / filename
            if not csv_path.is_file():
                raise SystemExit(f"Missing artefact: {csv_path}")
            _write(TOOLS_OUT / variant / f"{stem}.json", _records(csv_path))

        detail = _shap_detail(cache_dir)
        _write(TOOLS_OUT / variant / "shap_detail.json", detail)
        per_variant[variant] = len(detail)

    files = sorted(p for p in TOOLS_OUT.rglob("*.json") if p.name != "manifest.json")
    manifest = {
        "exported_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "exported_from_commit": _git("rev-parse", "HEAD"),
        "uncommitted_changes_in_source_paths": [
            line for line in _git("status", "--porcelain", "--", *SOURCE_PATHS).splitlines()
            if line
        ],
        "export_script_sha256": _sha256(Path(__file__)),
        "source_sha256": {
            p: _sha256(ROOT / p) for p in SOURCE_PATHS if (ROOT / p).is_file()
        } | {
            f"{v}/{fn}": _sha256(d / fn)
            for v, d in VARIANTS.items() for fn, _ in TABLES.values()
        },
        "variants": {
            "layer1": {"cache": "outputs/agent_cache",
                       "features": per_variant["layer1"],
                       "canary": None},
            "canary": {"cache": "outputs/agent_cache_canary",
                       "features": per_variant["canary"],
                       "canary": "recoveries"},
        },
        "dictionary_entries": len(FEATURE_DOCS),
        "tool_schemas_note":
            "tool_schemas.json is agent.tools.TOOL_SCHEMAS exported verbatim, "
            "so the definitions the browser sends are the ones the recorded "
            "runs sent.",
        "system_prompt_note":
            "system_prompt.json carries the prompt as a template with five "
            "placeholders, not as a rendered instance, so the ceilings it "
            "states are always the ceilings the caller is enforcing.",
        "tool_sources": {tool: f"<variant>/{stem}.json"
                         for stem, (_f, tool) in TABLES.items()}
                        | {"get_feature_shap_detail": "<variant>/shap_detail.json",
                           "lookup_feature": "dictionary.json",
                           "search_data_dictionary": "dictionary.json"},
        "shap_detail_note":
            "Computed once by calling ToolLayer.get_feature_shap_detail over "
            "shap_values.parquet (30 MB, not shipped). The values are the "
            "tool's own output, unchanged.",
        "retrieval_note":
            "search_data_dictionary has two tiers. Tier 1, substring over "
            "column names, is carried in full. Tier 2 is semantic retrieval "
            "over description embeddings (pgvector, bge-small-en-v1.5) and is "
            "not carried: no embeddings and no model are exported. A browser "
            "port serves the substring-over-descriptions fallback that "
            "agent/data_dictionary.py already defines, so its retrieval "
            "differs from the recorded runs.",
        "switches_note":
            "include_populated and include_vintage_scopes are not applied "
            "here. The dictionary ships with its `populated` field and "
            "coverage ships all six scopes; a caller drops them at serve time.",
        "files": [str(p.relative_to(TOOLS_OUT)) for p in files],
    }
    _write(TOOLS_OUT / "manifest.json", manifest)

    print(f"{'file':44} {'bytes':>10} {'gzipped':>9}")
    print("-" * 65)
    raw = gz = 0
    for path in sorted(TOOLS_OUT.rglob("*.json")):
        data = path.read_bytes()
        z = len(gzip.compress(data, 9))
        raw += len(data)
        gz += z
        print(f"{str(path.relative_to(TOOLS_OUT)):44} {len(data):>10,} {z:>9,}")
    print("-" * 65)
    print(f"{'TOTAL':44} {raw:>10,} {gz:>9,}")



def main() -> int:
    if not (ROOT / "data" / "processed" / "X_test.parquet").exists():
        print("data/processed/X_test.parquet is missing, so nothing is exported.")
        return 2
    export_tools()
    return export_bundle()


if __name__ == "__main__":
    sys.exit(main())
