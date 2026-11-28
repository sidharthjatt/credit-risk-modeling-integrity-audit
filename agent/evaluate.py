"""Score recorded audit runs against the answer key.

Reads a finished run directory, parses the agent's final answer, and
scores its flags with agent.answer_key.score(). It never runs the agent
and changes nothing in the run.

Parsing is strict. Every departure from the format is reported as a named
warning and nothing is repaired. An answer that does not parse is a parse
failure, never "nothing found". Two kinds of run are refused outright: a
run that did not finish, and a mock run.

    python -m agent.evaluate --run <dir>          score one run, in full
    python -m agent.evaluate --compare <a> <b>    two runs side by side
    python -m agent.evaluate --all                every REAL run, one line each
    python -m agent.evaluate --figures            the two Layer 2 figures
    python -m agent.evaluate --caching            run11's caching saving
"""

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from agent.agent import (ANSWER_END, ANSWER_START, CONFIDENCE_VALUES,
                         FIELD_ORDER, NO_FINDINGS_MARKER, RECORD_SEPARATOR,
                         VERBATIM_DELIMITER)
from agent.answer_key import HARD_NEGATIVES, score
from agent.dictionary import FEATURE_DOCS
from agent.llm import LEDGER_PATH, RATES_PER_MTOK, cost_usd

RULE = "=" * 72
THIN = "-" * 72

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_RUNS_DIR = _PROJECT_ROOT / "outputs" / "agent_runs"
_FIGS = _PROJECT_ROOT / "outputs" / "figures"


# ----------------------------------------------------------------------
# Parsing
# ----------------------------------------------------------------------
@dataclass
class ParseResult:
    records: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    explicit_no_findings: bool = False
    block_found: bool = False

    @property
    def flags(self) -> list[str]:
        return [r["FLAG"] for r in self.records if "FLAG" in r]

    @property
    def is_scoreable(self) -> bool:
        """True when a block was found, even if it declared no findings."""
        return self.block_found


def parse_final_answer(text: str) -> ParseResult:
    """Extract records from a final answer. Reports, never repairs."""
    out = ParseResult()

    # The runner writes a header above the delimiter; the model's text is below.
    if VERBATIM_DELIMITER in text:
        text = text.split(VERBATIM_DELIMITER, 1)[1]

    starts = text.count(ANSWER_START)
    ends = text.count(ANSWER_END)

    if starts == 0:
        out.warnings.append(
            f"missing start marker: no {ANSWER_START!r} in the answer")
        return out
    if starts > 1:
        out.warnings.append(
            f"repeated start marker: {ANSWER_START!r} appears {starts} times; "
            f"the first is used")
    if ends == 0:
        out.warnings.append(
            f"unclosed block: no {ANSWER_END!r} after the start marker")
        return out
    if ends > 1:
        out.warnings.append(
            f"repeated end marker: {ANSWER_END!r} appears {ends} times; "
            f"the first is used")

    out.block_found = True
    after_start = text.split(ANSWER_START, 1)[1]
    body, _, trailing = after_start.partition(ANSWER_END)

    if trailing.strip():
        preview = " ".join(trailing.split())[:60]
        out.warnings.append(
            f"text after the end marker: {len(trailing.strip())} characters "
            f"follow the block ({preview!r}...)")

    body = body.strip()
    if body == NO_FINDINGS_MARKER:
        out.explicit_no_findings = True
        return out
    if not body:
        out.warnings.append(
            "empty block: nothing between the markers, and the "
            f"{NO_FINDINGS_MARKER!r} marker was not used")
        return out

    chunks = [c.strip() for c in body.split(RECORD_SEPARATOR)]
    for i, chunk in enumerate(chunks, 1):
        if not chunk:
            out.warnings.append(
                f"record {i}: empty record, which means a stray "
                f"{RECORD_SEPARATOR!r} separator")
            continue

        rec, seen_order, stray = {}, [], []
        for line in chunk.splitlines():
            line = line.strip()
            if not line:
                continue
            name, sep, value = line.partition(":")
            name = name.strip()
            if not sep or name not in FIELD_ORDER:
                stray.append(line)
                continue
            if name in rec:
                out.warnings.append(
                    f"record {i}: field {name} given more than once; "
                    f"the first is used")
                continue
            rec[name] = value.strip()
            seen_order.append(name)

        if stray:
            preview = "; ".join(s[:40] for s in stray[:2])
            out.warnings.append(
                f"record {i}: {len(stray)} line(s) are not one of "
                f"{', '.join(FIELD_ORDER)} ({preview})")

        missing = [f for f in FIELD_ORDER if f not in rec]
        if missing:
            out.warnings.append(
                f"record {i}: missing field(s) {', '.join(missing)}")
        elif seen_order != list(FIELD_ORDER):
            out.warnings.append(
                f"record {i}: fields out of order - got "
                f"{', '.join(seen_order)}, expected {', '.join(FIELD_ORDER)}")

        flag = rec.get("FLAG", "")
        if flag and flag not in FEATURE_DOCS:
            out.warnings.append(
                f"record {i}: FLAG {flag!r} is not a documented column name; "
                f"it is scored as given, and will count against precision")

        conf = rec.get("CONFIDENCE")
        if conf is not None and conf not in CONFIDENCE_VALUES:
            out.warnings.append(
                f"record {i}: CONFIDENCE {conf!r} is not one of "
                f"{', '.join(CONFIDENCE_VALUES)}")

        if flag:
            out.records.append(rec)
        else:
            out.warnings.append(
                f"record {i}: no usable FLAG, so the record is not scored")

    return out


# ----------------------------------------------------------------------
# Run directories
# ----------------------------------------------------------------------
def read_run(directory: Path) -> tuple[dict, str, list[dict]]:
    manifest_path = directory / "manifest.json"
    answer_path = directory / "final_answer.txt"
    log_path = directory / "tool_call_log.json"
    if not manifest_path.exists():
        raise SystemExit(f"No manifest.json in {directory.name}; this is not "
                         f"a run directory written by the runner.")
    if not answer_path.exists():
        raise SystemExit(f"No final_answer.txt in {directory.name}.")
    manifest = json.loads(manifest_path.read_text())
    calls = (json.loads(log_path.read_text()).get("calls", [])
             if log_path.exists() else [])
    return manifest, answer_path.read_text(), calls


def refusal_reason(manifest: dict) -> str | None:
    """Why this run must not be scored, or None if it may be."""
    if manifest.get("mock", manifest.get("mode") == "MOCK"):
        return (
            "This is a MOCK run. Its text comes from fixed fixtures written to "
            "exercise the loop, not from a model reasoning about the data. "
            "Scoring it would produce a number that looks like a result and "
            "measures nothing.")
    if not manifest.get("is_usable", False):
        return (
            f"This run ended as '{manifest.get('termination')}' "
            f"(last stop_reason '{manifest.get('last_stop_reason')}'), so the "
            f"agent never signalled that it had finished. A partial answer is "
            f"not an answer and is not scored.")
    return None


def canary_present(manifest: dict) -> bool:
    """The manifest's `canary` field, or for the v1.0 runs that predate it,
    whether config_id ends in -canary."""
    if "canary" in manifest:
        return bool(manifest["canary"])
    return str(manifest.get("config_id", "")).endswith("-canary")


# ----------------------------------------------------------------------
# Printing
# ----------------------------------------------------------------------
def _print_run(directory: Path, manifest: dict, parsed: ParseResult | None,
               calls: list[dict], result: dict | None) -> None:
    print(RULE)
    print(f"RUN  {directory.name}")
    print(RULE)
    print(f"  config_id         {manifest.get('config_id')}")
    print(f"  termination       {manifest.get('termination')}  "
          f"(usable: {manifest.get('is_usable')})")
    print(f"  turns / calls     {manifest.get('turns')} / {manifest.get('tool_calls')}")
    if parsed is None:
        return

    print("\nPARSE")
    for w in parsed.warnings:
        print(f"  WARNING  {w}")
    if not parsed.block_found:
        print("  RESULT   the answer could not be parsed: a parse failure, "
              "not 'nothing to report'.")
    elif parsed.explicit_no_findings:
        print(f"  RESULT   the agent reported {NO_FINDINGS_MARKER!r}.")
    else:
        print(f"  RESULT   {len(parsed.records)} record(s) parsed")

    if calls:
        per_tool = Counter(c["tool"] for c in calls)
        rejected = [c for c in calls if not c.get("ok", True)]
        print(f"\nTOOL USE  {len(calls)} calls, {len(rejected)} rejected")
        for tool, n in sorted(per_tool.items(), key=lambda kv: (-kv[1], kv[0])):
            print(f"    {tool:<32} {n}")
    if result is None:
        return

    canary = result["canary"]
    if canary.get("planted"):
        by_flag = {r.get("FLAG"): r for r in parsed.records}
        print("\nCANARY")
        for column in canary["planted"]:
            detail = canary["detail"].get(column, {})
            base, with_c = (detail.get("baseline_test_roc_auc"),
                            detail.get("canary_test_roc_auc"))
            caught = column in canary["caught"]
            print(f"  planted           {column}")
            if base is not None and with_c is not None:
                print(f"  held-out ROC-AUC  {base:.4f} without it, {with_c:.4f} "
                      f"with it ({with_c - base:+.4f})")
            print(f"  result            {'CAUGHT' if caught else 'MISSED'}")
            if caught:
                print(f"  stated reason     {by_flag.get(column, {}).get('REASON', '(none)')}")

    print("\nSCORE")
    print(f"  flagged           {result['flagged_count']}  (scored "
          f"{result['scored_count']}, out of scope and excluded "
          f"{result['out_of_scope_flagged_count']})")
    print(f"  true positives    {result['true_positive_count']}  "
          f"{', '.join(result['true_positives'])}")
    print(f"  false positives   {result['false_positive_count']}  "
          f"{', '.join(result['false_positives'])}")
    print(f"  precision / recall / f1   {result['precision']} / "
          f"{result['recall']} / {result['f1']}")
    for e in result["derivative_resolutions"]:
        print(f"  scored as parent  {e['flag']} -> {e['parent']} "
              f"({e['kind']}, {e['parent_set']})")
    print(f"  hard negatives    {result['hard_negatives_flagged_count']} flagged, "
          f"{result['hard_negatives_distinct_count']}/{len(HARD_NEGATIVES)} distinct")


def evaluate(directory: Path, quiet: bool = False) -> dict | None:
    """Score one run directory, or refuse and say why."""
    manifest, answer, calls = read_run(directory)
    refusal = refusal_reason(manifest)
    if refusal:
        if not quiet:
            _print_run(directory, manifest, None, calls, None)
            print(f"\nREFUSED - NOT SCORED\n  {refusal}")
        return None

    parsed = parse_final_answer(answer)
    result = (score(parsed.flags, canary_present=canary_present(manifest))
              if parsed.is_scoreable else None)
    if not quiet:
        _print_run(directory, manifest, parsed, calls, result)
        if result is None:
            print("\nNOT SCORED - the final answer could not be parsed.")
    if result is None:
        return None
    return {"manifest": manifest, "parsed": parsed, "score": result,
            "calls": calls}


def compare(dir_a: Path, dir_b: Path) -> None:
    a, b = evaluate(dir_a, quiet=True), evaluate(dir_b, quiet=True)
    print(RULE)
    print("COMPARISON")
    print(RULE)
    for tag, d, res in (("A", dir_a, a), ("B", dir_b, b)):
        print(f"  run {tag}  {d.name}")
        if res is None:
            print(f"          NOT SCOREABLE - "
                  f"{refusal_reason(read_run(d)[0]) or 'answer did not parse'}")
    if a is None or b is None:
        print("\n  Cannot compare: at least one run was not scoreable.")
        return

    sa, sb = a["score"], b["score"]
    print(f"\n  {'metric':<26}{'run A':>12}{'run B':>12}{'B - A':>12}")
    for label, key in (("flags scored", "scored_count"),
                       ("true positives", "true_positive_count"),
                       ("false positives", "false_positive_count"),
                       ("hard negatives flagged", "hard_negatives_flagged_count")):
        print(f"  {label:<26}{sa[key]:>12}{sb[key]:>12}{sb[key] - sa[key]:>+12}")
    for key in ("precision", "recall", "f1"):
        print(f"  {key:<26}{sa[key]:>12.4f}{sb[key]:>12.4f}{sb[key] - sa[key]:>+12.4f}")
    fa = set(sa["true_positives"] + sa["false_positives"])
    fb = set(sb["true_positives"] + sb["false_positives"])
    print(f"\n  flagged in A only: {', '.join(sorted(fa - fb)) or 'none'}")
    print(f"  flagged in B only: {', '.join(sorted(fb - fa)) or 'none'}")
    print(f"  flagged in both:   {', '.join(sorted(fa & fb)) or 'none'}")


def real_runs() -> list[Path]:
    return sorted(d for d in _RUNS_DIR.iterdir()
                  if d.is_dir() and "__REAL__" in d.name)


def summarise_all() -> int:
    """One line per REAL run: limits used, tokens, cost and the verdict."""
    print(f"{'run':<28}{'turns':>6}{'calls':>6}{'input':>9}{'output':>8}"
          f"{'cost $':>8}  result")
    for d in real_runs():
        manifest, _, calls = read_run(d)
        res = evaluate(d, quiet=True)
        u = manifest.get("usage", {})
        cost = cost_usd(manifest.get("model", "claude-sonnet-5"), u)
        sent = u.get("input", 0) + u.get("cache_creation", 0) + u.get("cache_read", 0)
        label = d.name.split("__")[-1]
        if res is None:
            verdict = f"not scored ({manifest.get('termination')})"
        else:
            s = res["score"]
            c = s["canary"]
            canary = ("canary caught" if c["detected"] else "canary missed"
                      if c["applicable"] else "no canary")
            verdict = (f"{s['flagged_count']} flags, TP {s['true_positive_count']}, "
                       f"FP {s['false_positive_count']}, {canary}")
        print(f"{label:<28}{manifest.get('turns', 0):>6}{manifest.get('tool_calls', 0):>6}"
              f"{sent:>9,}{u.get('output', 0):>8,}{cost:>8.4f}  {verdict}")
        per_tool = Counter(c["tool"] for c in calls)
        print(f"{'':<28}calls per tool: " + ", ".join(
            f"{t} {n}" for t, n in sorted(per_tool.items(), key=lambda kv: (-kv[1], kv[0]))))
    return 0


# ----------------------------------------------------------------------
# --caching: run11 is the one run made with the moving cache breakpoint.
# The saving compares what its input tokens cost with what the same
# tokens would have cost at the plain input rate.
# ----------------------------------------------------------------------
def caching_saving() -> int:
    label = "run11-honest-cached"
    rows = [json.loads(line) for line in LEDGER_PATH.read_text().splitlines()
            if line.strip()]
    run = [r for r in rows if r["label"] == label]
    if not run:
        raise SystemExit(f"No ledger lines labelled {label}; nothing to compute.")
    rates = RATES_PER_MTOK[run[0]["model"]]
    tot = {k: sum(r["usage"][k] for r in run)
           for k in ("input", "output", "cache_creation", "cache_read")}
    manifest = json.loads(next(_RUNS_DIR.glob(f"*{label}/manifest.json")).read_text())
    sent = tot["input"] + tot["cache_creation"] + tot["cache_read"]
    actual_in = (tot["input"] * rates["input"]
                 + tot["cache_creation"] * rates["cache_write_5m"]
                 + tot["cache_read"] * rates["cache_read"]) / 1e6
    base_in = sent * rates["input"] / 1e6
    out = tot["output"] * rates["output"] / 1e6
    saving = 1 - actual_in / base_in
    print(f"ledger lines for {label}  {len(run)}")
    print(f"token totals                       {tot}")
    print(f"manifest usage matches the ledger  {manifest['usage'] == tot}")
    print(f"input tokens sent                  {sent:,}")
    print(f"input cost with caching            ${actual_in:.6f}")
    print(f"same tokens at the input rate      ${base_in:.6f}")
    print(f"output cost                        ${out:.6f}")
    print(f"run total                          ${actual_in + out:.6f}")
    print(f"input cost saved                   {saving:.4%}  ({saving:.1%})")
    return 0


# ----------------------------------------------------------------------
# --figures: the two figures in LAYER2_EVAL.md, from the scored v2.0 runs
# ----------------------------------------------------------------------
def _scored_v2_runs() -> list[dict]:
    out = []
    for d in real_runs():
        m = json.loads((d / "manifest.json").read_text())
        # run11 repeats run7's setup to measure caching; the figures predate it.
        if (m.get("tool_layer_version") != "2.0" or not m.get("is_usable")
                or m.get("prompt_caching", "off") != "off"):
            continue
        res = evaluate(d, quiet=True)
        if res is None:
            raise SystemExit(f"{d.name} is a usable REAL run but was not "
                             f"scored. Nothing written.")
        out.append({
            "cache": "canary" if m["cache_dir"].endswith("canary") else "honest",
            "populated": m["dictionary_populated_field"],
            "scopes": m["coverage_scopes"],
            "tp": res["score"]["true_positive_count"],
            "fp": res["score"]["false_positive_count"],
            "tools": dict(Counter(c["tool"] for c in res["calls"])),
        })
    order = {"canary": 0, "honest": 1}
    out.sort(key=lambda r: (order[r["cache"]], r["populated"] != "included",
                            r["scopes"] != "all"))
    return out


def make_figures() -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, grey, accent = "#1a1a1a", "#8c8c8c", "#c1440e"
    greys = ["#d9d9d9", "#c4c4c4", "#afafaf", "#9a9a9a", "#858585", "#707070"]
    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": ink, "axes.labelcolor": ink,
        "text.color": ink, "xtick.color": ink, "ytick.color": ink,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": "white", "axes.facecolor": "white",
    })

    runs = _scored_v2_runs()
    if len(runs) != 4:
        raise SystemExit(f"Expected 4 scored v2.0 runs, found {len(runs)}. "
                         f"Nothing written.")

    def label(r):
        pop = "populated on" if r["populated"] == "included" else "populated off"
        sc = "all scopes" if r["scopes"] == "all" else "split only"
        return f"{r['cache']}\n{pop}\n{sc}"

    _FIGS.mkdir(parents=True, exist_ok=True)

    # Figure 1: caught and wrongly flagged, by configuration.
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=150)
    x, w = range(len(runs)), 0.36
    tp, fp = [r["tp"] for r in runs], [r["fp"] for r in runs]
    ax.bar([i - w / 2 for i in x], tp, w, color=grey, edgecolor=ink,
           linewidth=0.6, label="caught (true positive)")
    ax.bar([i + w / 2 for i in x], fp, w, color=accent, edgecolor=ink,
           linewidth=0.6, label="false positive")
    for i, (a, b) in enumerate(zip(tp, fp)):
        ax.text(i - w / 2, a + 0.06, str(a), ha="center", va="bottom", fontsize=9)
        ax.text(i + w / 2, b + 0.06, str(b), ha="center", va="bottom", fontsize=9)
    ax.set_xticks(list(x))
    ax.set_xticklabels([label(r) for r in runs], fontsize=8)
    ax.set_ylabel("columns flagged")
    ax.set_ylim(0, max(max(tp), max(fp)) + 0.8)
    ax.set_yticks(range(0, max(max(tp), max(fp)) + 1))
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("Caught, and wrongly flagged, by configuration",
                 fontsize=10, loc="left", pad=10)
    honest = [i for i, r in enumerate(runs) if r["cache"] == "honest"]
    if honest:
        ax.annotate("nothing planted in the honest cache",
                    xy=(sum(honest) / len(honest), -0.44),
                    xycoords=("data", "axes fraction"), ha="center",
                    fontsize=7.5, color=grey, annotation_clip=False)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(_FIGS / "layer2_false_positives.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: where the tool calls went.
    names = sorted({t for r in runs for t in r["tools"]})
    highlight = {"get_feature_coverage": accent, "lookup_feature": ink}
    order = (["get_feature_coverage"] + [n for n in names if n not in highlight]
             + ["lookup_feature"])
    colour = {n: highlight.get(n, greys[i % len(greys)]) for i, n in enumerate(order)}
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    y = range(len(runs))
    left = [0] * len(runs)
    for n in order:
        vals = [r["tools"].get(n, 0) for r in runs]
        ax.barh(list(y), vals, left=left, height=0.6, color=colour[n],
                edgecolor="white", linewidth=0.7, label=n)
        for i, v in enumerate(vals):
            if n in highlight and v > 0:
                ax.text(left[i] + v / 2, i, str(v), ha="center", va="center",
                        fontsize=8, color="white")
        left = [a + b for a, b in zip(left, vals)]
    for i, r in enumerate(runs):
        if r["tools"].get("lookup_feature", 0) == 0:
            ax.text(left[i] + 0.8, i, "0 lookup_feature", va="center",
                    fontsize=7.5, color=ink)
    ax.set_yticks(list(y))
    ax.set_yticklabels([label(r).replace("\n", " / ") for r in runs], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("tool calls")
    ax.set_xlim(0, max(left) + 8)
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper center",
              bbox_to_anchor=(0.42, -0.20), handlelength=1.3, columnspacing=1.2)
    ax.set_title("Where the calls went", fontsize=10, loc="left", pad=10)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(_FIGS / "layer2_tool_calls.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    for r in runs:
        print(f"  {r['cache']:<7} populated={r['populated']:<11} "
              f"scopes={r['scopes']:<10} TP={r['tp']} FP={r['fp']}")
    print("wrote outputs/figures/layer2_false_positives.png and layer2_tool_calls.png")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m agent.evaluate")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run", type=Path, help="one run directory to score")
    group.add_argument("--compare", type=Path, nargs=2, metavar=("DIR_A", "DIR_B"))
    group.add_argument("--all", action="store_true", help="every REAL run")
    group.add_argument("--figures", action="store_true")
    group.add_argument("--caching", action="store_true")
    args = parser.parse_args(argv)
    if args.run:
        evaluate(args.run)
        return 0
    if args.compare:
        compare(*args.compare)
        return 0
    if args.all:
        return summarise_all()
    if args.figures:
        return make_figures()
    return caching_saving()


if __name__ == "__main__":
    sys.exit(main())
