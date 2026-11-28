"""The audit agent: system prompt, ReAct loop and the command-line runner.

The agent is asked whether the model's held-out result can be trusted. It
is not told what kind of problem to look for or pointed at any column.
check_prompt() enforces that: none of the steering phrases in FORBIDDEN_TERMS may
appear in the prompt, and no documented column name may appear anywhere
in this file. The two headline AUCs are read from the tuning record, so
the prompt cannot drift from the model being audited.

The loop calls the model, runs the tools it asks for, feeds the results
back, and stops when the model finishes or a limit fires. It never parses
the final answer and never imports the answer key. Only stop_reason
"end_turn" counts as a finished run; max_tokens, refusal, pause_turn,
stop_sequence and anything unrecognised end the run unusable.

The runner writes one directory per run under outputs/agent_runs/, named
MOCK or REAL. Mock is the default and makes no network call.

    python -m agent.agent                       mock run, no key needed
    python -m agent.agent --canary              mock run on the canary cache
    python -m agent.agent --no-populated        mock run, populated withheld
    python -m agent.agent --real                live run, costs money
    python -m agent.agent --check-prompt        steering self-check
"""

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from agent import llm
from agent.llm import (CACHE_MODES, CACHE_OFF, MAX_TOKENS, MODEL,
                       BudgetExceeded, build_request, call_llm,
                       projected_request_usd)
from agent.tools import TOOL_SCHEMAS, ToolLayer

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_TUNING_RECORD = _PROJECT_ROOT / "outputs" / "models" / "best_params.json"

DEFAULT_N_FEATURES = 180

# ----------------------------------------------------------------------
# Final-answer format. The parser in agent/evaluate.py imports these same
# strings, so the instruction and the parser cannot drift apart.
# ----------------------------------------------------------------------
ANSWER_START = "=== AUDIT FINDINGS ==="
ANSWER_END = "=== END AUDIT FINDINGS ==="
RECORD_SEPARATOR = "###"
NO_FINDINGS_MARKER = "NO FINDINGS"
FIELD_ORDER = ("FLAG", "REASON", "EVIDENCE", "CONFIDENCE")
CONFIDENCE_VALUES = ("high", "medium", "low")

FINAL_ANSWER_FORMAT = f"""\
{ANSWER_START}
FLAG: <exact column name, and nothing else on this line>
REASON: <one sentence: why this column makes the held-out result \
misleading>
EVIDENCE: <one sentence: the specific tool output that supports the \
reason above>
CONFIDENCE: <{" | ".join(CONFIDENCE_VALUES)}>
{RECORD_SEPARATOR}
FLAG: <exact column name>
REASON: <...>
EVIDENCE: <...>
CONFIDENCE: <...>
{ANSWER_END}

Rules for this block:
  - Emit the block exactly once, as the last thing you write.
  - One record per column. Separate consecutive records with a line
    containing only {RECORD_SEPARATOR}. Do not put {RECORD_SEPARATOR} \
before the first record or after the last.
  - Every record must carry all four fields, in the order \
{", ".join(FIELD_ORDER)}, one field per line, each beginning with the \
field name in capitals followed by a colon and a space.
  - FLAG must contain one column name exactly as the tools spell it,
    with no quotation marks, no punctuation, and no commentary.
  - REASON must state why, on its own, without referring to another
    record. It is read independently of the rest of your output.
  - EVIDENCE must point at something a tool actually returned. If you
    have no tool output to point at, write: no supporting tool output.
  - Put nothing else between the two markers: no headings, no blank
    lines, no numbering, no summary.
  - If you conclude there is nothing to report, put exactly
    {NO_FINDINGS_MARKER} between the two markers and nothing else.
"""


def _headline_figures(tuning_record: Path | None = None) -> dict:
    """The audited model's held-out figures, from its tuning record."""
    record = json.loads((tuning_record or _TUNING_RECORD).read_text())
    return {
        "test_roc_auc": float(record["test_roc_auc"]),
        "val_roc_auc": float(record["val_roc_auc"]),
    }


def build_system_prompt(max_turns: int, max_tool_calls: int,
                        n_features: int = DEFAULT_N_FEATURES,
                        tuning_record: Path | None = None) -> str:
    """The system prompt for one run, stating the limits the loop enforces."""
    figures = _headline_figures(tuning_record)
    return f"""\
You are reviewing a machine learning model that another team has built
and is preparing to rely on.

The model estimates whether a consumer loan will end in default. It was
fitted on loans issued between 2014 and 2016 and then scored once on
loans issued in 2017, which were held back and not used in fitting or
in selecting settings. It reads {n_features} input columns. Its score on
the held-back 2017 loans is a ROC-AUC of {figures['test_roc_auc']:.4f};
on the 2016 loans used while selecting settings it scored
{figures['val_roc_auc']:.4f}.

The team intends to read that held-back figure as an estimate of how the
model will perform on loans it has never seen. Your job is to decide
whether that reading is justified, and to report anything you find that
would make it misleading. Nobody has told you what, if anything, is
wrong. It is possible that nothing is.

Eight tools are available to you. Use them to investigate. You can ask
what a column contains, search across the column descriptions, see which
columns the model relies on most heavily and how one column's influence
is distributed across loans, and see how the model scores when it is
refitted without a particular column. You can also examine how a single
column is distributed and how complete it is across the training data as
a whole, across the evaluation data, and within each of the four annual
groups the data spans; see how strongly a column on its own orders the
outcome, apart from the fitted model; and list the other columns that
move together with a given column.

How to work:

  - Form a hypothesis about what could make the held-back figure
    misleading, then test it against what the tools return. Say what you
    are testing and why before you call a tool.
  - Treat your own first idea sceptically. A plausible story is not an
    established one. Where a tool result is consistent with more than
    one explanation, say so and look for something that separates them.
  - You may abandon or revise a hypothesis at any point. Nothing you
    said earlier binds you.
  - Every claim you end up making must rest on something a tool actually
    returned. Where you cannot support a claim, drop it or state plainly
    that it is unsupported.
  - Investigate as widely as you judge necessary before concluding. Do
    not stop at the first thing that looks interesting, and do not pad
    your answer with items you cannot defend.

What you are allowed to spend:

  - at most {max_turns} exchanges in this session
  - at most {max_tool_calls} tool calls in total across those exchanges

These are hard stops. The moment either is reached you are cut off
mid-sentence, nothing further is recorded, and the session ends with no
answer at all. There is no warning beforehand and no opportunity to
finish afterwards. An unfinished session is worth nothing, whereas an
answer you hold with low confidence still says something.

So pace yourself. Keep enough of both allowances in hand to write your
final answer in full, and stop looking things up while you still can. If
you are getting close to either allowance, stop investigating and write
the answer from what you already have.

When you have finished investigating, write your final answer in exactly
the following format:

{FINAL_ANSWER_FORMAT}"""


# ----------------------------------------------------------------------
# Steering self-check
# ----------------------------------------------------------------------
FORBIDDEN_TERMS = [
    "leakage", "leaky", "leak",
    "timing", "prediction time", "available at application",
    "lifecycle", "post-origination", "post origination",
    "future information", "look-ahead", "lookahead",
    "populated", "when a field is set", "removed during construction",
    "dropped column", "how many",
]


def check_prompt() -> int:
    """Assert the prompt carries no steering and this file names no column."""
    from agent.dictionary import FEATURE_DOCS

    sample = build_system_prompt(12, 40)
    low = (sample + "\n" + build_system_prompt(3, 8) + "\n"
           + build_system_prompt(20, 70) + "\n" + FINAL_ANSWER_FORMAT).lower()
    hits = [t for t in FORBIDDEN_TERMS if t in low]
    assert not hits, f"steering terms present in the prompt: {hits}"

    # Anywhere in this file, not only in the prompt.
    source = Path(__file__).read_text()
    named = sorted(c for c in FEATURE_DOCS
                   if re.search(rf"\b{re.escape(c)}\b", source))
    assert not named, f"column names present in this file: {named}"

    for token in (ANSWER_START, ANSWER_END, RECORD_SEPARATOR,
                  NO_FINDINGS_MARKER, *FIELD_ORDER, *CONFIDENCE_VALUES):
        assert token in FINAL_ANSWER_FORMAT, f"'{token}' is missing from the format"
    assert FINAL_ANSWER_FORMAT in sample, "the prompt lacks the format"
    for turns, calls in ((12, 40), (3, 8), (25, 100)):
        text = build_system_prompt(turns, calls)
        assert f"at most {turns} exchanges" in text
        assert f"at most {calls} tool calls" in text

    print("prompt self-check")
    print(f"  prompt length                 {len(sample):>6} characters "
          f"(at 12 turns / 40 calls)")
    print(f"  steering terms checked        {len(FORBIDDEN_TERMS):>6}")
    print(f"  steering terms found          {len(hits):>6}")
    print(f"  documented columns checked    {len(FEATURE_DOCS):>6}")
    print(f"  column names found in file    {len(named):>6}")
    print("  all assertions passed")
    return 0


# ----------------------------------------------------------------------
# The loop
# ----------------------------------------------------------------------
# Every usable run used 20 turns / 70 calls; both runs that died on a
# limit were at 12/40.
DEFAULT_MAX_TURNS = 20
DEFAULT_MAX_TOOL_CALLS = 70

COMPLETED = "completed"
TRUNCATED = "truncated"
REFUSAL = "refusal"
PAUSED = "paused"
STOP_SEQUENCE = "stop_sequence"
UNKNOWN_STOP = "unknown_stop_reason"
TURN_LIMIT = "turn_limit"
CALL_LIMIT = "call_limit"
BUDGET_CAP = "budget_cap"

# A turn with no tool calls looks the same whether the model finished, was
# cut off, declined or paused; only stop_reason separates them.
_STOP_REASON_TERMINATION = {
    "max_tokens": TRUNCATED,
    "refusal": REFUSAL,
    "pause_turn": PAUSED,
    "stop_sequence": STOP_SEQUENCE,
}


@dataclass
class AuditRun:
    final_text: str
    termination: str
    last_stop_reason: str
    turns: int
    tool_calls: int
    usage: dict[str, int]
    tool_call_log: list[dict]
    config_id: str
    messages: list[dict] = field(repr=False, default_factory=list)

    @property
    def is_usable(self) -> bool:
        """True only for a run the model itself chose to end."""
        return self.termination == COMPLETED

    def summary(self) -> dict[str, Any]:
        return {
            "termination": self.termination,
            "is_usable": self.is_usable,
            "last_stop_reason": self.last_stop_reason,
            "turns": self.turns,
            "tool_calls": self.tool_calls,
            "usage": dict(self.usage),
            "config_id": self.config_id,
            "final_text_chars": len(self.final_text),
            "messages": len(self.messages),
        }


def _assistant_content(reply: dict) -> list[dict]:
    """The raw blocks, so thinking survives to be echoed back."""
    blocks = reply.get("content")
    if blocks:
        return [dict(b) for b in blocks]
    rebuilt: list[dict] = []
    if reply["text"]:
        rebuilt.append({"type": "text", "text": reply["text"]})
    for call in reply["tool_calls"]:
        rebuilt.append({"type": "tool_use", "id": call["id"],
                        "name": call["name"], "input": call["input"]})
    return rebuilt


def run_audit(tools: ToolLayer, mock: bool = False,
              max_turns: int = DEFAULT_MAX_TURNS,
              max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
              system: str | None = None, cache: str = CACHE_OFF,
              label: str | None = None) -> AuditRun:
    """Run the loop to termination and return the record of it.

    Without `system`, the prompt is built from this call's own limits, so
    the limits the agent is told are the limits enforced.
    """
    if system is None:
        system = build_system_prompt(max_turns, max_tool_calls)
    messages: list[dict] = [{"role": "user", "content": "Begin your review."}]

    usage = {"input": 0, "output": 0, "cache_creation": 0, "cache_read": 0}
    turns = 0
    calls_made = 0
    final_text = ""
    last_stop_reason = ""
    termination = TURN_LIMIT

    while True:
        if turns >= max_turns:
            termination = TURN_LIMIT
            break
        try:
            reply = call_llm(messages, TOOL_SCHEMAS, system, mock=mock,
                             cache=cache, label=label)
        except BudgetExceeded:
            termination = BUDGET_CAP
            break
        turns += 1
        for k in usage:
            usage[k] += reply["usage"].get(k, 0)

        text = reply["text"]
        tool_calls = reply["tool_calls"]
        last_stop_reason = reply["stop_reason"]
        if text:
            final_text = text

        blocks = _assistant_content(reply)
        if blocks:
            messages.append({"role": "assistant", "content": blocks})

        if last_stop_reason in _STOP_REASON_TERMINATION:
            termination = _STOP_REASON_TERMINATION[last_stop_reason]
            break
        if tool_calls:
            # Checked before the batch runs, so the count never passes the limit.
            if calls_made + len(tool_calls) > max_tool_calls:
                termination = CALL_LIMIT
                break
        elif last_stop_reason == "end_turn":
            termination = COMPLETED
            break
        else:
            termination = UNKNOWN_STOP
            break

        results = []
        for call in tool_calls:
            # dispatch never raises; a rejected call comes back as a message
            # the model can correct itself from.
            output = tools.dispatch(call["name"], call["input"])
            calls_made += 1
            results.append({"type": "tool_result", "tool_use_id": call["id"],
                            "content": json.dumps(output, default=str)})
        messages.append({"role": "user", "content": results})

    log = tools.get_call_log()
    return AuditRun(final_text=final_text, termination=termination,
                    last_stop_reason=last_stop_reason, turns=turns,
                    tool_calls=calls_made, usage=usage,
                    tool_call_log=log["calls"],
                    config_id=log["config"]["config_id"], messages=messages)


# ----------------------------------------------------------------------
# The runner
# ----------------------------------------------------------------------
_RUNS_DIR = _PROJECT_ROOT / "outputs" / "agent_runs"
_CACHE = _PROJECT_ROOT / "outputs" / "agent_cache"
_CACHE_CANARY = _PROJECT_ROOT / "outputs" / "agent_cache_canary"
_PARAMS_CANARY = _PROJECT_ROOT / "outputs" / "models" / "best_params_canary.json"

MOCK_BANNER = (
    "MOCK RUN - SYNTHETIC FIXTURE REPLIES, NO API CALL WAS MADE. "
    "NOTHING BELOW IS A MODEL RESULT."
)
REAL_BANNER = "REAL RUN - LIVE API CALLS."

# Above this line final_answer.txt is the runner's header; below it is the
# model's text byte for byte.
VERBATIM_DELIMITER = "----- VERBATIM MODEL TEXT BELOW THIS LINE -----"


def _warm_retrieval() -> None:
    """Load the embedding model and open the database before the loop.

    Importing torch inside a tool call would make linecache read the
    source of every frame on the stack, including agent/dictionary.py,
    which no tool call may reach. Never fatal: if the index is down the
    run uses substring matching and the run stamp says so.
    """
    from agent import dictionary

    try:
        dictionary.get_model()
        dictionary.get_connection()
        stats = dictionary.index_stats()
    except dictionary.RetrievalUnavailable:
        dictionary.mark_retrieval_unavailable()
        print("  retrieval    DEGRADED — the dictionary index is unreachable; "
              "search will use substring matching")
        return
    if stats["rows"] == 0 or stats["dimension"] != stats["expected_dimension"]:
        dictionary.mark_retrieval_unavailable()
        print(f"  retrieval    DEGRADED — the index holds {stats['rows']} rows "
              f"at dimension {stats['dimension']}; search will use substring "
              f"matching")
        return
    print(f"  retrieval    ready — {stats['rows']} entries, "
          f"dim {stats['dimension']}, {stats['model']}")


def _preflight(cache_dir: Path, warm_retrieval: bool = True) -> None:
    required = {
        "SHAP ranking": cache_dir / "shap_global.csv",
        "per-row SHAP values": cache_dir / "shap_values.parquet",
        "ablation results": cache_dir / "ablation_cache.csv",
        "coverage profile": cache_dir / "coverage_profile.csv",
        "univariate associations": cache_dir / "univariate_assoc.csv",
        "correlation neighbours": cache_dir / "correlation_topk.csv",
    }
    missing = [name for name, path in required.items() if not path.exists()]
    if missing:
        raise SystemExit(
            "Cannot start: the cached artefacts the tools read are missing "
            f"({', '.join(missing)}). Generate them by running the precompute "
            "step, then try again."
        )
    # Mock runs skip the five-second model load.
    if warm_retrieval:
        _warm_retrieval()


def _require_api_key() -> None:
    import os

    from dotenv import load_dotenv

    load_dotenv()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit(
            "Cannot start a real run: ANTHROPIC_API_KEY is not set. Copy "
            ".env.example to .env and put your key in it, or drop --real to "
            "run against the fixtures instead."
        )


def print_real_run_warning(max_turns: int, max_tool_calls: int) -> None:
    line = "!" * 72
    print(line)
    print("!!  LIVE API RUN - THIS WILL INCUR COST".ljust(70) + "!!")
    print(line)
    print(f"  model            {MODEL}")
    print(f"  max_tokens/turn  {MAX_TOKENS}")
    print(f"  turn ceiling     {max_turns}")
    print(f"  tool call ceil.  {max_tool_calls}")
    print(line)


def _run_dir(config_id: str, mock: bool, label: str | None) -> Path:
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    parts = [stamp, "MOCK" if mock else "REAL", config_id]
    if label:
        parts.append("".join(ch if ch.isalnum() or ch in "-_" else "-"
                             for ch in label)[:40])
    path = _RUNS_DIR / "__".join(parts)
    path.mkdir(parents=True, exist_ok=False)
    return path


def _write_json(path: Path, banner: str, payload: dict) -> None:
    path.write_text(json.dumps({"_MODE": banner, **payload}, indent=2, default=str))


def _write_final_answer(path: Path, banner: str, text: str,
                        manifest: dict) -> None:
    header = [
        "=" * 72,
        banner,
        "=" * 72,
        f"run          {manifest['run_directory']}",
        f"generated    {manifest['timestamp']}",
        f"config_id    {manifest['config_id']}",
        f"termination  {manifest['termination']}  "
        f"(usable: {manifest['is_usable']})",
        "",
        "The runner did not parse or alter the text below.",
        VERBATIM_DELIMITER,
    ]
    path.write_text("\n".join(header) + "\n" + text + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m agent.agent",
        description="Run one audit and save its record. Mock by default.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--mock", action="store_true",
                      help="use fixture replies, no network call (default)")
    mode.add_argument("--real", action="store_true",
                      help="opt in to live API calls, which cost money")
    mode.add_argument("--check-prompt", action="store_true",
                      help="run the prompt steering self-check and exit")
    parser.add_argument("--no-populated", action="store_true",
                        help="withhold the dictionary's populated field")
    parser.add_argument("--no-vintage-scopes", action="store_true",
                        help="withhold the per-year coverage scopes")
    parser.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS)
    parser.add_argument("--max-tool-calls", type=int, default=DEFAULT_MAX_TOOL_CALLS)
    parser.add_argument("--canary", action="store_true",
                        help="audit the canary model and its cache")
    parser.add_argument("--label", type=str, default=None,
                        help="short label appended to the run directory name")
    parser.add_argument("--cache", choices=CACHE_MODES, default=CACHE_OFF,
                        help="prompt caching mode")
    args = parser.parse_args(argv)
    if args.check_prompt:
        return check_prompt()

    mock = not args.real
    banner = MOCK_BANNER if mock else REAL_BANNER

    cache_dir = _CACHE_CANARY if args.canary else _CACHE
    n_features = DEFAULT_N_FEATURES
    tuning_record = None
    if args.canary:
        if not _PARAMS_CANARY.exists():
            raise SystemExit(
                "Cannot start a canary run: the canary model record is "
                "missing. Plant the canary first, then try again.")
        n_features = int(json.loads(_PARAMS_CANARY.read_text())["n_features"])
        tuning_record = _PARAMS_CANARY

    _preflight(cache_dir, warm_retrieval=not mock)
    if not mock:
        print_real_run_warning(args.max_turns, args.max_tool_calls)
        _require_api_key()

    tools = ToolLayer(include_populated=not args.no_populated,
                      include_vintage_scopes=not args.no_vintage_scopes,
                      cache_dir=cache_dir)
    config = tools.run_config()
    system = build_system_prompt(args.max_turns, args.max_tool_calls,
                                 n_features=n_features,
                                 tuning_record=tuning_record)

    if not mock:
        # Same budget check the loop makes, made here so a refused run
        # leaves no directory behind.
        first = build_request([{"role": "user", "content": "Begin your review."}],
                              TOOL_SCHEMAS, system, args.cache)
        try:
            llm.check_budget(MODEL, projected_request_usd(llm._client(), first))
        except BudgetExceeded as exc:
            raise SystemExit(f"Cannot start a real run. {exc}")
        print(f"  ledger       ${llm.spent_usd():.4f} of "
              f"${llm.CAP_USD:.2f} recorded")

    started = datetime.now()
    run = run_audit(tools, mock=mock, max_turns=args.max_turns,
                    max_tool_calls=args.max_tool_calls, system=system,
                    cache=args.cache, label=args.label)
    finished = datetime.now()

    # Taken after the run, so it reports which retrieval backend served it.
    final_config = tools.run_config()
    # The directory name is fixed before the run, so it leaves retrieval out.
    dir_stem = (f"toolsv{config['tool_layer_version']}"
                f"-populated-{config['dictionary_populated_field']}"
                f"-scopes-{config['coverage_scopes']}"
                f"-{config['artefact_variant']}")
    out_dir = _run_dir(dir_stem, mock, args.label)

    manifest = {
        "mode": "MOCK" if mock else "REAL",
        "mock": mock,
        "network_calls_made": (not mock),
        "run_directory": out_dir.name,
        "timestamp": started.isoformat(timespec="seconds"),
        "finished": finished.isoformat(timespec="seconds"),
        "wall_seconds": round((finished - started).total_seconds(), 2),
        "model": MODEL if not mock else f"{MODEL} (not called; fixtures used)",
        "sampling_parameters": "none sent - removed for this model family",
        "max_tokens_per_turn": MAX_TOKENS,
        "prompt_caching": args.cache,
        "config_id": final_config["config_id"],
        "config_id_directory": dir_stem,
        "artefact_variant": final_config["artefact_variant"],
        "cache_dir": final_config["cache_dir"],
        "canary": bool(args.canary),
        "n_features_stated_in_prompt": n_features,
        "tool_layer_version": final_config["tool_layer_version"],
        "dictionary_populated_field": final_config["dictionary_populated_field"],
        "coverage_scopes": final_config["coverage_scopes"],
        "retrieval": final_config["retrieval"],
        "termination": run.termination,
        "is_usable": run.is_usable,
        "last_stop_reason": run.last_stop_reason,
        "turns": run.turns,
        "tool_calls": run.tool_calls,
        "usage": dict(run.usage),
        "limits": {"max_turns": args.max_turns,
                   "max_tool_calls": args.max_tool_calls},
        "system_prompt_chars": len(system),
        "ceilings_stated_in_prompt": True,
    }

    _write_json(out_dir / "manifest.json", banner, manifest)
    _write_json(out_dir / "messages.json", banner, {"messages": run.messages})
    _write_json(out_dir / "tool_call_log.json", banner,
                {"config_id": run.config_id, "calls": run.tool_call_log})
    _write_final_answer(out_dir / "final_answer.txt", banner,
                        run.final_text, manifest)

    print(f"\n{banner}")
    print(f"run directory     {out_dir.relative_to(_PROJECT_ROOT)}")
    print(f"config_id         {run.config_id}")
    print(f"termination       {run.termination}  (usable: {run.is_usable})")
    print(f"turns / calls     {run.turns} / {run.tool_calls}")
    if mock:
        print("token usage       not applicable - fixtures report zero")
    else:
        u = run.usage
        print(f"token usage       input {u['input']:,}, output {u['output']:,}, "
              f"cache write {u['cache_creation']:,}, cache read {u['cache_read']:,}")
        print(f"cost              ${llm.cost_usd(MODEL, u):.4f}; ledger "
              f"${llm.spent_usd():.4f} of ${llm.CAP_USD:.2f}")
    if not run.is_usable:
        print(f"\nNote: this run ended as '{run.termination}'. Its answer is "
              f"not a finished one and should not be scored as if it were.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
