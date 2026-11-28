"""The model call, the spend ledger and the scripted mock replies.

call_llm(messages, tools, system, mock=False, cache=...) returns the same
shape on the real and the mock path:
    {"text": str, "tool_calls": list, "content": list, "stop_reason": str,
     "usage": {"input", "output", "cache_creation", "cache_read"}}

`content` keeps every raw block, thinking included, because thinking
blocks must be sent back unchanged on the next turn. build_request makes
the request on both paths, so a mock run exercises the same construction
a real run sends. The API key is read only on the real path.

Every real request is checked against a hard spend cap before it is sent
and appended to outputs/ledger/spend.jsonl after it returns. Mock calls
never touch the ledger.

    python -m agent.llm --selftest    no network, no key, no run records read
"""

import json
from datetime import datetime
from pathlib import Path

MODEL = "claude-sonnet-5"

# 12,400 output tokens per turn: the largest answer block seen (~2,330
# tokens for 39 records) plus room for adaptive thinking, plus 30%. A
# ceiling costs nothing unused, and this stays under the ~16k that keeps a
# non-streaming request inside the default HTTP timeout.
MAX_TOKENS = 12_400
# No sampling parameters: this model family rejects temperature/top_p/top_k.

# Summarised thinking puts the reasoning in the transcript at no extra cost.
THINKING = {"type": "adaptive", "display": "summarized"}

# "off" sends requests exactly as every Layer 2 run did. "moving-breakpoint"
# puts one cache marker on the last block of the newest user turn, so each
# request reads back everything the previous one wrote.
CACHE_OFF = "off"
CACHE_MOVING = "moving-breakpoint"
CACHE_MODES = (CACHE_OFF, CACHE_MOVING)

# The API rejects a request with more than four.
MAX_BREAKPOINTS = 4


def count_breakpoints(obj) -> int:
    """Number of cache_control markers anywhere inside a request part."""
    if isinstance(obj, dict):
        return (("cache_control" in obj)
                + sum(count_breakpoints(v) for v in obj.values()))
    if isinstance(obj, list):
        return sum(count_breakpoints(v) for v in obj)
    return 0


def build_request(messages, tools, system, cache=CACHE_OFF) -> dict:
    """The keyword arguments for messages.create, for either cache mode.

    The caller's messages are never modified. In caching mode every
    message is copied, a plain-string content becomes one text block so
    its bytes stay the same across turns, and the marker goes on the
    copy's last block. The stored history never carries a marker.
    """
    if cache not in CACHE_MODES:
        raise ValueError(f"Unknown cache mode {cache!r}; expected one of "
                         f"{', '.join(CACHE_MODES)}.")

    if cache == CACHE_OFF:
        kwargs = dict(model=MODEL, max_tokens=MAX_TOKENS, thinking=THINKING,
                      system=system, messages=messages)
    else:
        if not messages or messages[-1]["role"] != "user":
            raise ValueError("A cached request must end on a user turn.")
        copied = []
        for message in messages:
            content = message["content"]
            if isinstance(content, str):
                content = [{"type": "text", "text": content}]
            else:
                content = [dict(block) for block in content]
            copied.append({**message, "content": content})
        if not copied[-1]["content"]:
            raise ValueError("The last user turn has no block to mark.")
        copied[-1]["content"][-1]["cache_control"] = {"type": "ephemeral"}
        # The marker on the message also caches tools and system before it.
        kwargs = dict(model=MODEL, max_tokens=MAX_TOKENS, thinking=THINKING,
                      system=[{"type": "text", "text": system}],
                      messages=copied)
    if tools:
        kwargs["tools"] = tools

    found = count_breakpoints(kwargs.get("tools", [])) + \
        count_breakpoints(kwargs["system"]) + \
        count_breakpoints(kwargs["messages"])
    if found > MAX_BREAKPOINTS:
        raise ValueError(f"The request carries {found} cache breakpoints; "
                         f"the API allows {MAX_BREAKPOINTS}.")
    return kwargs


def call_llm(messages, tools, system, mock=False, cache=CACHE_OFF,
             label=None) -> dict:
    """The next model reply, real or scripted. Raises BudgetExceeded, with
    nothing sent, when a real request could pass the spend cap."""
    kwargs = build_request(messages, tools, system, cache)
    if mock:
        return _call_mock()
    return _call_real(kwargs, cache, label)


def _block_to_dict(block) -> dict:
    """An SDK content block as a plain dict, valid to send back and to save."""
    if hasattr(block, "model_dump"):
        return block.model_dump(exclude_none=True)
    return dict(block)


def _client():
    import os

    import anthropic
    from dotenv import load_dotenv

    load_dotenv()
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY not found — copy .env.example to .env and set it, "
            "or call with mock=True"
        )
    return anthropic.Anthropic(api_key=api_key)


def projected_request_usd(client, kwargs) -> float:
    """Worst-case cost of one built request, from a free token count."""
    counted = client.messages.count_tokens(
        **{k: v for k, v in kwargs.items() if k != "max_tokens"}
    ).input_tokens
    return worst_case_usd(kwargs["model"], counted, kwargs["max_tokens"])


def _call_real(kwargs, cache, label) -> dict:
    client = _client()
    # A failed count raises here and the request is never sent.
    check_budget(kwargs["model"], projected_request_usd(client, kwargs))
    response = client.messages.create(**kwargs)

    usage = {
        "input": response.usage.input_tokens,
        "output": response.usage.output_tokens,
        "cache_creation": getattr(
            response.usage, "cache_creation_input_tokens", 0) or 0,
        "cache_read": getattr(
            response.usage, "cache_read_input_tokens", 0) or 0,
    }
    record_spend(kwargs["model"], usage, cache, label)

    text_parts, tool_calls = [], []
    for block in response.content:
        if block.type == "text":
            text_parts.append(block.text)
        elif block.type == "tool_use":
            tool_calls.append({"id": block.id, "name": block.name,
                               "input": block.input})
    return {
        "text": "".join(text_parts),
        "tool_calls": tool_calls,
        "content": [_block_to_dict(b) for b in response.content],
        "stop_reason": response.stop_reason,
        "usage": usage,
    }


# ----------------------------------------------------------------------
# Spend ledger: one JSON line per real request. A request is refused when
# recorded spend plus its worst case would pass the cap. A line that
# cannot be read stops the check rather than being skipped.
# ----------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
LEDGER_PATH = _PROJECT_ROOT / "outputs" / "ledger" / "spend.jsonl"

CAP_USD = 15.00

# Per million tokens. Only the 5-minute cache write is listed because no
# request asks for the 1-hour TTL.
RATES_PER_MTOK = {
    "claude-sonnet-5": {
        "input": 2.00,
        "cache_write_5m": 2.50,
        "cache_read": 0.20,
        "output": 10.00,
    },
}
RATES_SOURCE = ("https://platform.claude.com/docs/en/about-claude/pricing, "
                "read 2026-09-14")


class BudgetExceeded(RuntimeError):
    """A request was refused because it could take spend past the cap."""


def _rates(model: str) -> dict:
    if model not in RATES_PER_MTOK:
        raise BudgetExceeded(
            f"No verified rates are recorded for {model}, so its cost cannot "
            f"be checked against the cap.")
    return RATES_PER_MTOK[model]


def cost_usd(model: str, usage: dict) -> float:
    r = _rates(model)
    return (usage.get("input", 0) * r["input"]
            + usage.get("cache_creation", 0) * r["cache_write_5m"]
            + usage.get("cache_read", 0) * r["cache_read"]
            + usage.get("output", 0) * r["output"]) / 1_000_000


def worst_case_usd(model: str, input_tokens: int, max_tokens: int) -> float:
    """All input at the cache-write rate and the full max_tokens of output."""
    r = _rates(model)
    return (input_tokens * r["cache_write_5m"]
            + max_tokens * r["output"]) / 1_000_000


def spent_usd(path: Path | None = None) -> float:
    path = path or LEDGER_PATH
    if not path.exists():
        return 0.0
    total = 0.0
    for n, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            total += float(json.loads(line)["cost_usd"])
        except (ValueError, KeyError, TypeError) as exc:
            raise BudgetExceeded(
                f"Ledger line {n} cannot be read, so recorded spend is "
                f"unknown. Fix the ledger before making any real request."
            ) from exc
    return total


def check_budget(model: str, projected_usd: float,
                 path: Path | None = None) -> None:
    spent = spent_usd(path)
    if spent + projected_usd > CAP_USD:
        raise BudgetExceeded(
            f"Refused: ${spent:.4f} is already recorded and this request "
            f"could cost up to ${projected_usd:.4f}, which would pass the "
            f"${CAP_USD:.2f} cap.")


def record_spend(model: str, usage: dict, cache: str, label: str | None,
                 path: Path | None = None) -> dict:
    path = path or LEDGER_PATH
    cost = cost_usd(model, usage)
    entry = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "label": label,
        "model": model,
        "cache": cache,
        "usage": dict(usage),
        "cost_usd": round(cost, 6),
        "cumulative_usd": round(spent_usd(path) + cost, 6),
        "cap_usd": CAP_USD,
        "rates": RATES_SOURCE,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(entry) + "\n")
    return entry


# ----------------------------------------------------------------------
# Mock replies. Plumbing fixtures, not sample answers: the narration says
# what a turn does, never what it concluded. In order they exercise one
# tool call; text plus a call; a thinking block before several calls;
# text plus several calls; a bad argument name (5) and an unknown tool (6),
# both deliberate; the three per-column tools on ordinary and on edge
# arguments; then a max_tokens stop, which ends a mock run. The last three
# (end_turn, refusal, an unknown stop_reason) are reached by carrying the
# cursor into later runs.
# ----------------------------------------------------------------------
# The 12 replies live in agent/data/mock_replies.json as content blocks
# plus a stop_reason; text and tool_calls are derived from the blocks.
_MOCK_JSON = Path(__file__).resolve().parent / "data" / "mock_replies.json"

DELIBERATE_ERROR_CALLS = {
    "toolu_mock_05": "argument name the tool does not accept",
    "toolu_mock_06": "tool name that does not exist",
}


def _derive(content: list[dict], stop_reason: str) -> dict:
    """Flatten blocks the way a real response is flattened."""
    return {
        "text": "".join(b["text"] for b in content if b["type"] == "text"),
        "tool_calls": [{"id": b["id"], "name": b["name"], "input": b["input"]}
                       for b in content if b["type"] == "tool_use"],
        "content": [dict(b) for b in content],
        "stop_reason": stop_reason,
        "usage": {"input": 0, "output": 0, "cache_creation": 0,
                  "cache_read": 0},
    }


MOCK_REPLIES = [_derive(r["content"], r["stop_reason"])
                for r in json.loads(_MOCK_JSON.read_text(encoding="utf-8"))]

_mock_index = 0


def reset_mock() -> None:
    global _mock_index
    _mock_index = 0


def _call_mock() -> dict:
    global _mock_index
    reply = MOCK_REPLIES[_mock_index % len(MOCK_REPLIES)]
    _mock_index += 1
    return {
        "text": reply["text"],
        "tool_calls": list(reply["tool_calls"]),
        "content": [dict(b) for b in reply["content"]],
        "stop_reason": reply.get("stop_reason", "end_turn"),
        "usage": {"input": 0, "output": 0,
                  "cache_creation": 0, "cache_read": 0},
    }


# ----------------------------------------------------------------------
# --selftest
#
# No network: anthropic.Anthropic is replaced before anything runs, and
# the real path is driven through a fake client. No run record is read:
# an audit hook fails the test if any file under outputs/agent_runs/ is
# opened. The real ledger is never written: ledger tests use temp files.
# Conversations come from running the mock loop, not from saved runs.
# ----------------------------------------------------------------------
def selftest() -> int:
    import copy
    import os
    import sys
    import tempfile
    from types import SimpleNamespace

    runs_dir = _PROJECT_ROOT / "outputs" / "agent_runs"
    opened = set()

    def audit(event, args):
        if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            path = os.path.abspath(os.fsdecode(args[0]))
            if path.startswith(str(runs_dir) + os.sep):
                opened.add(path)

    sys.addaudithook(audit)

    import anthropic
    clients_built = []

    class NoClient:
        def __init__(self, *a, **k):
            clients_built.append(1)
            raise RuntimeError("the self-test must not build a real client")

    anthropic.Anthropic = NoClient

    from agent import agent as loop
    from agent.tools import TOOL_SCHEMAS, ToolLayer

    me = sys.modules[__name__]
    passed, failed = [], []

    def check(name, cond, detail=None):
        (passed if cond else failed).append(name)
        print(f"  {'ok  ' if cond else 'FAIL'}  {name}"
              + ("" if cond or detail is None else f"  {detail}"))

    def raises(fn, exc=ValueError):
        try:
            fn()
        except exc:
            return True
        except Exception:
            pass
        return False

    def stat(path):
        return (path.stat().st_mtime_ns, path.stat().st_size) if path.exists() else None

    def strip_markers(obj):
        if isinstance(obj, dict):
            return {k: strip_markers(v) for k, v in obj.items() if k != "cache_control"}
        if isinstance(obj, list):
            return [strip_markers(v) for v in obj]
        return obj

    def normalised(messages):
        return [{**m, "content": [{"type": "text", "text": m["content"]}]
                 if isinstance(m["content"], str) else m["content"]}
                for m in messages]

    def user_prefixes(messages):
        return [messages[:i + 1] for i, m in enumerate(messages) if m["role"] == "user"]

    def moving_ok(req, sent):
        ok = isinstance(req["system"], list) and len(req["system"]) == 1 \
            and req["system"][0] == {"type": "text", "text": system}
        ok &= req.get("tools") == TOOL_SCHEMAS and count_breakpoints(req) == 1
        ok &= "cache_control" in req["messages"][-1]["content"][-1]
        ok &= req["messages"][-1]["role"] == "user"
        ok &= req["messages"][-1]["content"][-1]["type"] in ("text", "tool_result")
        ok &= all(isinstance(m["content"], list) for m in req["messages"])
        ok &= strip_markers(req["messages"]) == normalised(sent)
        return ok

    real_ledger = LEDGER_PATH
    ledger_before = stat(real_ledger)
    tmp = tempfile.TemporaryDirectory()
    tmpdir = Path(tmp.name)
    system = loop.build_system_prompt(20, 70)

    # Mock conversations, both caches, captured with every request built.
    orig_build = me.build_request
    captured = []

    def capturing_build(*a, **k):
        req = orig_build(*a, **k)
        captured.append((copy.deepcopy(req), copy.deepcopy(a[0])))
        return req

    conversations, histories = {}, {}
    me.build_request = capturing_build
    try:
        for variant, cache_dir in (("honest", "agent_cache"), ("canary", "agent_cache_canary")):
            for mode in CACHE_MODES:
                reset_mock()
                captured.clear()
                run = loop.run_audit(ToolLayer(cache_dir=_PROJECT_ROOT / "outputs" / cache_dir),
                                     mock=True, cache=mode, system=system)
                conversations[(variant, mode)] = (run, list(captured))
                histories[(variant, mode)] = json.dumps(run.messages)
    finally:
        me.build_request = orig_build

    print("\n[0] mock replies")
    schemas = {t["name"]: t["input_schema"] for t in TOOL_SCHEMAS}
    calls_ok = True
    for reply in MOCK_REPLIES:
        calls_ok &= reply["text"] == "".join(b["text"] for b in reply["content"]
                                             if b["type"] == "text")
        for call in reply["tool_calls"]:
            if call["id"] in DELIBERATE_ERROR_CALLS:
                continue
            schema = schemas.get(call["name"])
            calls_ok &= (schema is not None
                         and set(call["input"]) <= set(schema["properties"])
                         and set(schema.get("required", [])) <= set(call["input"]))
    check(f"{len(MOCK_REPLIES)} replies; every non-deliberate call matches its schema",
          calls_ok)
    check("a thinking block and the end_turn, max_tokens and refusal stops are scripted",
          any(b["type"] == "thinking" for r in MOCK_REPLIES for b in r["content"])
          and {"end_turn", "max_tokens", "refusal"} <= {r["stop_reason"] for r in MOCK_REPLIES})

    print("\n[1] caching off builds the Layer 2 request unchanged")
    msgs = conversations[("honest", CACHE_OFF)][0].messages
    same = True
    for prefix in user_prefixes(msgs):
        kw = build_request(prefix, TOOL_SCHEMAS, system, CACHE_OFF)
        expected = dict(model="claude-sonnet-5", max_tokens=12_400,
                        thinking={"type": "adaptive", "display": "summarized"},
                        system=system, messages=prefix, tools=TOOL_SCHEMAS)
        same &= (kw == expected and list(kw) == list(expected)
                 and kw["messages"] is prefix and kw["system"] is system
                 and count_breakpoints(kw) == 0)
    check("off: same keys, order, values and objects, no markers", same)
    check("off: the default mode is off",
          build_request(msgs[:1], TOOL_SCHEMAS, system)
          == build_request(msgs[:1], TOOL_SCHEMAS, system, CACHE_OFF))
    check("off: no tools key when tools are empty",
          "tools" not in build_request(msgs[:1], [], system))

    print("\n[2] moving breakpoint on every user turn of each mock conversation")
    for variant in ("honest", "canary"):
        msgs = conversations[(variant, CACHE_OFF)][0].messages
        before = copy.deepcopy(msgs)
        prefixes = user_prefixes(msgs)
        reqs = [build_request(p, TOOL_SCHEMAS, system, CACHE_MOVING) for p in prefixes]
        check(f"{variant}: {len(reqs)} requests, one marker on the last user block",
              len(reqs) > 1 and all(moving_ok(r, p) for r, p in zip(reqs, prefixes)))
        check(f"{variant}: each request, markers removed, is a prefix of the next",
              all(json.dumps(strip_markers(b["messages"])[:len(a["messages"])])
                  == json.dumps(strip_markers(a["messages"]))
                  and json.dumps(a["system"]) == json.dumps(b["system"])
                  for a, b in zip(reqs, reqs[1:])))
        check(f"{variant}: history not modified and carries no marker",
              msgs == before and count_breakpoints(msgs) == 0)

    print("\n[3] mock loop end to end, both modes")
    for (variant, mode), (run, reqs) in conversations.items():
        tag = f"{variant}/{mode}"
        check(f"{tag}: one request per turn ({run.turns} turns)", len(reqs) == run.turns)
        check(f"{tag}: usage is fixture zeros", all(v == 0 for v in run.usage.values()))
        check(f"{tag}: stored history carries no marker", count_breakpoints(run.messages) == 0)
        check(f"{tag}: ends truncated on the scripted max_tokens turn",
              run.termination == loop.TRUNCATED and run.turns == 9 and run.tool_calls == 15)
        if mode == CACHE_MOVING:
            check(f"{tag}: every built request passes the structure checks",
                  all(moving_ok(r, sent) for r, sent in reqs))
        else:
            check(f"{tag}: every built request has a string system and no marker",
                  all(isinstance(r["system"], str) and count_breakpoints(r) == 0
                      for r, _ in reqs))
    for variant in ("honest", "canary"):
        check(f"{variant}: both modes produce the same conversation",
              histories[(variant, CACHE_OFF)] == histories[(variant, CACHE_MOVING)])

    print("\n[4] requests the builder refuses")
    one = [{"role": "user", "content": "hi"}]
    check("unknown cache mode", raises(lambda: build_request(one, TOOL_SCHEMAS, system, "on")))
    check("cached request ending on an assistant turn",
          raises(lambda: build_request(one + [{"role": "assistant", "content": "x"}],
                                       TOOL_SCHEMAS, system, CACHE_MOVING)))
    check("cached request whose last user turn is empty",
          raises(lambda: build_request([{"role": "user", "content": []}],
                                       TOOL_SCHEMAS, system, CACHE_MOVING)))

    def history_with(n):
        h = []
        for i in range(n):
            h += [{"role": "user", "content": [{"type": "text", "text": f"u{i}",
                                                "cache_control": {"type": "ephemeral"}}]},
                  {"role": "assistant", "content": [{"type": "text", "text": f"a{i}"}]}]
        return h + [{"role": "user", "content": "last"}]

    check("three stray markers plus the moving one is accepted at four",
          count_breakpoints(build_request(history_with(3), TOOL_SCHEMAS, system,
                                          CACHE_MOVING)) == 4)
    check("four stray markers plus the moving one is refused at five",
          raises(lambda: build_request(history_with(4), TOOL_SCHEMAS, system, CACHE_MOVING)))
    check("a request over the limit is refused on the off path too",
          raises(lambda: build_request(history_with(5), TOOL_SCHEMAS, system, CACHE_OFF)))

    print("\n[5] ledger arithmetic on temporary files")
    m = MODEL

    def close(a, b):
        return abs(a - b) < 1e-12

    check("run7-sized uncached usage costs 303,979 x $2 + 18,754 x $10 per MTok",
          close(cost_usd(m, {"input": 303_979, "output": 18_754}), 0.607958 + 0.18754))
    check("each usage field priced at its own rate",
          close(cost_usd(m, {"input": 100, "cache_creation": 1000, "cache_read": 10_000,
                             "output": 10}), (200 + 2500 + 2000 + 100) / 1e6))
    check("worst case prices all input as a write and the full max_tokens",
          close(worst_case_usd(m, 3482, 12_400), (3482 * 2.5 + 12_400 * 10) / 1e6))
    check("unknown model has no rates and is refused",
          raises(lambda: cost_usd("other", {}), BudgetExceeded))
    lp = tmpdir / "ledger_a.jsonl"
    check("missing ledger means zero spent", spent_usd(lp) == 0.0)
    record_spend(m, {"input": 1_000_000}, "off", "t1", path=lp)
    e2 = record_spend(m, {"output": 100_000}, CACHE_MOVING, "t2", path=lp)
    check("two records sum, with a running cumulative figure",
          close(spent_usd(lp), 3.0) and close(e2["cumulative_usd"], 3.0)
          and len(lp.read_text().splitlines()) == 2)
    lp_cap = tmpdir / "ledger_cap.jsonl"
    lp_cap.write_text(json.dumps({"cost_usd": 14.5}) + "\n")
    check("a projection landing exactly on the cap is allowed",
          not raises(lambda: check_budget(m, 0.5, path=lp_cap), BudgetExceeded))
    check("a projection past the cap is refused",
          raises(lambda: check_budget(m, 0.5001, path=lp_cap), BudgetExceeded))
    lp_bad = tmpdir / "ledger_bad.jsonl"
    lp_bad.write_text(json.dumps({"cost_usd": 1.0}) + "\nnot json\n")
    check("an unreadable ledger line refuses instead of undercounting",
          raises(lambda: spent_usd(lp_bad), BudgetExceeded))

    print("\n[6] real path through a fake client, no network")

    class Block(SimpleNamespace):
        def model_dump(self, exclude_none=True):
            return dict(self.__dict__)

    class FakeMessages:
        def __init__(self, count, fail_count=False):
            self.count, self.fail_count = count, fail_count
            self.counted, self.created = [], []

        def count_tokens(self, **kw):
            self.counted.append(kw)
            if self.fail_count:
                raise RuntimeError("count failed")
            return SimpleNamespace(input_tokens=self.count)

        def create(self, **kw):
            self.created.append(kw)
            return SimpleNamespace(
                content=[Block(type="text", text="ready")], stop_reason="end_turn",
                usage=SimpleNamespace(input_tokens=12, output_tokens=5,
                                      cache_creation_input_tokens=0,
                                      cache_read_input_tokens=3480))

    orig_client = me._client

    def use_fake(count, ledger_file, fail_count=False, prior=None):
        fake = SimpleNamespace(messages=FakeMessages(count, fail_count))
        me._client = lambda: fake
        me.LEDGER_PATH = ledger_file
        ledger_file.write_text("" if prior is None else json.dumps({"cost_usd": prior}) + "\n")
        return fake.messages

    try:
        fm = use_fake(3482, tmpdir / "real_a.jsonl")
        reply = call_llm(one, TOOL_SCHEMAS, system, cache=CACHE_MOVING, label="fake")
        sent = build_request(one, TOOL_SCHEMAS, system, CACHE_MOVING)
        check("room under the cap: exactly one request sent, built by build_request",
              len(fm.created) == 1 and fm.created[0] == sent)
        check("the count was taken on the same request minus max_tokens",
              len(fm.counted) == 1
              and fm.counted[0] == {k: v for k, v in sent.items() if k != "max_tokens"})
        lines = [json.loads(x) for x in (tmpdir / "real_a.jsonl").read_text().splitlines()]
        check("one ledger line with the returned usage and its cost",
              len(lines) == 1 and lines[0]["usage"] == {"input": 12, "output": 5,
                                                        "cache_creation": 0, "cache_read": 3480}
              and close(lines[0]["cost_usd"], round((12 * 2 + 3480 * 0.2 + 5 * 10) / 1e6, 6))
              and lines[0]["cache"] == CACHE_MOVING and lines[0]["label"] == "fake")
        check("usage returned to the caller matches the ledger", reply["usage"] == lines[0]["usage"])

        fm = use_fake(3482, tmpdir / "real_b.jsonl", prior=14.99)
        check("near the cap: refused with BudgetExceeded",
              raises(lambda: call_llm(one, TOOL_SCHEMAS, system, cache=CACHE_MOVING),
                     BudgetExceeded))
        check("near the cap: nothing sent, ledger unchanged",
              fm.created == [] and len((tmpdir / "real_b.jsonl").read_text().splitlines()) == 1)

        fm = use_fake(3482, tmpdir / "real_c.jsonl", fail_count=True)
        check("count failure: the call raises",
              raises(lambda: call_llm(one, TOOL_SCHEMAS, system), RuntimeError))
        check("count failure: nothing sent, nothing recorded",
              fm.created == [] and (tmpdir / "real_c.jsonl").read_text() == "")

        fm = use_fake(3482, tmpdir / "real_d.jsonl", prior=14.99)
        run = loop.run_audit(ToolLayer(cache_dir=_PROJECT_ROOT / "outputs" / "agent_cache"),
                             mock=False, cache=CACHE_MOVING)
        check("loop: a refused first request ends the run as budget_cap, no turn taken",
              run.termination == loop.BUDGET_CAP and run.turns == 0 and fm.created == [])

        fm = use_fake(3482, tmpdir / "real_e.jsonl", prior=14.99)
        saved = (loop._preflight, loop._require_api_key, loop.print_real_run_warning)
        loop._preflight = lambda *a, **k: None
        loop._require_api_key = lambda: None
        loop.print_real_run_warning = lambda *a, **k: None
        dirs_before = sorted(p.name for p in runs_dir.iterdir()) if runs_dir.exists() else []
        try:
            loop.main(["--real", "--cache", CACHE_MOVING])
            refused, message = False, ""
        except SystemExit as exc:
            refused, message = True, str(exc)
        finally:
            loop._preflight, loop._require_api_key, loop.print_real_run_warning = saved
        check("runner: a real run over the cap is refused at start",
              refused and "Refused" in message and fm.created == [], message)
        dirs_after = sorted(p.name for p in runs_dir.iterdir()) if runs_dir.exists() else []
        check("runner: the refused run left no run directory", dirs_after == dirs_before)
    finally:
        me._client = orig_client
        me.LEDGER_PATH = real_ledger

    print("\n[7] guarantees")
    check("no file under outputs/agent_runs/ was opened", not opened, sorted(opened)[:3])
    check("no real anthropic client was constructed", clients_built == [])
    check("the real ledger file was not created or modified",
          stat(real_ledger) == ledger_before)

    tmp.cleanup()
    print(f"\n{len(passed)} passed, {len(failed)} failed")
    if failed:
        print("FAILED:", *failed, sep="\n  ")
    return 1 if failed else 0


if __name__ == "__main__":
    import sys

    if sys.argv[1:] != ["--selftest"]:
        raise SystemExit("usage: python -m agent.llm --selftest")
    # Run inside the importable module, so the patches below reach the
    # same module object the loop uses.
    from agent.llm import selftest as _selftest
    sys.exit(_selftest())
