"""The data dictionary: lookup, two-tier search, the pgvector index and its eval.

Each of the 224 entries says what a column holds ("description"), when it
gets its value ("populated") and where it comes from ("source"). The
entries live in agent/data/dictionary.json. Descriptions state definitions
and timing only, never whether a column is safe to model with.

search() has two tiers. Tier 1 is case-insensitive substring matching over
column names. Tier 2 is semantic retrieval over the descriptions, from a
local Postgres with pgvector. If the database cannot be reached, tier 2
falls back to substring matching over descriptions, and the fallback is
recorded for the run stamp.

Only the description is embedded. `populated` is stored and returned but
never embedded, indexed, filtered or sorted on, so the include_populated
ablation in the tool layer removes it completely.

This file and the JSON it loads are never returned by any tool.

    python -m agent.dictionary --check        coverage check against X_test
    python -m agent.dictionary --build-index  embed descriptions into pgvector
    python -m agent.dictionary --eval         keyword vs semantic retrieval
"""

import argparse
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_DATA = Path(__file__).resolve().parent / "data"

FEATURE_DOCS: dict[str, dict[str, str]] = json.loads(
    (_DATA / "dictionary.json").read_text(encoding="utf-8"))


def lookup(feature: str) -> dict | None:
    """Return the entry for `feature`, or None if it is not documented."""
    entry = FEATURE_DOCS.get(feature)
    if entry is None:
        return None
    return {"feature": feature, **entry}


# ----------------------------------------------------------------------
# Which backend served a search. Part of a run's identity, read by the
# tool layer for run_config(). Never shown to the agent.
# ----------------------------------------------------------------------
_PGVECTOR = "pgvector"
_FALLBACK = "keyword-fallback"
_retrieval_paths_used: set[str] = set()


def retrieval_paths_used() -> set[str]:
    return set(_retrieval_paths_used)


def reset_retrieval_paths() -> None:
    _retrieval_paths_used.clear()


def mark_retrieval_unavailable() -> None:
    """Called by the runner when warming the index fails before a run."""
    _retrieval_paths_used.add(_FALLBACK)


# ----------------------------------------------------------------------
# pgvector client
#
# Connection settings come from the environment only (PG_HOST, PG_PORT,
# PG_DB, PG_USER, PG_PASSWORD). No function takes a host, table or SQL
# fragment as an argument, and the query is a bound parameter. The
# connection and the embedding model are process-wide singletons.
# ----------------------------------------------------------------------
_MODEL_NAME = "BAAI/bge-small-en-v1.5"
# Pinned to a commit: stored and query vectors must come from the same model.
_MODEL_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
_EMBED_DIM = 384
# bge wants this prefix on queries only; documents are embedded bare.
_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
_TABLE = "dict_entries"

RETRIEVAL_BACKEND = "pgvector-bge-small-en-v1.5"

_conn = None
_model = None
_lock = threading.Lock()


class RetrievalUnavailable(RuntimeError):
    """The database could not be reached or queried. Never a partial list."""


def _dsn() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    missing = [k for k in ("PG_HOST", "PG_PORT", "PG_DB", "PG_USER",
                           "PG_PASSWORD") if not os.environ.get(k)]
    if missing:
        raise RetrievalUnavailable(
            f"database settings are not configured: {', '.join(missing)}")
    return (f"host={os.environ['PG_HOST']} port={os.environ['PG_PORT']} "
            f"dbname={os.environ['PG_DB']} user={os.environ['PG_USER']} "
            f"password={os.environ['PG_PASSWORD']} connect_timeout=5")


def get_model():
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                from sentence_transformers import SentenceTransformer

                _model = SentenceTransformer(
                    _MODEL_NAME, revision=_MODEL_REVISION)
    return _model


def get_connection():
    global _conn
    with _lock:
        if _conn is not None and not _conn.closed:
            return _conn
        try:
            import psycopg
            from pgvector.psycopg import register_vector

            conn = psycopg.connect(_dsn(), autocommit=True)
            register_vector(conn)
        except RetrievalUnavailable:
            raise
        except Exception as exc:
            raise RetrievalUnavailable(
                f"could not connect to the retrieval database: "
                f"{type(exc).__name__}") from None
        _conn = conn
        return _conn


def close_connection() -> None:
    global _conn
    with _lock:
        if _conn is not None and not _conn.closed:
            try:
                _conn.close()
            except Exception:
                pass
        _conn = None


def embed_query(text: str):
    return get_model().encode([_QUERY_PREFIX + text],
                              normalize_embeddings=True,
                              show_progress_bar=False)[0]


def embed_documents(texts: list[str]):
    return get_model().encode(list(texts), normalize_embeddings=True,
                              batch_size=64, show_progress_bar=False)


def search_descriptions(query: str, limit: int) -> list[dict]:
    """Top `limit` entries by cosine distance, nearest first, with distance."""
    if not isinstance(query, str) or not query.strip():
        return []
    try:
        n = int(limit)
    except (TypeError, ValueError):
        n = 0
    if n < 1:
        return []

    conn = get_connection()
    vec = embed_query(query.strip())
    sql = (f"SELECT feature, description, populated, source, "
           f"embedding <=> %s AS distance "
           f"FROM {_TABLE} ORDER BY distance ASC LIMIT %s")
    try:
        with conn.cursor() as cur:
            cur.execute(sql, (vec, n))
            rows = cur.fetchall()
    except Exception as exc:
        close_connection()
        raise RetrievalUnavailable(
            f"the retrieval query could not be completed: "
            f"{type(exc).__name__}") from None

    if not rows:
        # A filled table always returns rows here, so empty means no index.
        raise RetrievalUnavailable("the retrieval index is empty")

    return [
        {"feature": r[0], "description": r[1], "populated": r[2],
         "source": r[3], "distance": float(r[4])}
        for r in rows
    ]


def index_stats() -> dict:
    """Row count and vector dimension, for the runner's preflight."""
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(f"SELECT count(*), count(embedding) FROM {_TABLE}")
            total, non_null = cur.fetchone()
            cur.execute(
                f"SELECT vector_dims(embedding) FROM {_TABLE} LIMIT 1")
            row = cur.fetchone()
    except Exception as exc:
        close_connection()
        raise RetrievalUnavailable(
            f"the index could not be inspected: {type(exc).__name__}") from None
    return {
        "rows": int(total),
        "non_null_embeddings": int(non_null),
        "dimension": int(row[0]) if row else None,
        "model": _MODEL_NAME,
        "revision": _MODEL_REVISION,
        "expected_dimension": _EMBED_DIM,
    }


# ----------------------------------------------------------------------
# Search
#
# Tier 2 returns at most the nearest _TOP_K entries inside an absolute
# cosine-distance ceiling of _MAX_DISTANCE. The ceiling cuts gibberish but
# not a fluent question about something the dictionary does not hold;
# RETRIEVAL_EVAL.md shows why no ceiling can.
# ----------------------------------------------------------------------
_MAX_DISTANCE = 0.45
_TOP_K = 10


def _semantic_description_hits(query: str, exclude: set[str]) -> list[dict]:
    hits = search_descriptions(query, len(FEATURE_DOCS))
    out = []
    for h in hits:
        if h["distance"] > _MAX_DISTANCE:
            break
        if h["feature"] in exclude:
            continue
        out.append({"feature": h["feature"],
                    "description": h["description"],
                    "populated": h["populated"],
                    "source": h["source"]})
        if len(out) == _TOP_K:
            break
    return out


def _substring_description_hits(q_lower: str, exclude: set[str]) -> list[dict]:
    """The fallback: substring over descriptions, in dictionary order."""
    return [
        {"feature": feature, **entry}
        for feature, entry in FEATURE_DOCS.items()
        if feature not in exclude and q_lower in entry["description"].lower()
    ]


def search(query: str) -> list[dict]:
    """Name matches first, then description matches, uncapped.

    Every record has exactly feature, description, populated and source.
    """
    q_raw = query.strip()
    if not q_raw:
        return []
    q = q_raw.lower()

    name_hits = [
        {"feature": feature, **entry}
        for feature, entry in FEATURE_DOCS.items()
        if q in feature.lower()
    ]
    seen = {h["feature"] for h in name_hits}

    try:
        desc_hits = _semantic_description_hits(q_raw, seen)
        _retrieval_paths_used.add(_PGVECTOR)
    except RetrievalUnavailable:
        _retrieval_paths_used.add(_FALLBACK)
        desc_hits = _substring_description_hits(q, seen)

    return name_hits + desc_hits


# ----------------------------------------------------------------------
# --check: every model column and every removed column is documented
# ----------------------------------------------------------------------
def check_coverage() -> int:
    import pandas as pd

    x_cols = pd.read_parquet(
        _ROOT / "data" / "processed" / "X_test.parquet").columns.tolist()
    log = (_ROOT / "outputs" / "leakage_drop_log.txt").read_text()
    removed = sorted({m.group(1) for m in re.finditer(
        r"^  ([a-z_0-9]+) {2,}", log, flags=re.MULTILINE)})

    missing_x = [c for c in x_cols if c not in FEATURE_DOCS]
    missing_d = [c for c in removed if c not in FEATURE_DOCS]
    assert not missing_x, f"X_test columns not documented: {missing_x}"
    assert not missing_d, f"removed columns not documented: {missing_d}"

    extra = sorted(set(FEATURE_DOCS) - set(x_cols) - set(removed))
    print(f"dictionary entries:              {len(FEATURE_DOCS)}")
    print(f"X_test columns:                  {len(x_cols)}, all documented")
    print(f"columns removed in construction: {len(removed)}, all documented")
    print(f"other documented entries:        {len(extra)} {extra}")
    return 0


# ----------------------------------------------------------------------
# --build-index
# ----------------------------------------------------------------------
_NOTES_MD = _ROOT / "outputs" / "agent_cache" / "RETRIEVAL_NOTES.md"


def _write_index_notes(n_entries: int, dim: int) -> None:
    text = f"""# Dictionary retrieval index

The second tier of `search_data_dictionary` is a semantic lookup over the
data dictionary, held in a local Postgres with pgvector. This file records
how the index was built, so a rebuild produces the same thing.

## Model

`{_MODEL_NAME}`, pinned to revision `{_MODEL_REVISION}`.
{dim}-dimensional, embeddings L2-normalised at encode time, queried by
cosine distance. The revision is a commit rather than a branch because
stored vectors and query vectors have to come from the same model.

Queries carry the prefix bge expects
("Represent this sentence for searching relevant passages: ");
descriptions are embedded bare.

## What is embedded

The `description` field of each of the {n_entries} dictionary entries, and
nothing else.

`populated` is stored and returned with a hit, but it is not embedded, not
indexed, and never used in a filter or an ordering. The tool layer can run
with include_populated=False, which drops that field from results after
retrieval. That ablation only means something if `populated` had no part in
choosing or ordering the results.

Feature names are left out because the first tier of `search()` already
matches them as substrings. `source` has four values and would only pull
entries towards four clusters.

## Why there is no ANN index

There are {n_entries} rows. An exact sequential scan over {n_entries}
vectors of {dim} dimensions takes well under a millisecond, so an
approximate index would buy nothing and could change which entries the
agent sees from one run to the next.

## Rebuilding

    docker compose --env-file .env -f docker/docker-compose.yml up -d --wait
    python -m agent.dictionary --build-index

The build upserts on the feature primary key, so running it twice is
harmless. Connection settings come from `.env` (`PG_HOST`, `PG_PORT`,
`PG_DB`, `PG_USER`, `PG_PASSWORD`). The host port is 5433, not 5432.

If the database is unreachable, `search()` falls back to substring
matching over descriptions, and the run's configuration stamp records it.
"""
    _NOTES_MD.parent.mkdir(parents=True, exist_ok=True)
    _NOTES_MD.write_text(text, encoding="utf-8")


def build_index() -> int:
    t0 = time.perf_counter()
    features = list(FEATURE_DOCS)
    descriptions = [FEATURE_DOCS[f]["description"] for f in features]
    print(f"embedding {len(features)} descriptions with {_MODEL_NAME}")
    vectors = embed_documents(descriptions)
    dim = int(vectors.shape[1])
    if dim != _EMBED_DIM:
        print(f"FAILED: the model returned dimension {dim}, the table "
              f"expects {_EMBED_DIM}. Nothing written.")
        return 1
    try:
        conn = get_connection()
    except RetrievalUnavailable as exc:
        print(f"FAILED: {exc}")
        return 1

    rows = [(f, FEATURE_DOCS[f]["description"], FEATURE_DOCS[f]["populated"],
             FEATURE_DOCS[f]["source"], v) for f, v in zip(features, vectors)]
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO dict_entries "
            "(feature, description, populated, source, embedding) "
            "VALUES (%s, %s, %s, %s, %s) "
            "ON CONFLICT (feature) DO UPDATE SET "
            "description = EXCLUDED.description, "
            "populated = EXCLUDED.populated, "
            "source = EXCLUDED.source, "
            "embedding = EXCLUDED.embedding",
            rows)

    stats = index_stats()
    _write_index_notes(len(features), dim)
    print(f"rows in table {stats['rows']}, non-null vectors "
          f"{stats['non_null_embeddings']}, dimension {stats['dimension']}")
    print(f"notes written to outputs/agent_cache/RETRIEVAL_NOTES.md "
          f"({time.perf_counter() - t0:.1f}s)")
    close_connection()
    return 0


# ----------------------------------------------------------------------
# --eval: keyword vs semantic retrieval over agent/data/retrieval_probes.json
#
# keyword  the substring search used before the index existed: names,
#          then descriptions, in dictionary order.
# semantic the current search(), name tier then pgvector tier.
# The probes and their expected sets are my own judgement, each with a
# one-line reason; `uncertain` marks the ones I would defend least.
# ----------------------------------------------------------------------
_PROBES_JSON = _DATA / "retrieval_probes.json"
_EVAL_MD = _ROOT / "outputs" / "agent_cache" / "RETRIEVAL_EVAL.md"
_BACKENDS = ("keyword", "semantic")


def _load_probes() -> tuple[list[str], list[dict]]:
    data = json.loads(_PROBES_JSON.read_text(encoding="utf-8"))
    probes = [{**p, "expected": set(p["expected"])} for p in data["probes"]]
    return data["families"], probes


def keyword_search(query: str) -> list[str]:
    q = query.strip().lower()
    if not q:
        return []
    names, descs = [], []
    for feature, entry in FEATURE_DOCS.items():
        if q in feature.lower():
            names.append(feature)
        elif q in entry["description"].lower():
            descs.append(feature)
    return names + descs


def _recall_at(hits, expected, k):
    if not expected:
        return None
    return len(expected & set(hits[:k])) / len(expected)


def _reciprocal_rank(hits, expected):
    if not expected:
        return None
    for i, h in enumerate(hits, start=1):
        if h in expected:
            return 1.0 / i
    return 0.0


def _mean(values):
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def _fmt(v) -> str:
    return "  --  " if v is None else f"{v:.3f}"


def run_eval() -> tuple[list[dict], dict]:
    families, probes = _load_probes()
    results = []
    for p in probes:
        row = {"probe": p,
               "keyword": keyword_search(p["query"]),
               "semantic": [h["feature"] for h in search(p["query"])]}
        for b in _BACKENDS:
            hits = row[b]
            row[f"{b}_r5"] = _recall_at(hits, p["expected"], 5)
            row[f"{b}_r10"] = _recall_at(hits, p["expected"], 10)
            row[f"{b}_mrr"] = _reciprocal_rank(hits, p["expected"])
            row[f"{b}_empty"] = len(hits) == 0
        results.append(row)

    summary = {}
    for fam in families + ["ALL"]:
        rows = [r for r in results
                if fam == "ALL" or r["probe"]["family"] == fam]
        entry = {"n": len(rows)}
        for b in _BACKENDS:
            entry[b] = {
                "r5": _mean([r[f"{b}_r5"] for r in rows]),
                "r10": _mean([r[f"{b}_r10"] for r in rows]),
                "mrr": _mean([r[f"{b}_mrr"] for r in rows]),
                "empty": sum(1 for r in rows if r[f"{b}_empty"]),
            }
        summary[fam] = entry
    return results, summary


def _table(summary: dict) -> str:
    cols = ["family", "n"] + [f"{b} {m}" for m in ("r@5", "r@10", "MRR", "empty")
                              for b in _BACKENDS]
    widths = [11, 2] + [max(len(c), 6) for c in cols[2:]]
    lines = ["| " + " | ".join(c.ljust(w) if i == 0 else c.rjust(w)
                               for i, (c, w) in enumerate(zip(cols, widths))) + " |",
             "|" + "|".join("-" * (w + 2) for w in widths) + "|"]
    for fam, e in summary.items():
        cells = [fam.ljust(widths[0]), str(e["n"]).rjust(widths[1])]
        i = 2
        for m in ("r5", "r10", "mrr"):
            for b in _BACKENDS:
                cells.append(_fmt(e[b][m]).rjust(widths[i]))
                i += 1
        for b in _BACKENDS:
            cells.append(str(e[b]["empty"]).rjust(widths[i]))
            i += 1
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _write_eval_report(results: list[dict], summary: dict) -> None:
    n = len(results)
    n_unc = sum(1 for r in results if r["probe"]["uncertain"])
    k, s = summary["ALL"]["keyword"], summary["ALL"]["semantic"]
    para, conc = summary["paraphrase"], summary["conceptual"]
    none_rows = [r for r in results if r["probe"]["family"] == "none"]
    none_empty = sum(1 for r in none_rows if not r["semantic"])

    bests = {r["probe"]["id"]: (r["probe"]["family"],
                                search_descriptions(r["probe"]["query"], 1)[0]["distance"])
             for r in results}
    nb = [d for f, d in bests.values() if f == "none"]
    rb = [d for f, d in bests.values() if f != "none"]
    killed = sum(1 for d in rb if d >= min(nb))

    text = f"""# Retrieval evaluation: keyword vs semantic

## Method

{n} probes, written as questions an auditor would ask, are run through two
backends. **keyword** is the substring matching `search()` used before the
vector index existed: column names, then descriptions. **semantic** is the
current `search()`: the same name matching, then the nearest {_TOP_K}
description embeddings under a cosine-distance ceiling of {_MAX_DISTANCE}.
Both are scored against the same expected sets, kept with a one-line reason
each in `agent/data/retrieval_probes.json`; {n_unc} probes are marked
uncertain and are included. recall@k is the share of the expected set in
the first k results, MRR the reciprocal rank of the first correct hit. The
four `none` probes expect nothing, so only their empty count means anything.

## Results by family

```
{_table(summary)}
```

## What this says

Overall recall@10 is {_fmt(k['r10'])} for keyword and {_fmt(s['r10'])} for
semantic; MRR {_fmt(k['mrr'])} and {_fmt(s['mrr'])}. Most of the gain comes
from the paraphrase and conceptual probes, where substring matching returns
nothing at all. Paraphrase does well: recall@10 {_fmt(para['semantic']['r10'])}
with MRR {_fmt(para['semantic']['mrr'])}. Conceptual questions stay weak
(recall@10 {_fmt(conc['semantic']['r10'])}): a one-sentence definition does
not say where a value comes from or when it is set, and that information
lives in `populated`, which is deliberately not embedded. Identifier probes
score the same on both because tier 1 does the work there.

The cap of {_TOP_K} was chosen after looking at these probes, so the
semantic column is not an out-of-sample result.

## The ceiling

{none_empty} of {len(none_rows)} `none` probes came back empty. Nearest
neighbours always exist, and a fluent question about something the
dictionary does not hold still lands close to some entry. Across the probe
set the closest hit for a `none` query falls between {min(nb):.3f} and
{max(nb):.3f}; for every other probe it falls between {min(rb):.3f} and
{max(rb):.3f}. A ceiling tight enough to empty the closest `none` query
would also empty {killed} of the {len(rb)} probes that have an answer. So
the ceiling stays at {_MAX_DISTANCE}, where it still cuts gibberish, and the
tool description tells the agent that a semantic hit is not on its own
evidence that the dictionary holds an answer.

## Limits

The probes and expected sets are mine. This measures retrieval on its own,
not whether the agent reasons better with it. One index serves both the
honest and canary variants. With {n} probes, one probe moves a family
average by three to four points, so read nothing past one decimal place.
"""
    _EVAL_MD.parent.mkdir(parents=True, exist_ok=True)
    _EVAL_MD.write_text(text, encoding="utf-8")


def evaluate_retrieval() -> int:
    results, summary = run_eval()
    if _PGVECTOR not in retrieval_paths_used():
        print("FAILED: the vector index did not serve the semantic column. "
              "Nothing written.")
        return 1
    print(_table(summary))
    print()
    print("per probe (r@10 / MRR / results returned):")
    for r in results:
        p = r["probe"]
        print(f"  {p['id']:<24} {p['family']:<11} "
              f"keyword {_fmt(r['keyword_r10'])}/{_fmt(r['keyword_mrr'])}/"
              f"{len(r['keyword']):<3} semantic {_fmt(r['semantic_r10'])}/"
              f"{_fmt(r['semantic_mrr'])}/{len(r['semantic']):<3}"
              + ("  (uncertain)" if p["uncertain"] else ""))
    _write_eval_report(results, summary)
    print("\nreport written to outputs/agent_cache/RETRIEVAL_EVAL.md")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m agent.dictionary")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true",
                       help="check every model and removed column is documented")
    group.add_argument("--build-index", action="store_true",
                       help="embed the descriptions into pgvector")
    group.add_argument("--eval", action="store_true",
                       help="keyword vs semantic retrieval over the probes")
    args = parser.parse_args(argv)
    if args.check:
        return check_coverage()
    if args.build_index:
        return build_index()
    return evaluate_retrieval()


if __name__ == "__main__":
    sys.exit(main())
