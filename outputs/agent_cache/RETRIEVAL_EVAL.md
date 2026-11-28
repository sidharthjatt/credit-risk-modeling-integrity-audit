# Retrieval evaluation: keyword vs semantic

## Method

28 probes, written as questions an auditor would ask, are run through two
backends. **keyword** is the substring matching `search()` used before the
vector index existed: column names, then descriptions. **semantic** is the
current `search()`: the same name matching, then the nearest 10
description embeddings under a cosine-distance ceiling of 0.45.
Both are scored against the same expected sets, kept with a one-line reason
each in `agent/data/retrieval_probes.json`; 7 probes are marked
uncertain and are included. recall@k is the share of the expected set in
the first k results, MRR the reciprocal rank of the first correct hit. The
four `none` probes expect nothing, so only their empty count means anything.

## Results by family

```
| family      |  n | keyword r@5 | semantic r@5 | keyword r@10 | semantic r@10 | keyword MRR | semantic MRR | keyword empty | semantic empty |
|-------------|----|-------------|--------------|--------------|---------------|-------------|--------------|---------------|----------------|
| lexical     |  5 |       0.671 |        0.821 |        0.743 |         0.943 |       0.800 |        0.900 |             1 |              0 |
| paraphrase  |  7 |       0.000 |        0.374 |        0.000 |         0.412 |       0.000 |        0.762 |             7 |              0 |
| conceptual  |  7 |       0.000 |        0.205 |        0.000 |         0.287 |       0.000 |        0.476 |             7 |              0 |
| identifier  |  5 |       0.585 |        0.585 |        0.723 |         0.723 |       1.000 |        1.000 |             0 |              0 |
| none        |  4 |        --   |         --   |         --   |          --   |        --   |         --   |             4 |              0 |
| ALL         | 28 |       0.262 |        0.462 |        0.305 |         0.551 |       0.375 |        0.757 |            19 |              0 |
```

## What this says

Overall recall@10 is 0.305 for keyword and 0.551 for
semantic; MRR 0.375 and 0.757. Most of the gain comes
from the paraphrase and conceptual probes, where substring matching returns
nothing at all. Paraphrase does well: recall@10 0.412
with MRR 0.762. Conceptual questions stay weak
(recall@10 0.287): a one-sentence definition does
not say where a value comes from or when it is set, and that information
lives in `populated`, which is deliberately not embedded. Identifier probes
score the same on both because tier 1 does the work there.

The cap of 10 was chosen after looking at these probes, so the
semantic column is not an out-of-sample result.

## The ceiling

0 of 4 `none` probes came back empty. Nearest
neighbours always exist, and a fluent question about something the
dictionary does not hold still lands close to some entry. Across the probe
set the closest hit for a `none` query falls between 0.240 and
0.352; for every other probe it falls between 0.183 and
0.436. A ceiling tight enough to empty the closest `none` query
would also empty 15 of the 24 probes that have an answer. So
the ceiling stays at 0.45, where it still cuts gibberish, and the
tool description tells the agent that a semantic hit is not on its own
evidence that the dictionary holds an answer.

## Limits

The probes and expected sets are mine. This measures retrieval on its own,
not whether the agent reasons better with it. One index serves both the
honest and canary variants. With 28 probes, one probe moves a family
average by three to four points, so read nothing past one decimal place.
