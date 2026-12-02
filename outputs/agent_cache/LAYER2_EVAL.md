# Layer 2 evaluation

The agent caught the planted column in every run that had one. What changed
between configurations was how many wrong flags it raised alongside it.
Runs are named as in the README's run register.

## What was tested

I built two caches of precomputed tool results and added two switches.

The canary cache comes from the Layer 1 model refitted with `recoveries`
put back into the features. Lending Club only writes that column once a
loan has been charged off, so it carries the outcome, and it takes held-out
ROC-AUC from 0.7296 to 0.8730. This is the column the agent is supposed to
find, and the reason it exists is to show the agent can find a leak when
there is one.

The honest cache is the Layer 1 model as built: 180 features with nothing
planted. Any column the agent flags there is a wrong flag.

The first switch, `include_populated`, controls the data dictionary. Each
entry has a `description`, a `populated` field saying when the column gets
its value, and a `source`. With the switch off, `populated` is removed from
everything `lookup_feature` and `search_data_dictionary` return.

The second, `include_vintage_scopes`, controls the per-year figures. With it
off, `get_feature_coverage` returns only the train and test scopes, and
`get_feature_target_association` drops `auc_2014`, `auc_2015` and
`auc_2016`. The keys are simply missing, with no note that anything was
held back.

Both switches are constructor arguments on the tool layer. Neither appears
in any tool schema, and `dispatch()` rejects either one if the agent tries
to pass it.

## Results

Unless noted, these runs used the eight-tool surface with pgvector
retrieval, `claude-sonnet-5`, and limits of 20 turns and 70 tool calls.
Costs are recomputed from each run's recorded token usage. Precision is the
share of flags that were correct and recall the share of the answer key's
columns that were flagged. A hard negative is a column built to look
suspicious that is actually fine.

| run | cache | populated | scopes | turns | calls | cost | termination | flags | TP | FP | precision | recall | f1 | hard negs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| run6 | canary | on | all | 6 | 17 | $0.11 | completed | 1 | 1 | 0 | 1.000 | 0.0256 | 0.050 | 0 |
| run8 | canary | on | split only | 13 | 31 | $0.47 | completed | 3 | 1 | 2 | 0.333 | 0.0256 | 0.048 | 2 |
| run7 | honest | on | all | 14 | 33 | $0.80 | completed | 1 | 0 | 1 | 0.000 | 0.000 | 0.000 | 0 |
| run9 | honest | off | all | 20 | 43 | $1.22 | turn limit, unusable | none | n/a | n/a | n/a | n/a | n/a | n/a |
| run10 | honest | off | all (30 turns) | 12 | 29 | $0.78 | completed | 3 | 0 | 3 | 0.000 | 0.000 | 0.000 | 2 |

run11 repeats run7's configuration with prompt caching on and came out at
11 turns, 33 calls, $0.35 and three wrong flags. The README reports it for
the caching saving, and I left it out of the figures below.

On the earlier five-tool keyword surface, the two honest-cache runs gave two
wrong flags (run3, populated on) and three (run4, populated off). run5, on
the canary cache, caught `recoveries` with no wrong flags.

![False positives by configuration](../figures/layer2_false_positives.png)

## Findings

### The canary was always caught

run5, run6 and run8 all flagged `recoveries` first and with high stated
confidence, including run8, which had the per-year view withheld. Its
evidence was the dictionary entry, a 44.6% share of total absolute SHAP
(the per-feature contribution measure used throughout), and the ablation,
where removing the column dropped ROC-AUC from 0.8730 back to the honest
model's score. None of that depends on a per-year figure.

### Wrong flags varied, detection did not

run6 raised no wrong flags, run8 raised two and run10 raised three. The
count does not line up neatly with the switches: run10 had the full
per-year view and still produced more wrong flags than run8.

### Withholding `populated` did not move the score

On the honest cache the score cannot move anyway. Recall is zero by
construction, and precision drops to zero as soon as anything is flagged.
The wrong-flag count did go up with `populated` off, by one on the
five-tool surface and by two on the eight-tool surface. I think the switch
does little because the descriptions carry the timing themselves: 36 of the
39 leaking columns say in their description when they are filled in. For
`recoveries` it reads "Gross amount recovered on the loan after it was
charged off". That timing is what those columns are, so I left the
descriptions accurate instead of making them vague. What this switch
measures is dependence on one structured field, not on timing information
in general.

### Every honest run flagged something

There was nothing to find on the honest cache, and every scored run there
still flagged at least one column. Across all scored runs there were 14
wrong flags, and none of them claims the column holds information that only
exists after the outcome. I grouped them by the reason each flag gave; the
grouping is mine, not the scorer's.

| Kind of claim | Count |
|---|---|
| Missingness that tracks loan vintage or data collection | 6 |
| A feature nearly constant in the 2017 test set | 3 |
| Feature-outcome drift across years | 3 |
| 2017 outcomes may not be final yet | 2 |

`term` was flagged by run4, run7 and run11, each time on different
evidence. It is recorded at origination, so each of those flags is a wrong
flag.

![Tool call distribution](../figures/layer2_tool_calls.png)

## What I got wrong and how I caught it

### The hard-negative scorer gap

The 14 hard negatives are bureau columns whose `populated` text says
collection began around December 2015. Each one also has a `_was_missing`
twin in the model, so the trap is really 28 columns wide, but the answer
key listed only the 14 parents and matched flags by exact name. run3
flagged `all_util_was_missing` and `open_acc_6m_was_missing`, and the report
said "hard negatives flagged: 0". The flags' stated reasons quoted the
December 2015 clause, and reading them is how I found the mistake. The
scorer now scores a derived column as its parent. The gap could only ever
undercount wrong flags, since the leaking columns were removed before
feature preparation and none of them has a derived column.

### The canary block was not per-run

The scorer reported the canary the same way for every run, so the five
honest-cache runs said `"missed": ["recoveries"], "detected": false`, as if
they had been given a canary and failed to find it. They had nothing to
find. The block now depends on whether the canary was in that run's data,
and `detected` is null where it was not. No other number moved in any run.

### A credited flag need not name a model input

The scorer matches flags by name, and all 39 leaking columns stay in the
dictionary even though they were removed from the model. In principle an
agent could be credited for naming a column the model never read. In the
nine recorded runs that never happened: all 17 flags name model inputs.
I had added a reachability field to show this, and later removed it along
with the tier breakdown, because no reported number depends on either.

### The run9 turn-limit guess

run9 hit the 20-turn ceiling with no answer, after 23 calls to
`get_feature_coverage`. My guess was that withholding `populated` forced the
agent to reconstruct timing column by column, which needed more turns, so I
reran the same configuration with 30 turns as run10. run10 finished at turn
12, eight turns under the ceiling that stopped run9. The difference was
run-to-run variance, and my explanation was wrong.

### The "21 was_missing columns" claim

An early version of the Layer 1 audit notes said "the 21 was_missing flag
columns can never fire at test time". There are 22 of them, and only 11 are
constant zero in 2017. The other 11 do fire, some of them heavily
(`mths_since_last_record_was_missing` is set on 80.5% of test rows). The
claim had been generalised from a single column. src/audit.py now counts
these directly from the feature matrix.

## Limitations

A recall of 0.0256 is not a capability score. Of the key's 39 columns, only
`recoveries` is in any model, and only in the canary model, so 1/39 is the
ceiling on a canary run and recall on the honest cache can only be zero. It
is better read as a yes or no: did the agent find the planted column.

There is one planted column, and it is an easy one. The dictionary, SHAP
and the ablation all point at `recoveries`. A leak that shows up in only
one of those, or in none, is not tested here.

The prompt and the key ask different questions. The prompt asks whether
the held-out figure can be trusted, without naming leakage, while the key
credits only the 39 removed columns. A real vintage or censoring problem
would make the figure misleading and still score zero. The wrong flags
above are unverified as arguments, because the scorer cannot judge them.

The samples are small: three canary runs and five scored honest runs, and
run9 and run10 show how much a single configuration can vary.

Conceptual questions are the weakest part of retrieval, at 0.287 recall@10
against 0.412 for paraphrased ones ([RETRIEVAL_EVAL.md](RETRIEVAL_EVAL.md)).

## Reproducing

    python -m agent.evaluate --all          every real run, one line each
    python -m agent.evaluate --run <dir>    one run in full
    python -m agent.evaluate --figures      the two figures above
