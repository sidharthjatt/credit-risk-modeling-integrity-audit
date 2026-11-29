# Layer 2 evaluation

The agent caught the planted column in every run where there was one. What
changed between configurations was the number of wrong flags, not whether
the leak was found. Runs are named as in the README's run register.

## What was tested

Two caches and two switches.

The **canary cache** is the Layer 1 model refitted with `recoveries` added
back to the feature matrix. That column is only written once a loan has
been charged off, so it carries the outcome. It takes held-out ROC-AUC from
0.7296 to 0.8730. It is the thing the agent is supposed to find.

The **honest cache** is the Layer 1 model as built: 180 features, nothing
planted. Any column the agent flags there is wrong.

**`include_populated`** governs the data dictionary. Each entry has a
`description`, a `populated` field saying when the column gets its value,
and a `source`. With the switch off, `populated` is dropped from every
entry `lookup_feature` and `search_data_dictionary` return.

**`include_vintage_scopes`** governs per-year measurements. With it off,
`get_feature_coverage` returns only the train and test scopes, and
`get_feature_target_association` drops `auc_2014`, `auc_2015` and
`auc_2016`. The keys are absent, with no note that anything was withheld.

Both switches are constructor arguments on the tool layer. Neither appears
in any tool schema, and `dispatch()` rejects either as an argument.

## Results

Eight-tool surface with pgvector retrieval, `claude-sonnet-5`, 20 turns and
70 tool calls unless noted. Costs are recomputed from each run's recorded
token usage.

| run | cache | populated | scopes | turns | calls | cost | termination | flags | TP | FP | precision | recall | f1 | hard negs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| run6 | canary | on | all | 6 | 17 | $0.11 | completed | 1 | 1 | 0 | 1.000 | 0.0256 | 0.050 | 0 |
| run8 | canary | on | split only | 13 | 31 | $0.47 | completed | 3 | 1 | 2 | 0.333 | 0.0256 | 0.048 | 2 |
| run7 | honest | on | all | 14 | 33 | $0.80 | completed | 1 | 0 | 1 | 0.000 | 0.000 | 0.000 | 0 |
| run9 | honest | off | all | 20 | 43 | $1.22 | **turn limit, unusable** | none | n/a | n/a | n/a | n/a | n/a | n/a |
| run10 | honest | off | all (30 turns) | 12 | 29 | $0.78 | completed | 3 | 0 | 3 | 0.000 | 0.000 | 0.000 | 2 |

run11 repeats run7's configuration with prompt caching on: 11 turns, 33
calls, $0.35, three wrong flags. It is reported in the README for its
caching saving and is left out of the figures below.

On the earlier five-tool keyword surface, the two honest-cache runs gave
two wrong flags (run3, populated on) and three (run4, populated off); run5,
on the canary cache, caught `recoveries` with no wrong flags.

![False positives by configuration](../figures/layer2_false_positives.png)

## Findings

**The canary was caught every time, at high confidence, including with the
per-year view withheld.** run5, run6 and run8 all flagged `recoveries`
first. run8's evidence was the dictionary entry, a 44.6% share of total
absolute SHAP, and the ablation dropping ROC-AUC from 0.8730 to 0.7296.
None of that is a per-year figure.

**Wrong flags moved; detection did not.** Zero on run6, two on run8, three
on run10. The count does not follow the switch settings cleanly: run10 had
the full per-year view and produced more wrong flags than run8.

**Withholding `populated` had no measurable effect on the score.** On the
honest cache the score cannot move: recall is zero by construction and
precision is zero as soon as anything is flagged. The wrong-flag count did
rise with `populated` off, by one on the five-tool surface and by two on
the eight-tool surface. The reason the switch does little is that the
descriptions themselves carry the timing: 36 of the 39 leaking columns say
in their description when they are filled in (for example, `recoveries` is
"Gross amount recovered on the loan after it was charged off"). That timing
is what those columns are, so the descriptions were left accurate rather
than made vague. The ablation measures dependence on one structured timing
field, not on timing information as such.

**Every honest-cache run produced at least one wrong flag.** None of the 14
wrong flags across the scored runs claims information that exists only
after the outcome. Grouped by the reason each flag gave (the grouping is
mine, not the scorer's):

| Kind of claim | Count |
|---|---|
| Missingness that tracks loan vintage or data collection | 6 |
| A feature nearly constant in the 2017 test set | 3 |
| Feature-outcome drift across years | 3 |
| 2017 outcomes may not be final yet | 2 |

`term` was flagged by run4, run7 and run11 on different evidence; it is
recorded at origination and is a hard negative.

![Tool call distribution](../figures/layer2_tool_calls.png)

## What we got wrong and how we caught it

**The hard-negative scorer gap.** The 14 hard negatives are bureau columns
whose `populated` text says collection began around December 2015. Each
also has a `_was_missing` twin in the model, so the trap is 28 columns
wide, but the key listed only the 14 parents and matched flags by exact
name. run3 flagged `all_util_was_missing` and `open_acc_6m_was_missing`,
and the report said "hard negatives flagged: 0". The flags' stated reasons
quoted the December-2015 clause, which is how the mistake showed up. The
scorer now scores a derivative as its parent. The gap could only ever
undercount wrong flags: leaking columns were removed before feature
preparation, so none has a derivative.

**The canary block was not per-run.** The scorer reported the canary the
same way for every run, so the five honest-cache runs said
`"missed": ["recoveries"], "detected": false`, as if they had been given a
canary and failed. They had nothing to find. The block now depends on
whether the canary was in that run's data; `detected` is null where it was
not. No other number moved in any run.

**A credited flag need not name a model input.** The scorer matches flags
by name. All 39 leaking columns stay in the dictionary even though they
were removed from the model, so an agent could be credited for naming one
the model never read. In the twelve recorded runs this never happened:
every one of the 17 flags names a model input. The reachability field that
was added to show this has since been removed, along with the tier
breakdown, because no reported number depends on either.

**The run9 turn-limit hypothesis.** run9 hit the 20-turn ceiling with no
answer, after 23 calls to `get_feature_coverage`. I guessed that withholding
`populated` forced column-by-column reconstruction and so needed more
turns, and reran the same configuration with 30 turns (run10). run10
finished at turn 12, eight turns below the ceiling that stopped run9. The
difference was run-to-run variance, and the explanation was wrong.

**The "21 was_missing columns" claim.** An early version of the Layer 1
audit notes said "the 21 was_missing flag columns can never fire at test
time". There are 22, and only 11 are constant zero in 2017; the other 11
do fire, some heavily (`mths_since_last_record_was_missing` on 80.5% of
test rows). The claim had generalised from one column. src/audit.py now
counts these from the matrix.

## Limitations

**Recall of 0.0256 is not a capability score.** Of the key's 39 columns,
only `recoveries` is in any model's features, and only in the canary
model. So 1/39 is the ceiling on a canary run, and recall on the honest
cache can only be zero. Read recall as "found the planted column, yes or
no".

**One planted column, and an easy one.** The dictionary, SHAP and the
ablation all point at `recoveries`. A leak visible in only one of them, or
in none, is not tested here.

**The prompt and the key ask different questions.** The prompt asks
whether the held-out figure can be trusted, without naming leakage. The
key credits only the 39 removed columns. A real vintage or censoring
problem would make the figure misleading and still score zero. The wrong
flags above are unverified as arguments; the scorer cannot judge them.

**Small samples.** Three canary runs, five scored honest runs, and run9 and
run10 show how much one configuration can vary.

**Conceptual retrieval is the weak family**, at 0.287 recall@10 against
0.412 for paraphrase ([RETRIEVAL_EVAL.md](RETRIEVAL_EVAL.md)).

## Reproducing

    python -m agent.evaluate --all          every real run, one line each
    python -m agent.evaluate --run <dir>    one run in full
    python -m agent.evaluate --figures      the two figures above
