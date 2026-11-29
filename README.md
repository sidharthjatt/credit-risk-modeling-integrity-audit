# Honest Mistake

A credit default model built without leakage, and an agent that audits it
without being told what to look for.

## What this is and why

Many public models on the Lending Club data report very high AUCs because
they train on columns that are only filled in after a loan's outcome is
known. This project removes every such column, splits by time, and gets a
held-out ROC-AUC of 0.7296. Layer 1 is that model. Layer 2 gives an agent
eight read-only tools over the finished model and asks whether its held-out
figure can be trusted. To test whether the agent can find a leak at all, a
leaking column is planted back into a second copy of the model (the
canary). Every number below is produced by the code in this repository.

## The data and the leakage rule

Lending Club accepted loans, 2007-2018 (`accepted_2007_to_2018Q4.csv`,
about 1.68 GB, read only). Kept: loans that ended Fully Paid or Charged
Off, issued 2014-2017.

| Step | Rows |
|---|---|
| Raw | 2,260,701 |
| Fully Paid or Charged Off | 1,345,310 |
| Issued 2014-2017 | 1,061,042 |

The target is `is_default`: 1 for Charged Off. The default rate is 21.14%.

The rule: a column is dropped if its value would not exist when the loan
decision is made. 41 columns were dropped: 38 for that reason (payments
received, recoveries, refreshed FICO scores, the hardship and settlement
fields and a few others), and 3 more (`member_id` and `desc`, which are
empty, and `loan_status`, the source of the label). Each is listed with
its reason in `outputs/leakage_drop_log.txt`.

The split is by issue year: train on 2014-2016 (891,742 loans), test on
2017 (169,300). Default rates rise across years (18.45%, 20.18%, 23.28%,
23.12%), so the test year is harder than training. Hyperparameters were
tuned on 2016 held out from training; the 2017 test set was scored once.

## Layer 1 results

On the 2017 test set:

| Model | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|
| Logistic regression | 0.7136 | 0.4105 | 0.2259 |
| XGBoost, untuned | 0.7181 | 0.4275 | 0.2139 |
| XGBoost, tuned | **0.7296** | **0.4404** | 0.2173 |

Tuning: 50 Optuna trials (TPE, seed 42); best trial #21 scored 0.72732 on
2016, close to the 0.7296 on 2017. The PR-AUC floor is the test default
rate, 0.2312.

The SHAP audit (`outputs/audit_notes.txt`) finds `term`, `sub_grade`,
`grade`, `dti` and `int_rate` at the top. ROC-AUC holds between 0.7268 and
0.7334 across the four 2017 quarters. `emp_length_was_missing` (the
applicant did not state employment length) raises a fairness question;
dropping it costs 0.0003 ROC-AUC (0.7296 to 0.7293). Of the 22
`_was_missing` flags, 11 never fire in 2017.

## Layer 2: the agent

A plain ReAct loop on the Anthropic API, with no framework. The system
prompt never mentions leakage, timing, or removed columns; a self-check
fails if any of 17 steering terms or any of the 224 documented column
names appears in it.

**Tools.** `lookup_feature`, `search_data_dictionary`, `get_shap_ranking`,
`get_feature_shap_detail`, `get_ablation_result`, `get_feature_coverage`,
`get_feature_target_association` and `get_correlated_features`. Each reads
one fixed precomputed file; none takes a path, lists a directory, or runs
code. The files holding the answer (the drop log, the Layer 1 notes, the
dictionary source and the answer key) are unreachable from every tool.
Two switches, set when the tool layer is built and invisible to the agent,
withhold the dictionary's `populated` field (when a column gets its value)
or the per-year figures.

**Honest cache vs canary.** The canary model adds `recoveries` back. It is
only written after a charge-off, and it lifts ROC-AUC from 0.7296 to
0.8730 (PR-AUC 0.4404 to 0.8017). It takes 44.6% of total mean |SHAP|. The
agent flagged it in all 3 canary runs. On the honest model there is
nothing to find, and every scored honest run still flagged at least one
column; none of those 14 wrong flags claims post-outcome information.
Details are in [LAYER2_EVAL.md](outputs/agent_cache/LAYER2_EVAL.md).

**Retrieval.** Dictionary search matches column names literally, then
ranks descriptions by embedding distance (`BAAI/bge-small-en-v1.5` in a
local Postgres with pgvector). Over 28 probes, recall@10 rose from 0.305
(substring matching) to 0.551, and MRR from 0.375 to 0.757
([RETRIEVAL_EVAL.md](outputs/agent_cache/RETRIEVAL_EVAL.md)).

**Caching.** run11 used prompt caching with one moving cache marker. Its
input cost was 71.1% below the same tokens at the plain input rate,
recomputed from its 11 spend-ledger lines.

**Run register.** Tools: 5 = the first five tools, 8 = all eight.

| Run | Tools | Config | Features | Result | Flags | TP | FP | Canary |
|---|---|---|---|---|---|---|---|---|
| run3 | 5 | populated on | 180 | completed, 16 turns / 52 calls | 2 | 0 | 2 | — |
| run4 | 5 | populated off | 180 | completed, 16 turns / 50 calls | 3 | 0 | 3 | — |
| run5 | 5 | populated on | 181 | completed, 6 turns / 13 calls | 1 | 1 | 0 | caught |
| run6 | 8 | populated on, all years | 181 | completed, 6 turns / 17 calls | 1 | 1 | 0 | caught |
| run7 | 8 | populated on, all years | 180 | completed, 14 turns / 33 calls | 1 | 0 | 1 | — |
| run8 | 8 | populated on, split only | 181 | completed, 13 turns / 31 calls | 3 | 1 | 2 | caught |
| run9 | 8 | populated off, all years | 180 | turn limit at 20, unusable | none | — | — | — |
| run10 | 8 | populated off, all years, 30 turns | 180 | completed, 12 turns / 29 calls | 3 | 0 | 3 | — |
| run11 | 8 | populated on, all years, caching | 180 | completed, 11 turns / 33 calls | 3 | 0 | 3 | — |

Three earlier runs (firstlight, run1, run2) hit a limit and are not
scored. All twelve are replayable on the
[site](https://sidharthjatt.github.io/honest-mistake/).

## How the results were verified

The whole pipeline was rebuilt from the raw CSV with the current code. It
reproduced every number above, all ten cache tables byte for byte, and
every figure except the SHAP beeswarm, whose point jitter is unseeded. The
Optuna search was also rerun: same best trial, same 50 trial results. The
agent-side code was checked against recorded outputs: 312 tool calls, 53
answer parses, the built API requests and the mock run are identical, and
all twelve recorded runs score the same.

## How to run it

Python 3.11.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then set PG_PASSWORD, and ANTHROPIC_API_KEY for live runs
```

With only the repository (no data, no key):

```bash
python -m agent.evaluate --all        # score the twelve recorded runs
python -m agent.evaluate --caching    # the 71.1% caching figure
python -m agent.llm --selftest        # request building, ledger, mock loop
python -m agent.agent --check-prompt  # the steering check
```

The full pipeline needs the CSV from the
[Kaggle Lending Club dataset](https://www.kaggle.com/datasets/wordsforthewise/lending-club/data)
in `data/raw/`, then about 35 minutes:

```bash
python -m src.data --explore              # exploration notes
python -m src.data                        # filter, drop columns, split
python -m src.features                    # features, fit on train only
python -m src.train                       # baselines and the final model (--tune reruns Optuna)
python -m src.audit                       # SHAP audit and fairness ablation
python -m agent.cache --variant honest    # tool artefacts
python -m agent.cache --plant-canary      # the canary model
python -m agent.cache --variant canary
```

Semantic search needs the pgvector container:

```bash
docker compose --env-file .env -f docker/docker-compose.yml up -d --wait
python -m agent.dictionary --build-index
python -m agent.dictionary --eval
```

Without it, search falls back to substring matching and the run records
that it did.

An agent run needs the caches from the pipeline above. Mock mode replays
scripted replies and needs no key; `--real` makes live calls and costs
money:

```bash
python -m agent.agent                     # mock run
python -m agent.agent --real --label my-run
python -m scripts.export_site             # rebuild the site data
```

## Limitations

- **The 2017 test set is biased toward fast outcomes.** The data ends in
  December 2018, so 2017 loans only appear if they were repaid early or
  defaulted early. Its 23.12% default rate is not the true 2017 rate.
- **Probabilities are not calibrated.** Class weighting inflates the
  Brier score; ROC-AUC and PR-AUC are unaffected.
- **One planted leak, and an obvious one.** The dictionary, SHAP and the
  ablation all point at `recoveries`. A subtle leak is not tested.
- **Recall says little.** Only 1 of the 39 answer-key columns is in any
  model (the canary), so recall is 1/39 at best and zero on the honest
  model.
- **The prompt and the answer key ask different questions.** The key
  credits only removed columns; a real drift or censoring problem would
  score as a wrong flag. The agent's reasons are not graded.
- **Withholding `populated` tests little.** 36 of the 39 leaking columns
  state their timing in their description.
- **Small samples.** Three canary runs and five scored honest runs; run9
  and run10 show how much one configuration can vary.
