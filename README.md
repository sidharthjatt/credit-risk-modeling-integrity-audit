# Credit Risk Modeling & Integrity Audit

A credit default model trained without data leakage, and an LLM agent that
audits it for leaks.

## What this is and why

Data leakage means a model learns from information it would not have when
it is used. The Lending Club file mixes what was known at approval with
what was recorded later, like payments after a default, and many public
models on it score very high for that reason. I wanted to know what an
honest model scores, and whether an agent could spot a leak by itself.

Layer 1 is the model, XGBoost on 180 features. Layer 2 is an agent with
eight read-only tools, asked whether the model's held-out score can be
trusted but never told to look for leakage. To check it can find a leak at
all, I planted one leaking column back into a second copy of the model, the
canary.

## The data and the leakage rule

The source is Lending Club's accepted loans for 2007-2018
(`accepted_2007_to_2018Q4.csv`, about 1.68 GB, read only). I kept loans
issued in 2014-2017 that ended Fully Paid or Charged Off.

| Step | Rows |
|---|---|
| Raw | 2,260,701 |
| Fully Paid or Charged Off | 1,345,310 |
| Issued 2014-2017 | 1,061,042 |

The target, `is_default`, is 1 for Charged Off; 21.14% of loans
defaulted.

My rule was that a column goes if its value would not exist on the day the
loan decision is made. That removed 38 columns, including payments
received, recoveries, FICO scores refreshed during the loan, and the
hardship and settlement fields. Three more went because they are empty
(`member_id`, `desc`) or are the label's source (`loan_status`). All 41 are
listed with reasons in `outputs/leakage_drop_log.txt`.

I split by issue year, not at random, because a lender trains on past
loans and scores future ones. Training is 2014-2016 (891,742 loans) and
testing is 2017 (169,300). Default rates rise by year (18.45%, 20.18%,
23.28%, 23.12%), so the test year is the harder one. Tuning fit on
2014-2015 and validated on 2016, so 2017 was scored only once.

## Layer 1 results

On the 2017 test set:

| Model | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|
| Logistic regression | 0.7136 | 0.4105 | 0.2259 |
| XGBoost, untuned | 0.7181 | 0.4275 | 0.2139 |
| XGBoost, tuned | **0.7296** | **0.4404** | 0.2173 |

PR-AUC, the area under the precision-recall curve, rewards ranking the
rarer defaulters well; random guessing scores the default rate, 0.2312.
The Brier score is the mean squared error of the predicted probabilities.

Tuning ran 50 Optuna trials with TPE, a search that picks each new setting
from how earlier trials went (seed 42). The best, trial #21, scored 0.72732
on 2016, close to the test result.

The audit (`outputs/audit_notes.txt`) uses SHAP, which splits a prediction
into one contribution per feature. The top five are `term`, `sub_grade`,
`grade`, `dti` and `int_rate`, and ROC-AUC stays between 0.7268 and 0.7334
across the 2017 quarters. `emp_length_was_missing` (employment length not
stated) raised a fairness question, but retraining without it cost only
0.0003 ROC-AUC (down to 0.7293). Of the 22 `_was_missing` flags, 11 never
fire in 2017.

## Layer 2: the agent

The agent is a plain ReAct loop on the Anthropic API, with no framework:
the model alternates between reasoning and calling a tool until it has an
answer. The system prompt never mentions leakage, timing or removed
columns, so any such idea has to come from the agent. A self-check fails if
any of 17 steering terms or 224 dictionary column names appears in it.

### Tools

`lookup_feature`, `search_data_dictionary`, `get_shap_ranking`,
`get_feature_shap_detail`, `get_ablation_result`, `get_feature_coverage`,
`get_feature_target_association` and `get_correlated_features` each read one
precomputed file; none takes a path, lists a directory or runs code. I kept
them read-only so the files holding the answer (the drop log, Layer 1 notes,
dictionary source and answer key) stay out of reach. Two
hidden switches can withhold the dictionary's `populated` field, which says
when a column gets its value, or the per-year figures.

### The honest cache and the canary

The honest cache is the Layer 1 model as built; any flag there is wrong. The canary model adds `recoveries` back, which is only filled in
after a charge-off and so holds the answer. It lifts
ROC-AUC to 0.8730 and PR-AUC to 0.8017 and carries 44.6% of total mean
absolute SHAP. The agent flagged it in all 3 canary runs.

The honest runs surprised me: with nothing to find, every scored one still
flagged at least one column. None of the 14 wrong flags across all scored
runs claims post-outcome information. They point at missingness, drift and
unfinished 2017 outcomes instead
([LAYER2_EVAL.md](outputs/agent_cache/LAYER2_EVAL.md)).

### Retrieval

Dictionary search matches column names literally, then ranks descriptions
by embedding distance. An embedding turns text into numbers so that similar
meanings sit close together; I use `BAAI/bge-small-en-v1.5` in a local
Postgres with pgvector, its vector search extension. On 28 probe questions,
recall@10 (the share of expected columns in the first 10 results) rose from
0.305 with substring matching to 0.551. MRR, which scores 1 if the first
correct hit is ranked first, 1/2 if second and so on, rose from 0.375 to
0.757
([RETRIEVAL_EVAL.md](outputs/agent_cache/RETRIEVAL_EVAL.md)).

### Caching

run11 used prompt caching, where the API keeps the unchanged start of a
request so later calls pay less for it. Recomputed from its 11 spend-ledger
lines, its input cost was 71.1% below the plain rate.

### What went wrong

Most mistakes showed up only when I read what the agent wrote.

Hard negatives are 14 columns that look suspicious but are fine: bureau
fields known at application whose dictionary entry says collection began
around December 2015. The key listed only these parents, so when run3
flagged two of their `_was_missing` twins the report said none were
flagged. The agent's reasons quoted the December 2015 wording, which
is how I caught it. A twin is now scored as its parent.

The scorer's canary block was the same for every run, so honest runs
reported `recoveries` as missed. It now depends on whether the run had it.

run9 hit the 20-turn limit after 23 calls to `get_feature_coverage`. I
guessed that withholding `populated` needed more turns and reran with 30 as
run10, which finished at turn 12. It was run-to-run variance, and my guess
was wrong.

### Run register

Tools: 5 is the first five, 8 is all eight.

| Run | Tools | Config | Features | Result | Flags | TP | FP | Canary |
|---|---|---|---|---|---|---|---|---|
| run3 | 5 | populated on | 180 | completed, 16 turns / 52 calls | 2 | 0 | 2 | n/a |
| run4 | 5 | populated off | 180 | completed, 16 turns / 50 calls | 3 | 0 | 3 | n/a |
| run5 | 5 | populated on | 181 | completed, 6 turns / 13 calls | 1 | 1 | 0 | caught |
| run6 | 8 | populated on, all years | 181 | completed, 6 turns / 17 calls | 1 | 1 | 0 | caught |
| run7 | 8 | populated on, all years | 180 | completed, 14 turns / 33 calls | 1 | 0 | 1 | n/a |
| run8 | 8 | populated on, split only | 181 | completed, 13 turns / 31 calls | 3 | 1 | 2 | caught |
| run9 | 8 | populated off, all years | 180 | turn limit at 20, unusable | none | n/a | n/a | n/a |
| run10 | 8 | populated off, all years, 30 turns | 180 | completed, 12 turns / 29 calls | 3 | 0 | 3 | n/a |
| run11 | 8 | populated on, all years, caching | 180 | completed, 11 turns / 33 calls | 3 | 0 | 3 | n/a |

Three earlier runs (firstlight, run1, run2) hit a limit and are not scored.
All twelve can be replayed on the
[site](https://sidharthjatt.github.io/credit-risk-modeling-integrity-audit/).

## How the results were verified

After simplifying the code I rebuilt everything from the raw CSV. It
reproduced every number above, all ten cache tables byte for byte, every
figure except the SHAP beeswarm (its jitter is unseeded) and the same 50
Optuna trials. For the agent, 312 tool calls, 53 answer parses, the API
requests and the mock run matched the recorded outputs, and all twelve runs
score the same.

## Project structure

```text
src/                   Layer 1, the model
  data.py              filter the raw CSV, drop leaking columns, split by year
  features.py          build the 180 features, fit on train only
  train.py             baselines and the tuned XGBoost model
  audit.py             SHAP audit, slice AUCs and the fairness ablation
agent/                 Layer 2, the agent
  agent.py             system prompt, ReAct loop and run records
  tools.py             the eight read-only tools and the two switches
  llm.py               API calls, spend ledger and the mock self-test
  dictionary.py        data dictionary lookup and search, pgvector index
  cache.py             precomputes the files the tools read, plants the canary
  answer_key.py        the columns that count as correct and wrong flags
  evaluate.py          parses and scores runs, figures, caching saving
  data/                dictionary, tool schemas, retrieval probes, mock replies
scripts/
  export_site.py       writes the site data in docs/data/
docker/                Postgres with pgvector for the dictionary index
docs/                  the static site
outputs/               notes, figures, tool caches and recorded agent runs
```

## How to run it

Python 3.11.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then set PG_PASSWORD, and ANTHROPIC_API_KEY for live runs
```

With only the repository, no data or key:

```bash
python -m agent.evaluate --all        # score the twelve recorded runs
python -m agent.evaluate --caching    # the caching saving
python -m agent.llm --selftest        # request building, ledger, mock loop
python -m agent.agent --check-prompt  # the steering check
```

The full pipeline needs the CSV from the
[Kaggle Lending Club dataset](https://www.kaggle.com/datasets/wordsforthewise/lending-club/data)
in `data/raw/` and takes about 35 minutes:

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

Semantic search needs the pgvector container. Without it, search falls back
to substring matching and the run records that.

```bash
docker compose --env-file .env -f docker/docker-compose.yml up -d --wait
python -m agent.dictionary --build-index
python -m agent.dictionary --eval
```

An agent run needs the caches above. Mock mode replays scripted replies
with no key; `--real` makes live calls and costs money.

```bash
python -m agent.agent                     # mock run
python -m agent.agent --real --label my-run
python -m scripts.export_site             # rebuild the site data
```

## Limitations

- The 2017 test set leans toward fast outcomes. The data ends in December
  2018, so a 2017 loan appears only if it was repaid or defaulted early,
  and its default rate is not the true 2017 rate.
- The probabilities are not calibrated. Class weighting, which gives
  defaulters more weight in training, inflates the Brier score.
- There is one planted leak, and an obvious one: the dictionary, SHAP and
  retraining all point at `recoveries`. A subtle leak is untested.
- Recall says little. Only 1 of the 39 answer-key columns is in any model
  (the canary), so recall is 1/39 at best and zero on the honest model.
- The key credits only removed columns, so a real drift or censoring
  problem would count as a wrong flag. The agent's reasons are not graded.
- Withholding `populated` tests little: 36 of the 39 leaking columns state
  their timing in the description anyway.
- The samples are small, three canary runs and five scored honest runs,
  and run9 and run10 show how much one setup can vary.

## License

The code is MIT licensed (see `LICENSE`). The Lending Club data is not
included and stays under its own terms on Kaggle.
