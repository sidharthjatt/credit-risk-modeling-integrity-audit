# Dictionary retrieval index

The second tier of `search_data_dictionary` is a semantic lookup over the
data dictionary, held in a local Postgres with pgvector. This file records
how the index was built, so a rebuild produces the same thing.

## Model

`BAAI/bge-small-en-v1.5`, pinned to revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`.
384-dimensional, embeddings L2-normalised at encode time, queried by
cosine distance. The revision is a commit rather than a branch because
stored vectors and query vectors have to come from the same model.

Queries carry the prefix bge expects
("Represent this sentence for searching relevant passages: ");
descriptions are embedded bare.

## What is embedded

The `description` field of each of the 224 dictionary entries, and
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

There are 224 rows. An exact sequential scan over 224
vectors of 384 dimensions takes well under a millisecond, so an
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
