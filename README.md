# Similar Companies

A consumer that turns the registry's `company-events` feed into Postgres + pgvector, and an API that powers the
portal's **"Similar companies"** panel.

- The brief: [`BRIEF.md`](BRIEF.md)
- Decisions, assumptions, evaluation and scaling: [`DESIGN.md`](DESIGN.md)

## Run it

Prerequisites (same as the brief): Docker, [uv](https://docs.astral.sh/uv/), [just](https://github.com/casey/just).

```bash
just setup                # install dependencies (Python 3.14 via uv)
just up                   # start Postgres (pgvector) and RabbitMQ
just publish              # put the registry feed on the company-events queue
just consume --drain 5    # load it into Postgres; exits once the queue has been empty for 5 s
just serve                # API on http://localhost:8000 (interactive docs at /docs)
```

The first `just consume` downloads the embedding model (~240 MB, once) into `.cache/`. To keep consuming new events,
run `just consume` without `--drain` (Ctrl-C to stop). The consumer and the API can start in any order, and you can
publish while the consumer is running.

If something else already listens on port 8000 (e.g. another project's container on `0.0.0.0:8000`), uvicorn can still
bind `127.0.0.1:8000` without an error and requests get split between the two. Use another port:
`just serve --port 8001`.

```bash
curl -s localhost:8000/companies/SYN-001550/similar | jq
```

```json
{
  "company": {"registrationNumber": "SYN-001550", "companyName": "Sinar Teguh Bakery Sdn. Bhd.",
              "industry": "Food & Beverage", "state": "Selangor",
              "natureOfBusiness": "Operating cafes and coffee shops in the Klang Valley", "status": "active"},
  "similar": [
    {"registrationNumber": "SYN-000539", "companyName": "Seri Sejahtera Food Sdn. Bhd.", "industry": "Food & Beverage", "state": "Johor", "similarity": 1.0},
    {"registrationNumber": "SYN-001650", "companyName": "Everbright Pacific Food Sdn. Bhd.", "industry": "Food & Beverage", "state": "Kuala Lumpur", "similarity": 0.9497},
    {"registrationNumber": "SYN-000263", "companyName": "Gemilang Delima Food Sdn. Bhd.", "industry": "Food & Beverage", "state": "Johor", "similarity": 0.9497},
    {"registrationNumber": "SYN-000463", "companyName": "Sinar Unity Kopi PLT", "industry": "Food & Beverage", "state": "Kuala Lumpur", "similarity": 0.8618}
  ]
}
```

### API

`GET /companies/{registrationNumber}/similar?limit=4`: the company plus its most similar listed companies, most
similar first. Ties between identical descriptions are spread by a per-page hash, so a panel is stable between loads.
`limit` is 1–20, default 4. The ID is normalised the same way as the feed (`syn-001550` works).

| Status | When | Body |
|---|---|---|
| 200 | Found, including a struck-off company (`status: "struck_off"`, with active peers) | as above |
| 404 | No such company | `{"error": "company_not_found", "message": …}` |
| 422 | Malformed ID or `limit` | `{"error": "invalid_registration_number" \| "invalid_request", …}` |
| 503 | Database unavailable or slow (>2 s for a connection, >1 s per query) | `{"error": "service_unavailable", …}` |
| 500 | Anything unexpected (logged) | `{"error": "internal_error", …}` |

`GET /health` returns 200 when the database is reachable, else 503.

## Test and evaluate

```bash
just test-unit            # parser, embedding and consumer failure handling; no services needed
just test                 # everything; integration tests need `just up` but use their own database and queue
just eval                 # compare embedding models against the feed's ground truth, with 95% CIs (DESIGN.md §6)
just eval --check         # regression gate: fails if the production model's R-precision drops below 0.90
just lint                 # ruff (lint + format) and pyrefly (types)
```

Benchmarks (need `just up`, a loaded database, and for latency a running `just serve`):

```bash
uv run python -m eval.latency          # p50/p95/p99 of the API at concurrency 1 and 10 (--url for another port)
uv run python -m eval.scale            # exact search vs HNSW at 20k and 200k rows (scratch database)
uv run python -m eval.experiments --db # error analysis, options tested, panels and coverage (DESIGN.md §3.5, §6)
uv run python -m eval.oracle           # expected final state of the feed, as the reference for the replay tests
```

## Layout

```
similar/
  events.py      parse + validate one message (every feed quirk in DESIGN.md §1)
  embedding.py   text to embed, the model, the text hash used as cache key
  schema.sql     companies, embeddings (cache), rejected_events
  db.py          order-independent write path; read queries for the API
  consumer.py    RabbitMQ → Postgres: ack after commit, quarantine, retry on outage
  api.py         FastAPI app
  config.py      connection settings (same env vars as the brief: POSTGRES_PORT, RABBITMQ_PORT)
eval/
  concepts.py    ground truth: each description → one of 43 business activities
  oracle.py      reference model of the final state (sort by source time, then fold)
  bakeoff.py     embedding model comparison
  experiments.py the other measurements behind DESIGN.md §3.5, §6 and §7
  latency.py     API latency against a running server
  scale.py       exact vs HNSW at 10x / 100x
tests/
  unit/          no services
  integration/   Postgres + RabbitMQ from `just up`
```
