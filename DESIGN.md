# Design: Similar Companies service

How to run it is in [`README.md`](README.md). This document covers what I found in the data, the decisions and
assumptions I made, how I tested and evaluated them, what changes at 10x, and what's left. Every number here was
measured with a script in this repo.

## TL;DR

- A consumer turns `company-events` into one row per company in Postgres. Each event is applied only if its source
  time is **newer** than what is stored, so duplicates, redeliveries and out-of-order events all end in the same state
  whatever the arrival order. Tested by replaying the feed shuffled with 20% redeliveries, through real RabbitMQ, and
  comparing with an independent reference model. Also tested by stopping Postgres mid-run: nothing was lost.
- Malformed messages are written to a `rejected_events` table and acked, so one bad message can't block the queue.
- Descriptions are embedded with **`paraphrase-multilingual-MiniLM-L12-v2`** (384-d, CPU, via fastembed), not the
  suggested `bge-small-en-v1.5`. About half the feed is in Malay. On a ground-truth benchmark built from the feed, the
  multilingual model ranks the right businesses first **0.94** of the time against **0.42** for `bge-small-en`. The
  example panel in the brief reproduces exactly with `bge-small-en`, including its wrong Logistics card. Ours replaces
  that card with a café.
- `GET /companies/{registrationNumber}/similar` runs an exact cosine search in pgvector: **p50 2.6 ms / p95 3.5 ms**
  end to end. Exact search is still about 5 ms at 10x, so no index is needed yet. At 100x, HNSW is needed, and so is a
  different query shape: the current one can't use the index (§8).
- Most panel slots are ties between companies with identical descriptions. A per-page hashed tie-break spreads them,
  so 1,966 of 1,992 listed companies appear in at least one panel. With a plain tie-break by registration number, only
  678 did (§3.5).

## 1. What the feed actually contains

Profiled from `data/feed.jsonl` (2,518 messages, 2,000 companies, SYN-000001 to SYN-002000 with no gaps). The whole
profile is pinned by `tests/unit/test_events.py::test_whole_feed_parses_into_the_expected_mix`.

| Finding | Count | Handling (§3) |
|---|---|---|
| Byte-identical duplicate messages | 68 | Newer-only write is a no-op on repeat |
| Older event arrives after a newer one (same company) | 66 | Compare parsed `updatedAt`, not arrival order |
| `updatedAt` formats: `+08:00` / `Z` / no offset / epoch ms (int) / missing | 2,428 / 28 / 14 / 30 / 7 | Parse all to UTC; no offset = MYT (+08:00) |
| Events with no `updatedAt` (all `{"companyName": "Unknown"}`) | 7 | Create-only, never overwrite |
| Registration number lowercase or padded (`" syn-000949 "`) | 49 | Strip + uppercase, validate `^SYN-\d{6}$` |
| Registration number missing, or an integer with junk data (`119`, `"X"`, `"Trading"`) | 7 + 3 | Reject; never coerce (A6) |
| `null` message / truncated JSON | 6 / 5 | Reject |
| Upsert with `data` missing or a string | 5 + 4 | Reject |
| `company-struck-off` events | 8 | Hidden from recommendations |
| Companies with no usable `natureOfBusiness` (null/empty) in any event | 39 | Fallback embedding text (§3.4) |
| Descriptions that are one phrase repeated (up to 3,359 chars) | 7 | Collapse the repetition before embedding |
| `state` written 47 different ways (casing); `state` / `industry` null in final state | 49 / 102 | Canonicalise casing; return null as null |
| Extra fields `source` / `ingestedBy` | 38 / 37 | Ignored |

Final state: **2,000 companies (1,992 active, 8 struck off), 30 rejected messages, no company named "Unknown" or
"X", and 213 distinct embedded texts.**

## 2. Architecture

```mermaid
flowchart LR
    Q[(RabbitMQ<br/>company-events)] --> C[Consumer<br/>parse → validate → embed → upsert → ack]
    C -->|valid| PG[(Postgres + pgvector<br/>companies, embeddings)]
    C -->|invalid| RJ[(rejected_events)]
    M[Embedding model<br/>MiniLM-L12 multilingual] --- C
    API[FastAPI<br/>GET /companies/id/similar] --> PG
    Portal --> API
```

Stack: Python 3.14, aio-pika, psycopg 3 with hand-written SQL (the correctness logic is in two SQL statements, and
an ORM would hide them), pgvector, fastembed (ONNX on CPU), FastAPI. The module layout is in the README.

## 3. Decisions

### 3.1 Event semantics: newer source time wins

- **Upserts are full snapshots.** The newest `updatedAt` wins for the whole profile. I first considered merging
  field by field, but that only gives an order-independent result if you also track a timestamp per field. Snapshots
  always do. On this feed both give the same result: no newer event ever nulls a value an older one set.
- **One SQL statement enforces it** (`similar/db.py`, `UPSERT_SQL`):
  `INSERT … ON CONFLICT (registration_number) DO UPDATE SET … WHERE c.company_name IS NULL OR c.profile_updated_at < EXCLUDED.profile_updated_at`.
  The row lock taken by `ON CONFLICT` keeps this correct with concurrent consumers. A Python pre-check skips
  embedding for events that would lose anyway, but it is only an optimisation. The tests run every scenario with it
  switched off, because a first round of mutation testing showed it was hiding the SQL guard from the tests (§5).
- **Equal timestamps:** the first one applied wins (strict `<`). The feed has no same-time events with different
  content.
- **Missing `updatedAt`:** stored as `-infinity`. Such an event can create a row but never overwrite a profile.
- **Struck-off has its own column.** `struck_off_at` keeps the latest strike-off time, and `is_listed` is a generated
  column: `company_name IS NOT NULL AND (struck_off_at IS NULL OR profile_updated_at > struck_off_at)`. Keeping the
  two separate means the result doesn't depend on order: if a strike-off arrives before the company's first upsert,
  it creates a row with no profile, and the older upsert that arrives later still ends up struck off. A strike-off
  wins a tie with a profile.
- **`message_id` is not what makes processing safe.** It is `sha256(body)` (`producer/publish.py`), so it only
  matches byte-identical repeats; the same event with a `Z` timestamp gets a different ID. Comparing timestamps is the
  real protection. `message_id` is stored on rejected events for tracing.

### 3.2 Delivery and failure handling (`similar/consumer.py`)

- Manual ack, **after** the database commit. A crash between commit and ack causes a redelivery, which is a no-op.
- **Permanent failures** (parse or validation errors) are inserted into `rejected_events` (raw body, reason, detail,
  `message_id`), then acked.
- **Temporary failures** (Postgres down, connection lost): not acked. The consumer retries with exponential backoff
  (0.5 s up to 30 s) and reconnects; the message stays with RabbitMQ.
- **Unexpected errors** (a bug, or data I didn't foresee): requeued once. On redelivery they are quarantined as
  `processing_error`, so a poison message can't loop forever.
- **A lost RabbitMQ channel** while acking is logged and tolerated: the broker redelivers anything unacked, and
  writes are idempotent.
- The queue is declared exactly as the registry team does: `durable=True`, no arguments. A dead-letter exchange would
  need `x-dead-letter-*` arguments, which RabbitMQ refuses (`PRECONDITION_FAILED`) on a queue we don't own. That is
  why quarantine lives in Postgres.
- Prefetch 32, messages processed one at a time. The whole feed takes about 7 s of processing (§8 covers ingest at
  10x).

### 3.3 Schema (`similar/schema.sql`)

- `companies`: the profile columns, `profile_updated_at` (`-infinity` = undated), `struck_off_at`, the generated
  `is_listed`, `text_hash`, `embedding_source` (`description` / `fallback`) and `embedding vector(384)`.
- `embeddings`: a cache keyed by `(model, text_hash)`. 213 texts cover 2,000 companies.
- `rejected_events`: id, `message_id`, reason, detail, raw body, `received_at`.
- No vector index: exact search is fast enough up to 10x (§7–8).

The schema is applied on startup by both the consumer and the API (`CREATE … IF NOT EXISTS`). A migration tool would
be needed once the schema has to change under live data.

### 3.4 Embeddings (`similar/embedding.py`)

- **Model: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`** through fastembed (ONNX, CPU). It is
  384-d, the same size as the suggested model. Evidence in §6. The model is cached in `.cache/` rather than fastembed's
  default temp directory, which gets cleared and would mean a surprise 240 MB re-download.
- **Text:** `natureOfBusiness` with whitespace normalised and repeated phrases collapsed. Location stays in the text;
  §6 explains why.
- **Fallback for the 39 companies with no description:** embed `"{industry}. {companyName}"` (only 4 lack both, and
  those get the name alone) and set `embedding_source = 'fallback'`. They still appear on the portal and in other
  companies' panels, as "no lost companies" requires.
- **Cache keyed by `(model, sha256(text))`.** Changing the model means changing the cache key, so a model change is a
  re-embed, not a migration.
- The model runs in a worker thread (`asyncio.to_thread`), so embedding doesn't block the consumer's event loop.

### 3.5 API (`similar/api.py`)

`GET /companies/{registrationNumber}/similar?limit=4`. The ID is normalised exactly like the feed's (strip,
uppercase), and `limit` is 1–20 with a default of 4 (the panel). Response and error table: see the README.

- **Ranking:** cosine distance, excluding the company itself and anything not `is_listed`.
- **Ties, and "no lost companies":** ties are the norm. 2,000 companies share about 200 descriptions, and 93% of all
  top-4 slots go to a company with the *same* text as the page. My first tie-break, by registration number, was stable
  but gave every slot to the same lowest-numbered twins: **1,314 of 1,992 listed companies appeared in no panel at
  all**. That breaks the brief's "users expect to see it … in other companies' recommendations". I found it in a final
  whole-system check, not in a unit test. The tie-break is now a hash of (page, candidate):
  `hashtextextended(candidate, hashtext(page))`. It's still fixed per page, so a panel doesn't reshuffle between
  loads, but different pages pick different twins. Never-shown companies: 1,314 → **26**; most appearances by one
  company: 42 → 13. Match quality is unchanged, because only the order among equal distances moves. `md5` gave the
  same spread but doubled the SQL time (1.2 → 2.4 ms); the built-in hash adds 0.1 ms. The remaining 26 are 6
  companies with a description nobody else shares, and 20 in groups of up to 43 identical companies competing for 4
  slots.
- **Response:** the company itself (for the page header) plus, for each card, what the mock draws: name, industry,
  state and registration number for the link. `similarity` is cosine similarity, a ranking signal and not a
  probability.
- **Failing fast:** the panel renders with the company page, so a slow database must not hang the page. Waiting for
  a connection is capped at 2 s and each statement at 1 s; past that the API returns **503**
  `service_unavailable`, and the portal can hide the panel. The API starts even when Postgres is down and recovers by
  itself when it is back.
- All errors share one shape: `{"error": <code>, "message": <text>}`.

## 4. Assumptions and product decisions

Where the brief is silent I made a call. Each one is cheap to reverse, and the "If wrong" column says how.

| # | Decision | Why | If wrong |
|---|---|---|---|
| A1 | `updatedAt` with no offset is Malaysia time (+08:00) | All 14 such values sit among `+08:00` neighbours and only line up with them under +08:00. Read as UTC they would be 8 hours out of line with their neighbours. | Change one constant |
| A2 | Integer `updatedAt` is epoch **milliseconds** | All 30 decode to 14 Aug 2026, inside the minute of their neighbours. Read as seconds they would be in the year 58,000. | Reject them instead |
| A3 | An upsert is a full snapshot of the company; a null field means "unknown at the source" | The only simple rule that gives the same result in any arrival order (§3.1). No newer event in the feed nulls an older value, so nothing is lost. | Per-field versions |
| A4 | An upsert **newer** than a strike-off re-lists the company. An older one never does. | Strike-offs can be reversed, and a newer upsert is the source saying the company is back. We can't tell a reversal from an upstream mistake, so we follow the source's own clock, the same rule as everything else. No upsert in this feed comes after a strike-off, so this changes no current result. | Make strike-off final: one `WHERE` condition |
| A5 | A struck-off company's own page returns **200** with `status: "struck_off"` and its active peers | People open a struck-off company's page for due diligence on a counterparty. "Active companies like this one" is the useful lead-generation answer. A 410 would make the portal special-case the page and break click-through. Struck-off companies never appear in *other* companies' panels. | Return 410; the portal hides the panel |
| A6 | An integer registration number is invalid, even when it looks like one (`1756`) | All 3 carry junk (`"X"`, `"Trading"`) and are newer than the real record. Coercing one would overwrite SYN-001756 permanently. | Coerce after confirming with the registry team |
| A7 | Similarity uses the business description only, not location | Brief: "nature of business is enough for a first version". §6 shows location in the text *hurts* matching. | Rerank by `state` (§9) |
| A8 | A company with no description is still listed, with a fallback embedding of industry + name | "No lost companies." A rough match is better than the company vanishing, and the `embedding_source` flag lets us measure or filter it later. | Exclude fallback rows from other companies' panels |

## 5. Testing

`just test` runs **100 tests** (about 70 s). `just test-unit` runs the 53 that need no services. Integration tests use
their own database and queue (`companies_test`, `company-events-test`), so they never touch the demo data.

- **Parser** (`tests/unit/test_events.py`): one case per row of §1, mostly real lines copied from the feed, plus a
  test that parses the whole feed and checks the profile.
- **Reference model** (`eval/oracle.py`): independently works out the expected final state (sort by source time, then
  fold). It shares the parser with the consumer, which has its own tests, but not the ordering logic: the consumer
  applies conditional upserts in arrival order.
- **Write path** (`tests/integration/test_store.py`): the feed replayed in arrival order and with three shuffled
  orders including 20% redeliveries, each compared with the reference model, plus single-company scenarios. Each
  scenario runs twice: with the stale-event pre-check, and with only the SQL guard.
- **End to end** (`tests/integration/test_consumer_e2e.py`): the shuffled feed with redeliveries, published to a
  real RabbitMQ queue, consumed, and compared with the reference model. Also checks that every message was settled
  exactly once and every bad copy was recorded.
- **Failure handling** (`tests/unit/test_consumer.py`): Postgres down means retry without acking; a bad message is
  quarantined and acked; an unexpected error is requeued once, then quarantined.
- **API contract** (`tests/integration/test_api.py`): the README company's panel, ordering, coverage (at most 2% of
  listed companies may be missing from every panel; it fails with the old tie-break), ID
  normalisation, struck-off companies never appearing in any of their peers' panels, the fallback companies,
  clicking through 25 cards, every error code, and 503 when the database is unreachable.
- **Mutation checks:** to show the tests can fail, I removed or weakened each guard by hand and confirmed a test
  catches it: the newer-only guard, the strike-off guard, the tie rule, undated-as-`now()`, the struck-off filter,
  self-exclusion and the tie-break. This found two real problems (a third, the tie-break coverage problem in §3.5,
  came from checking the loaded database against the brief's requirements):
  - The first suite still **passed with the SQL newer-only guard deleted**, because the Python pre-check was doing
    the job. Hence the pre-check switch in the tests.
  - Two edge cases were untested: a late, older strike-off moving `struck_off_at` backwards, and an undated upsert
    after a strike-off-only row.
- **Outage drill** (by hand): consumer running, feed published, `docker compose stop postgres` partway through, then
  started again. The consumer backed off (0.5 s → 8 s), reconnected and finished. Result: 2,000/2,000 companies
  identical to the reference model, 30 rejected, nothing lost.
- **Quality regression:** `just eval --check` exits 1 if the chosen model's R-precision drops below 0.90 (it measures
  0.936).
- **Static checks:** `just lint` runs ruff (lint and formatting) and pyrefly (types). Ruff found a latent bug: the
  consumer's reject callback closed over the `except` variable `e`, which Python unbinds when the block ends. It only
  worked because the callback ran inside the block.
- **Fresh clone:** `git clone` → `just setup` → `just test-unit` passes with nothing from my machine (the model is
  downloaded on first use).

## 6. Recommendation quality (deep dive)

**Ground truth.** Each description is one of **43 business activities** × language (English or Malay) × an optional
city, e.g. "Operating cafes and coffee shops in Ipoh" and "Mengusahakan kedai kopi dan kafe di Penang". Each activity
always maps to one industry. `eval/concepts.py` maps every description to its activity, which labels each pair of
companies 2 = same activity, 1 = same industry, 0 = otherwise. No manual relevance judgements are needed, the labels
can be audited, and the script fails if a description is unlabelled.

**The first benchmark was flawed.** At the panel level (each company's top 4), every model scored about 1.0,
including a bag-of-words baseline. Every activity has more than 4 companies with *identical* text, so the top 4 is
filled by copy-paste twins. The benchmark used instead ranks the **169 distinct descriptions** against each other,
with identical texts removed. That tests matching on meaning, which is what production free text needs.

| Model | Same-activity R-precision | Cross-language: no wrong business above the translation | City leak@5 | NDCG@10 |
|---|---|---|---|---|
| Hashed bag-of-words (baseline) | 0.39 | 12% | 0.2% | 0.61 |
| `BAAI/bge-small-en-v1.5` (suggested) | 0.42 | 17% | 6.9% | 0.64 |
| **`paraphrase-multilingual-MiniLM-L12-v2`** | **0.94** | **88%** | **0.9%** | **0.88** |
| `paraphrase-multilingual-mpnet-base-v2` (768-d) | 0.96 | 99% | 0.4% | 0.91 |
| `potion-multilingual-128M` (static) | 0.75 | 73% | 2.0% | 0.80 |
| `embeddinggemma-300m`, best of 3 prompts (768-d, 1.2 GB) | 0.88 | 89% | 1.1% | 0.82 |
| `Qwen3-Embedding-0.6B` (quantised, with an instruction; 1 GB) | 0.69 | 72% | 9.8% | 0.77 |
| `multilingual-e5-large` (`query:` prefix; 1024-d, 2.2 GB) | 0.61 | 42% | 0.0% | 0.75 |

- **R-precision:** with R other variants of the same activity, the share of the top R that are those variants.
- **Cross-language:** for each description, take the first variant of the same activity in the *other* language,
  and ask whether every result ranked above it is also the right activity. In other words: does the language barrier
  ever let a wrong business beat the right one?
- **City leak:** the share of the top 5 that share the query's city but not its activity.

**The first cross-language metric was flawed too.** It asked whether the other-language variant was in the top 5,
and MiniLM scored 77%. Of its 36 misses, 33 had a top 5 made up entirely of *correct* results: the same business in
the same language in other cities ("parcel delivery across Ipoh, Melaka, Kuantan…"). Only 3 had a wrong business in
the top 5. The metric above counts only real failures. It also separates the two multilingual models, which the old
one hid (77% vs 79% became 88% vs 99%). Two things remain for MiniLM:
- **A language gap:** the same activity scores 0.81 on average in the same language (other city) but 0.69 across
  languages (other city). A translation only catches up when it names the same city (0.81).
- **Free translations:** the generator's Malay isn't always literal. "Kedai runcit barangan keperluan harian" (a
  shop selling daily necessities) vs "Mini market selling groceries and household goods" scores 0.51, and the
  weakest pair, parcel delivery in Seremban, scores 0.29.

**The README panel reproduces this failure.** Running `bge-small-en` on SYN-001550 ("…cafes and coffee shops in the
Klang Valley") puts SYN-000539 first, as in the mock, and a *parcel delivery across the Klang Valley* company at
rank 4: the mock's Logistics card. `bge-small-en` got 768 results wrong across the benchmark, and 94% of those were
from a different industry, pulled in by a shared city ("kindergarten in Ipoh" next to "cafes in Ipoh"). It groups by
city and language, not by business. With MiniLM, the panel is the three Klang Valley cafés (English and Malay) and
then a café in Kuantan. `tests/unit/test_embedding.py` encodes this failure as a test.

**Newer, larger models are worse here.** EmbeddingGemma, Qwen3-Embedding and multilingual-e5 are 3–10× larger and
rank higher on public leaderboards, yet all score below MiniLM on R-precision, and Qwen3 and e5 also on
cross-language matching. I gave each its
documented prompt; that helped Gemma (0.83 → 0.88) but not enough. The likely reason: the `paraphrase-multilingual`
models were trained on parallel sentences specifically so that a sentence and its translation land on the same
vector, which is this feed's main difficulty. The newer models are tuned for search (a question finding a passage)
and keep more of the language and wording. Leaderboard rank didn't transfer to this task; measuring did.

**Where MiniLM still goes wrong (113 wrong results, 85% fewer than `bge-small-en`):** 71 come from one activity,
parcel delivery. The *Malay* variants ("Penghantaran bungkusan ke seluruh Johor Bahru") are the weak spot. The model
doesn't really understand the phrase, so it falls back on the city and ranks "phones in Johor Bahru" (25 errors),
hotels and cafés in the same city above other parcel companies. Another 25 are parcel delivery next to freight or
cold chain: same industry, arguably fine. Confusion with packaging (*bungkusan* also means "packaging") is only 5.

**What users actually see is already perfect on this feed.** The benchmark above deliberately removes identical
texts. On the real 4-card panels in the database, all 1,953 companies with a description get 4 cards of the same
activity, and 97% have an identical-text twin first. So no change in this section would visibly improve a panel
here, except for the 39 companies with no description: 82% of their cards are in the same industry. The benchmark
stands in for production, where descriptions are free text and rarely identical.

**Options tested but not adopted:**
- **Using `industry` in the ranking** (tested, not adopted):
  - *Boost same-industry candidates* (+0.1 to cosine similarity): R-precision 0.94 → 0.96, cross-language 88% → 93%,
    city leak 0.9% → 0.2%, and the no-description companies' same-industry cards 82% → 92%. But it **hides companies
    with no industry**: they never get the boost and sink below every boosted candidate. 74 of the 102 vanish from
    every panel (never-shown overall 26 → 98). That breaks "no lost companies".
  - *Penalise only a known, different industry* (−0.1 when both are set and differ): the same quality gains, and
    coverage unchanged (26 never shown; 1 of the 102 no-industry companies).
  - **Why not ship the second one:** this benchmark can only show its upside. In the synthetic feed every activity
    belongs to exactly one industry, so a cross-industry neighbour is wrong by construction. In a real registry,
    similar businesses often sit under different industry codes (a bakery under F&B or Manufacturing, IT support
    under Technology or Professional Services), and `industry` is unvalidated upstream data. That's exactly where the
    penalty would hurt, and offline evaluation here can't see it. The visible gain on this feed is limited to the 39
    no-description companies, and the brief says description matching is enough for a first version. So it's a
    ready candidate for an A/B test on click-through, not a default. It's one term in the `ORDER BY`:
    `+ 0.1 * coalesce(c.industry <> t.industry, false)::int`.
- Removing city names before embedding: +1 point R-precision for the multilingual models, but it depends on a list of
  this generator's 9 cities. Not worth that coupling.
- **mpnet** (the trade-off I weighed hardest): +2 points R-precision and clearly better across languages (99% vs
  88%), with no visible change on this feed. Measured costs: model 1 GB vs 0.22 GB, peak RAM 1.9 GB vs 0.8 GB,
  5.2 ms vs 2.9 ms to embed one description, load 1.6 s vs 0.4 s. Naively it also makes search **5× slower**
  (5.1 ms vs 1.0 ms on 1,992 rows): a `vector(768)` is 3 KB, above Postgres's ~2 KB limit for storing a value inside
  the row, so every vector is stored out of line (TOAST) and fetched separately during the scan. `halfvec(768)`
  (16-bit) stays in the row and searches in 0.94 ms. So the upgrade path is mpnet + `halfvec`, and what it really
  costs is RAM, embedding time and download size. I kept MiniLM: the gain doesn't show on this feed, and the
  industry penalty below would close most of the gap. I'd revisit it with real free-text descriptions.
- **Half precision (`halfvec`) for MiniLM:** identical scores to 3 decimals and half the storage. Not needed at this
  size, but free at 100x (§8).
- **Embedding post-processing** (unsupervised, no labels): centring the vectors gives +1 point cross-language;
  removing the top principal components ("all-but-the-top") *hurts* (R-precision 0.94 → 0.86 with one removed).
  Those components carry business meaning, not language: none correlates with English vs Malay above 0.17, so there
  is no single "language direction" to remove. Centring each language separately helps more (cross-language 88% →
  92%, even with the true language labels), but needs a language detector. Not worth it.
- **Putting the industry in the text** (`"Retail: Mini market…"`): cross-language 94%, but R-precision only 0.94
  and the industry gets baked into the vector, so a changed industry means re-embedding. The query-time boost is
  cleaner. Averaging MiniLM and mpnet: no better than mpnet.
- Training a model on these labels: it would be training on the test set. With 169 template-generated texts, it
  would learn the generator, not Malaysian business descriptions.

**Limits:** the data is synthetic and template-generated, so these scores are an upper bound for real registry text.
The labels are used only for evaluation, never as features. Ranking by `industry` and then scoring on industry would
be circular.

Reproduce: `just eval` prints this table and the mock panel for every model; the three larger models are not run by
default (5.6 GB of downloads). Try one with `just eval --models google/embeddinggemma-300m` (without its prompt). `just eval --check` is the regression
gate.

## 7. Latency

`uv run python -m eval.latency`: 2,000 requests for random companies against `just serve` (one uvicorn worker), on
a laptop that is also running Postgres, RabbitMQ and the load generator.

| Concurrency | p50 | p95 | p99 | Throughput |
|---|---|---|---|---|
| 1 | 2.6 ms | 3.5 ms | 4.2 ms | 361 req/s |
| 10 | 6.4 ms | 42.0 ms | 91.0 ms | 812 req/s |

The SQL takes about 1.3 ms (a sequential scan of 1,992 rows plus a top-N heapsort; 500 random companies, timed
from the client). The rest is HTTP,
JSON and Python. The tail at concurrency 10 is one Python worker sharing the CPU with everything else, not Postgres.
In production, run several workers.

**Freshness** (the portal wants "the latest information"): from publishing an upsert to its row being committed with
an embedding, with the consumer idle, takes **p50 9.9 ms / p95 11.7 ms** for a new description (the embedding is
computed) and **p50 3.3 ms / p95 5.1 ms** when the description is already cached. This was a one-off run on a
scratch queue and database. Under a backlog, freshness is the queue depth divided by throughput (about 210
messages/s for the whole feed, sequential), which is what the consumer-lag alert in §9 watches.

## 8. At 10x the volume (~20k companies, ~25k events)

**Query.** `uv run python -m eval.scale` builds synthetic tables from noisy copies of the real vectors and compares
exact search with an HNSW index (m=16, ef_construction=64). Recall@10 is measured against exact search.

| Rows | Exact p50 / p95 | HNSW p50 / p95 | HNSW recall@10 | HNSW build |
|---|---|---|---|---|
| 20k (10x) | 5.4 / 8.0 ms | 0.5 / 0.7 ms | 0.96 | 3.4 s |
| 200k (100x) | 32 / 34 ms | 2.9 / 5.0 ms | 0.92 (ef_search=40) – 0.95 (ef_search=100) | 72 s |

- **At 10x I would not add an index.** About 5 ms is fine for the panel, and exact search keeps the results exact
  and in a fixed order.
- **Around 100x, add HNSW, but the query has to change too.** The first benchmark run showed HNSW exactly as fast as
  exact search with perfect recall, which meant the index was never used. `EXPLAIN` confirmed it: the service's query
  shape (a self-join, plus the `registration_number` tie-break in `ORDER BY`) forces a full scan. The index-friendly
  shape takes the query vector from a scalar subquery and orders by distance alone. It would become two stages: HNSW
  picks candidates, then an outer query sorts them by `(distance, tie-break hash)`. With approximate search,
  the order among tied companies at the cut-off is best effort. The benchmark now asserts that the plan uses the
  index, so this can't silently regress.
- **Index settings:** use `hnsw.iterative_scan` (pgvector 0.8) so filtering out struck-off companies doesn't shrink
  the results, and tune `ef_search` by measured recall. Parallel index builds need more than Docker's default 64 MB
  `/dev/shm` (`shm_size`).

**Ingest.**
- Writes give the same result in any order and are protected by row locks, so more consumers can run in parallel
  without per-company ordering. The tests show the SQL guard is correct on its own, but they don't yet run truly
  concurrent consumers (§9).
- The text-hash cache means a repeated description costs nothing: 213 model calls for 2,518 events. At 10x, embed
  new texts in batches instead of one at a time.

**Read path.** Several uvicorn workers; a connection pool sized to them; panels cached per company, invalidated when
that company or one of its neighbours changes.

**Re-embedding on a model change:** a backfill job keyed by `(model, text_hash)`; switch over once it is complete.

## 9. What's left / next

- **Truly concurrent consumers:** add a test with several consumers on one queue. The guard is designed and tested
  for it, but only one consumer at a time has been run.
- **The two-stage HNSW query (§8):** needed only past roughly 100k companies.
- **Fallback quality:** the 39 companies with no description use industry + name. Their match quality isn't
  measured, and the 4 with neither field get name-only matches.
- **Exposure:** 26 listed companies still appear in no panel (§3.5). Guaranteeing every company a slot would need
  exposure-aware allocation (e.g. rotating twins per day). Whether that's wanted is a product question for lead
  generation.
- **Variety:** in 89% of panels all 4 cards have the page's exact description, and only 15% of cards are in the
  page's state. That's "most similar", but for lead generation a panel might be more useful with some spread (e.g.
  at most 2 exact twins), or with same-state companies first. Product question; I'd decide it with click-through
  data.
- **Location:** rerank by `state` or distance as a separate signal, rather than letting the city in the text decide.
- **Operations:** a tool to replay quarantined events after a fix; a real migration tool for schema changes.
- **Deployment:** container images for the consumer and the API. Today they run with `uv`.
- **Monitoring:** designed below, not built. Today there are logs (the consumer logs a per-run summary by outcome
  and reason) and `GET /health`.

### Monitoring in production (design)

What would page someone, and what would only go on a dashboard. Each signal comes from code that exists today.

| Signal | Source | Alert when |
|---|---|---|
| Panel availability: share of `/similar` responses that aren't 5xx | API middleware counter by status | < 99.5% over 10 min |
| Panel latency p95 | API histogram | > 50 ms over 10 min (measured today: 3.5 ms) |
| Consumer lag: messages ready in `company-events`, and age of the oldest | RabbitMQ management API | > 5 min behind the source |
| Consumer stuck: database retries in a row (`database unavailable` log) | consumer counter | retrying > 2 min |
| Rejected events by reason (`rejected_events.reason`) | SQL / consumer counter | a reason's rate jumps vs its 7-day baseline: the upstream feed changed shape |
| `processing_error` quarantines | consumer counter | any; it means a bug, not bad data |
| Listed companies without an embedding | `SELECT count(*) … WHERE is_listed AND embedding IS NULL` | > 0 (invariant from §5) |

Dashboard-only, for slow-moving quality signals:
- The share of fallback embeddings, which rises if the registry stops sending descriptions.
- The embedding cache hit rate, which shows whether description text is changing.
- The distribution of top-1 similarity: a drop means panels are getting weaker matches.
- Coverage: the share of listed companies that appear in at least one panel (98.7% today), a nightly batch query.
- `just eval --check` in CI, so a model or text-cleaning change that hurts quality fails the build before it ships.

Tracing a single message from queue to row would reuse the AMQP `message_id`, which is already stored on rejected
events.

## 10. Use of AI tools

**Claude Code (Claude Opus 5.5)**, used as a pair programmer throughout. I made the product and stack decisions
(psycopg with hand-written SQL, FastAPI, uv + just, tests against the compose services, local commits only).

- **Analysis:**
  - Profiled `data/feed.jsonl` and found the data-quality issues in §1.
  - Built `eval/` (activity labels, reference model, model comparison) and ran the evaluation in §6.
- **Design:** proposed the event rules in §3.1. They changed twice when a weakness turned up: field-by-field merge
  became full snapshots, then a single version column became a separate `struck_off_at`.
- **Build:** wrote the parser, embedding module, schema, write path, consumer, API, tests and benchmarks, and
  drafted this document and the README.
- **Checking its own work:**
  - Ran mutation checks, which exposed the untested SQL guard (§5).
  - A failing unit test caught a bug in the consumer's counts of rejected messages (`None` was ambiguous), fixed with
    a sentinel value.
  - The scale benchmark exposed the query shape that can't use HNSW (§8).
  - Ruff exposed the `except`-variable closure in the consumer (§5).

**ChatGPT**, used for early architecture brainstorming:
- Adopted: the newer-only conditional upsert, ack after commit, the split between permanent and temporary failures,
  and an explicit API error contract.
- Not adopted:
  - A `processed_messages` table as the duplicate protection: `message_id` only matches byte-identical repeats (§3.1).
  - Using `bge-small-en` without testing it (§6).
  - Revenue and geography weighting for an 11M-company registry: out of scope for this brief.

**How the AI output was checked:**
- Every count and timing in this document comes from a script or test run against the feed, not from a model's
  summary. Two of my own early estimates were wrong and were corrected this way.
- §6–8 are reproducible with `just eval`, `eval.latency` and `eval.scale`.

<!-- Keep this line only once it's true: -->
I can explain and defend every part of this submission.
