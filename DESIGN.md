# Design: Similar Companies service

How to run it is in [`README.md`](README.md). This document covers what I found in the data, the decisions and
assumptions I made, how I tested and evaluated them, what changes at 10x, and what's left. Every number was measured:
the outage drill by hand (§5), everything else with the scripts in `eval/`.

## TL;DR

- A consumer turns `company-events` into one row per company in Postgres. Each event is applied only if its source
  time is **newer** than what is stored, so duplicates, redeliveries and out-of-order events end in the same state
  whatever the arrival order. Tested by replaying the feed shuffled with 20% redeliveries, through real RabbitMQ,
  against an independent reference model, and by stopping Postgres mid-run: nothing was lost.
- Malformed messages go to a `rejected_events` table and are acked, so one bad message can't block the queue.
- Descriptions are embedded with **`paraphrase-multilingual-MiniLM-L12-v2`** (384-d, CPU, fastembed), not the
  suggested `bge-small-en-v1.5`: about half the feed is Malay. On a ground-truth benchmark built from the feed it
  scores R-precision **0.94** (95% CI 0.85–0.99) against **0.42** for `bge-small-en`. The brief's example panel
  reproduces with `bge-small-en` up to ties, including its wrong Logistics card; ours replaces that card with a café.
- `GET /companies/{registrationNumber}/similar` runs an exact cosine search in pgvector: **p50 3.3 ms / p95 4.3 ms**
  end to end. Exact search stays fast at 10x, so no index yet. At 100x, HNSW is needed, and so is a different query
  shape: the current one can't use the index (§8).
- Most panel slots are ties between companies with identical descriptions. A per-page hashed tie-break spreads them,
  so 1,966 of 1,992 listed companies appear in at least one 4-card panel, against 678 with a tie-break by
  registration number; at the API's maximum of 20 cards, all 1,992 do (§3.5).
- Where to find the brief's items: assumptions §4 · testing §5 · deep dive on recommendation quality §6 ·
  10x §8 · what's left and monitoring §9 · AI use §10.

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
"X".** The live companies use 208 distinct texts (169 descriptions + 39 fallbacks); the embedding cache holds 213,
including descriptions that newer events replaced.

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

- **Upserts are full snapshots.** The newest `updatedAt` wins for the whole profile. Merging field by field only
  gives an order-independent result if you also track a timestamp per field; snapshots always do. On this feed both
  give the same result: no newer event ever nulls a value an older one set.
- **One SQL statement enforces it** (`similar/db.py`, `UPSERT_SQL`):
  `INSERT … ON CONFLICT (registration_number) DO UPDATE SET … WHERE c.company_name IS NULL OR c.profile_updated_at < EXCLUDED.profile_updated_at`.
  The row lock taken by `ON CONFLICT` keeps this correct with concurrent consumers. A Python pre-check skips
  embedding for events that would lose anyway, but it is only an optimisation. The tests run every scenario with it
  switched off, because mutation testing showed it was hiding the SQL guard from the tests (§5).
- **Equal timestamps:** between two upserts the first one applied wins (strict `<`); the feed has no same-time
  upserts with different content. Between an upsert and a strike-off, the strike-off wins, in either arrival order.
- **Missing `updatedAt`:** stored as `-infinity`. Such an event can create a row but never overwrite a profile.
- **Far-future `updatedAt`:** rejected (A9). Under newer-wins, one event dated 2999 would freeze a company for good.
- **Struck-off has its own column.** `struck_off_at` keeps the latest strike-off time, and `is_listed` is a generated
  column: `company_name IS NOT NULL AND (struck_off_at IS NULL OR profile_updated_at > struck_off_at)`. Keeping the
  two separate means the result doesn't depend on order: if a strike-off arrives before the company's first upsert,
  it creates a row with no profile, and the older upsert that arrives later still ends up struck off.
- **`message_id` is not what makes processing safe.** It is `sha256(body)` (`producer/publish.py`), so it only
  matches byte-identical repeats; the same event with a `Z` timestamp gets a different ID. Comparing timestamps is the
  real protection. `message_id` is stored on rejected events for tracing.

### 3.2 Delivery and failure handling (`similar/consumer.py`)

- Manual ack, **after** the database commit. A crash between commit and ack causes a redelivery, which is a no-op.
- **Permanent failures** (parse or validation errors) are inserted into `rejected_events` (raw body, reason, detail,
  `message_id`), then acked. "Parse errors" include hostile inputs: JSON nested 100,000 deep, a 5,000-digit number,
  dates that overflow when converted to UTC. Each is pinned by a test.
- **Temporary failures** (Postgres down, connection lost): not acked. The consumer closes the connection, retries
  with exponential backoff (0.5 s up to 30 s) and reconnects; the message stays with RabbitMQ.
- **Unexpected errors** (a bug, or data I didn't foresee, including any exception the parser didn't anticipate):
  requeued once, then quarantined as `processing_error` on redelivery, so a poison message can neither loop forever
  nor crash the consumer. Caveat: RabbitMQ marks *every* unacked message as redelivered after a consumer restart, so
  up to 32 prefetched messages could skip their one retry. Acceptable: they are kept in quarantine, not lost.
- **A lost RabbitMQ connection or channel** while acking is logged and tolerated: the broker redelivers anything
  unacked, and writes are idempotent. Drilled by force-closing the connection mid-feed: 28 acks failed, the consumer
  reconnected and finished with the same final state. A bad message redelivered this way is recorded twice in
  `rejected_events`; `message_id` identifies the repeats.
- **The model is loaded before the consumer takes any message.** If it can't load (a failed download), the process
  exits with the queue untouched, instead of quarantining valid companies one by one.
- The queue is declared exactly as the registry team does: `durable=True`, no arguments. A dead-letter exchange would
  need `x-dead-letter-*` arguments, which RabbitMQ refuses (`PRECONDITION_FAILED`) on a queue we don't own. That is
  why quarantine lives in Postgres.
- Prefetch 32, messages processed one at a time: the whole feed takes about 12 s (~200 messages/s), most of it the
  first-time embedding of each distinct text. §8 covers ingest at 10x.

### 3.3 Schema (`similar/schema.sql`)

- `companies`: the profile columns, `profile_updated_at` (`-infinity` = undated), `struck_off_at`, the generated
  `is_listed`, `text_hash`, `embedding_source` (`description` / `fallback`) and `embedding vector(384)`.
- `embeddings`: a cache keyed by `(model, text_hash)`.
- `rejected_events`: id, `message_id`, reason, detail, raw body, `received_at`.
- No vector index: exact search is fast enough up to 10x (§7–8).

The consumer applies the schema when it connects, and the API on its first successful connection, so an API
started while Postgres is down still finds the tables once it is back (`CREATE … IF NOT EXISTS`). Both take a
Postgres advisory lock first: two sessions running `CREATE … IF NOT EXISTS` at the same moment can still collide,
which would happen if both start together on an empty database. A migration tool would be needed once the schema
has to change under live data.

### 3.4 Embeddings (`similar/embedding.py`)

- **Model: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`** through fastembed (quantised ONNX, CPU),
  384-d, the same size as the suggested model. Evidence in §6. The model is cached in `.cache/` rather than
  fastembed's default temp directory, which gets cleared and would mean a surprise 240 MB re-download.
- **Text:** `natureOfBusiness` with whitespace normalised and repeated phrases collapsed. Location stays in the text;
  §6 explains why.
- **Fallback for the 39 companies with no description:** embed `"{industry}. {companyName}"` (only 4 lack both, and
  those get the name alone) and set `embedding_source = 'fallback'`. They still appear on the portal and in other
  companies' panels, as "no lost companies" requires.
- **Cache keyed by `(model, sha256(text))`.** A model change is a re-embed, not a migration.
- The vector is computed before the write, outside any transaction (the first call loads the model), in a worker
  thread so it doesn't block the consumer's event loop. A crash between caching and upserting is harmless: the
  redelivered event finds the vector cached.

### 3.5 API (`similar/api.py`)

`GET /companies/{registrationNumber}/similar?limit=4`. The ID is normalised exactly like the feed's (strip,
uppercase), and `limit` is 1–20 with a default of 4 (the panel). Response and error table: see the README.

- **Ranking:** cosine distance, excluding the company itself and anything not `is_listed`.
- **Ties, and "no lost companies":** ties are the norm. 2,000 companies share 169 descriptions, and 93% of all
  top-4 slots go to a company with the *same* text as the page. My first tie-break, by registration number, was
  stable but gave every slot to the same lowest-numbered twins: **1,314 of 1,992 listed companies appeared in no
  panel at all**, against the brief's "users expect to see it … in other companies' recommendations". A whole-system
  check of the loaded database against the brief found it; no unit test did. The tie-break is now a hash of (page,
  candidate), `hashtextextended(candidate, hashtext(page))`: fixed per page, so a panel doesn't reshuffle between
  loads, but different pages pick different twins. Never-shown companies 1,314 → **26**; most appearances by one
  company 42 → 13. Match quality is unchanged, because only the order among equal distances moves. `md5` gave the
  same spread but doubled the query time (1.2 → 2.4 ms); the built-in hash adds 0.1 ms. The remaining 26 are 6
  companies with a description nobody else shares and 20 in groups of up to 43 identical companies competing for 4
  slots. With `limit=20`, every listed company appears in some panel.
- **Response:** the company itself (for the page header) plus, for each card, what the mock draws: name, industry,
  state and registration number for the link. `similarity` is cosine similarity, a ranking signal, not a probability.
- **Failing fast:** the panel renders with the company page, so a slow database must not hang the page. Waiting for
  a connection is capped at 2 s and each statement at 1 s; past that the API returns **503** `service_unavailable`
  and the portal can hide the panel. The API starts even when Postgres is down and recovers by itself when it is back.
- **One error shape** for every failure, including unexpected ones (500 `internal_error`, logged):
  `{"error": <code>, "message": <text>}`.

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
| A7 | Similarity uses the business description only, not location or industry | Brief: "nature of business is enough for a first version". §6 shows location in the text *hurts* matching, and why using `industry` isn't safe to ship yet. | Rerank by `state` (§9); the industry penalty in §6 |
| A8 | A company with no description is still listed, with a fallback embedding of industry + name | "No lost companies." A rough match is better than the company vanishing, and the `embedding_source` flag lets us measure or filter it. | Exclude fallback rows from other companies' panels |
| A9 | An `updatedAt` more than 1 day in the future is invalid (`bad_timestamp`) | Under newer-wins, a single far-future event would win every later comparison and freeze the company. One day tolerates clock skew between sources. No event in the feed is affected. | Change one constant |

## 5. Testing

`just test` runs **113 tests** (about 70 s). `just test-unit` runs the 63 that need no services. Integration tests use
their own database and queue (`companies_test`, `company-events-test`), so they never touch the demo data.

- **Parser** (`tests/unit/test_events.py`): one case per row of §1, mostly real lines copied from the feed, hostile
  inputs (deep nesting, over-long numbers, out-of-range and far-future dates), and a test that parses the whole feed
  and checks the profile.
- **Reference model** (`eval/oracle.py`): independently works out the expected final state (sort by source time, then
  fold). It shares the parser with the consumer, but not the ordering logic: the consumer applies conditional upserts
  in arrival order.
- **Write path** (`tests/integration/test_store.py`): the feed replayed in arrival order and in three shuffled orders
  with 20% redeliveries, each compared with the reference model, plus single-company scenarios (late older events,
  strike-off before the first upsert, re-listing, ties in either order, undated placeholders). Each runs twice: with
  the stale-event pre-check, and with only the SQL guard.
- **End to end** (`tests/integration/test_consumer_e2e.py`): the shuffled feed with redeliveries, published to a
  real RabbitMQ queue, consumed, and compared with the reference model. Also checks that the broker queue is empty
  afterwards, each message was counted once, and every bad copy was recorded.
- **Failure handling** (`tests/unit/test_consumer.py`): Postgres down means retry without acking; a bad message is
  quarantined and acked; an unexpected error, including a parser crash, is requeued once, then quarantined; a
  channel that closed before the ack doesn't stop the consumer; a model that can't load stops it before it takes a
  message.
- **API contract** (`tests/integration/test_api.py`): the README company's panel, ordering, coverage (at most 2% of
  listed companies missing from every 4-card panel; it fails with the old tie-break), no struck-off company in any
  panel, ID normalisation, the fallback companies, clicking through 25 cards, every error code including 500, and
  503 when the database is unreachable.
- **Mutation checks:** I removed or weakened each guard by hand and confirmed a test catches it: the newer-only
  guard, the strike-off guard, the tie rules, undated-as-`now()`, the struck-off filter, self-exclusion, the
  tie-break, and the consumer's parser backstop. This found:
  - The first suite still **passed with the SQL newer-only guard deleted**, because the Python pre-check was doing
    the job. Hence the pre-check switch in the tests.
  - Untested edge cases: a late, older strike-off moving `struck_off_at` backwards, and an undated upsert after a
    strike-off-only row.
- **A final review** (adversarial inputs, then the code against this document) found two real gaps, both now fixed
  and tested: messages that crashed the parser instead of being rejected (a crash the consumer would repeat on every
  redelivery), and far-future timestamps (A9). Plus smaller ones: plain-text 500s, the reference model resolving a
  same-time strike-off and upsert by arrival order, and the schema race in §3.3. A second, independent review found
  two more failure paths, also fixed and tested: a closed channel at ack time stopped the consume loop (aio-pika
  raises a `RuntimeError` there, not an AMQP error), and a model that failed to download quarantined valid
  companies. The replay tests hadn't caught the first because they publish redeliveries as fresh messages; the
  broker drill in §3.2 now covers it.
- **Outage drill** (by hand): consumer running, feed published, `docker compose stop postgres` partway through, then
  started again. The consumer backed off (0.5 s → 8 s), reconnected and finished: 2,000/2,000 companies identical to
  the reference model, 30 rejected, nothing lost. Stopping Postgres under a running API gives 503 in 0.01 s (`/health`)
  and 2 s (a panel, the pool timeout), and the API recovers without a restart.
- **Quality regression:** `just eval --check` runs the production embedder and exits 1 if R-precision drops below
  0.90 (it measures 0.936).
- **Static checks:** `just lint` runs ruff (lint and formatting) and pyrefly (types). Ruff found a latent bug: the
  consumer's reject callback closed over the `except` variable `e`, which Python unbinds when the block ends.
- **Fresh clone:** `git clone` → `just setup` → `just test-unit` passes with nothing from my machine.

## 6. Recommendation quality (deep dive)

**Ground truth.** Each description is one of **43 business activities** × language (English or Malay) × an optional
city, e.g. "Operating cafes and coffee shops in Ipoh" and "Mengusahakan kedai kopi dan kafe di Penang". Each activity
always maps to one industry. `eval/concepts.py` maps every description to its activity, which labels each pair of
companies 2 = same activity, 1 = same industry, 0 = otherwise. No manual judgements are needed, the labels can be
audited, and the script fails if a description is unlabelled.

**The first benchmark was flawed.** At the panel level (each company's top 4), every model scored about 1.0,
including a bag-of-words baseline: every activity has more than 4 companies with *identical* text, so the top 4 is
filled by copy-paste twins. The benchmark ranks the **169 distinct descriptions** against each other instead, with
identical texts removed. Within one language, an activity's variants differ only by city, so it measures two things
production free text needs: ignoring the city, and matching across languages.

| Model | R-precision [95% CI] | Macro | vs MiniLM, paired [95% CI] | Cross-language [95% CI] | City leak@5 | NDCG@10 |
|---|---|---|---|---|---|---|
| Hashed bag-of-words (baseline) | 0.39 [0.25, 0.47] | 0.16 | −0.55 [−0.71, −0.43] | 12% [0, 33] | 0.2% | 0.61 |
| `BAAI/bge-small-en-v1.5` (suggested) | 0.42 [0.29, 0.50] | 0.21 | −0.51 [−0.66, −0.42] | 17% [4, 38] | 6.9% | 0.64 |
| **`paraphrase-multilingual-MiniLM-L12-v2`** | **0.94 [0.85, 0.99]** | **0.95** | | **88% [70, 100]** | **0.9%** | **0.88** |
| `paraphrase-multilingual-mpnet-base-v2` (768-d) | 0.96 [0.93, 0.99] | 0.97 | +0.02 [−0.03, +0.09] | 99% [96, 100] | 0.4% | 0.91 |
| `potion-multilingual-128M` (static) | 0.75 [0.65, 0.84] | 0.74 | −0.18 [−0.28, −0.10] | 73% [49, 90] | 2.0% | 0.80 |
| `embeddinggemma-300m` (768-d, 1.2 GB) | 0.88 [0.78, 0.95] | 0.86 | −0.06 [−0.17, +0.03] | 89% [77, 97] | 1.1% | 0.82 |
| `Qwen3-Embedding-0.6B` (quantised, 1 GB) | 0.69 [0.61, 0.78] | 0.69 | −0.24 [−0.34, −0.15] | 72% [53, 87] | 9.8% | 0.77 |
| `multilingual-e5-large` (1024-d, 2.2 GB) | 0.61 [0.51, 0.70] | 0.52 | −0.33 [−0.43, −0.24] | 42% [21, 65] | 0.0% | 0.75 |

157 queries have a same-activity variant to find (12 activities have a single description and only count towards
NDCG). Macro is the clearest view of the gap: `bge-small-en` scores 0.21 per activity, MiniLM 0.95.

- **R-precision:** with R other variants of the same activity, the share of the top R that are those variants.
  *Macro* averages per activity, so the 7 activities written with many cities don't dominate.
- **Cross-language:** for each description, take the first variant of the same activity in the *other* language,
  and ask whether every result ranked above it is the right activity: does the language barrier ever let a wrong
  business win?
- **City leak:** the share of the top 5 that share the query's city but not its activity. **NDCG@10** uses the 2/1/0
  gains above.
- **Confidence intervals:** an activity's variants rise and fall together, so CIs come from a bootstrap that
  resamples whole activities. With 43 activities they are wide, so a difference counts only when the paired CI
  excludes zero: multilingual vs English-only is decisive; mpnet and EmbeddingGemma vs MiniLM are not.

**The first cross-language metric was flawed too.** It asked whether the other-language variant was in the top 5,
and MiniLM scored 77%. Of its 36 misses, 33 had a top 5 made up entirely of *correct* results (the same business in
the same language, other cities). The metric above counts only real failures, and it separates the multilingual
models, which the old one hid (77% vs 79% became 88% vs 99%).

**The brief's example panel reproduces with `bge-small-en`, up to ties.** On SYN-001550 ("…cafes and coffee shops in
the Klang Valley") it gives the same four texts as the mock: SYN-000539 first, the two Malay café translations tied at
0.834, then the Malay *parcel delivery across the Klang Valley* text at 0.830 (SYN-000700; the mock's Logistics card
is another company with that same text). `bge-small-en` got 768 benchmark results wrong: 94% are from a different
industry, and 68% share the query's city ("kindergarten in Ipoh" next to "cafes in Ipoh"). It groups by city and
language, not by business. With MiniLM, the panel is the three Klang Valley cafés (English and Malay) and then a
café in Kuantan. `tests/unit/test_embedding.py` pins this.

**Newer, larger models don't help.** EmbeddingGemma, Qwen3-Embedding and multilingual-e5 are 3–10× larger and rank
higher on public leaderboards, yet none beats MiniLM here: Gemma is level within the noise, Qwen3 and e5 are
clearly worse (each run with the prompt its model card recommends; that helped Gemma, 0.83 → 0.88). The likely
reason: the `paraphrase-multilingual` models were trained on parallel sentences so that a sentence and its
translation land on the same vector, which is this feed's main difficulty. The newer models are tuned for search (a
question finding a passage) and keep more of the language and wording.

**Where MiniLM still goes wrong.** 113 wrong results (85% fewer than `bge-small-en`), 83 of them for one activity,
parcel delivery (48 from Malay queries, 35 English). Its intruders are phone shops (25), freight (16) and cold chain
(9), the last two the same industry and arguably fine; 33 of the 83 share the query's city. Two causes:
- **A language gap:** the same activity scores 0.81 on average within a language (other city) but 0.69 across
  languages (other city); a translation only catches up when it names the same city (0.81).
- **Free translations:** "Kedai runcit barangan keperluan harian" (a shop selling daily necessities) vs "Mini market
  selling groceries and household goods" scores 0.51; the weakest pair, parcel delivery in Seremban, 0.29.

**What users see is already right on this feed.** On the real 4-card panels, all 1,953 companies with a description
get 4 cards of the same activity, and 99% have an identical-text twin first. So nothing in this section would
visibly improve a panel here, except for the 39 companies with no description: of their 156 cards, 107 are in the
same industry, 24 in a different one, and 25 can't be judged because one side has no industry (82% of those that
can). The benchmark stands in for production, where descriptions are free text and rarely identical.

**Options tested but not adopted** (benchmark: R-precision / cross-language, MiniLM 0.936 / 88%):

| Option | Result | Why not |
|---|---|---|
| **mpnet** instead of MiniLM | 0.96 / 99% | The trade-off I weighed hardest. R-precision is level within the noise; cross-language is better, mostly on parcel delivery. Costs: 1 GB vs 0.22 GB model, 1.9 vs 0.8 GB peak RAM, 5.7 vs 2.8 ms per embedding. Naively also 5× slower search: a `vector(768)` is 3 KB, over Postgres's ~2 KB in-row limit, so every vector is stored out of line (TOAST); `halfvec(768)` stays in the row and searches as fast as today. No visible change on this feed; revisit with real free text, using mpnet + `halfvec`. |
| **Use `industry`: boost the same industry** (+0.1) | 0.96 / 93% | **Hides companies with no industry**: they never get the boost, so 74 of the 102 vanish from every panel (never-shown 26 → 98). |
| **Use `industry`: penalise a known, different industry** (−0.1) | 0.96 / 93%, coverage unchanged | Offline evaluation can only show its upside. In the feed, `industry` equals the label's industry for every description, so a cross-industry neighbour is wrong by construction and the gain is partly circular. In a real registry, similar businesses sit under different codes (a bakery under F&B or Manufacturing) and `industry` is unvalidated. A candidate for an A/B test on click-through: one `ORDER BY` term. |
| Industry in the embedded text | 0.94 / 94% | Same circularity, and a changed industry would mean re-embedding. |
| Strip city names | 0.95 / 90% | Needs this generator's list of 9 cities. |
| Centre the vectors; remove top principal components | +1 pt; then 0.86 → 0.72 | The top components carry business meaning, not language (none correlates with English vs Malay above 0.17). Centring each language separately: 92% cross-language, but needs a language detector. |
| `halfvec` (16-bit) | identical | Not needed at this size; free storage halving at 100x (§8). |
| Fine-tune on these labels | not run | It would be training on the test set: 169 template texts teach the generator, not Malaysian business descriptions. |

**Limits.** The data is synthetic and template-generated, so these scores are an upper bound for real registry text.
The generator leaves English in the Malay ("di the Klang Valley"), which flatters same-city cross-language matches.
Most quality differences other than "multilingual vs English-only" are within the confidence intervals. The labels
are used only for evaluation, never as features.

Reproduce: `just eval` prints the table with CIs and the mock panel (`--large` adds the three larger models, ~4.6 GB
of downloads); `uv run python -m eval.experiments --db` reproduces the error analysis, the options and the panel and
coverage numbers. `just eval --check` is the regression gate.

## 7. Latency

`uv run python -m eval.latency`: 2,000 requests for random companies against `just serve` (one uvicorn worker), on
a laptop that is also running Postgres, RabbitMQ and the load generator.

| Concurrency | p50 | p95 | p99 | Throughput |
|---|---|---|---|---|
| 1 | 3.3 ms | 4.3 ms | 5.1 ms | 298 req/s |
| 10 | 6.5 ms | 41 ms | 77 ms | 828 req/s |

Measured with another project's worker using about half a CPU core; on an idle machine p50 was 2.6 ms. The SQL takes
about 1 ms (a sequential scan of 1,992 rows plus a top-N heapsort); the rest is HTTP, JSON and Python.
The tail at concurrency 10 is one Python worker sharing the CPU with everything else, not Postgres. In production,
run several workers.

**Freshness** (the portal wants "the latest information"): from publishing an upsert to its row being committed with
an embedding, with the consumer idle, takes **p50 6.8 ms** for a new description and **3.0 ms** when it is already
cached (`eval.experiments --timings`, on a scratch queue and database). Under a backlog, freshness is the queue depth
divided by throughput (~200 messages/s), which is what the consumer-lag alert in §9 watches.

## 8. At 10x the volume (~20k companies, ~25k events)

**Query.** `uv run python -m eval.scale` builds synthetic tables from noisy copies of the real vectors and compares
exact search with an HNSW index (m=16, ef_construction=64), measuring recall@10 against exact search.

| Rows | Exact p50 / p95 | Exact, service's query shape p50 | HNSW p50 / p95 | HNSW recall@10 | HNSW build |
|---|---|---|---|---|---|
| 20k (10x) | 5.2 / 7.0 ms | 7.1 ms | 0.6 / 0.8 ms | 0.998 (0.94–0.998 across runs) | 3.6 s |
| 200k (100x) | 31 / 34 ms | 96 ms | 2.0 / 5.2 ms (ef_search=40) – 2.8 / 4.0 ms (100) | 0.88 – 0.91 | 71 s |

One run each, except where noted. Recall is the same by id and by distance (no near-ties at the cut-off), and the
HNSW build is not deterministic, so it varies between runs.

- **At 10x I would not add an index.** The service's own query takes about 7 ms, fine for the panel, and exact search
  keeps the results exact and in a fixed order. At 100x it takes about 96 ms: the self-join and the hashed tie-break
  are evaluated for every row, which is what the two-stage query below avoids.
- **Around 100x, add HNSW, but the query has to change too.** The first benchmark run showed HNSW exactly as fast as
  exact search with perfect recall: the index was never used. `EXPLAIN` confirmed that the service's query shape (a
  self-join, plus the hashed tie-break in `ORDER BY`) forces a full scan. The index-friendly shape takes the query
  vector from a scalar subquery and orders by distance alone. It would become two stages: HNSW picks candidates, then
  an outer query sorts them by `(distance, tie-break hash)`; with approximate search, the order among tied companies
  at the cut-off is best effort. The benchmark asserts that the plan uses the index, so this can't silently regress.
- **Caveat on recall:** the synthetic rows are ~200 distinct vectors copied up to 1,000 times with small noise, i.e.
  dense balls of near-equidistant points. That is harder for HNSW than real, more varied text, so the recall above is
  pessimistic.
- **Index settings:** use `hnsw.iterative_scan` (pgvector 0.8) so filtering out struck-off companies doesn't shrink
  the results, and tune `ef_search` by measured recall. Parallel index builds need more than Docker's default 64 MB
  `/dev/shm` (`shm_size`). `halfvec` halves the index and table size at no measured quality cost (§6).

**Ingest.**
- Writes give the same result in any order and are protected by row locks, so more consumers can run in parallel
  without per-company ordering. The tests show the SQL guard is correct on its own, but they don't yet run truly
  concurrent consumers (§9).
- The text-hash cache means a repeated description costs nothing: 213 model calls for 2,518 events. At 10x, embed
  new texts in batches instead of one at a time.

**Read path.** Several uvicorn workers and a connection pool sized to them. No panel cache: the query is fast
enough, and a cache is hard to invalidate correctly, because a new or changed company can enter any page's top 4
without that page or its current neighbours changing. If one is ever needed, a short TTL is the honest option.

**Re-embedding on a model change:** a backfill job keyed by `(model, text_hash)`; switch over once it is complete.

## 9. What's left / next

- **Truly concurrent consumers:** add a test with several consumers on one queue. The guard is designed and tested
  for it, but only one consumer at a time has been run.
- **The two-stage HNSW query (§8):** needed only past roughly 100k companies.
- **Fallback quality:** 82% of the judgeable cards for the 39 companies with no description are in the same
  industry (§6); the 4 with neither description nor industry get name-only matches.
- **One snapshot per response:** the page header and the panel are two reads, so an update landing between them can
  pair an old description with neighbours for the new one. Rare and self-correcting; one repeatable-read transaction
  would close it.
- **Exposure and variety:** 26 listed companies still appear in no panel (§3.5); in 89% of panels all 4 cards have
  the page's exact description, and only 15% of cards are in the page's state. Rotating twins, capping exact twins
  per panel or putting same-state companies first are product questions for lead generation, best settled with
  click-through data.
- **Location:** rerank by `state` or distance as a separate signal, rather than letting the city in the text decide.
- **Operations:** a tool to replay quarantined events after a fix; a real migration tool for schema changes.
- **Deployment:** container images for the consumer and the API. Today they run with `uv`.
- **Monitoring:** designed below, not built. Today there are logs (the consumer logs a per-run summary by outcome
  and reason) and `GET /health`.

### Monitoring in production (design)

What would page someone, and what would only go on a dashboard. Most signals need only a counter at a point that
already exists in the code (the consumer's per-outcome stats, the API's error handlers).

| Signal | Source | Alert when |
|---|---|---|
| Panel availability: share of `/similar` responses that aren't 5xx | API counter by status | < 99.5% over 10 min |
| Panel latency p95 | API histogram | > 50 ms over 10 min (measured today: 4.3 ms) |
| Consumer lag: messages ready in `company-events`, and age of the oldest | RabbitMQ management API | > 5 min behind the source |
| Consumer stuck: database retries in a row (`database unavailable` log) | consumer counter | retrying > 2 min |
| Rejected events by reason (`rejected_events.reason`) | SQL / consumer counter | a reason's rate jumps vs its 7-day baseline: the upstream feed changed shape |
| `processing_error` quarantines | consumer counter | any; it means a bug, not bad data |
| Listed companies without an embedding | `SELECT count(*) … WHERE is_listed AND embedding IS NULL` | > 0 (an invariant `test_store.py` checks) |

Dashboard-only, for slow-moving quality signals:
- The share of fallback embeddings, which rises if the registry stops sending descriptions.
- The embedding cache hit rate, which shows whether description text is changing.
- The distribution of top-1 similarity: a drop means panels are getting weaker matches.
- Coverage: the share of listed companies in at least one panel (98.7% today), a nightly batch query.
- `just eval --check` in CI, so a model or text-cleaning change that hurts quality fails the build before it ships.

Tracing a single message from queue to row would reuse the AMQP `message_id`, which is already stored on rejected
events.

## 10. Use of AI tools

**Claude Code (Claude Opus 5.5)**, used as a pair programmer throughout. I made the product and stack decisions
(psycopg with hand-written SQL, FastAPI, uv + just, tests against the compose services) and the calls in §4 and §6.

- **Analysis:** profiled `data/feed.jsonl` (§1); built `eval/` (activity labels, reference model, model comparison,
  experiments) and ran the evaluation in §6.
- **Design:** proposed the event rules in §3.1. They changed twice when a weakness turned up: field-by-field merge
  became full snapshots, then a single version column became a separate `struck_off_at`.
- **Build:** wrote the parser, embedding module, schema, write path, consumer, API, tests and benchmarks, and
  drafted this document and the README.
- **Checking its own work:** mutation checks (the untested SQL guard, §5); a failing unit test that caught a bug in
  the consumer's rejected-message counts; the scale benchmark that exposed the query shape HNSW can't use (§8); the
  whole-system check that found the tie-break coverage problem (§3.5); the two flawed metrics in §6; and the final
  review in §5.
- **Independent review agents** (Claude): a separate code, ML and documentation review before submitting, which found
  the parser crashes, A9, and several stale or overstated numbers in this document, all fixed.

**OpenAI Codex**, for a second independent review of the finished repository. It found the two consumer failure
paths in §5 and the API's schema setup when Postgres is down, and corrected three figures in §6 and §8. I reproduced
each finding before fixing it.

**ChatGPT**, used for early architecture brainstorming:
- Adopted: the newer-only conditional upsert, ack after commit, the split between permanent and temporary failures,
  and an explicit API error contract.
- Not adopted: a `processed_messages` table as the duplicate protection (`message_id` only matches byte-identical
  repeats, §3.1); using `bge-small-en` without testing it (§6); revenue and geography weighting for an 11M-company
  registry (out of scope for this brief).

**How the AI output was checked:** every count and timing here comes from a script or test run against the feed, not
from a model's summary. That caught wrong figures more than once: two first-pass profile counts (strings in `data`,
lowercase registration numbers), an error analysis whose counts didn't reproduce, and an overstated claim that the
brief's panel reproduces "exactly".
