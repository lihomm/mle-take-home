"""The experiments behind DESIGN.md §3.5, §6 and §7 that are not part of the main model comparison.

    uv run python -m eval.experiments              # benchmark only: errors, language gap, options that keep the model
    uv run python -m eval.experiments --db         # + panels users see, coverage, the industry options (loaded DB)
    uv run python -m eval.experiments --timings    # + storage, model and freshness timings (needs `just up`)

Benchmark numbers use the chosen model on the 169 distinct descriptions (eval/bakeoff.py). Database numbers read the
companies loaded by `just consume`; the timing runs use temporary tables and a scratch queue and database.
"""

import argparse
import asyncio
import hashlib
import json
import statistics
import sys
import time
from collections import Counter
from datetime import UTC, datetime, timedelta

import numpy as np
import psycopg
from psycopg import sql

from eval.bakeoff import CHOSEN_MODEL, embedder, load_benchmark, normalise, rank, score
from eval.concepts import label, split_city
from similar import config, db


class Sims:
    """Lets bakeoff.score() take a ready-made similarity matrix (e.g. after re-ranking)."""

    def __init__(self, m: np.ndarray):
        self.m, self.T = m, self

    def __matmul__(self, _):
        return self.m


def show(name: str, result: dict[str, float]) -> None:
    print(f"  {name:<46}" + "  ".join(f"{k} {v:.3f}" for k, v in result.items()))


# --- benchmark ------------------------------------------------------------------------------------------------------


def error_analysis(texts, labs, s):
    print("\nWhere the chosen model goes wrong (results in the top R that are another activity):")
    wrong = []
    for q, lq in enumerate(labs):
        r = sum(lab["concept"] == lq["concept"] for lab in labs) - 1
        wrong += [(q, j) for j in rank(s, q)[:r] if labs[j]["concept"] != lq["concept"]]
    same_ind = sum(labs[q]["industry"] == labs[j]["industry"] for q, j in wrong)
    print(f"  {len(wrong)} wrong results; {same_ind / len(wrong):.0%} from the same industry")
    by_query = Counter(labs[q]["concept"] for q, _ in wrong)
    print("  by query activity:", ", ".join(f"{c} {n}" for c, n in by_query.most_common(4)))
    parcel = [(q, j) for q, j in wrong if labs[q]["concept"] == "parcel"]
    print(
        f"  parcel queries: {sum(labs[q]['lang'] == 'ms' for q, _ in parcel)} Malay, "
        f"{sum(labs[q]['lang'] == 'en' for q, _ in parcel)} English"
    )
    print(
        "  parcel intruders:",
        ", ".join(f"{c} {n}" for c, n in Counter(labs[j]["concept"] for _, j in parcel).most_common(6)),
    )
    same_city = sum(bool(labs[q]["city"]) and labs[q]["city"] == labs[j]["city"] for q, j in parcel)
    print(f"  parcel intruders sharing the query's city: {same_city} of {len(parcel)}")
    weakest = sorted(
        (s[a, b], texts[a], texts[b])
        for a in range(len(texts))
        for b in range(a + 1, len(texts))
        if labs[a]["concept"] == labs[b]["concept"]
        and labs[a]["lang"] != labs[b]["lang"]
        and labs[a]["city"] == labs[b]["city"]
    )[:3]
    print("  weakest translation pairs:", "; ".join(f"{v:.2f} {a!r} ~ {b!r}" for v, a, b in weakest))


def language_gap(labs, s):
    groups = {
        "same activity, same language, other city": [],
        "same activity, other language, same city": [],
        "same activity, other language, other city": [],
        "other activity, same language, same city": [],
    }
    for a in range(len(labs)):
        for b in range(a + 1, len(labs)):
            la, lb = labs[a], labs[b]
            same_lang, same_city = la["lang"] == lb["lang"], la["city"] == lb["city"]
            if la["concept"] == lb["concept"]:
                if same_lang and not same_city:
                    groups["same activity, same language, other city"].append(s[a, b])
                elif not same_lang:
                    groups["same activity, other language, " + ("same city" if same_city else "other city")].append(
                        s[a, b]
                    )
            elif same_lang and la["city"] and same_city:
                groups["other activity, same language, same city"].append(s[a, b])
    print("\nMean cosine similarity by pair type:")
    for k, v in groups.items():
        print(f"  {k:<46}{np.mean(v):.3f}  (n={len(v)})")


def options_that_keep_the_model(texts, labs, industry, v):
    embed = embedder(CHOSEN_MODEL)
    s = v @ v.T
    print("\nOptions that keep the model (benchmark):")
    show("current", score(v, labs))
    show("half precision (halfvec)", score(v.astype(np.float16).astype(np.float32), labs))
    for k in (0, 1, 2, 3):  # centre, then remove the top-k principal directions ("all-but-the-top")
        x = v - v.mean(0)
        if k:
            _, _, vt = np.linalg.svd(x, full_matrices=False)
            x = x - (x @ vt[:k].T) @ vt[:k]
        show(f"centre + remove top {k} components", score(normalise(x), labs))
    lang = np.array([lab["lang"] for lab in labs])
    x = v.copy()
    for la in set(lang):
        x[lang == la] -= v[lang == la].mean(0)
    show("centre each language (true labels)", score(normalise(x), labs))
    x = v - v.mean(0)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    corr = [abs(np.corrcoef(x @ vt[k], lang == "en")[0, 1]) for k in range(4)]
    print("    |correlation with language| of the top 4 components:", " ".join(f"{c:.2f}" for c in corr))
    show("city names stripped", score(normalise(embed([split_city(t)[0] for t in texts])), labs))
    print("  using `industry` (circular here: the labels' industry equals the field for every description):")
    show(
        "industry in the embedded text",
        score(normalise(embed([f"{i}: {t}" for i, t in zip(industry, texts, strict=True)])), labs),
    )
    same = np.array([[a == b for b in industry] for a in industry], dtype=np.float32)
    show("boost same industry +0.1", score(Sims(s + 0.1 * same), labs))
    show("penalise known different industry -0.1", score(Sims(s - 0.1 * (1 - same)), labs))


# --- database: what users see, coverage -----------------------------------------------------------------------------


PENALTY_SQL = db.SIMILAR_SQL.replace(
    "ORDER BY c.embedding <=> t.embedding,",
    "ORDER BY (c.embedding <=> t.embedding) + 0.1 * coalesce(c.industry <> t.industry, false)::int,",
)
BOOST_SQL = db.SIMILAR_SQL.replace(
    "ORDER BY c.embedding <=> t.embedding,",
    "ORDER BY (c.embedding <=> t.embedding) - 0.1 * coalesce(c.industry = t.industry, false)::int,",
)
REG_TIEBREAK_SQL = db.SIMILAR_SQL.replace(
    "hashtextextended(c.registration_number, hashtext(t.registration_number))", "c.registration_number"
)


def panels_and_coverage(conn):
    rows = conn.execute("""SELECT registration_number, nature_of_business, industry, state, embedding_source,
                                  text_hash, is_listed FROM companies WHERE company_name IS NOT NULL""").fetchall()
    info = {r[0]: r for r in rows}
    pages = list(info)
    listed = {k for k, r in info.items() if r[6]}
    no_industry = {k for k in listed if info[k][2] is None}
    concept = {k: (lab["concept"] if (lab := label(r[1])) else None) for k, r in info.items() if r[1]}

    print("\nPanels and coverage (top 4 for every company page):")
    for name, query in (
        ("current", db.SIMILAR_SQL),
        ("ties by registration number", REG_TIEBREAK_SQL),
        ("boost same industry", BOOST_SQL),
        ("penalise different industry", PENALTY_SQL),
    ):
        shown, act, fb, twin1, all4, state = Counter(), [], [], [], [], []
        for p in pages:
            nb = [r[0] for r in conn.execute(query, {"registration_number": p, "limit": 4})]
            shown.update(nb)
            src, ind = info[p][4], info[p][2]
            if src == "description":
                act += [concept.get(n) == concept[p] for n in nb]
                twin1.append(bool(nb) and info[nb[0]][5] == info[p][5])
                all4.append(all(info[n][5] == info[p][5] for n in nb))
                state += [info[n][3] == info[p][3] for n in nb if info[p][3]]
            elif ind:
                fb += [info[n][2] == ind for n in nb if info[n][2]]
        never = listed - set(shown)
        print(f"  {name}:")
        print(
            f"    listed companies in no panel {len(never)} of {len(listed)} (no-industry: {len(never & no_industry)}"
            f" of {len(no_industry)}); most appearances {max(shown.values())}"
        )
        print(
            f"    described pages: same-activity cards {np.mean(act):.1%}, identical text first {np.mean(twin1):.1%},"
            f" all 4 identical {np.mean(all4):.0%}, same-state cards {np.mean(state):.0%}"
        )
        print(f"    no-description pages: same-industry cards {np.mean(fb):.1%}")


# --- timings ----------------------------------------------------------------------------------------------------------


def storage_timings(conn):
    print("\nSimilarity search on 1,992 random unit vectors, by storage type:")
    rng = np.random.default_rng(0)
    for typ, d in (("vector", 384), ("vector", 768), ("halfvec", 768)):
        t = f"tmp_{typ}{d}"
        conn.execute(
            sql.SQL("CREATE TEMP TABLE {} (id int PRIMARY KEY, e {}({}))").format(
                sql.Identifier(t), sql.SQL(typ), sql.Literal(d)
            )
        )
        with conn.cursor().copy(sql.SQL("COPY {} FROM STDIN").format(sql.Identifier(t))) as cp:
            for i in range(1992):
                x = rng.standard_normal(d)
                cp.write_row((i, "[" + ",".join(f"{v:.6f}" for v in x / np.linalg.norm(x)) + "]"))
        conn.execute(sql.SQL("ANALYZE {}").format(sql.Identifier(t)))
        q = sql.SQL(
            "SELECT c.id FROM {t} x JOIN {t} c ON c.id <> x.id WHERE x.id = %s "
            "ORDER BY c.e <=> x.e, hashtextextended(c.id::text, hashtext(x.id::text)) LIMIT 4"
        ).format(t=sql.Identifier(t))
        toast = conn.execute(
            "SELECT coalesce(pg_relation_size(reltoastrelid), 0) FROM pg_class WHERE relname = %s", (t,)
        ).fetchone()[0]
        for i in range(20):
            conn.execute(q, (i,)).fetchall()
        ms = []
        for i in range(300):
            t0 = time.perf_counter()
            conn.execute(q, (i,)).fetchall()
            ms.append((time.perf_counter() - t0) * 1000)
        print(f"  {typ}({d}): p50 {statistics.median(ms):.2f} ms; stored out of line (TOAST): {toast / 1e6:.1f} MB")


def model_costs():
    print("\nModel costs (one process per model; peak RAM includes the Python process):")
    import subprocess

    for name in (CHOSEN_MODEL, "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"):
        out = subprocess.run(
            [sys.executable, "-c", MODEL_COST_SNIPPET, name], capture_output=True, text=True, check=True
        )
        print(f"  {name.split('/')[1]:<44}{out.stdout.strip()}")


MODEL_COST_SNIPPET = """
import resource, statistics, sys, time
from similar.embedding import Embedder
e = Embedder(sys.argv[1]); t = time.perf_counter(); e.embed(["warm up"]); load = time.perf_counter() - t
ms = []
for i in range(60):
    t = time.perf_counter()
    e.embed([f"Operating cafes and coffee shops, branch {i}"])
    ms.append((time.perf_counter() - t) * 1000)
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
rss_mb = rss / 1e6 if sys.platform == "darwin" else rss / 1e3
print(f"load {load:.1f} s, embed one text p50 {statistics.median(ms):.1f} ms, peak RAM {rss_mb:.0f} MB")
"""


async def freshness():
    """Publish -> row committed with its embedding, through a scratch queue and database."""
    import aio_pika

    from similar.consumer import run
    from similar.embedding import Embedder

    name, queue_name = "companies_freshness", "company-events-freshness"
    admin = config.DATABASE_URL.rsplit("/", 1)[0] + "/postgres"
    url = config.DATABASE_URL.rsplit("/", 1)[0] + f"/{name}"
    with psycopg.connect(admin, autocommit=True) as c:
        c.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name)))
        c.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    with psycopg.connect(url, autocommit=True) as c:
        c.execute(db.SCHEMA)  # before polling it; the consumer would otherwise create it only on its first message
    connection = await aio_pika.connect_robust(config.RABBITMQ_URL)
    channel = await connection.channel(publisher_confirms=True)
    queue = await channel.declare_queue(queue_name, durable=True)
    await queue.purge()
    consumer = asyncio.create_task(run(queue_name, database_url=url, embedder=Embedder()))
    poll = await psycopg.AsyncConnection.connect(url, autocommit=True)
    t0 = datetime.now(UTC) - timedelta(days=1)

    async def one(i: int, text: str) -> float:
        reg = f"SYN-9{i:05d}"
        body = json.dumps(
            {
                "type": "company-upserted",
                "registrationNumber": reg,
                "updatedAt": (t0 + timedelta(seconds=i)).isoformat(),
                "data": {"companyName": f"Fresh {i} Sdn. Bhd.", "natureOfBusiness": text},
            }
        ).encode()
        start = time.perf_counter()
        await channel.default_exchange.publish(
            aio_pika.Message(body, message_id=hashlib.sha256(body).hexdigest()), routing_key=queue_name
        )
        while True:
            cur = await poll.execute(
                "SELECT 1 FROM companies WHERE registration_number = %s AND embedding IS NOT NULL", (reg,)
            )
            if await cur.fetchone():
                return (time.perf_counter() - start) * 1000
            await asyncio.sleep(0.0005)

    await one(0, "warm-up: the first message loads the model")
    new = [await one(i, f"Selling bicycles and spare parts, branch {i}") for i in range(1, 41)]
    cached = [await one(i, "Selling bicycles and spare parts, branch 1") for i in range(41, 81)]
    print("\nFreshness, publish -> committed with embedding (idle consumer):")
    for what, ms in (("new description", new), ("cached description", cached)):
        print(f"  {what:<20} p50 {statistics.median(ms):.1f} ms  p95 {statistics.quantiles(ms, n=20)[18]:.1f} ms")
    consumer.cancel()
    await poll.close()
    await queue.delete(if_unused=False, if_empty=False)
    await connection.close()
    with psycopg.connect(admin, autocommit=True) as c:
        c.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", action="store_true", help="also measure panels and coverage on the loaded database")
    ap.add_argument("--timings", action="store_true", help="also run storage, model-cost and freshness timings")
    args = ap.parse_args()

    state, texts, labs = load_benchmark()
    by_text = {c.description: c.industry for c in state.values() if c.description and c.industry}
    industry = [by_text[t] for t in texts]
    v = normalise(embedder(CHOSEN_MODEL)(texts))
    print(f"{CHOSEN_MODEL}, {len(texts)} distinct descriptions")
    error_analysis(texts, labs, v @ v.T)
    language_gap(labs, v @ v.T)
    options_that_keep_the_model(texts, labs, industry, v)
    if args.db or args.timings:
        with psycopg.connect(config.DATABASE_URL, autocommit=True) as conn:
            if args.db:
                panels_and_coverage(conn)
            if args.timings:
                storage_timings(conn)
    if args.timings:
        model_costs()
        asyncio.run(freshness())
    return 0


if __name__ == "__main__":
    sys.exit(main())
