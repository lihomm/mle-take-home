"""Exact search vs HNSW at 10x and 100x the feed (DESIGN.md §8), in a scratch database.

Synthetic rows are copies of the real company vectors with small Gaussian noise, so the neighbourhood structure
(many near-duplicate businesses) is like the real data. Recall is measured against exact search, by id and by distance.
Caveat: ~200 distinct vectors copied up to 1,000 times each make dense balls of near-equidistant points, which is
harder for HNSW than real, more varied text; treat the recall here as a pessimistic estimate.

    uv run python -m eval.scale [--sizes 20000 200000] [--queries 100]
"""

import argparse
import statistics
import time

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql

from similar import config

SCRATCH_DB = "companies_scale"
K = 10


def admin_url() -> str:
    return config.DATABASE_URL.rsplit("/", 1)[0] + "/postgres"


def build(conn, base: np.ndarray, size: int, rng) -> None:
    conn.execute("DROP TABLE IF EXISTS items")
    conn.execute("CREATE TABLE items (id int PRIMARY KEY, embedding vector(384) NOT NULL)")
    vecs = base[rng.integers(0, len(base), size)] + rng.normal(0, 0.01, (size, base.shape[1])).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    with conn.cursor().copy("COPY items (id, embedding) FROM STDIN WITH (FORMAT BINARY)") as copy:
        copy.set_types(["int4", "vector"])
        for i, v in enumerate(vecs):
            copy.write_row((i, v))
    conn.execute("ANALYZE items")


# Index-friendly shape: the query vector comes from a scalar subquery (evaluated once, so the planner treats it as a
# constant) and ORDER BY is the distance alone. The service's query (a self-join, plus the hashed tie-break) can never
# use HNSW: both the join and the second sort key force a full scan. See DESIGN.md §8.
KNN_SQL = """
SELECT id, embedding <=> (SELECT embedding FROM items WHERE id = %(q)s) AS distance FROM items WHERE id <> %(q)s
ORDER BY embedding <=> (SELECT embedding FROM items WHERE id = %(q)s)
LIMIT %(k)s
"""
# The service's shape (similar/db.py SIMILAR_SQL), for its exact-search cost at each size.
SERVICE_SQL = """
SELECT c.id FROM items t JOIN items c ON c.id <> t.id WHERE t.id = %(q)s
ORDER BY c.embedding <=> t.embedding, hashtextextended(c.id::text, hashtext(t.id::text))
LIMIT 4
"""


def top_k(conn, qid: int) -> tuple[list[tuple[int, float]], float]:
    t0 = time.perf_counter()
    rows = conn.execute(KNN_SQL, {"q": qid, "k": K}).fetchall()
    return [(r[0], r[1]) for r in rows], (time.perf_counter() - t0) * 1000


def uses_index(conn) -> bool:
    plan = "\n".join(r[0] for r in conn.execute("EXPLAIN " + KNN_SQL, {"q": 0, "k": K}))
    return "Index Scan using items_embedding" in plan  # noqa: SIM103


def run_queries(conn, qids):
    results, ms = {}, []
    for q in qids:
        results[q], t = top_k(conn, q)
        ms.append(t)
    return results, ms


def summary(ms: list[float]) -> str:
    q = statistics.quantiles(ms, n=100)
    return f"p50 {q[49]:7.2f} ms  p95 {q[94]:7.2f} ms"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", type=int, nargs="+", default=[20_000, 200_000])
    ap.add_argument("--queries", type=int, default=100)
    args = ap.parse_args()

    with psycopg.connect(config.DATABASE_URL) as conn:
        register_vector(conn)
        rows = conn.execute("SELECT embedding FROM companies WHERE is_listed").fetchall()
        base = np.array([r[0].to_numpy() for r in rows], dtype=np.float32)
    with psycopg.connect(admin_url(), autocommit=True) as conn:
        if not conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (SCRATCH_DB,)).fetchone():
            conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(SCRATCH_DB)))

    rng = np.random.default_rng(0)
    with psycopg.connect(admin_url().rsplit("/", 1)[0] + f"/{SCRATCH_DB}", autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(conn)
        for size in args.sizes:
            build(conn, base, size, rng)
            qids = [int(x) for x in rng.integers(0, size, args.queries)]
            exact, exact_ms = run_queries(conn, qids)
            print(f"\n{size:,} rows   exact            {summary(exact_ms)}   recall@{K} 1.000")
            service_ms = []
            for q in qids:
                t0 = time.perf_counter()
                conn.execute(SERVICE_SQL, {"q": q}).fetchall()
                service_ms.append((time.perf_counter() - t0) * 1000)
            print(f"             exact, service's query shape   {summary(service_ms)}")
            t0 = time.perf_counter()
            # Docker's default /dev/shm (64 MB) is too small for a parallel build; build single-threaded here.
            conn.execute("SET max_parallel_maintenance_workers = 0")
            conn.execute("SET maintenance_work_mem = '512MB'")
            conn.execute("CREATE INDEX ON items USING hnsw (embedding vector_cosine_ops)")
            print(f"             HNSW build {time.perf_counter() - t0:6.1f} s (m=16, ef_construction=64)")
            assert uses_index(conn), "planner is not using the HNSW index; the numbers below would be meaningless"
            for ef in (40, 100):
                conn.execute(sql.SQL("SET hnsw.ef_search = {}").format(sql.Literal(ef)))
                conn.execute("SET hnsw.iterative_scan = relaxed_order")
                approx, approx_ms = run_queries(conn, qids)
                by_id = statistics.mean(len({i for i, _ in approx[q]} & {i for i, _ in exact[q]}) / K for q in qids)
                # By distance: near-duplicates are nearly equidistant, and any neighbour at least as close as the
                # exact k-th one is an equally good answer.
                by_dist = statistics.mean(sum(d <= exact[q][-1][1] + 1e-6 for _, d in approx[q]) / K for q in qids)
                print(
                    f"             HNSW ef_search={ef:<4} {summary(approx_ms)}   "
                    f"recall@{K} {by_id:.3f} by id, {by_dist:.3f} by distance"
                )
        conn.execute("DROP TABLE IF EXISTS items")


if __name__ == "__main__":
    main()
