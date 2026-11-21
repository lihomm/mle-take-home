"""Latency of /companies/{id}/similar against a running server (`just serve`), as the portal would see it.

uv run python -m eval.latency [--url http://localhost:8000] [--requests 2000] [--concurrency 1 10]
"""

import argparse
import asyncio
import random
import statistics
import time

import httpx
import psycopg

from similar import config


async def measure(url: str, ids: list[str], n: int, concurrency: int) -> list[float]:
    rng = random.Random(0)
    todo = [rng.choice(ids) for _ in range(n)]
    timings: list[float] = []

    async def worker(client: httpx.AsyncClient):
        while todo:
            reg = todo.pop()
            t0 = time.perf_counter()
            r = await client.get(f"{url}/companies/{reg}/similar")
            timings.append((time.perf_counter() - t0) * 1000)
            r.raise_for_status()

    async with httpx.AsyncClient(timeout=5) as client:
        await client.get(f"{url}/companies/{ids[0]}/similar")  # warm up the pool
        await asyncio.gather(*(worker(client) for _ in range(concurrency)))
    return timings


def pct(xs: list[float], p: float) -> float:
    return statistics.quantiles(xs, n=100)[int(p) - 1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--requests", type=int, default=2000)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 10])
    args = ap.parse_args()
    with psycopg.connect(config.DATABASE_URL) as conn:
        ids = [r[0] for r in conn.execute("SELECT registration_number FROM companies WHERE company_name IS NOT NULL")]
    print(f"{len(ids)} companies, {args.requests} requests per run, random companies")
    for c in args.concurrency:
        t0 = time.perf_counter()
        ms = asyncio.run(measure(args.url, ids, args.requests, c))
        rps = len(ms) / (time.perf_counter() - t0)
        print(
            f"concurrency {c:>3}: p50 {pct(ms, 50):6.2f} ms   p95 {pct(ms, 95):6.2f} ms   "
            f"p99 {pct(ms, 99):6.2f} ms   {rps:7.0f} req/s"
        )


if __name__ == "__main__":
    main()
