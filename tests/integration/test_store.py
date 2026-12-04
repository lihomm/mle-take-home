"""The write path ends in the same state as the reference model (eval/oracle.py) whatever order events arrive in."""

import contextlib
import json
import random
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from eval.oracle import fold
from similar import db
from similar.embedding import embedding_text
from similar.events import InvalidEvent, StruckOff, Upsert, parse

FEED_LINES = (Path(__file__).resolve().parents[2] / "data" / "feed.jsonl").read_text(encoding="utf-8").splitlines()
T0 = datetime(2026, 8, 14, 1, 0, tzinfo=UTC)


def valid_events(lines):
    for line in lines:
        with contextlib.suppress(InvalidEvent):
            yield parse(line)


def expected_state():
    companies, _ = fold(FEED_LINES)
    return {
        reg: (c.company_name, c.nature_of_business, c.industry, c.state, c.status == "active")
        for reg, c in companies.items()
    }


async def actual_state(conn):
    cur = await conn.execute("""SELECT registration_number, company_name, nature_of_business, industry, state, is_listed
                                FROM companies WHERE company_name IS NOT NULL""")
    return {
        r["registration_number"]: (
            r["company_name"],
            r["nature_of_business"],
            r["industry"],
            r["state"],
            r["is_listed"],
        )
        for r in await cur.fetchall()
    }


async def replay(store, events):
    for event in events:
        await store.apply(event)


def upsert(reg="SYN-000001", minutes=0, name="Acme Sdn. Bhd.", description="Boutique hotel in Penang", dated=True):
    return Upsert(
        reg, T0 + timedelta(minutes=minutes) if dated else None, name, description, "Hospitality", "Pulau Pinang"
    )


# --- the whole feed --------------------------------------------------------------------------------------------------


async def test_feed_in_arrival_order_matches_reference(store, conn):
    await replay(store, valid_events(FEED_LINES))
    assert await actual_state(conn) == expected_state()


@pytest.mark.parametrize("seed", [1, 2, 3])
async def test_feed_shuffled_with_redeliveries_matches_reference(store, conn, seed):
    """At-least-once delivery in any order: shuffle the feed and redeliver 20% of it."""
    rng = random.Random(seed)
    events = list(valid_events(FEED_LINES))
    events += rng.sample(events, len(events) // 5)
    rng.shuffle(events)
    await replay(store, events)
    assert await actual_state(conn) == expected_state()


async def test_feed_invariants(store, conn):
    await replay(store, valid_events(FEED_LINES))
    cur = await conn.execute("""SELECT count(*) AS companies,
                                       count(*) FILTER (WHERE is_listed) AS listed,
                                       count(*) FILTER (WHERE is_listed AND embedding IS NULL) AS listed_without_vector,
                                       count(*) FILTER (WHERE company_name IN ('Unknown', 'X')) AS junk_names,
                                       count(*) FILTER (WHERE embedding_source = 'fallback') AS fallback
                                FROM companies""")
    assert await cur.fetchone() == {
        "companies": 2000,
        "listed": 1992,
        "listed_without_vector": 0,
        "junk_names": 0,
        "fallback": 39,
    }
    # One embedding per distinct text, not per company.
    companies, _ = fold(FEED_LINES)
    texts = {
        embedding_text(Upsert(reg, None, c.company_name, c.nature_of_business, c.industry, c.state))[0]
        for reg, c in companies.items()
    }
    cur = await conn.execute("SELECT count(DISTINCT text_hash) AS n FROM companies")
    assert (await cur.fetchone())["n"] == len(texts) < 2000


# --- single-company scenarios ----------------------------------------------------------------------------------------


async def test_older_event_arriving_late_is_ignored(store, conn):
    assert await store.apply(upsert(minutes=10, description="Cold chain transport"))
    assert not await store.apply(upsert(minutes=5, description="Trucking services"))
    assert (await db.fetch_company(conn, "SYN-000001")).nature_of_business == "Cold chain transport"


async def test_redelivery_is_a_no_op(store):
    assert await store.apply(upsert(minutes=1))
    assert not await store.apply(upsert(minutes=1))


async def test_undated_event_creates_but_never_overwrites(store, conn):
    assert await store.apply(upsert(name="Unknown", description=None, dated=False))
    assert await store.apply(upsert(minutes=0, name="Real Name"))
    assert not await store.apply(upsert(name="Unknown", description=None, dated=False))
    assert (await db.fetch_company(conn, "SYN-000001")).company_name == "Real Name"


async def test_strike_off_before_first_upsert_still_wins(store, conn):
    """A strike-off overtakes the company's (older) first upsert in the queue."""
    await store.apply(StruckOff("SYN-000001", T0 + timedelta(minutes=10)))
    assert await db.fetch_company(conn, "SYN-000001") is None  # nothing to show yet
    await store.apply(upsert(minutes=5, name="Late Profile"))
    company = await db.fetch_company(conn, "SYN-000001")
    assert (company.company_name, company.status) == ("Late Profile", "struck_off")


async def test_newer_upsert_relists_struck_off_company(store, conn):
    """DESIGN.md A4."""
    await store.apply(upsert(minutes=0))
    await store.apply(StruckOff("SYN-000001", T0 + timedelta(minutes=5)))
    assert (await db.fetch_company(conn, "SYN-000001")).status == "struck_off"
    await store.apply(upsert(minutes=9))
    assert (await db.fetch_company(conn, "SYN-000001")).status == "active"


async def test_late_older_strike_off_does_not_move_strike_time_back(store, conn):
    """Struck off at 10, re-listed at 15, struck off again at 20. The 10 arriving last must not re-list it."""
    await store.apply(StruckOff("SYN-000001", T0 + timedelta(minutes=20)))
    await store.apply(upsert(minutes=15))
    await store.apply(StruckOff("SYN-000001", T0 + timedelta(minutes=10)))
    assert (await db.fetch_company(conn, "SYN-000001")).status == "struck_off"


async def test_undated_upsert_fills_a_row_that_only_has_a_strike_off(store, conn):
    """Matches the reference model, where the undated event sorts first and the strike-off then hides it."""
    await store.apply(StruckOff("SYN-000001", T0))
    await store.apply(upsert(name="Placeholder Name", dated=False))
    company = await db.fetch_company(conn, "SYN-000001")
    assert (company.company_name, company.status) == ("Placeholder Name", "struck_off")


@pytest.mark.parametrize("strike_off_first", [False, True])
async def test_strike_off_wins_a_tie_in_either_order(store, conn, strike_off_first):
    """Same source time for a profile and a strike-off. The database and the reference model must agree."""
    at = (T0 + timedelta(minutes=5)).isoformat()
    lines = [
        json.dumps(
            {
                "type": "company-upserted",
                "registrationNumber": "SYN-000001",
                "updatedAt": at,
                "data": {"companyName": "Acme Sdn. Bhd.", "natureOfBusiness": "Boutique hotel in Penang"},
            }
        ),
        json.dumps({"type": "company-struck-off", "registrationNumber": "SYN-000001", "updatedAt": at}),
    ]
    if strike_off_first:
        lines.reverse()
    for line in lines:
        await store.apply(parse(line))
    assert (await db.fetch_company(conn, "SYN-000001")).status == "struck_off"
    assert fold(lines)[0]["SYN-000001"].status == "struck_off"


async def test_identical_texts_share_one_cached_embedding(store, conn):
    await store.apply(upsert("SYN-000001"))
    await store.apply(upsert("SYN-000002"))
    cur = await conn.execute("SELECT count(DISTINCT text_hash) AS n FROM companies")
    assert (await cur.fetchone())["n"] == 1
