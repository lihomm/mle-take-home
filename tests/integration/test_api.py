"""API contract tests (DESIGN.md §3.5) against a database loaded from the whole feed."""

import asyncio
import contextlib
from pathlib import Path

import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg import sql

from eval.oracle import fold
from similar import db
from similar.api import create_app
from similar.embedding import Embedder
from similar.events import InvalidEvent, parse
from tests.integration.conftest import ADMIN_URL

API_DB = "companies_api_test"
API_DATABASE_URL = ADMIN_URL.rsplit("/", 1)[0] + f"/{API_DB}"
FEED_LINES = (Path(__file__).resolve().parents[2] / "data" / "feed.jsonl").read_text(encoding="utf-8").splitlines()
STRUCK_OFF = {reg for reg, c in fold(FEED_LINES)[0].items() if c.status == "struck_off"}


async def _load_feed() -> None:
    conn = await db.connect(API_DATABASE_URL)
    store = db.Store(conn, Embedder())
    for line in FEED_LINES:
        with contextlib.suppress(InvalidEvent):
            await store.apply(parse(line))
    await conn.close()


@pytest.fixture(scope="module")
def client():
    try:
        with psycopg.connect(ADMIN_URL, autocommit=True, connect_timeout=3) as conn:
            conn.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(API_DB)))
            conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(API_DB)))
    except psycopg.OperationalError:
        pytest.skip("Postgres not reachable; run `just up` first")
    asyncio.run(_load_feed())
    with TestClient(create_app(API_DATABASE_URL)) as c:
        yield c


def test_panel_for_the_readme_company(client):
    r = client.get("/companies/SYN-001550/similar")
    assert r.status_code == 200
    body = r.json()
    assert body["company"] == {
        "registrationNumber": "SYN-001550",
        "companyName": "Sinar Teguh Bakery Sdn. Bhd.",
        "industry": "Food & Beverage",
        "state": "Selangor",
        "status": "active",
        "natureOfBusiness": "Operating cafes and coffee shops in the Klang Valley",
    }
    similar = body["similar"]
    assert len(similar) == 4
    assert set(similar[0]) == {"registrationNumber", "companyName", "industry", "state", "similarity"}
    assert similar[0]["registrationNumber"] == "SYN-000539"  # identical description: the README mock's first card
    assert all(s["industry"] == "Food & Beverage" for s in similar)  # no Logistics card (DESIGN.md §6)


def test_ordering_is_by_similarity_then_registration_number(client):
    similar = client.get("/companies/SYN-001550/similar?limit=20").json()["similar"]
    keys = [(-s["similarity"], s["registrationNumber"]) for s in similar]
    assert keys == sorted(keys)
    assert "SYN-001550" not in {s["registrationNumber"] for s in similar}


def test_same_request_gives_same_panel(client):
    assert client.get("/companies/SYN-000001/similar").json() == client.get("/companies/SYN-000001/similar").json()


@pytest.mark.parametrize("raw", ["syn-001550", "%20SYN-001550%20"])
def test_registration_number_is_normalised_like_the_feed(client, raw):
    r = client.get(f"/companies/{raw}/similar")
    assert r.status_code == 200 and r.json()["company"]["registrationNumber"] == "SYN-001550"


def test_struck_off_company_page_shows_active_peers(client):
    """DESIGN.md A5."""
    body = client.get("/companies/SYN-001722/similar").json()
    assert body["company"]["status"] == "struck_off"
    assert len(body["similar"]) == 4


def test_struck_off_companies_never_appear_in_panels(client):
    # The peers of each struck-off company are the panels most likely to include it.
    for reg in STRUCK_OFF:
        peers = client.get(f"/companies/{reg}/similar?limit=20").json()["similar"]
        for peer in peers[:3]:
            panel = client.get(f"/companies/{peer['registrationNumber']}/similar?limit=20").json()["similar"]
            assert not STRUCK_OFF & {s["registrationNumber"] for s in panel}


def test_company_without_description_is_still_served(client):
    body = client.get("/companies/SYN-001869/similar").json()  # natureOfBusiness was null in every event
    assert body["company"]["natureOfBusiness"] is None and len(body["similar"]) == 4


def test_clicking_through_cards_always_works(client):
    reg = "SYN-001550"
    for _ in range(25):
        r = client.get(f"/companies/{reg}/similar")
        assert r.status_code == 200
        reg = r.json()["similar"][-1]["registrationNumber"]


@pytest.mark.parametrize(
    ("path", "status", "code"),
    [
        ("/companies/SYN-999999/similar", 404, "company_not_found"),
        ("/companies/ABC/similar", 422, "invalid_registration_number"),
        ("/companies/1550/similar", 422, "invalid_registration_number"),
        ("/companies/SYN-001550/similar?limit=0", 422, "invalid_request"),
        ("/companies/SYN-001550/similar?limit=21", 422, "invalid_request"),
        ("/companies/SYN-001550/similar?limit=four", 422, "invalid_request"),
    ],
)
def test_errors(client, path, status, code):
    r = client.get(path)
    assert r.status_code == status
    assert r.json()["error"] == code and r.json()["message"]


def test_limit(client):
    assert len(client.get("/companies/SYN-001550/similar?limit=1").json()["similar"]) == 1
    assert len(client.get("/companies/SYN-001550/similar?limit=20").json()["similar"]) == 20


def test_database_down_gives_503_not_a_hang():
    with TestClient(create_app("postgresql://postgres:postgres@localhost:1/none")) as c:
        r = c.get("/companies/SYN-001550/similar")
        assert r.status_code == 503 and r.json()["error"] == "service_unavailable"
        assert c.get("/health").status_code == 503
