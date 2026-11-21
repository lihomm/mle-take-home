"""Integration tests run against the `just up` services, in their own database so they never touch demo data."""

import os

import psycopg
import pytest
from psycopg import sql

from similar import config, db
from similar.embedding import Embedder

TEST_DB = "companies_test"
ADMIN_URL = config.DATABASE_URL.rsplit("/", 1)[0] + "/postgres"
TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL", config.DATABASE_URL.rsplit("/", 1)[0] + f"/{TEST_DB}")

pytestmark = pytest.mark.integration


def _ensure_test_database() -> None:
    try:
        with psycopg.connect(ADMIN_URL, autocommit=True, connect_timeout=3) as conn:
            if not conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (TEST_DB,)).fetchone():
                conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(TEST_DB)))
    except psycopg.OperationalError as e:
        pytest.skip(f"Postgres not reachable ({e.__class__.__name__}); run `just up` first", allow_module_level=True)


@pytest.fixture(scope="session")
def embedder() -> Embedder:
    return Embedder()


@pytest.fixture
async def conn():
    _ensure_test_database()
    connection = await psycopg.AsyncConnection.connect(TEST_DATABASE_URL, autocommit=True)
    await connection.execute("DROP TABLE IF EXISTS companies, rejected_events")  # keep `embeddings`: a pure cache
    await connection.close()
    connection = await db.connect(TEST_DATABASE_URL)
    yield connection
    await connection.close()


@pytest.fixture(params=[True, False], ids=["precheck", "sql-guard-only"])
def store(request, conn, embedder) -> db.Store:
    """Every write-path test runs twice: with the stale-event shortcut, and with only the SQL guard protecting us."""
    return db.Store(conn, embedder, precheck=request.param)
