"""Postgres access: the schema, the write path used by the consumer, and the read path used by the API."""

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pgvector.psycopg import register_vector_async
from psycopg import AsyncConnection
from psycopg.rows import DictRow, dict_row

from similar.embedding import Embedder, embedding_text, text_hash
from similar.events import Event, StruckOff, Upsert

SCHEMA = (Path(__file__).parent / "schema.sql").read_bytes()


SCHEMA_LOCK = 7_310_552  # any fixed number; serialises schema creation across processes


async def connect(url: str) -> AsyncConnection[DictRow]:
    """Open an autocommit connection with the schema applied and the vector type registered."""
    conn = await AsyncConnection[DictRow].connect(url, autocommit=True, row_factory=dict_row)
    try:
        await apply_schema(conn)
        await register_vector_async(conn)
    except BaseException:
        await conn.close()
        raise
    return conn


async def apply_schema(conn: AsyncConnection[Any]) -> None:
    """Idempotent. `CREATE ... IF NOT EXISTS` can still fail when two sessions run it at the same moment (the
    consumer and the API starting together on an empty database), so take a lock first."""
    await conn.execute("SELECT pg_advisory_lock(%s)", (SCHEMA_LOCK,))
    try:
        await conn.execute(SCHEMA)
    finally:
        await conn.execute("SELECT pg_advisory_unlock(%s)", (SCHEMA_LOCK,))


# --- write path ------------------------------------------------------------------------------------------------------

# Newer source time wins. A row with no profile yet (only a strike-off seen) accepts any profile.
# An undated upsert arrives as -infinity, so it can create a row but never replace a profile.
UPSERT_SQL = """
INSERT INTO companies AS c (registration_number, company_name, nature_of_business, industry, state,
                            profile_updated_at, text_hash, embedding_source, embedding)
VALUES (%(registration_number)s, %(company_name)s, %(nature_of_business)s, %(industry)s, %(state)s,
        COALESCE(%(updated_at)s::timestamptz, '-infinity'), %(text_hash)s, %(embedding_source)s, %(embedding)s)
ON CONFLICT (registration_number) DO UPDATE SET
    company_name       = EXCLUDED.company_name,
    nature_of_business = EXCLUDED.nature_of_business,
    industry           = EXCLUDED.industry,
    state              = EXCLUDED.state,
    profile_updated_at = EXCLUDED.profile_updated_at,
    text_hash          = EXCLUDED.text_hash,
    embedding_source   = EXCLUDED.embedding_source,
    embedding          = EXCLUDED.embedding
WHERE c.company_name IS NULL OR c.profile_updated_at < EXCLUDED.profile_updated_at
RETURNING registration_number
"""

# Keep the latest strike-off time. If no upsert has arrived yet, this creates a row with no profile, so an older
# upsert arriving later still ends up struck off (DESIGN.md §3.1).
STRUCK_OFF_SQL = """
INSERT INTO companies AS c (registration_number, struck_off_at)
VALUES (%(registration_number)s, %(updated_at)s)
ON CONFLICT (registration_number) DO UPDATE SET struck_off_at = EXCLUDED.struck_off_at
WHERE c.struck_off_at IS NULL OR c.struck_off_at < EXCLUDED.struck_off_at
RETURNING registration_number
"""

# Cheap pre-check so we don't embed text for an event that will lose anyway. Correctness does not depend on it:
# the WHERE clause in UPSERT_SQL decides.
IS_STALE_SQL = """
SELECT company_name IS NOT NULL AND profile_updated_at >= COALESCE(%s::timestamptz, '-infinity') AS stale
FROM companies WHERE registration_number = %s
"""


class Store:
    def __init__(self, conn: AsyncConnection[DictRow], embedder: Embedder, precheck: bool = True):
        """`precheck=False` skips the stale-event shortcut, leaving the SQL guard as the only protection.
        Tests use it to prove the guard alone is correct, which is what matters with concurrent consumers."""
        self.conn = conn
        self.embedder = embedder
        self.precheck = precheck

    async def apply(self, event: Event) -> bool:
        """Apply one event. Returns True if it changed the company, False if it was older than what we have."""
        if isinstance(event, StruckOff):
            cur = await self.conn.execute(
                STRUCK_OFF_SQL, {"registration_number": event.registration_number, "updated_at": event.updated_at}
            )
            return await cur.fetchone() is not None
        return await self._apply_upsert(event)

    async def _apply_upsert(self, event: Upsert) -> bool:
        if self.precheck:
            cur = await self.conn.execute(IS_STALE_SQL, (event.updated_at, event.registration_number))
            row = await cur.fetchone()
            if row and row["stale"]:
                return False
        text, source = embedding_text(event)
        h = text_hash(text)
        # Embed first, outside any transaction (the first call may load the model). The upsert is one statement, so
        # it commits on its own; if we crash in between, the redelivered event just finds the vector cached.
        vector = await self._embedding_for(text, h)
        cur = await self.conn.execute(
            UPSERT_SQL,
            {
                "registration_number": event.registration_number,
                "company_name": event.company_name,
                "nature_of_business": event.nature_of_business,
                "industry": event.industry,
                "state": event.state,
                "updated_at": event.updated_at,
                "text_hash": h,
                "embedding_source": source,
                "embedding": vector,
            },
        )
        return await cur.fetchone() is not None

    async def _embedding_for(self, text: str, h: str) -> np.ndarray:
        """Read-through cache keyed by (model, text hash)."""
        model = self.embedder.model_name
        cur = await self.conn.execute(
            "SELECT embedding FROM embeddings WHERE model = %s AND text_hash = %s", (model, h)
        )
        row = await cur.fetchone()
        if row:
            return row["embedding"]
        [vector] = await asyncio.to_thread(self.embedder.embed, [text])  # CPU-bound; keep the event loop free
        await self.conn.execute(
            "INSERT INTO embeddings (model, text_hash, embedding) VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
            (model, h, vector),
        )
        return vector

    async def reject(self, body: bytes, reason: str, detail: str = "", message_id: str | None = None) -> None:
        await self.conn.execute(
            "INSERT INTO rejected_events (message_id, reason, detail, body) VALUES (%s, %s, %s, %s)",
            (message_id, reason, detail[:500], body),
        )


# --- read path -------------------------------------------------------------------------------------------------------


@dataclass
class CompanyCard:
    registration_number: str
    company_name: str
    industry: str | None
    state: str | None


@dataclass
class Company(CompanyCard):
    nature_of_business: str | None
    status: str  # "active" | "struck_off"


@dataclass
class SimilarCompany(CompanyCard):
    similarity: float


async def fetch_company(conn: AsyncConnection[DictRow], registration_number: str) -> Company | None:
    cur = await conn.execute(
        """SELECT registration_number, company_name, industry, state, nature_of_business,
                  CASE WHEN is_listed THEN 'active' ELSE 'struck_off' END AS status
           FROM companies WHERE registration_number = %s AND company_name IS NOT NULL""",
        (registration_number,),
    )
    row = await cur.fetchone()
    return Company(**row) if row else None


# Exact cosine search (DESIGN.md §3.5, §7). Ties are the norm: 2,000 companies share about 200 descriptions, so most
# panel slots go to identical-text twins. Breaking ties by registration number alone would hand every slot to the same
# lowest-numbered twins and leave two thirds of companies in no panel at all. Hashing (page, candidate) spreads them
# out, and stays fixed for a given page, so a panel doesn't reshuffle between loads. (Postgres's built-in hash: md5
# gave the same spread but doubled the query time.)
SIMILAR_SQL = """
SELECT c.registration_number, c.company_name, c.industry, c.state,
       1 - (c.embedding <=> t.embedding) AS similarity
FROM companies t
JOIN companies c ON c.registration_number <> t.registration_number
WHERE t.registration_number = %(registration_number)s
  AND c.is_listed
ORDER BY c.embedding <=> t.embedding, hashtextextended(c.registration_number, hashtext(t.registration_number))
LIMIT %(limit)s
"""


async def fetch_similar(conn: AsyncConnection[DictRow], registration_number: str, limit: int) -> list[SimilarCompany]:
    cur = await conn.execute(SIMILAR_SQL, {"registration_number": registration_number, "limit": limit})
    return [SimilarCompany(**row) for row in await cur.fetchall()]
