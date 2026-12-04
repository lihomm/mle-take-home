"""The API the portal calls for the "Similar companies" panel (DESIGN.md §3.5).

uv run uvicorn similar.api:app --port 8000        # docs at http://localhost:8000/docs
"""

import logging
from contextlib import asynccontextmanager
from typing import Annotated, Literal

import psycopg
from fastapi import FastAPI, Path, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pgvector.psycopg import register_vector_async
from psycopg.rows import DictRow, dict_row
from psycopg_pool import AsyncConnectionPool, PoolTimeout
from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel

from similar import config, db
from similar.events import InvalidEvent, parse_registration_number

log = logging.getLogger("similar.api")

POOL_TIMEOUT_S = 2.0  # how long a request waits for a connection before answering 503
STATEMENT_TIMEOUT_MS = 1000  # the panel renders with the page; a slow query should fail fast, not hang it


# --- response models -------------------------------------------------------------------------------------------------


class _Model(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, from_attributes=True)


class CompanyCard(_Model):
    registration_number: str
    company_name: str
    industry: str | None
    state: str | None


class SimilarCompany(CompanyCard):
    similarity: float  # cosine similarity of business descriptions: a ranking signal, not a probability


class Company(CompanyCard):
    nature_of_business: str | None
    status: Literal["active", "struck_off"]


class SimilarCompaniesResponse(_Model):
    company: Company
    similar: list[SimilarCompany]


class ErrorResponse(_Model):
    error: str
    message: str


def error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": code, "message": message})


# --- app -------------------------------------------------------------------------------------------------------------


def create_app(database_url: str = config.DATABASE_URL) -> FastAPI:
    async def configure(conn: psycopg.AsyncConnection[DictRow]) -> None:
        await register_vector_async(conn)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:  # create the schema if the consumer hasn't yet; don't refuse to start if Postgres is down
            async with await psycopg.AsyncConnection.connect(database_url, autocommit=True, connect_timeout=3) as conn:
                await db.apply_schema(conn)
        except psycopg.OperationalError as e:
            log.warning("Postgres unavailable at startup (%s); serving 503 until it is back", e.__class__.__name__)
        pool = AsyncConnectionPool(
            database_url,
            min_size=1,
            max_size=10,
            open=False,
            configure=configure,
            timeout=POOL_TIMEOUT_S,
            connection_class=psycopg.AsyncConnection[DictRow],
            kwargs={
                "autocommit": True,
                "row_factory": dict_row,
                "options": f"-c statement_timeout={STATEMENT_TIMEOUT_MS}",
            },
        )
        await pool.open(wait=False)
        app.state.pool = pool
        yield
        await pool.close()

    app = FastAPI(title="Similar companies", version="1.0.0", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_: Request, exc: RequestValidationError):
        problems = "; ".join(f"{'.'.join(map(str, e['loc'][1:]))}: {e['msg']}" for e in exc.errors())
        return error(422, "invalid_request", problems)

    @app.exception_handler(psycopg.OperationalError)
    @app.exception_handler(PoolTimeout)
    async def database_unavailable(_: Request, exc: Exception):
        log.warning("database unavailable: %s", exc.__class__.__name__)
        return error(503, "service_unavailable", "Similar companies are temporarily unavailable.")

    @app.exception_handler(Exception)
    async def internal_error(_: Request, exc: Exception):  # anything else: log it, keep the error shape
        log.error("unhandled error", exc_info=exc)
        return error(500, "internal_error", "Something went wrong on our side.")

    @app.get(
        "/companies/{registration_number}/similar",
        response_model=SimilarCompaniesResponse,
        responses={
            404: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
        summary="A company and its most similar companies, most similar first",
    )
    async def similar_companies(
        request: Request,
        registration_number: Annotated[str, Path(examples=["SYN-001550"])],
        limit: Annotated[int, Query(ge=1, le=20, description="How many similar companies to return")] = 4,
    ):
        try:
            reg = parse_registration_number(registration_number)  # same normalisation as the feed: " syn-1 " -> "SYN-…"
        except InvalidEvent:
            return error(422, "invalid_registration_number", f"{registration_number!r} is not like SYN-000123.")
        async with request.app.state.pool.connection() as conn:
            company = await db.fetch_company(conn, reg)
            if company is None:
                return error(404, "company_not_found", f"No company {reg}.")
            similar = await db.fetch_similar(conn, reg, limit)
        return SimilarCompaniesResponse(
            company=Company.model_validate(company),
            similar=[
                SimilarCompany.model_validate(s).model_copy(update={"similarity": round(s.similarity, 4)})
                for s in similar
            ],
        )

    @app.get("/health", responses={503: {"model": ErrorResponse}})
    async def health(request: Request):
        async with request.app.state.pool.connection() as conn:
            await conn.execute("SELECT 1")
        return {"status": "ok"}

    return app


app = create_app()
