"""End to end through real RabbitMQ: shuffled feed with redeliveries in, reference state out."""

import hashlib
import random
from pathlib import Path

import aio_pika

from eval.oracle import fold
from similar import config
from similar.consumer import run
from similar.events import InvalidEvent, parse
from tests.integration.conftest import TEST_DATABASE_URL

QUEUE = "company-events-test"  # never the real queue
FEED_LINES = (Path(__file__).resolve().parents[2] / "data" / "feed.jsonl").read_text(encoding="utf-8").splitlines()


async def publish(lines: list[str]) -> None:
    """Same message format as producer/publish.py, but to the test queue, which is emptied first."""
    connection = await aio_pika.connect_robust(config.RABBITMQ_URL)
    async with connection:
        channel = await connection.channel(publisher_confirms=True)
        queue = await channel.declare_queue(QUEUE, durable=True)
        await queue.purge()
        for line in lines:
            await channel.default_exchange.publish(
                aio_pika.Message(
                    line.encode(),
                    message_id=hashlib.sha256(line.encode()).hexdigest(),
                    delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
                ),
                routing_key=QUEUE,
            )


async def messages_ready(queue_name: str) -> int:
    connection = await aio_pika.connect_robust(config.RABBITMQ_URL)
    async with connection:
        channel = await connection.channel()
        queue = await channel.declare_queue(queue_name, passive=True)
        return queue.declaration_result.message_count or 0


def is_valid(line: str) -> bool:
    try:
        parse(line)
        return True
    except InvalidEvent:
        return False


async def test_shuffled_feed_with_redeliveries_ends_in_reference_state(conn, embedder):
    rng = random.Random(42)
    lines = FEED_LINES + rng.sample(FEED_LINES, len(FEED_LINES) // 5)
    rng.shuffle(lines)
    await publish(lines)

    stats = await run(QUEUE, drain_after=3, database_url=TEST_DATABASE_URL, embedder=embedder)

    expected, _ = fold(FEED_LINES)
    cur = await conn.execute("""SELECT registration_number, company_name, nature_of_business, is_listed
                                FROM companies WHERE company_name IS NOT NULL""")
    actual = {
        r["registration_number"]: (r["company_name"], r["nature_of_business"], r["is_listed"])
        for r in await cur.fetchall()
    }
    assert actual == {reg: (c.company_name, c.nature_of_business, c.status == "active") for reg, c in expected.items()}

    # Nothing left unacked on the broker, every message counted once, every bad copy on record.
    assert await messages_ready(QUEUE) == 0
    invalid = sum(not is_valid(line) for line in lines)
    assert stats["applied"] + stats["stale"] == len(lines) - invalid
    assert sum(n for key, n in stats.items() if key.startswith("rejected:")) == invalid
    cur = await conn.execute("SELECT count(*) AS n FROM rejected_events")
    assert (await cur.fetchone())["n"] == invalid
