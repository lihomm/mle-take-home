"""Consume `company-events` into Postgres (DESIGN.md §3.1–3.2).

    uv run python -m similar.consumer                 # run until stopped
    uv run python -m similar.consumer --drain 5       # exit after 5 s with no messages (tests, demos)

Each message is acked only after its database write commits. Bad messages go to `rejected_events` and are acked, so
they can't block the queue. When Postgres is unreachable nothing is acked: we wait and reconnect, and RabbitMQ keeps
the messages.
"""

import argparse
import asyncio
import contextlib
import logging
import time
from collections import Counter
from collections.abc import Awaitable, Callable
from typing import Any

import aio_pika
import psycopg
from aio_pika.abc import AbstractIncomingMessage

from similar import config, db
from similar.embedding import Embedder
from similar.events import InvalidEvent, parse

log = logging.getLogger("similar.consumer")

MAX_BACKOFF_S = 30.0
NOT_WRITTEN = object()  # sentinel: the message went back to RabbitMQ or to quarantine


class Consumer:
    def __init__(self, database_url: str, embedder: Embedder):
        self.database_url = database_url
        self.embedder = embedder
        self.store: db.Store | None = None
        self.stats = Counter()

    async def _store(self) -> db.Store:
        if self.store is None or self.store.conn.closed:
            self.store = db.Store(await db.connect(self.database_url), self.embedder)
        return self.store

    async def handle(self, message: AbstractIncomingMessage) -> None:
        """Process one message and settle it (ack, or nack for redelivery). Never raises."""
        try:
            event = parse(message.body)
        except InvalidEvent as e:
            reason, detail = e.reason, str(e)  # bind now: Python unbinds `e` when the except block ends
            outcome = await self._write(message, lambda s: s.reject(message.body, reason, detail, message.message_id))
            if outcome is not NOT_WRITTEN:
                self.stats[f"rejected:{reason}"] += 1
            return
        except Exception as e:  # a parser bug must not crash the consumer and then crash it again on redelivery
            await self._failed(message, e)
            return
        changed = await self._write(message, lambda s: s.apply(event))
        if changed is not NOT_WRITTEN:
            self.stats["applied" if changed else "stale"] += 1

    async def _write(self, message: AbstractIncomingMessage, write: Callable[[db.Store], Awaitable[Any]]) -> Any:
        """Run `write` against the store, retrying while Postgres is unavailable, then ack.
        Returns the write's result, or NOT_WRITTEN if the message was handed back to RabbitMQ or quarantined."""
        backoff = 0.5
        while True:
            try:
                result = await write(await self._store())
            except psycopg.OperationalError as e:
                # Transient: Postgres down or connection lost. Keep the message unacked and retry with backoff.
                log.warning("database unavailable (%s); retrying in %.1fs", e.__class__.__name__, backoff)
                if self.store is not None:
                    await self.store.conn.close()  # reconnect cleanly; don't leak a connection that is still open
                    self.store = None
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, MAX_BACKOFF_S)
                continue
            except Exception as e:
                await self._failed(message, e)
                return NOT_WRITTEN
            await settle(message.ack())  # only after the write has committed
            return result

    async def _failed(self, message: AbstractIncomingMessage, error: Exception) -> None:
        """A bug or data we didn't foresee. Retry once via redelivery, then quarantine so it can't loop forever."""
        if not message.redelivered:
            log.exception("failed to process message %s; requeueing once", message.message_id)
            await settle(message.nack(requeue=True))
            return
        log.exception("quarantining message %s after a repeated failure", message.message_id)
        try:
            store = await self._store()
            await store.reject(message.body, "processing_error", repr(error), message.message_id)
        except psycopg.OperationalError:
            await settle(message.nack(requeue=True))
            return
        await settle(message.ack())
        self.stats["rejected:processing_error"] += 1


async def settle(ack_or_nack) -> None:
    """Ack or nack, tolerating a lost RabbitMQ channel.

    The broker redelivers unacked messages, and writes are idempotent, so losing a settle is safe. aio-pika raises
    ChannelInvalidStateError (a RuntimeError, not an AMQPError) when the delivery's channel has already closed."""
    try:
        await ack_or_nack
    except (aio_pika.exceptions.AMQPError, aio_pika.exceptions.ChannelInvalidStateError) as e:
        log.warning("could not settle message (%s); it will be redelivered", e.__class__.__name__)


async def run(
    queue_name: str = config.QUEUE,
    drain_after: float | None = None,
    prefetch: int = 32,
    database_url: str = config.DATABASE_URL,
    rabbitmq_url: str = config.RABBITMQ_URL,
    embedder: Embedder | None = None,
) -> Counter:
    consumer = Consumer(database_url, embedder or Embedder())
    # Load the model before taking any message. If it can't load (e.g. the download fails), exit now with the queue
    # untouched, rather than fail each message and quarantine valid companies.
    await asyncio.to_thread(consumer.embedder.embed, ["warm-up"])
    connection = await aio_pika.connect_robust(rabbitmq_url)
    started = time.perf_counter()
    async with connection:
        channel = await connection.channel()
        await channel.set_qos(prefetch_count=prefetch)
        # Declared exactly as the registry team does (durable, no arguments). Anything else, e.g. a dead-letter
        # exchange, would be refused with PRECONDITION_FAILED on a queue we don't own.
        queue = await channel.declare_queue(queue_name, durable=True)
        log.info("consuming %s", queue_name)
        try:
            async with queue.iterator(timeout=drain_after) as messages:  # pyrefly: ignore[bad-context-manager]
                async for message in messages:
                    await consumer.handle(message)
        except TimeoutError:
            log.info("no messages for %.1fs; stopping", drain_after)
    if consumer.store:
        await consumer.store.conn.close()
    log.info("done in %.1fs: %s", time.perf_counter() - started, dict(consumer.stats))
    return consumer.stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--queue", default=config.QUEUE)
    parser.add_argument("--drain", type=float, metavar="SECONDS", help="exit after this long with no messages")
    parser.add_argument("--prefetch", type=int, default=32)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(run(args.queue, args.drain, args.prefetch))


if __name__ == "__main__":
    main()
