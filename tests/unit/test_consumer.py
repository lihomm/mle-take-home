"""How the consumer settles messages under failure. Fakes stand in for RabbitMQ and Postgres."""

import psycopg
import pytest
from aio_pika.exceptions import ChannelInvalidStateError

from similar import consumer as consumer_module
from similar.consumer import Consumer

VALID = b'{"type": "company-struck-off", "registrationNumber": "SYN-000001", "updatedAt": "2026-08-14T16:00:00+08:00"}'


class FakeMessage:
    def __init__(self, body: bytes, redelivered: bool = False):
        self.body, self.redelivered, self.message_id = body, redelivered, "m-1"
        self.settled: list[str] = []

    async def ack(self):
        self.settled.append("ack")

    async def nack(self, requeue: bool = True):
        self.settled.append(f"nack(requeue={requeue})")


class FakeStore:
    def __init__(self, failures: list[Exception] | None = None):
        self.failures = list(failures or [])
        self.applied, self.rejected = [], []

    async def apply(self, event):
        if self.failures:
            raise self.failures.pop(0)
        self.applied.append(event)
        return True

    async def reject(self, body, reason, detail="", message_id=None):
        self.rejected.append(reason)


@pytest.fixture
def make_consumer(monkeypatch):
    async def no_sleep(_):
        pass

    monkeypatch.setattr(consumer_module.asyncio, "sleep", no_sleep)

    def make(store: FakeStore) -> Consumer:
        c = Consumer("postgresql://unused", embedder=None)

        async def fake_store():
            return store

        c._store = fake_store
        return c

    return make


async def test_valid_message_is_applied_then_acked(make_consumer):
    store, msg = FakeStore(), FakeMessage(VALID)
    await make_consumer(store).handle(msg)
    assert len(store.applied) == 1 and msg.settled == ["ack"]


async def test_invalid_message_is_quarantined_and_acked(make_consumer):
    store, msg = FakeStore(), FakeMessage(b"null")
    c = make_consumer(store)
    await c.handle(msg)
    assert store.rejected == ["not_an_object"] and msg.settled == ["ack"]
    assert c.stats == {"rejected:not_an_object": 1}


async def test_database_outage_retries_without_acking_until_it_recovers(make_consumer):
    store = FakeStore(failures=[psycopg.OperationalError("down")] * 3)
    msg = FakeMessage(VALID)
    await make_consumer(store).handle(msg)
    assert len(store.applied) == 1
    assert msg.settled == ["ack"]  # exactly one ack, after the write finally succeeded; never nacked or dropped


async def test_unexpected_error_is_requeued_once(make_consumer):
    store, msg = FakeStore(failures=[RuntimeError("bug")]), FakeMessage(VALID)
    await make_consumer(store).handle(msg)
    assert msg.settled == ["nack(requeue=True)"] and store.rejected == []


async def test_parser_bug_is_requeued_once_not_raised(make_consumer, monkeypatch):
    """An exception the parser didn't anticipate must not escape handle(): that would kill the consumer, and the
    redelivered message would kill it again on every restart."""

    def broken_parse(_):
        raise RecursionError("unforeseen input")

    monkeypatch.setattr(consumer_module, "parse", broken_parse)
    store = FakeStore()
    first, again = FakeMessage(VALID), FakeMessage(VALID, redelivered=True)
    await make_consumer(store).handle(first)
    await make_consumer(store).handle(again)
    assert first.settled == ["nack(requeue=True)"]
    assert again.settled == ["ack"] and store.rejected == ["processing_error"]


async def test_lost_channel_at_ack_does_not_stop_the_consumer(make_consumer):
    """The write committed but the channel closed before the ack. RabbitMQ will redeliver (a no-op, since writes are
    idempotent); handle() must not raise, or the consume loop would stop."""

    class ClosedChannelMessage(FakeMessage):
        async def ack(self):
            raise ChannelInvalidStateError("channel closed")

    store = FakeStore()
    await make_consumer(store).handle(ClosedChannelMessage(VALID))
    assert len(store.applied) == 1


async def test_model_that_cannot_load_stops_the_consumer_before_it_takes_messages(monkeypatch):
    """A failed model download must not turn every valid company into a quarantined processing_error."""

    class BrokenEmbedder:
        def embed(self, texts):
            raise RuntimeError("model download failed")

    async def must_not_connect(*args, **kwargs):
        raise AssertionError("connected to RabbitMQ before the model loaded")

    monkeypatch.setattr(consumer_module.aio_pika, "connect_robust", must_not_connect)
    with pytest.raises(RuntimeError, match="model download failed"):
        await consumer_module.run(embedder=BrokenEmbedder())  # pyrefly: ignore[bad-argument-type]


async def test_unexpected_error_on_redelivery_is_quarantined(make_consumer):
    """A poison message that keeps failing must not loop forever."""
    store, msg = FakeStore(failures=[RuntimeError("bug")]), FakeMessage(VALID, redelivered=True)
    await make_consumer(store).handle(msg)
    assert store.rejected == ["processing_error"] and msg.settled == ["ack"]
