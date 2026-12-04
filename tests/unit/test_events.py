"""Parser tests. Most inputs are real lines copied from data/feed.jsonl, one per data-quality issue in DESIGN.md §1."""

from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from similar.events import (
    InvalidEvent,
    StruckOff,
    Upsert,
    canonical_state,
    clean_description,
    parse,
    parse_timestamp,
)

FEED = Path(__file__).resolve().parents[2] / "data" / "feed.jsonl"


def utc(*args) -> datetime:
    return datetime(*args, tzinfo=UTC)


# --- valid events ---------------------------------------------------------------------------------------------------


def test_clean_upsert():
    line = '{"type": "company-upserted", "registrationNumber": "SYN-001550", "updatedAt": "2026-08-14T12:45:52+08:00", "data": {"companyName": "Sinar Teguh Bakery Sdn. Bhd.", "natureOfBusiness": "Operating cafes and coffee shops in the Klang Valley", "state": "Selangor", "industry": "Food & Beverage"}}'
    assert parse(line) == Upsert(
        registration_number="SYN-001550",
        updated_at=utc(2026, 8, 14, 4, 45, 52),
        company_name="Sinar Teguh Bakery Sdn. Bhd.",
        nature_of_business="Operating cafes and coffee shops in the Klang Valley",
        industry="Food & Beverage",
        state="Selangor",
    )


def test_struck_off():
    line = (
        '{"type": "company-struck-off", "registrationNumber": "SYN-001722", "updatedAt": "2026-08-14T16:54:43+08:00"}'
    )
    assert parse(line) == StruckOff("SYN-001722", utc(2026, 8, 14, 8, 54, 43))


@pytest.mark.parametrize("raw", ["syn-001988", " SYN-000949 "])
def test_registration_number_is_normalised(raw):
    line = f'{{"type": "company-struck-off", "registrationNumber": "{raw}", "updatedAt": "2026-08-14T16:00:00+08:00"}}'
    assert parse(line).registration_number == raw.strip().upper()


def test_undated_upsert_is_accepted_with_no_time():
    # Line 56: a placeholder that may only create a company, never overwrite one (DESIGN.md §3.1).
    event = parse(
        '{"type": "company-upserted", "registrationNumber": "SYN-000829", "data": {"companyName": "Unknown"}}'
    )
    assert event.updated_at is None
    assert event.company_name == "Unknown"
    assert event.nature_of_business is None


def test_extra_fields_are_ignored():
    line = '{"type": "company-upserted", "registrationNumber": "SYN-001466", "updatedAt": "2026-08-14T09:16:02", "data": {"companyName": "Indah Prima Makanan PLT", "natureOfBusiness": "Operating cafes and coffee shops in Johor Bahru", "state": "SELANGOR", "industry": "Food & Beverage"}, "source": "partner-api"}'
    event = parse(line)
    assert event.state == "Selangor"
    assert event.updated_at == utc(2026, 8, 14, 1, 16, 2)  # no offset = MYT


# --- timestamps ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        "2026-08-14T12:41:32+08:00",
        "2026-08-14T04:41:32Z",
        "2026-08-14T12:41:32",  # no offset: Malaysia time
        1786682492000,  # epoch milliseconds
    ],
)
def test_all_timestamp_formats_mean_the_same_instant(raw):
    assert parse_timestamp(raw) == utc(2026, 8, 14, 4, 41, 32)


def test_z_timestamp_compares_by_instant_not_text():
    # SYN-001722: as strings "…04:41:32Z" < "…12:40:32+08:00", but it is one minute LATER.
    assert parse_timestamp("2026-08-14T04:41:32Z") > parse_timestamp("2026-08-14T12:40:32+08:00")


@pytest.mark.parametrize("raw", ["yesterday", True, 1.5, [], {}])
def test_bad_timestamp_is_rejected(raw):
    with pytest.raises(InvalidEvent) as e:
        parse_timestamp(raw)
    assert e.value.reason == "bad_timestamp"


@pytest.mark.parametrize(
    "raw",
    [
        "0001-01-01T00:00:00",  # no offset = MYT, so converting to UTC falls off the start of the calendar
        "9999-12-31T23:00:00-08:00",  # ... or off the end
        10**20,  # epoch milliseconds far beyond year 9999
    ],
)
def test_out_of_range_timestamp_is_rejected_not_crashed(raw):
    with pytest.raises(InvalidEvent) as e:
        parse_timestamp(raw)
    assert e.value.reason == "bad_timestamp"


def test_far_future_timestamp_is_rejected():
    """DESIGN.md A9: a 2999 timestamp would otherwise win every comparison and freeze the company."""
    with pytest.raises(InvalidEvent) as e:
        parse_timestamp("2999-01-01T00:00:00Z")
    assert e.value.reason == "bad_timestamp"


def test_small_clock_skew_is_tolerated():
    soon = datetime.now(UTC) + timedelta(hours=1)
    assert parse_timestamp(soon.isoformat()) == soon


def test_missing_timestamp_is_none():
    assert parse_timestamp(None) is None


def test_struck_off_without_time_is_rejected():
    with pytest.raises(InvalidEvent) as e:
        parse('{"type": "company-struck-off", "registrationNumber": "SYN-001722"}')
    assert e.value.reason == "missing_timestamp"


# --- rejected messages (real feed lines) ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("line", "reason"),
    [
        ("null", "not_an_object"),
        (
            '{"type": "company-upserted", "registrationNumber": "SYN-000509", "updatedAt": "2026-08-14T09:15:13+08:00", "data": {"companyName": "Bes',
            "invalid_json",
        ),
        # Integer registration number with junk data, NEWER than the real SYN-001756 record: coercing it would overwrite it.
        (
            '{"type": "company-upserted", "registrationNumber": 1756, "updatedAt": "2026-08-14T13:33:08+08:00", "data": {"companyName": "X", "natureOfBusiness": "Trading", "state": "Perak", "industry": "Retail"}}',
            "bad_registration_number",
        ),
        (
            '{"type": "company-upserted", "updatedAt": "2026-08-14T09:20:07+08:00", "data": {"companyName": "No Reg Sdn. Bhd."}}',
            "bad_registration_number",
        ),
        (
            '{"type": "company-upserted", "registrationNumber": "SYN-000175", "updatedAt": "2026-08-14T09:17:46+08:00"}',
            "missing_or_invalid_data",
        ),
        (
            '{"type": "company-upserted", "registrationNumber": "SYN-000001", "updatedAt": "2026-08-14T09:00:00+08:00", "data": "companyName=Foo; state=Perak"}',
            "missing_or_invalid_data",
        ),
        (
            '{"type": "company-renamed", "registrationNumber": "SYN-000001", "updatedAt": "2026-08-14T09:00:00+08:00"}',
            "unknown_type",
        ),
        (
            '{"type": "company-upserted", "registrationNumber": "SYN-000001", "updatedAt": "2026-08-14T09:00:00+08:00", "data": {"companyName": "  "}}',
            "missing_company_name",
        ),
        (b"\xff\xfe", "invalid_json"),
        (b"[" * 100_000, "invalid_json"),  # nesting deep enough to blow Python's recursion limit
        (b'{"updatedAt": ' + b"9" * 5000 + b"}", "invalid_json"),  # over Python's integer-digit limit
    ],
)
def test_invalid_messages_are_rejected_with_a_reason(line, reason):
    with pytest.raises(InvalidEvent) as e:
        parse(line)
    assert e.value.reason == reason


# --- field cleaning --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Hotel butik di Seremban Hotel butik di Seremban", "Hotel butik di Seremban"),
        ("Perunding pengurusan untuk PKS " * 40, "Perunding pengurusan untuk PKS"),
        ("  Boutique   hotel in Penang ", "Boutique hotel in Penang"),
        ("Bakery producing bread, cakes and pastries", "Bakery producing bread, cakes and pastries"),
        ("Import and export", "Import and export"),  # not a repeat
        ("", None),
        (None, None),
    ],
)
def test_clean_description(raw, expected):
    assert clean_description(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("KUALA LUMPUR", "Kuala Lumpur"),
        ("pulau pinang", "Pulau Pinang"),
        ("Negeri Sembilan", "Negeri Sembilan"),
        ("Atlantis", "Atlantis"),
        (None, None),
        ("", None),
    ],
)
def test_canonical_state(raw, expected):
    assert canonical_state(raw) == expected


# --- whole-feed contract ---------------------------------------------------------------------------------------------


def test_whole_feed_parses_into_the_expected_mix():
    """Pins the feed profile in DESIGN.md §1. If the feed or the parser changes, this says so."""
    events, rejected = [], Counter()
    for line in FEED.read_text(encoding="utf-8").splitlines():
        try:
            events.append(parse(line))
        except InvalidEvent as e:
            rejected[e.reason] += 1

    assert rejected == {
        "bad_registration_number": 10,
        "missing_or_invalid_data": 9,
        "not_an_object": 6,
        "invalid_json": 5,
    }
    assert len(events) == 2518 - 30
    assert len({e.registration_number for e in events}) == 2000
    assert sum(isinstance(e, StruckOff) for e in events) == 8
    assert sum(e.updated_at is None for e in events) == 7
    upserts = [e for e in events if isinstance(e, Upsert)]
    assert all(
        e.state is None
        or e.state
        in {
            "Johor",
            "Kedah",
            "Kelantan",
            "Melaka",
            "Negeri Sembilan",
            "Pahang",
            "Perak",
            "Perlis",
            "Pulau Pinang",
            "Sabah",
            "Sarawak",
            "Selangor",
            "Terengganu",
            "Kuala Lumpur",
            "Labuan",
            "Putrajaya",
        }
        for e in upserts
    )
    assert max(len(e.nature_of_business or "") for e in upserts) < 100
