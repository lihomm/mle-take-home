"""Parse and validate one raw message from the `company-events` queue.

The registry feed is unvalidated (see DESIGN.md §1). `parse` either returns a clean, normalised event or raises
`InvalidEvent` with a short machine-readable reason, which the consumer stores in `rejected_events`.
"""

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone

MYT = timezone(timedelta(hours=8))  # DESIGN.md A1: timestamps without an offset are Malaysia time
REGISTRATION_RE = re.compile(r"^SYN-\d{6}$")
# DESIGN.md A9: newer-wins means one far-future timestamp would freeze a company for good, so reject those.
MAX_CLOCK_SKEW = timedelta(days=1)

STATES = [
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
]
_STATE_BY_KEY = {s.casefold(): s for s in STATES}


class InvalidEvent(ValueError):
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


@dataclass(frozen=True)
class Upsert:
    registration_number: str
    updated_at: datetime | None  # None: the source sent no time; such an event may only create a company
    company_name: str
    nature_of_business: str | None
    industry: str | None
    state: str | None


@dataclass(frozen=True)
class StruckOff:
    registration_number: str
    updated_at: datetime


Event = Upsert | StruckOff


def parse(body: bytes | str) -> Event:
    try:
        raw = json.loads(body)
    except (ValueError, RecursionError) as e:  # bad JSON or encoding, an over-long integer, absurdly deep nesting
        raise InvalidEvent("invalid_json", str(e)) from None
    if not isinstance(raw, dict):
        raise InvalidEvent("not_an_object", type(raw).__name__)

    registration_number = parse_registration_number(raw.get("registrationNumber"))
    updated_at = parse_timestamp(raw.get("updatedAt"))

    match raw.get("type"):
        case "company-struck-off":
            if updated_at is None:
                raise InvalidEvent("missing_timestamp", "a strike-off must say when it happened")
            return StruckOff(registration_number, updated_at)
        case "company-upserted":
            data = raw.get("data")
            if not isinstance(data, dict):
                raise InvalidEvent("missing_or_invalid_data", type(data).__name__)
            name = clean_text(data.get("companyName"))
            if name is None:
                raise InvalidEvent("missing_company_name")
            return Upsert(
                registration_number=registration_number,
                updated_at=updated_at,
                company_name=name,
                nature_of_business=clean_description(data.get("natureOfBusiness")),
                industry=clean_text(data.get("industry")),
                state=canonical_state(data.get("state")),
            )
        case other:
            raise InvalidEvent("unknown_type", repr(other))


def parse_registration_number(value) -> str:
    # DESIGN.md A6: only strings. Integers like 1756 carry junk data and must not be coerced to SYN-001756.
    if not isinstance(value, str):
        raise InvalidEvent("bad_registration_number", repr(value))
    normalised = value.strip().upper()
    if not REGISTRATION_RE.match(normalised):
        raise InvalidEvent("bad_registration_number", repr(value))
    return normalised


def parse_timestamp(value) -> datetime | None:
    """ISO 8601 (with offset, `Z`, or none = MYT) or epoch milliseconds (DESIGN.md A2).

    Returns UTC, or None if absent. Rejects times more than MAX_CLOCK_SKEW in the future (A9)."""
    if value is None:
        return None
    if isinstance(value, bool):  # bool is a subclass of int
        raise InvalidEvent("bad_timestamp", repr(value))
    try:
        if isinstance(value, int):
            ts = datetime.fromtimestamp(value / 1000, UTC)
        elif isinstance(value, str):
            ts = datetime.fromisoformat(value.strip())
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=MYT)
            ts = ts.astimezone(UTC)  # can overflow at the edges of the calendar, e.g. year 1 or 9999
        else:
            raise InvalidEvent("bad_timestamp", repr(value))
    except (ValueError, OverflowError, OSError):
        raise InvalidEvent("bad_timestamp", repr(value)) from None
    if ts > datetime.now(UTC) + MAX_CLOCK_SKEW:
        raise InvalidEvent("bad_timestamp", f"{value!r} is in the future")
    return ts


def clean_text(value) -> str | None:
    """Collapse whitespace; non-strings and empty strings become None."""
    if not isinstance(value, str):
        return None
    text = " ".join(value.split())
    return text or None


def clean_description(value) -> str | None:
    """Like clean_text, and also collapse a phrase repeated back to back ("A B A B A B" -> "A B")."""
    text = clean_text(value)
    if text is None:
        return None
    words = text.split(" ")
    n = len(words)
    for period in range(1, n // 2 + 1):
        if n % period == 0 and words == words[:period] * (n // period):
            return " ".join(words[:period])
    return text


def canonical_state(value) -> str | None:
    """Map case variants to the canonical state name; keep unknown values as cleaned text rather than lose them."""
    text = clean_text(value)
    if text is None:
        return None
    return _STATE_BY_KEY.get(text.casefold(), text)
