"""Reference model of the expected final state, used by the replay test and the evaluation.

It shares the parser with the consumer (the parser has its own unit tests) but applies events in a deliberately
different way: sort everything by source time, then fold in order. The consumer instead applies conditional upserts
in whatever order messages arrive. If both end in the same state, the ordering logic is right.

    uv run python -m eval.oracle [data/feed.jsonl]
"""

import sys
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from similar.events import InvalidEvent, StruckOff, Upsert, parse

NEG_INF = datetime.min.replace(tzinfo=UTC)  # stands in for a missing source time


@dataclass
class Company:
    company_name: str
    nature_of_business: str | None
    industry: str | None
    state: str | None
    updated_at: datetime
    status: str  # "active" | "struck_off"

    @property
    def description(self) -> str | None:
        return self.nature_of_business


def fold(lines: list[str]) -> tuple[dict[str, Company], list[tuple[int, str]]]:
    """Return (final state by registration number, [(line index, reject reason)])."""
    events, rejected = [], []
    for i, line in enumerate(lines):
        try:
            events.append((i, parse(line)))
        except InvalidEvent as e:
            rejected.append((i, e.reason))

    # Source time, then upserts before strike-offs at the same time (so a tie goes to the strike-off whatever the
    # arrival order, as in the database's is_listed rule), then arrival.
    events.sort(key=lambda ie: (ie[1].updated_at or NEG_INF, isinstance(ie[1], StruckOff), ie[0]))
    state: dict[str, Company] = {}
    for _, ev in events:
        current = state.get(ev.registration_number)
        ts = ev.updated_at or NEG_INF
        match ev:
            case StruckOff():
                # In time order, a strike-off before any profile has nothing to hide yet. At an exact tie with the
                # profile, the strike-off wins (same as the database's is_listed rule).
                if current is not None and ts >= current.updated_at:
                    current.updated_at, current.status = ts, "struck_off"
            case Upsert():
                if current is not None and not ts > current.updated_at:
                    continue  # same or older than what we have; undated events only ever create
                state[ev.registration_number] = Company(
                    ev.company_name, ev.nature_of_business, ev.industry, ev.state, ts, "active"
                )
    return state, rejected


if __name__ == "__main__":
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "data/feed.jsonl")
    companies, rejects = fold(path.read_text(encoding="utf-8").splitlines())
    print("companies", len(companies), Counter(c.status for c in companies.values()))
    print("rejected", len(rejects), Counter(reason for _, reason in rejects))
    print("no description", sum(c.description is None for c in companies.values()))
    for reg in ["SYN-000675", "SYN-001756", "SYN-000829", "SYN-001722", "SYN-000509"]:
        c = companies[reg]
        print(reg, c.status, c.company_name, "|", c.description)
