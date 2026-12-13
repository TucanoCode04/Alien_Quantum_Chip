"""What the organisers do to teams and logs during the event; cli.py runs it.

Kept apart from the CLI's arguments, so that the same operations can get endpoints under /admin if the hosting doesn't
let us run commands in the container (N2).
"""

from __future__ import annotations

import heapq
import math
import secrets
from collections import Counter
from collections.abc import Callable, Iterator
from datetime import UTC, datetime

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from . import accounting
from .auth import hash_key, new_api_key
from .db import DiscoveryReportRow, Query, Refund, Team

BLOCKED = (
    "blocked:"  # starts the key hash of a blocked team: no key has it (a real one is 64 hex digits)
)
RECORDS = {"queries": Query, "discovery reports": DiscoveryReportRow, "refunds": Refund}


class OrganiserError(ValueError):
    """A command that can't be done as asked: nothing changed."""


def _utc(t: datetime) -> datetime:
    return t if t.tzinfo else t.replace(tzinfo=UTC)  # stored in UTC; SQLite drops the time zone


# --- Teams


def find_team(session: Session, name: str) -> Team:
    team = session.scalar(select(Team).where(Team.name == name))
    if team is None:
        raise OrganiserError(f"no team named {name!r}")
    return team


def _new_name(session: Session, name: str) -> str:
    if not name or name != name.strip() or len(name) > 100 or not name.isprintable():
        raise OrganiserError(
            f"{name!r} can't be a team name: 1 to 100 printable characters, no spaces around them"
        )
    if session.scalar(select(Team.id).where(Team.name == name)) is not None:
        raise OrganiserError(f"there is already a team named {name!r}")
    return name


def _cap(cap: float) -> float:
    if not 0 < cap < math.inf:
        raise OrganiserError("the cap must be a positive number")
    return cap


def create_team(session: Session, name: str, cap: float) -> str:
    """Returns its API key, to show once: only its hash is kept."""
    key = new_api_key()
    session.add(
        Team(name=_new_name(session, name), api_key_hash=hash_key(key), query_cost_cap=_cap(cap))
    )
    session.commit()
    return key


def set_cap(session: Session, team: Team, cap: float) -> None:
    team.query_cost_cap = _cap(cap)
    session.commit()


def new_key(session: Session, team: Team) -> str:
    """A new API key (the old one was lost, or seen by others): the old one stops working at once. It also unblocks
    a blocked team. Returns the key, to show once."""
    key = new_api_key()
    team.api_key_hash = hash_key(key)
    session.commit()
    return key


def block(session: Session, team: Team) -> None:
    """Its key stops working (401) until it gets a new one. Its Q, log and scores stay."""
    team.api_key_hash = BLOCKED + secrets.token_hex(28)
    session.commit()


def is_blocked(team: Team) -> bool:
    return team.api_key_hash.startswith(BLOCKED)


def rename(session: Session, team: Team, name: str) -> None:
    team.name = _new_name(session, name)
    session.commit()


def records(session: Session, team: Team) -> dict[str, int]:
    return {
        what: session.scalar(
            select(func.count()).select_from(table).where(table.team_id == team.id)
        )
        for what, table in RECORDS.items()
    }


def running_queries(session: Session, team: Team) -> int:
    """Its queries charged and not ended yet: deleting the team now would break them."""
    return session.scalar(
        select(func.count())
        .select_from(Query)
        .where(Query.team_id == team.id, Query.status == accounting.PENDING)
    )


def delete_team(session: Session, team: Team) -> dict[str, int]:
    """The team and everything it did, e.g. our test teams before the event. Returns how many records went."""
    deleted = records(session, team)
    for table in RECORDS.values():
        session.execute(delete(table).where(table.team_id == team.id))
    session.delete(team)
    session.commit()
    return deleted


# --- Logs


def export_logs(session: Session, team: Team | None = None) -> Iterator[dict]:
    """Everything the teams did, oldest first: queries, discovery reports and refunds, one dict each.

    For the organisers only: a task attempt's summary holds its raw fidelity, which the teams never see. Read in
    batches, so a long event doesn't fill the memory.
    """
    names = dict(session.execute(select(Team.id, Team.name)).all())

    def query(q: Query) -> dict:
        return {
            "type": "query",
            "number": q.number,
            "kind": q.kind,
            "status": q.status,
            "cost": q.cost,
            "error": q.error,
            "duration_ms": q.duration_ms,
            "engine": q.engine,
            "request": q.request_json,
            "summary": q.summary_json,
        }

    def report(r: DiscoveryReportRow) -> dict:
        return {"type": "discovery_report", "report": r.payload_json}

    def refund(r: Refund) -> dict:
        return {"type": "refund", "amount": r.amount, "reason": r.reason}

    def rows(table, line: Callable) -> Iterator[tuple[datetime, dict]]:
        stmt = select(table).order_by(table.created_at, table.id).execution_options(yield_per=500)
        if team is not None:
            stmt = stmt.where(table.team_id == team.id)
        for r in session.scalars(stmt):
            when = _utc(r.created_at)
            yield when, {"time": when.isoformat(), "team": names[r.team_id]} | line(r)

    merged = heapq.merge(
        rows(Query, query),
        rows(DiscoveryReportRow, report),
        rows(Refund, refund),
        key=lambda x: x[0],
    )
    for _, line in merged:
        yield line


def _cause(error: str | None) -> str:
    return {accounting.INTERNAL_ERROR: "internal", accounting.INTERRUPTED: "interrupted"}.get(
        error or "", "invalid"
    )


def errors(session: Session, last: int) -> tuple[Counter, list[tuple[Query, str]]]:
    """How many queries failed, by cause, and the latest `last` that failed on our side, oldest first, with their
    team's name: the simulator failed ("internal"), or a restart cut them off ("interrupted"). The rest ("invalid")
    were the teams' own mistakes."""
    counts: Counter = Counter()
    for error, n in session.execute(
        select(Query.error, func.count())
        .where(Query.status == accounting.ERROR)
        .group_by(Query.error)
    ):
        counts[_cause(error)] += n
    ours = (
        select(Query, Team.name)
        .join(Team, Team.id == Query.team_id)
        .where(
            Query.status == accounting.ERROR,
            Query.error.in_([accounting.INTERNAL_ERROR, accounting.INTERRUPTED]),
        )
        .order_by(Query.id.desc())
        .limit(last)
    )
    return counts, [(q, name) for q, name in reversed(session.execute(ours).all())]
