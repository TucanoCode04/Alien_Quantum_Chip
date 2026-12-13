"""Atomic query-cost accounting: Q only ever grows by exactly what was charged, even with
parallel requests, and never past the safety cap.

Q is always the sum of the costs in the team's log, minus the organisers' refunds (`audit` checks it):
- a charge writes its query record in the same transaction, as "pending" until the work ends;
- a failed query is refunded and its record says why, in one transaction;
- if the server stops in the middle (crash, restart), the queries still pending are refunded when it starts again
  (`refund_interrupted`).
"""

from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import case, func, select, update
from sqlalchemy.orm import Session

from .db import Query, Refund, Team

PENDING, OK, ERROR = "pending", "ok", "error"
INTERNAL_ERROR = "internal error"  # the simulator failed: the details stay in the server's log
INTERRUPTED = "interrupted: the server stopped while it ran; not charged"
# A query pending this long is suspicious. Pending counts from the charge, so the wait in the queue counts too: under
# load that alone can take many minutes (each request up to 2 min, several per team, a fair share per team).
STUCK_S = 1800


class CapReached(Exception):
    pass


def charge(
    session: Session,
    team_id: int,
    kind: str,
    request_json: dict,
    cost: float,
    engine: str | None = None,
) -> Query:
    """Add `cost` to Q, take the next query number and record the query as pending, all at once. `engine`: the
    version of the code and device that runs it (state.engine_version).

    Raises CapReached (nothing changed) if the cap would be exceeded.
    """
    number = session.execute(
        update(Team)
        .where(Team.id == team_id, Team.query_cost_total + cost <= Team.query_cost_cap)
        .values(
            query_cost_total=Team.query_cost_total + cost,
            query_counter=Team.query_counter + 1,
        )
        .returning(Team.query_counter)
    ).scalar()
    if number is None:
        session.rollback()
        raise CapReached
    row = Query(
        team_id=team_id,
        number=number,
        kind=kind,
        request_json=request_json,
        cost=cost,
        status=PENDING,
        engine=engine,
    )
    session.add(row)
    session.commit()
    return row


def finish(session: Session, row: Query, summary: dict | None, duration_ms: int) -> bool:
    """The work is done: the query is ok. False if it had been refunded meanwhile as interrupted, which happens only
    if a second server started on the same database: then the team got it for free, and its log says so."""
    done = session.execute(
        update(Query)
        .where(Query.id == row.id, Query.status == PENDING)
        .values(status=OK, summary_json=summary, duration_ms=duration_ms)
        .execution_options(synchronize_session=False)
    ).rowcount
    session.commit()
    return done == 1


def fail(session: Session, row: Query, error: str, duration_ms: int | None) -> None:
    """The work failed: refund the query, and record why."""
    _refund_pending(session, row, error, duration_ms)
    session.commit()


def refund_interrupted(session: Session) -> list[Query]:
    """When the server starts: a query still pending was cut off when the server stopped (one server process, so
    none of them can be running). Refund them all; returns them."""
    rows = list(session.scalars(select(Query).where(Query.status == PENDING).order_by(Query.id)))
    for row in rows:
        _refund_pending(session, row, INTERRUPTED, None)
    session.commit()
    return rows


def _refund_pending(session: Session, row: Query, error: str, duration_ms: int | None) -> None:
    cost = row.cost
    refunded = session.execute(
        update(Query)
        .where(Query.id == row.id, Query.status == PENDING)
        .values(status=ERROR, cost=0.0, error=error, duration_ms=duration_ms)
        .execution_options(synchronize_session=False)
    ).rowcount
    if refunded:  # once only, however many times it is tried
        session.execute(
            update(Team)
            .where(Team.id == row.team_id)
            .values(query_cost_total=Team.query_cost_total - cost)
            .execution_options(synchronize_session=False)
        )


class RefundTooLarge(Exception):
    """More than Q minus the cost of the team's queries still running (`q`, `running`)."""

    def __init__(self, q: float, running: float):
        super().__init__(q, running)
        self.q, self.running = q, running


def refund(session: Session, team_id: int, amount: float, reason: str) -> None:
    """The organisers give back query cost (cli refund). Q never goes below 0: the cost of a query still running
    stays in Q, because the query may still fail and be refunded by itself."""
    running = select(func.coalesce(func.sum(Query.cost), 0.0)).where(
        Query.team_id == team_id, Query.status == PENDING
    )
    # Q is a sum of costs: 0.1 + 0.7 is 0.7999999999999999, shown as 0.8. Refunding the Q shown must work (costs
    # are multiples of 0.001, so a tolerance far below that), and leave Q at the cost still running, not a hair
    # below: when a running query fails, its refund must not take Q under 0.
    left, kept = Team.query_cost_total - amount, running.scalar_subquery()
    done = session.execute(
        update(Team)
        .where(Team.id == team_id, Team.query_cost_total - kept >= amount - 1e-6)
        .values(query_cost_total=case((left < kept, kept), else_=left))
        .execution_options(synchronize_session=False)
    ).rowcount
    if not done:
        session.rollback()
        q = session.scalar(select(Team.query_cost_total).where(Team.id == team_id))
        raise RefundTooLarge(q or 0.0, session.scalar(running) or 0.0)
    session.add(Refund(team_id=team_id, amount=amount, reason=reason))
    session.commit()


@dataclass
class AuditResult:
    problems: list[str]  # Q or the numbering doesn't match the log: should never happen
    pending: list[str]  # the queries running now (and those stuck)


def audit(session: Session, now: datetime | None = None) -> AuditResult:
    """Every team's Q is the sum of the costs in its log minus its refunds, and its queries are numbered 1, 2, ...
    with one record each.

    One statement reads it all, so it sees one moment: while the server runs, separate reads would see a query charged
    between them, and report a mismatch that isn't there (on SQLite and on Postgres alike)."""
    now = now or datetime.now(UTC)

    def per_team(table, value):
        return select(value).where(table.team_id == Team.id).correlate(Team).scalar_subquery()

    teams = session.execute(
        select(
            Team.name,
            Team.query_cost_total,
            Team.query_counter,
            per_team(Query, func.coalesce(func.sum(Query.cost), 0.0)),
            per_team(Query, func.count(Query.id)),
            per_team(Query, func.count(func.distinct(Query.number))),
            per_team(Query, func.coalesce(func.max(Query.number), 0)),
            per_team(Refund, func.coalesce(func.sum(Refund.amount), 0.0)),
        ).order_by(Team.id)
    )
    problems = []
    for name, q, counter, cost, count, distinct, top, refunded in teams:
        expected = cost - refunded
        if abs(q - expected) > 1e-6:
            problems.append(f"{name}: Q is {q:.6f}, its log says {expected:.6f}")
        if not count == distinct == top == counter:
            problems.append(
                f"{name}: {counter} queries counted, {count} records ({distinct} numbers, up to {top})"
            )
    pending = []
    names = dict(session.execute(select(Team.id, Team.name)).all())
    for row in session.scalars(select(Query).where(Query.status == PENDING).order_by(Query.id)):
        age = (now - _utc(row.created_at)).total_seconds()
        line = f"{names[row.team_id]} #{row.number} ({row.kind}): pending for {age:.0f} s"
        if age > STUCK_S:
            problems.append(line + ", stuck?")
        pending.append(line)
    return AuditResult(problems, pending)


def _utc(t: datetime) -> datetime:
    return t if t.tzinfo else t.replace(tzinfo=UTC)  # stored in UTC; SQLite drops the time zone
