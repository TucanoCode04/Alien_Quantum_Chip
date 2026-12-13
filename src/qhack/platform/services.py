"""The one place where query cost is charged, plus team status and the cached leaderboard."""

import json
import logging
import time
from collections.abc import Callable
from typing import Any

from fastapi import HTTPException
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from qhack.contracts import InvalidExperiment

from . import accounting, logs, scoring
from .db import Query, Team
from .schemas import EventStats, LeaderboardRow, StatusResponse
from .state import Platform


def charged(
    session: Session,
    team: Team,
    kind: str,
    request_json: dict,
    cost: float,
    work: Callable[[int], tuple[Any, dict | None]],
    engine: str | None = None,
) -> tuple[int, Any, float]:
    """Charge (the query is recorded as pending), run `work(query_number)`, record the outcome. Refund if the work
    fails, or if the server stops before it ends (accounting.py).

    Returns (query_number, result, new query_cost_total)."""
    try:
        row = accounting.charge(session, team.id, kind, request_json, cost, engine)
    except accounting.CapReached:
        logs.event("cap_reached", team=team.id, kind=kind, cost=cost)
        raise HTTPException(
            402, "query cost safety cap reached for your team; contact the organisers"
        ) from None
    number = row.number
    t0 = time.perf_counter()
    try:
        result, summary = work(number)
    except Exception as exc:
        invalid = isinstance(exc, InvalidExperiment)
        error, ms = str(exc)[:500] if invalid else accounting.INTERNAL_ERROR, _ms(t0)
        accounting.fail(session, row, error, ms)
        logs.event(
            "query",
            level=logging.INFO if invalid else logging.ERROR,
            exc=None if invalid else exc,  # the traceback stays in our logs, never in the response
            team=team.id,
            number=number,
            kind=kind,
            cost=0.0,
            status="invalid" if invalid else "error",
            ms=ms,
        )
        if invalid:
            raise HTTPException(400, str(exc)) from None
        raise HTTPException(500, "simulation failed; the query was not charged") from exc
    finished = accounting.finish(session, row, summary, _ms(t0))
    if not finished:
        logs.event(
            "query_refunded_before_it_ended", level=logging.WARNING, team=team.id, number=number
        )
    session.refresh(team)
    logs.event(  # as `cli audit` counts it: a query refunded meanwhile costs nothing
        "query",
        team=team.id,
        number=number,
        kind=kind,
        cost=cost if finished else 0.0,
        status="ok" if finished else "refunded",
        ms=_ms(t0),
    )
    return number, result, round(team.query_cost_total, 3)


def _ms(t0: float) -> int:
    return int((time.perf_counter() - t0) * 1000)


def status_of(p: Platform, session: Session, team: Team) -> StatusResponse:
    best = scoring.best_scores(session, team.id, p.tasks)
    q = team.query_cost_total
    return StatusResponse(
        team=team.name,
        query_cost_total=round(q, 3),
        efficiency=scoring.efficiency(q, p.settings.q0),
        queries=team.query_counter,
        query_cost_cap=team.query_cost_cap,
        best_scores=best,
        live_score=scoring.live_score(best, p.tasks, q, p.settings.q0),
        event_start=p.settings.event_start,
        event_end=p.settings.event_end,
    )


def leaderboard(p: Platform, session: Session) -> list[LeaderboardRow]:
    """Recomputed at most every LEADERBOARD_CACHE_S seconds (the landing page polls it)."""
    return p.leaderboard_cache.get(lambda: _compute_leaderboard(p, session))


def stats(p: Platform, session: Session) -> EventStats:
    """The event's counters, recomputed at most every 6 x LEADERBOARD_CACHE_S seconds (30 s by default)."""
    return p.stats_cache.get(lambda: _compute_stats(session))


def _compute_stats(session: Session) -> EventStats:
    done = dict(  # charged queries that ran (a refunded error doesn't count)
        session.execute(
            select(Query.kind, func.count()).where(Query.status == "ok").group_by(Query.kind)
        ).all()
    )
    return EventStats(
        teams=session.scalar(select(func.count()).select_from(Team)) or 0,
        experiments=done.get("experiment", 0),
        calibration_reports=done.get("calibration", 0),
        task_attempts=done.get("task", 0),
        query_cost_total=round(session.scalar(select(func.sum(Team.query_cost_total))) or 0.0, 3),
    )


def _final_bonuses(p: Platform) -> dict[str, float] | None:
    """The published law bonuses, {team: points}, or None (no file: the event's live ranking). A broken file is
    logged and ignored, so the leaderboard keeps working."""
    path = p.settings.final_bonus_path
    if path is None or not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return {str(team): float(points) for team, points in raw.items()}
    except (OSError, ValueError, TypeError, AttributeError) as e:
        logs.event("final_bonus_unreadable", level=logging.WARNING, path=str(path), error=str(e))
        return None


def _compute_leaderboard(p: Platform, session: Session) -> list[LeaderboardRow]:
    rows = [status_of(p, session, t) for t in session.scalars(select(Team))]
    bonus = _final_bonuses(p)
    if bonus is None:
        # tie-break: the lower Q, on the live score as shown (3 decimals): digits nobody sees must not decide
        rows.sort(key=lambda st: (-round(st.live_score, 3), st.query_cost_total))
    else:  # final = live + law bonus, as `cli final-ranking`; ties to the lower Q
        rows.sort(
            key=lambda st: (-round(st.live_score + bonus.get(st.team, 0.0), 2), st.query_cost_total)
        )
    return [
        LeaderboardRow(
            rank=i + 1,
            team=st.team,
            live_score=round(st.live_score, 3),
            best_scores=st.best_scores,
            query_cost_total=st.query_cost_total,
            law_bonus=None if bonus is None else round(bonus.get(st.team, 0.0), 2),
            final_score=None
            if bonus is None
            else round(st.live_score + bonus.get(st.team, 0.0), 2),
        )
        for i, st in enumerate(rows)
    ]
