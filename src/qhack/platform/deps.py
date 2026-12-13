"""FastAPI dependencies: platform state, DB session, the team behind an API key, rate limits, admin."""

from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request
from fastapi.security import APIKeyHeader
from sqlalchemy import select
from sqlalchemy.orm import Session

from .auth import hash_key, is_admin
from .db import Team
from .state import Platform


async def get_platform(request: Request) -> Platform:
    """async: it needs no thread, so /health answers even when every thread is busy."""
    return request.app.state.platform


PlatformDep = Annotated[Platform, Depends(get_platform)]


def get_session(p: PlatformDep):
    with p.sessionmaker() as s:
        yield s


SessionDep = Annotated[Session, Depends(get_session)]

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def get_team(
    request: Request,
    session: SessionDep,
    x_api_key: Annotated[str | None, Depends(api_key_header)] = None,
) -> Team:
    if not x_api_key:
        raise HTTPException(401, "missing X-API-Key header")
    team = session.scalar(select(Team).where(Team.api_key_hash == hash_key(x_api_key)))
    if team is None:
        raise HTTPException(401, "invalid API key")
    request.state.team_id = team.id  # for the access log (the key itself is never logged)
    return team


AuthTeam = Annotated[Team, Depends(get_team)]


def team_light(p: PlatformDep, team: AuthTeam) -> Team:
    """Any team endpoint: a generous per-team limit, against runaway scripts."""
    if not p.light_limiter.allow(team.id):
        raise HTTPException(429, "too many requests, slow down")
    return team


def team_heavy(p: PlatformDep, team: AuthTeam) -> Iterator[Team]:
    """Endpoints that charge or run the simulator: the main per-team limit, and at most
    MAX_PARALLEL_PER_TEAM of them at the same time."""
    if not p.parallel.enter(team.id):
        raise HTTPException(
            429, f"too many requests at once: your team can run {p.parallel.limit} at the same time"
        )
    try:
        if not p.limiter.allow(team.id):
            raise HTTPException(429, "too many requests, slow down")
        yield team
    finally:
        p.parallel.leave(team.id)


TeamDep = Annotated[Team, Depends(team_light)]
HeavyTeamDep = Annotated[Team, Depends(team_heavy)]


def event_open(p: PlatformDep, _: AuthTeam) -> None:
    """Charged queries, task attempts and discovery reports happen only during the event (EVENT_START, EVENT_END).
    Free reads always work. The team is authenticated first: a wrong key is still a 401."""
    if (reason := p.closed_reason()) is not None:
        raise HTTPException(403, reason)


# On every route that changes a team's state (tests/platform/test_event_window.py checks that none is missing).
EventOpen = Depends(event_open)


def require_admin(p: PlatformDep, x_admin_key: Annotated[str | None, Header()] = None) -> None:
    if not is_admin(x_admin_key, p.settings.admin_key):
        raise HTTPException(403, "admin only")
