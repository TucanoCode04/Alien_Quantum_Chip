"""Organiser endpoints. Off unless a strong ADMIN_KEY is set (see settings)."""

from fastapi import APIRouter, Depends
from sqlalchemy import select

from .. import services
from ..db import DiscoveryReportRow, Query, Refund, Team
from ..deps import PlatformDep, SessionDep, require_admin
from ..schemas import QueryRecord

router = APIRouter(prefix="/admin", tags=["admin"], dependencies=[Depends(require_admin)])


@router.get("/teams")
def admin_teams(p: PlatformDep, session: SessionDep):
    teams = session.scalars(select(Team).order_by(Team.id))
    return [{"id": t.id} | services.status_of(p, session, t).model_dump() for t in teams]


@router.get("/teams/{team_id}/log")
def admin_log(team_id: int, session: SessionDep):
    rows = session.scalars(select(Query).where(Query.team_id == team_id).order_by(Query.number))
    reports = session.scalars(
        select(DiscoveryReportRow)
        .where(DiscoveryReportRow.team_id == team_id)
        .order_by(DiscoveryReportRow.id)
    )
    refunds = session.scalars(select(Refund).where(Refund.team_id == team_id).order_by(Refund.id))
    return {
        "queries": [
            QueryRecord.of(q).model_dump()
            | {"summary": q.summary_json, "duration_ms": q.duration_ms, "engine": q.engine}
            for q in rows
        ],
        "discovery_reports": [r.payload_json for r in reports],
        "refunds": [
            {"amount": r.amount, "reason": r.reason, "created_at": r.created_at.isoformat()}
            for r in refunds
        ],
    }
