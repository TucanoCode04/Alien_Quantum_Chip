"""Task attempts (charged) and the discovery report (free)."""

from fastapi import APIRouter, HTTPException
from sqlalchemy import delete

from qhack.contracts import DiscoveryReport, InvalidExperiment, TaskSubmission, validate_basic

from .. import finite, pricing, scoring, services, timing
from ..db import DiscoveryReportRow
from ..deps import EventOpen, HeavyTeamDep, PlatformDep, SessionDep, TeamDep
from ..discovery import ReportFormatError, check_report
from ..schemas import DiscoveryAck, TaskResponse

router = APIRouter(prefix="/submissions", tags=["submissions"])


@router.post("/task", response_model=TaskResponse, dependencies=[EventOpen])
def submit_task(sub: TaskSubmission, p: PlatformDep, team: HeavyTeamDep, session: SessionDep):
    """Submit an attempt at a target task. Unlimited attempts; each one costs query units.
    Returns F' (0 = no better than the textbook circuit, 1 = perfect)."""
    if sub.task_id not in {t.id for t in p.tasks}:
        raise HTTPException(400, f"unknown task {sub.task_id!r}")
    finite.check_operations(sub.operations)
    try:
        validate_basic(p.device, [], sub.operations)
    except InvalidExperiment as exc:
        raise HTTPException(400, str(exc)) from None
    timing.check_duration(sub.operations, p.nominal_cz_ns)
    timing.check_seconds(p.bounds, p.task_seconds(sub))
    cost = pricing.task_cost(sub)

    def work(n: int):
        ts = p.score_task(team.id, sub)
        score = scoring.shown_score(ts.score)  # the raw fidelity is kept for the organisers only
        return score, {"task_id": sub.task_id, "fidelity": ts.fidelity, "score": score}

    request_json = sub.model_dump(mode="json")
    n, score, total = services.charged(session, team, "task", request_json, cost, work, p.engine)
    best = scoring.best_scores(session, team.id, p.tasks)[sub.task_id]
    return TaskResponse(
        query_number=n,
        cost=cost,
        query_cost_total=total,
        task_id=sub.task_id,
        score=score,
        best_score=best,
    )


@router.post("/discovery", response_model=DiscoveryAck, dependencies=[EventOpen])
def submit_discovery(rep: DiscoveryReport, p: PlatformDep, team: TeamDep, session: SessionDep):
    """Submit your discovery report (handout §5): estimates with error bars, the coupled pairs and the effects you
    found. Free; only the latest one is kept, and it counts; graded after the end. A report in the wrong format is
    refused (422, with the fields at fault) and your previous one stays."""
    try:
        claims = check_report(rep, p.device)
    except ReportFormatError as exc:
        raise HTTPException(422, exc.errors) from None
    # the previous one goes: the database can't grow with free requests
    session.execute(delete(DiscoveryReportRow).where(DiscoveryReportRow.team_id == team.id))
    session.add(DiscoveryReportRow(team_id=team.id, payload_json=rep.model_dump(mode="json")))
    session.commit()
    n_claims = len(claims.coupled_pairs) + len(claims.effects)
    return DiscoveryAck(status="received", n_estimates=len(rep.estimates), n_claims=n_claims)
