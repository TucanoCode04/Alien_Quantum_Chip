"""Experiments: quote (free), run (charged), history (free), re-download a result (free)."""

from typing import Annotated

from fastapi import APIRouter, HTTPException
from fastapi import Query as Param
from sqlalchemy import select

from qhack.contracts import Experiment, InvalidExperiment, MeasurementResult, query_rng

from .. import finite, pricing, services, timing
from ..db import Query
from ..deps import EventOpen, HeavyTeamDep, PlatformDep, SessionDep, TeamDep
from ..schemas import ExperimentResponse, QueryRecord, QuoteResponse
from ..state import Platform

router = APIRouter(prefix="/experiments", tags=["experiments"])


def _check(p: Platform, exp: Experiment) -> float | None:
    """Structural checks only (never hidden physics): an invalid experiment gets 400, for free.
    Returns its time bound (timing.py; None: no bounds)."""
    finite.check_operations(exp.operations)
    try:
        p.simulator.validate(p.device, exp)
    except InvalidExperiment as exc:
        raise HTTPException(400, str(exc)) from None
    timing.check_duration(exp.operations, p.nominal_cz_ns)
    seconds = p.experiment_seconds(exp)
    timing.check_seconds(p.bounds, seconds)
    return seconds


@router.post("/quote", response_model=QuoteResponse)
def quote(exp: Experiment, p: PlatformDep, team: TeamDep):
    """Price an experiment without running it (free), and say how long its answer takes. It is
    checked exactly like a run: what a run would reject gets the same 400 here."""
    seconds = _check(p, exp)
    return QuoteResponse(cost=pricing.experiment_cost(exp, p.nominal_cz_ns), seconds=seconds)


@router.post("", response_model=ExperimentResponse, dependencies=[EventOpen])
def run_experiment(exp: Experiment, p: PlatformDep, team: HeavyTeamDep, session: SessionDep):
    """Run an experiment on the chip and get the raw IQ readout. Adds its cost to your Q."""
    _check(p, exp)
    cost = pricing.experiment_cost(exp, p.nominal_cz_ns)

    def work(n: int):
        return p.simulate(team.id, exp, query_rng(p.device, team.id, n)), None

    request_json = exp.model_dump(mode="json")
    n, result, total = services.charged(
        session, team, "experiment", request_json, cost, work, p.engine
    )
    return ExperimentResponse(query_number=n, cost=cost, query_cost_total=total, result=result)


@router.get("", response_model=list[QueryRecord])
def list_queries(
    team: TeamDep,
    session: SessionDep,
    after: Annotated[int, Param(ge=0, description="only queries numbered above this")] = 0,
    limit: Annotated[int, Param(ge=1, le=100, description="at most this many")] = 100,
):
    """Your query history, oldest first: request, cost, status, and the result of calibration
    reports and task attempts. Experiment results: download them again (free) with /result.
    More than `limit` queries? Ask again with `after` = the last query_number you got."""
    stmt = (
        select(Query)
        .where(Query.team_id == team.id, Query.number > after)
        .order_by(Query.number)
        .limit(limit)
    )
    return [QueryRecord.of(q) for q in session.scalars(stmt)]


@router.get("/{number}/result", response_model=MeasurementResult)
def rerun_result(number: int, p: PlatformDep, team: HeavyTeamDep, session: SessionDep):
    """Download again the exact result of one of your past experiments (free)."""
    q = session.scalar(
        select(Query).where(
            Query.team_id == team.id,
            Query.number == number,
            Query.kind == "experiment",
            Query.status == "ok",
        )
    )
    if q is None:
        raise HTTPException(404, "no successful experiment with that number")
    if (
        q.engine is not None and q.engine != p.engine
    ):  # else: the new physics, for free, on any past request
        raise HTTPException(
            410,
            "this experiment ran on an earlier version of the simulator: its result can't be computed again "
            "identically. Run the experiment again if you need it",
        )
    exp = Experiment.model_validate(q.request_json)
    session.commit()  # end the read: no database connection is held while the simulation waits and runs
    return p.simulate(team.id, exp, query_rng(p.device, team.id, number))
