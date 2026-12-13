"""Response models of the API. Request models are the shared contract (`qhack.contracts`)."""

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

from qhack.contracts import CalibrationReport, MeasurementResult

from .db import Query


class Charged(BaseModel):
    query_number: int
    cost: float
    query_cost_total: float


class ExperimentResponse(Charged):
    result: MeasurementResult


class CalibrationResponse(Charged):
    report: CalibrationReport


class TaskResponse(Charged):
    task_id: str
    score: float  # F' = max(0, (F - F_base) / (1 - F_base))
    best_score: float


class QuoteResponse(BaseModel):
    cost: float
    # The answer comes this long after the simulation starts (the most it may take, whatever the chip does);
    # None: this server sets no bound.
    seconds: float | None = None


class DiscoveryAck(BaseModel):
    status: str
    n_estimates: int
    n_claims: int  # the coupled pairs and the effects


class StatusResponse(BaseModel):
    team: str
    query_cost_total: float
    efficiency: float
    queries: int
    query_cost_cap: float
    best_scores: dict[str, float]
    live_score: float
    event_start: datetime | None = None  # charged queries and reports are accepted from here...
    event_end: datetime | None = None  # ...until here (None: no limit)


class LeaderboardRow(BaseModel):
    rank: int
    team: str
    live_score: float
    best_scores: dict[str, float]
    query_cost_total: float
    # only after the event, once the organisers publish the law bonuses (FINAL_BONUS_PATH)
    law_bonus: float | None = None
    final_score: float | None = None


class EventStats(BaseModel):
    """Counters of the whole event (public, recomputed at most every 30 s): no team's own numbers."""

    teams: int
    experiments: int = Field(description="experiments run, all teams together")
    calibration_reports: int
    task_attempts: int
    query_cost_total: float = Field(description="Q of all teams together")


class QueryRecord(BaseModel):
    query_number: int
    kind: str
    cost: float
    status: str = Field(
        description="ok; error (not charged: cost 0); pending: still running, charged now and refunded if it fails"
    )
    error: str | None
    created_at: str
    request: dict[str, Any]
    result: dict[str, Any] | None = None  # calibration report / task score; experiments: /result

    @classmethod
    def of(cls, q: Query) -> "QueryRecord":
        return cls(
            query_number=q.number,
            kind=q.kind,
            cost=q.cost,
            status=q.status,
            error=q.error,
            created_at=_utc(q.created_at).isoformat(),
            request=q.request_json,
            result=_public_result(q),
        )


def _utc(t: datetime) -> datetime:
    return t if t.tzinfo else t.replace(tzinfo=UTC)  # we store UTC; SQLite drops the time zone


def _public_result(q: Query) -> dict[str, Any] | None:
    """What the team already received for this query (so a lost answer can be recovered).
    Whitelisted keys only: NEVER the raw task fidelity, which stays hidden."""
    s = q.summary_json or {}
    if q.status != "ok":
        return None
    if q.kind == "calibration":
        return {k: s.get(k) for k in ("parameter", "value", "uncertainty")}
    if q.kind == "task":
        return {"task_id": s.get("task_id"), "score": s.get("score")}
    return None
