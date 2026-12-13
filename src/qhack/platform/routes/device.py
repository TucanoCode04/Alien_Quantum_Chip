"""The device: public info (free) and calibration reports (charged)."""

from fastapi import APIRouter, HTTPException

from qhack.contracts import CalibrationRequest, PublicDeviceInfo, query_rng

from .. import pricing, services
from ..deps import EventOpen, HeavyTeamDep, PlatformDep, SessionDep, TeamDep
from ..schemas import CalibrationResponse

router = APIRouter()


@router.get("/device", response_model=PublicDeviceInfo, tags=["device"])
def get_device(p: PlatformDep, team: TeamDep):
    return p.device.public


@router.post(
    "/calibration",
    response_model=CalibrationResponse,
    tags=["calibration"],
    dependencies=[EventOpen],
)
def buy_calibration(
    req: CalibrationRequest, p: PlatformDep, team: HeavyTeamDep, session: SessionDep
):
    """Buy a noisy reading of one standard parameter (see /device calibration_parameters)."""
    if req.parameter not in p.device.public.calibration_parameters:
        raise HTTPException(400, f"unknown calibration parameter {req.parameter!r}")
    cost = pricing.calibration_cost(req.parameter)

    def work(n: int):
        rng = query_rng(p.device, team.id, n)
        rep = p.calibration_report(team.id, req.parameter, rng)
        return rep, rep.model_dump(mode="json")

    request_json = req.model_dump(mode="json")
    n, rep, total = services.charged(
        session, team, "calibration", request_json, cost, work, p.engine
    )
    return CalibrationResponse(query_number=n, cost=cost, query_cost_total=total, report=rep)
