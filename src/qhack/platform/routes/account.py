"""Your team's status."""

from fastapi import APIRouter

from .. import services
from ..deps import PlatformDep, SessionDep, TeamDep
from ..schemas import StatusResponse

router = APIRouter()


@router.get("/status", response_model=StatusResponse, tags=["account"])
def get_status(p: PlatformDep, team: TeamDep, session: SessionDep):
    """Your query cost Q, efficiency, best score per task and live score."""
    return services.status_of(p, session, team)
