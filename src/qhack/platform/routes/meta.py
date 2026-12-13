"""Public endpoints, no API key: health, pricing, leaderboard, event counters, the Python client and the handout."""

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from .. import pricing, services
from ..deps import PlatformDep, SessionDep
from ..schemas import EventStats, LeaderboardRow

router = APIRouter()

# nothing else is ever served from client/
CLIENT_FILES = ("qhack_client.py", "rabi_sweep.py", "rabi_sweep.ipynb")
HANDOUT = "participant_handout.md"  # from settings.handout_path, not from client/


@router.get("/health", tags=["meta"])
async def health(p: PlatformDep):
    return {"status": "ok", "device": p.device.public.name}


@router.get("/pricing", tags=["device"])
def get_pricing(p: PlatformDep):
    return pricing.as_dict() | {"q0": p.settings.q0}


@router.get("/leaderboard", response_model=list[LeaderboardRow], tags=["leaderboard"])
def leaderboard(p: PlatformDep, session: SessionDep):
    """Live leaderboard (public). The law bonus is NOT included: it's added at the final reveal."""
    return services.leaderboard(p, session)


@router.get("/stats", response_model=EventStats, tags=["leaderboard"])
def event_stats(p: PlatformDep, session: SessionDep):
    """How much the whole event has run so far (public): teams, experiments, calibration reports, task attempts."""
    return services.stats(p, session)


@router.get("/client/{name}", tags=["meta"], response_class=FileResponse)
def client_file(name: str, p: PlatformDep):
    """Download the Python client (`qhack_client.py`), its example, as a script (`rabi_sweep.py`) or a notebook
    (`rabi_sweep.ipynb`), or the participant handout (`participant_handout.md`)."""
    if name == HANDOUT:
        if not p.settings.handout_path.is_file():
            raise HTTPException(404, "no such file")
        return FileResponse(p.settings.handout_path, media_type="text/markdown; charset=utf-8")
    path = p.settings.client_dir / name
    if name not in CLIENT_FILES or not path.is_file():
        raise HTTPException(404, "no such file")
    if name.endswith(".ipynb"):  # a browser saves it instead of showing its JSON
        return FileResponse(path, media_type="application/x-ipynb+json", filename=name)
    return FileResponse(path, media_type="text/plain; charset=utf-8")
