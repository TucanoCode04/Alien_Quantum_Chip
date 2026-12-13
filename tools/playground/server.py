"""Physics playground: a LOCAL web page to play with the real chip simulator (development tool, never deployed).

RUN
    .venv\\Scripts\\python tools\\playground\\server.py                     # dev device, opens the browser
    .venv\\Scripts\\python tools\\playground\\server.py path\\to\\device.yaml --port 8765 --no-browser

ROLE
    index.html (the page)  ──HTTP/JSON──▶  server.py (this file)  ──▶  analysis.py  ──▶  qhack.physics
    The page holds the hidden parameters you are editing and sends them with every request, so nothing is
    stored server-side; the YAML file on disk is only read (to start from) and never overwritten. To keep a
    change, copy the YAML shown by the page's "Export" button into the device file and log it under CHANGES.

SAFETY
    It binds to 127.0.0.1 only and shows the HIDDEN parameters: never expose it to participants.
"""

import argparse
import sys
import threading
import webbrowser
from pathlib import Path

import uvicorn
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ValidationError

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis  # sibling module: its folder is put on sys.path just above

REPO = HERE.parent.parent
DEFAULT_DEVICE = REPO / "device_configs" / "physics_dev_device.yaml"

app = FastAPI(title="Alien chip physics playground")
STATE = {"device_path": DEFAULT_DEVICE}


class Req(BaseModel):
    """Every request: the hidden parameters being edited + the arguments of the chosen computation."""

    hidden: dict
    args: dict = {}


def _call(fn, req: Req):
    """Run an analysis function; turn bad input (invalid parameters or operations) into a readable 400."""
    try:
        return fn(req.hidden, **req.args)
    except (ValidationError, ValueError, TypeError, KeyError, IndexError) as exc:
        raise HTTPException(400, f"{type(exc).__name__}: {exc}") from exc


@app.get("/")
def page():
    """The playground page itself."""
    # no-store: the browser always takes the current page (no stale copy after an edit)
    return FileResponse(HERE / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/device")
def device():
    """The device file to start from: hidden parameters, public info, and its path."""
    data = yaml.safe_load(STATE["device_path"].read_text(encoding="utf-8"))
    return {
        "path": str(STATE["device_path"]),
        "hidden": data["hidden"],
        "public": data.get("public", {}),
    }


ROUTES = {
    "simulate": analysis.simulate,
    "pulse": analysis.pulse_lab,
    "sweep": analysis.sweep,
    "fluxmap": analysis.flux_map,
    "readout": analysis.readout,
    "chip": analysis.chip_info,
    "textbook": analysis.textbook,
    "transmon": analysis.transmon_picture,
    "resonator": analysis.resonator_picture,
}


@app.post("/api/{name}")
def compute(name: str, req: Req):
    """One endpoint per analysis function (see ROUTES)."""
    if name not in ROUTES:
        raise HTTPException(404, f"unknown computation {name!r}")
    return _call(ROUTES[name], req)


def main() -> None:
    """Parse the command line, start uvicorn on localhost and open the browser."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "device", nargs="?", default=str(DEFAULT_DEVICE), help="device YAML to start from"
    )
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    STATE["device_path"] = Path(a.device).resolve()
    url = f"http://127.0.0.1:{a.port}/"
    print(f"Physics playground on {url}  (device: {STATE['device_path']})  Ctrl+C to stop")
    if not a.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
