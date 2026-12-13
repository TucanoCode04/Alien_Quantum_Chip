"""Fixtures for the participant client: a real HTTP server (stub simulator) in a thread."""

import socket
import sys
import threading
import time
from types import SimpleNamespace

import pytest
import uvicorn

from qhack.platform.settings import REPO_ROOT

from ..platform.conftest import make_client

CLIENT_DIR = REPO_ROOT / "client"
sys.path.insert(0, str(CLIENT_DIR))  # like a participant: qhack_client.py sits next to the code


@pytest.fixture
def server(tmp_path):
    """A real server (stub simulator) with teams alpha (key-alpha) and beta (key-beta).
    `.url` to reach it, `.app` to look inside."""
    app = make_client(tmp_path).app
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))  # bound before the server starts: no race for the port
    config = uvicorn.Config(app, log_config=None, log_level="warning", access_log=False)
    srv = uvicorn.Server(config)
    thread = threading.Thread(target=srv.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    deadline = time.monotonic() + 15
    while not srv.started:
        if not thread.is_alive() or time.monotonic() > deadline:
            raise RuntimeError("the test server did not start")
        time.sleep(0.02)
    yield SimpleNamespace(url=f"http://127.0.0.1:{sock.getsockname()[1]}", app=app)
    srv.should_exit = True
    thread.join(timeout=10)
