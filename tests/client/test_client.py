"""The participant client (client/qhack_client.py) against a real HTTP server (stub simulator)."""

import ast
import http.server
import io
import os
import subprocess
import sys
import threading
import urllib.error

import numpy as np
import pytest
import qhack_client
from qhack_client import ConnectionLost, Device, QHackError, cz, idle, pulse, set_flux
from sqlalchemy import select, update

from qhack.contracts import Experiment, TaskSubmission
from qhack.platform import accounting
from qhack.platform.db import Team

from .conftest import CLIENT_DIR

OPS = [set_flux(2, 0.1), pulse(0, 0.5, 5.1, 20), cz(0, 1), idle(100)]


@pytest.fixture
def dev(server):
    return Device(server.url, "key-alpha", verbose=False)


# ---------- the file itself ----------


def test_helpers_match_the_contract():
    Experiment.model_validate({"operations": OPS, "measure": [0, 1], "shots": 10})
    TaskSubmission.model_validate({"task_id": "ghz5", "operations": OPS})
    assert cz(0, 1, duration_ns=150)["duration_ns"] == 150


def test_client_is_one_file_for_python_3_9_with_only_numpy():
    source = (CLIENT_DIR / "qhack_client.py").read_text(encoding="utf-8")
    tree = ast.parse(source, feature_version=(3, 9))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    assert names - set(sys.stdlib_module_names) == {"numpy"}


# ---------- against the server ----------


def test_free_calls(dev):
    info = dev.info()
    assert info["n_qubits"] == 5 and "hidden" not in info
    assert dev.pricing()["q0"] == 300
    assert dev.quote(OPS, measure=[0, 1], shots=500) > 0
    assert (
        dev.quote_time(OPS, measure=[0, 1], shots=500) is None
    )  # this test server sets no time bounds
    assert {row["team"] for row in dev.leaderboard()} == {"alpha", "beta"}
    assert dev.status()["query_cost_total"] == 0


def test_run_gives_complex_iq_and_charges(dev):
    res = dev.run(OPS, measure=[3, 0], shots=50)
    assert res.qubits == [3, 0] and res.iq.shape == (2, 50) and res.iq.dtype == complex
    assert np.array_equal(res[0], res.iq[1]) and np.array_equal(res.i, res.iq.real)
    assert res.query_number == 1 and res.cost == dev.quote(OPS, [3, 0], 50)
    assert dev.status()["query_cost_total"] == pytest.approx(res.cost)
    with pytest.raises(KeyError):
        res[2]
    with pytest.raises(TypeError):
        list(res)


def test_result_can_be_downloaded_again_for_free(dev):
    res = dev.run(OPS, measure=[0], shots=30)
    q = dev.status()["query_cost_total"]
    again = dev.result(res.query_number)
    assert np.array_equal(again.iq, res.iq) and again.qubits == [0]
    assert dev.status()["query_cost_total"] == q


def test_numpy_values_one_operation_and_one_qubit_are_accepted(dev):
    ops = [pulse(np.int64(0), np.float32(0.25), np.float64(5.1), np.int32(20))]
    assert dev.run(ops, measure=np.arange(2), shots=np.int64(10)).qubits == [0, 1]
    assert dev.run(pulse(0, 0.1, 5.1, 20), measure=0, shots=5).shots == 5


def test_history_pages_and_last_queries(dev, monkeypatch):
    for _ in range(3):
        dev.run(OPS, measure=[0], shots=5)
    assert [h["query_number"] for h in dev.history()] == [1, 2, 3]
    assert [h["query_number"] for h in dev.history(after=1)] == [2, 3]
    assert [h["query_number"] for h in dev.last_queries(2)] == [2, 3]
    monkeypatch.setattr(qhack_client, "_PAGE", 2)  # several pages are joined
    assert [h["query_number"] for h in dev.history()] == [1, 2, 3]


def test_last_queries_shows_a_query_still_running(dev, server):
    dev.run(OPS, measure=[0], shots=5)
    with (
        server.app.state.sessionmaker() as s
    ):  # a query starts: charged, numbered, recorded as pending
        alpha = s.scalar(select(Team).where(Team.name == "alpha"))
        accounting.charge(s, alpha.id, "experiment", {"shots": 5}, 0.5)
    first, running = dev.last_queries()
    assert first["query_number"] == 1 and first["status"] == "ok"
    assert (running["query_number"], running["status"], running["cost"]) == (2, "pending", 0.5)


def test_calibration_task_and_discovery(dev):
    cal = dev.calibration("q0.t1_us")
    assert cal["cost"] == 3 and set(cal["report"]) == {"parameter", "value", "uncertainty"}
    task = dev.submit_task("ghz5", OPS)
    assert task["cost"] == 5 and task["score"] == 0  # the stub scores everything 0
    ack = dev.submit_discovery(
        estimates={"q0.t1_us": (40.0, 3.0)}, claims={"coupled_pairs": [[0, 1]]}
    )
    assert ack == {"status": "received", "n_estimates": 1, "n_claims": 1}
    cal_record, task_record = dev.history()
    assert cal_record["result"] == cal["report"]
    assert task_record["result"] == {"task_id": "ghz5", "score": 0.0}
    assert dev.status()["query_cost_total"] == pytest.approx(8)


def test_server_errors_are_readable_and_free(dev, server):
    with pytest.raises(QHackError) as e:
        Device(server.url, "wrong-key", verbose=False).status()
    assert e.value.status == 401
    with pytest.raises(QHackError) as e:
        dev.run(OPS, measure=[9], shots=10)
    assert e.value.status == 400 and "qubit 9" in e.value.detail
    with pytest.raises(QHackError) as e:
        dev.run(OPS, measure=[0], shots=10**6)
    assert e.value.status == 422 and e.value.detail.startswith("shots:")
    assert dev.status()["query_cost_total"] == 0


# ---------- network trouble ----------


def fake_network(monkeypatch, *answers):
    """The next HTTP calls get these answers in turn: bytes (a 200 body) or a function that makes
    the exception to raise. Returns (requests sent, pauses taken); nobody really sleeps."""
    sent, pauses = [], []

    def fake_open(req, timeout):
        sent.append(req)
        answer = answers[len(sent) - 1]
        if callable(answer):
            raise answer()
        return io.BytesIO(answer)

    monkeypatch.setattr(qhack_client._OPENER, "open", fake_open)
    monkeypatch.setattr(qhack_client.time, "sleep", pauses.append)
    return sent, pauses


def http_error(code):
    body = b'{"detail": "something"}'
    return lambda: urllib.error.HTTPError("http://test", code, "error", {}, io.BytesIO(body))


def test_429_is_retried_after_a_pause(monkeypatch):
    sent, pauses = fake_network(monkeypatch, http_error(429), b'{"ok": true}')
    assert Device("http://localhost:1", "k").status() == {"ok": True}
    assert len(sent) == 2 and pauses == [1.0]
    sent, _ = fake_network(monkeypatch, http_error(429))
    with pytest.raises(QHackError) as e:
        Device("http://localhost:1", "k", max_wait_on_429=0).status()
    assert e.value.status == 429 and len(sent) == 1


@pytest.mark.parametrize(
    "failure",
    [lambda: urllib.error.URLError(TimeoutError("timed out")), http_error(504)],
    ids=["timeout", "gateway-504"],
)
def test_a_lost_answer_is_never_retried(monkeypatch, failure):
    sent, _ = fake_network(monkeypatch, failure, failure)
    dev = Device("http://localhost:1", "k")
    with pytest.raises(ConnectionLost) as e:
        dev.run(OPS, measure=[0], shots=10)
    assert "MAY have been charged" in e.value.detail and len(sent) == 1
    assert "'error' = it failed and was not charged" in e.value.detail
    with pytest.raises(ConnectionLost) as e:
        dev.info()
    assert "Nothing was charged" in e.value.detail and len(sent) == 2


def answer_500(detail: bytes):
    return lambda: urllib.error.HTTPError("http://test", 500, "error", {}, io.BytesIO(detail))


def test_a_500_after_the_charge_warns_that_it_may_be_charged(monkeypatch):
    """The server's generic 500 can come after the charge. Its 500 for a failed simulation says "not charged", and
    a free call's 500 is free: those stay plain errors."""
    generic = answer_500(b'{"detail": "internal error"}')
    refunded = answer_500(b'{"detail": "simulation failed; the query was not charged"}')
    fake_network(monkeypatch, generic, refunded, generic)
    dev = Device("http://localhost:1", "k")
    with pytest.raises(ConnectionLost, match="MAY have been charged"):
        dev.run(OPS, measure=[0], shots=10)
    for call in (lambda: dev.run(OPS, measure=[0], shots=10), dev.info):
        with pytest.raises(QHackError) as e:
            call()
        assert type(e.value) is QHackError and e.value.status == 500


def test_a_proxys_5xx_to_a_charged_call_may_be_charged(monkeypatch):
    """A CDN in front of the server can answer 524 (its own timeout) while the server goes on and charges."""

    def cdn_timeout():
        return urllib.error.HTTPError(
            "http://test", 524, "timeout", {}, io.BytesIO(b"<html>524</html>")
        )

    fake_network(monkeypatch, cdn_timeout, cdn_timeout)
    dev = Device("http://localhost:1", "k")
    with pytest.raises(ConnectionLost, match="MAY have been charged") as e:
        dev.run(OPS, measure=[0], shots=10)
    assert e.value.status == 524
    with pytest.raises(QHackError) as e:  # a free call: nothing to lose, a plain error
        dev.info()
    assert type(e.value) is QHackError and e.value.status == 524


def test_an_answer_that_isnt_json_to_a_charged_call_may_be_charged(monkeypatch):
    fake_network(monkeypatch, b"<html>a proxy's page</html>", b"<html>a proxy's page</html>")
    dev = Device("http://localhost:1", "k")
    with pytest.raises(ConnectionLost, match="MAY have been charged"):
        dev.run(OPS, measure=[0], shots=10)
    with pytest.raises(QHackError, match="unexpected answer") as e:
        dev.info()
    assert type(e.value) is QHackError


class BrokenBody(io.BytesIO):
    def read(self, *args):
        raise ConnectionResetError("reset while the body came")


def test_an_error_whose_body_breaks_is_still_a_lost_answer(monkeypatch):
    def gateway_timeout():
        return urllib.error.HTTPError("http://test", 504, "Gateway Timeout", {}, BrokenBody())

    fake_network(monkeypatch, gateway_timeout)
    with pytest.raises(ConnectionLost, match="MAY have been charged"):
        Device("http://localhost:1", "k").run(OPS, measure=[0], shots=10)


def test_a_task_score_is_printed_with_3_decimals(monkeypatch, capsys):
    answer = (
        b'{"query_number": 3, "cost": 5, "query_cost_total": 9, "score": 0.5, "best_score": 0.5}'
    )
    fake_network(monkeypatch, answer)
    Device("http://localhost:1", "k").submit_task("ghz5", OPS)
    assert "ghz5: score 0.500 (best 0.500)" in capsys.readouterr().out


@pytest.mark.parametrize(
    "url", ["localhost:8000", "qhack.example:443", "example.com", "ftp://example.com"]
)
def test_a_url_without_http_or_https_is_refused_at_once(url):
    with pytest.raises(ValueError, match="https://"):
        Device(url, "k")


def test_plain_http_warns_in_any_case(capsys):
    Device("HTTP://example.com", "k")
    assert "plain http" in capsys.readouterr().err
    Device("http://localhost:8000", "k")
    assert capsys.readouterr().err == ""


def test_nan_is_refused_before_sending(monkeypatch):
    sent, _ = fake_network(monkeypatch)
    with pytest.raises(ValueError, match="NaN"):
        Device("http://localhost:1", "k").run([pulse(0, float("nan"), 5.1, 20)], [0], 10)
    assert sent == []


def test_redirects_are_not_followed():
    """urllib would turn the POST into a GET (here: the free history!) and send the key along."""
    seen = []

    class Moved(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(self.command)
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self.send_response(301)
            self.send_header("Location", "https://elsewhere.example/experiments")
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_GET = do_POST

        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Moved)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        dev = Device(f"http://127.0.0.1:{srv.server_port}", "k", verbose=False)
        with pytest.raises(QHackError) as e:
            dev.run(OPS, measure=[0], shots=10)
    finally:
        srv.shutdown()
        srv.server_close()
    assert e.value.status == 301 and "https://elsewhere.example" in e.value.detail
    assert seen == ["POST"]


# ---------- the example script, run like a participant would ----------


def test_rabi_sweep_cut_short_keeps_its_points(server, tmp_path):
    """The cap stops the sweep after 2 of 4 points: the script plots those, and ends with 1 (cut short)."""
    one_point = Device(server.url, "key-alpha", verbose=False).quote(
        [pulse(0, 0.0, 5.10, 40.0)], [0], 20
    )
    with server.app.state.sessionmaker() as s:
        s.execute(update(Team).where(Team.name == "alpha").values(query_cost_cap=2.5 * one_point))
        s.commit()
    out = tmp_path / "rabi.png"
    env = os.environ | {"QHACK_URL": server.url, "QHACK_API_KEY": "key-alpha", "MPLBACKEND": "Agg"}
    args = ["--yes", "--points", "4", "--shots", "20", "--no-show", "--out", str(out)]
    run = subprocess.run(
        [sys.executable, str(CLIENT_DIR / "rabi_sweep.py"), *args],
        check=False,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == 1, run.stderr
    assert "goes past your cap" in run.stdout and "stopped after 2 of 4 points" in run.stderr
    assert "on the 2 points answered" in run.stdout and out.stat().st_size > 10_000


def test_rabi_sweep_example_runs(server, tmp_path):
    out = tmp_path / "rabi.png"
    env = os.environ | {"QHACK_URL": server.url, "QHACK_API_KEY": "key-alpha", "MPLBACKEND": "Agg"}
    args = ["--yes", "--points", "4", "--shots", "20", "--no-show", "--out", str(out)]
    run = subprocess.run(
        [sys.executable, str(CLIENT_DIR / "rabi_sweep.py"), *args],
        check=False,  # the return code is checked below, with stderr in the message
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == 0, run.stderr
    assert "estimated cost" in run.stdout and out.stat().st_size > 10_000
    dev = Device(server.url, "key-alpha", verbose=False)
    one_point = dev.quote([pulse(0, 0.0, 5.10, 40.0)], [0], 20)
    assert dev.status()["query_cost_total"] == pytest.approx(4 * one_point)
    assert [h["kind"] for h in dev.history()] == ["experiment"] * 4
