"""qhack_client: a small Python client for The Alien Quantum Chip.

One file, Python >= 3.9, needs only NumPy. Put it next to your code and:

    from qhack_client import Device, pulse, cz, idle, set_flux

    dev = Device()                  # reads QHACK_URL and QHACK_API_KEY from the environment
    info = dev.info()               # what you may know about the chip (free)
    f0 = info["approx_frequencies_ghz"][0]
    ops = [pulse(0, amplitude=0.3, frequency_ghz=f0, duration_ns=40)]
    dev.quote(ops, measure=[0], shots=500)         # price an experiment (free)
    res = dev.run(ops, measure=[0], shots=500)     # run it: adds its cost to your Q
    res[0]                          # complex IQ points of qubit 0, one per shot: I + 1j*Q

Charged: run, calibration, submit_task. Free: info, pricing, quote, quote_time, status, history,
last_queries, result (re-download), leaderboard, submit_discovery.

Two safety rules are built in:
- A charged call is never retried when its answer is lost: it may already have been charged. You
  get a ConnectionLost error; look at dev.last_queries() and, for an experiment, download its
  result again for free with dev.result(query_number).
- "429 too many requests" is never charged, so the client waits a little and retries by itself.
"""

from __future__ import annotations

import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

import numpy as np

__version__ = "0.1.0"
__all__ = ["ConnectionLost", "Device", "QHackError", "Result", "cz", "idle", "pulse", "set_flux"]

_PAGE = 100  # history page size (the server's maximum)
_GATEWAY_ERRORS = (502, 503, 504)  # a proxy in front of the server gave up: the query may have run
# the server's 500 when the simulation failed and the query was refunded: the only 500 known to be free
_NOT_CHARGED = "simulation failed; the query was not charged"


# ---------- operations: plain dicts, exactly the JSON the server expects ----------


def pulse(qubit, amplitude, frequency_ghz, duration_ns, phase_rad=0.0, drag=0.0) -> dict:
    """Gaussian drive pulse. amplitude: hardware units (-1..1); frequency: absolute, in GHz;
    duration_ns: 0.5 to 1000; phase_rad: 0 = X axis, pi/2 = Y axis; drag: DRAG coefficient, -5 to 5."""
    return {
        "op": "pulse",
        "qubit": qubit,
        "amplitude": amplitude,
        "frequency_ghz": frequency_ghz,
        "duration_ns": duration_ns,
        "phase_rad": phase_rad,
        "drag": drag,
    }


def set_flux(qubit, flux) -> dict:
    """Set the flux bias of a qubit (a.u., -0.5..0.5). It stays until you change it."""
    return {"op": "set_flux", "qubit": qubit, "flux": flux}


def cz(a, b, duration_ns=None) -> dict:
    """Two-qubit gate, accepted on any pair. duration_ns=None: the nominal duration (see info())."""
    op = {"op": "cz", "qubits": [a, b]}
    if duration_ns is not None:
        op["duration_ns"] = duration_ns
    return op


def idle(duration_ns) -> dict:
    """Wait: all qubits evolve freely."""
    return {"op": "idle", "duration_ns": duration_ns}


# ---------- results and errors ----------


@dataclass(eq=False)
class Result:
    """Raw IQ readout: iq[k, s] = I + 1j*Q of qubit qubits[k] in shot s.

    All measured qubits are read in the same shot, so column s is one shot of the whole chip.
    """

    qubits: list
    iq: np.ndarray
    query_number: int | None = None
    cost: float | None = None
    query_cost_total: float | None = None

    __iter__ = None  # res[q] looks a qubit up by its label: iterate over res.qubits instead

    @classmethod
    def from_json(cls, data: dict, **extra) -> Result:
        n = len(data["qubits"])
        iq = np.asarray(data["i"], dtype=float) + 1j * np.asarray(data["q"], dtype=float)
        return cls(qubits=list(data["qubits"]), iq=iq.reshape(n, -1), **extra)

    @property
    def shots(self) -> int:
        return self.iq.shape[1]

    @property
    def i(self) -> np.ndarray:
        return self.iq.real

    @property
    def q(self) -> np.ndarray:
        return self.iq.imag

    def __getitem__(self, qubit: int) -> np.ndarray:
        """The IQ points (complex, one per shot) of one measured qubit, by its label."""
        if qubit not in self.qubits:
            raise KeyError(f"qubit {qubit} was not measured (measured: {self.qubits})")
        return self.iq[self.qubits.index(qubit)]

    def __repr__(self) -> str:
        return (
            f"Result(qubits={self.qubits}, shots={self.shots}, "
            f"query_number={self.query_number}, cost={self.cost})"
        )


class QHackError(Exception):
    """The server said no. `status` is the HTTP code, `detail` its explanation."""

    def __init__(self, status: int, detail: str):
        super().__init__(f"[{status}] {detail}")
        self.status = status
        self.detail = detail


class ConnectionLost(QHackError):
    """The answer was lost. For a charged call, it MAY have been charged: don't retry blindly."""


# ---------- the device ----------


class Device:
    """Your connection to the chip.

    url, api_key: default to the QHACK_URL and QHACK_API_KEY environment variables (better than
    pasting the key into a notebook you might share).
    timeout: seconds to wait for one answer (15 min: when many requests are queued, an answer can
    take minutes). max_wait_on_429: seconds to keep retrying when the server says "too many
    requests". verbose: print one line with the cost of each charged call.
    """

    def __init__(
        self,
        url: str | None = None,
        api_key: str | None = None,
        *,
        timeout: float = 900.0,
        max_wait_on_429: float = 60.0,
        verbose: bool = True,
    ):
        url = url or os.environ.get("QHACK_URL")
        api_key = api_key or os.environ.get("QHACK_API_KEY")
        if not url or not api_key:
            raise ValueError("give url and api_key, or set QHACK_URL and QHACK_API_KEY")
        self.url = url.rstrip("/")
        parsed = urllib.parse.urlparse(self.url)  # the scheme comes out in lowercase
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(
                f"the URL must start with https:// or http://, e.g. https://host: {url!r}"
            )
        self._key = api_key
        self.timeout = timeout
        self.max_wait_on_429 = max_wait_on_429
        self.verbose = verbose
        if parsed.scheme == "http" and parsed.hostname not in ("localhost", "127.0.0.1", "::1"):
            print("warning: plain http, your API key travels unencrypted", file=sys.stderr)

    def __repr__(self) -> str:
        return f"Device({self.url!r}, api_key='...{self._key[-4:]}')"

    # ----- free -----

    def info(self) -> dict:
        """Public facts about the chip: approximate frequencies, tasks, calibration parameters..."""
        return self._call("GET", "/device")

    def pricing(self) -> dict:
        """The query-cost formula, its constants and Q0."""
        return self._call("GET", "/pricing", auth=False)

    def quote(self, ops, measure, shots) -> float:
        """The cost of an experiment, without running it."""
        body = _experiment(ops, measure, shots)
        return self._call("POST", "/experiments/quote", body)["cost"]

    def quote_time(self, ops, measure, shots) -> float | None:
        """How long the answer of an experiment takes, in seconds from when its simulation starts
        (free). It depends only on what you send, never on the chip. None: the server sets none."""
        body = _experiment(ops, measure, shots)
        return self._call("POST", "/experiments/quote", body).get("seconds")

    def status(self) -> dict:
        """Your query cost Q, efficiency, best score per task and live score."""
        return self._call("GET", "/status")

    def history(self, after: int = 0) -> list:
        """Your queries numbered above `after`, oldest first: request, cost, status, and the
        result of calibration reports and task attempts (experiments: use result(n))."""
        out = []
        while True:
            page = self._call("GET", f"/experiments?after={int(after)}&limit={_PAGE}")
            out += page
            if len(page) < _PAGE:
                return out
            after = page[-1]["query_number"]

    def last_queries(self, n: int = 5) -> list:
        """Your n most recent queries, oldest first. Look here after a ConnectionLost, before
        trying again. A query that is still running shows as {"status": "pending"}: it is charged
        now and refunded if it fails."""
        last = self.status()["queries"]
        first = max(last - n, 0) + 1
        done = {h["query_number"]: h for h in self.history(after=first - 1)}
        return [
            done.get(k, {"query_number": k, "status": "pending"}) for k in range(first, last + 1)
        ]

    def result(self, query_number: int) -> Result:
        """Download again the result of one of your experiments (free, identical to the first)."""
        data = self._call("GET", f"/experiments/{int(query_number)}/result")
        return Result.from_json(data, query_number=int(query_number))

    def leaderboard(self) -> list:
        """The live ranking (public)."""
        return self._call("GET", "/leaderboard", auth=False)

    def submit_discovery(self, estimates: dict | None = None, claims: dict | None = None) -> dict:
        """Your discovery report: free, the latest one counts, graded at the end.

        estimates: {"q0.t1_us": (value, uncertainty), ...}. claims: see the handout.
        """
        est = {name: _estimate(v) for name, v in (estimates or {}).items()}
        return self._call(
            "POST", "/submissions/discovery", {"estimates": est, "claims": claims or {}}
        )

    # ----- charged: each call adds to your query cost Q -----

    def run(self, ops, measure, shots) -> Result:
        """Run an experiment: start in |0...0>, apply `ops`, read out the qubits in `measure`."""
        data = self._call("POST", "/experiments", _experiment(ops, measure, shots), charged=True)
        self._say(data)
        return Result.from_json(
            data["result"],
            query_number=data["query_number"],
            cost=data["cost"],
            query_cost_total=data["query_cost_total"],
        )

    def calibration(self, parameter: str) -> dict:
        """Buy a noisy reading of one standard parameter (names in info()["calibration_parameters"])."""
        data = self._call("POST", "/calibration", {"parameter": parameter}, charged=True)
        rep = data["report"]
        self._say(data, f"{rep['parameter']} = {rep['value']:.4g} +- {rep['uncertainty']:.2g}")
        return data

    def submit_task(self, task_id: str, ops) -> dict:
        """Submit an attempt at a task. Returns its score F' (and your best so far)."""
        body = {"task_id": task_id, "operations": _ops(ops)}
        data = self._call("POST", "/submissions/task", body, charged=True)
        self._say(data, f"{task_id}: score {data['score']:.3f} (best {data['best_score']:.3f})")
        return data

    # ----- plumbing -----

    def _say(self, data: dict, extra: str = "") -> None:
        if self.verbose:
            line = f"query #{data['query_number']}: cost {data['cost']:.3f}, "
            print(line + f"Q = {data['query_cost_total']:.3f}" + (f" | {extra}" if extra else ""))

    def _call(self, method: str, path: str, body=None, *, auth: bool = True, charged=False):
        headers = {"Accept": "application/json", "User-Agent": f"qhack-client/{__version__}"}
        data = None
        if body is not None:
            try:  # NaN or infinity (a failed fit?) is refused here, before anything is sent
                data = json.dumps(body, default=_jsonable, allow_nan=False).encode()
            except ValueError:
                raise ValueError("the request contains NaN or infinity: nothing was sent") from None
            headers["Content-Type"] = "application/json"
        if auth:
            headers["X-API-Key"] = self._key
        waited, pause = 0.0, 1.0
        while True:
            req = urllib.request.Request(self.url + path, data=data, headers=headers, method=method)
            try:
                with _OPENER.open(req, timeout=self.timeout) as resp:
                    raw = resp.read()
            except urllib.error.HTTPError as err:
                detail = _detail(err)
                if err.code == 429 and waited + pause <= self.max_wait_on_429:
                    time.sleep(pause)  # 429 is never charged: safe to try again
                    waited, pause = waited + pause, min(pause * 2, 15.0)
                    continue
                if err.code in _GATEWAY_ERRORS:
                    raise ConnectionLost(err.code, _lost(f"HTTP {err.code}", charged)) from None
                # the server's own 500 for a failed simulation: it gave the charge back
                refunded = err.code == 500 and detail == _NOT_CHARGED
                if charged and 500 <= err.code < 600 and not refunded:
                    # an error after the charge (the server's 500, a proxy's 5xx such as a CDN's timeout): the
                    # query may be charged, and may still be running
                    raise ConnectionLost(
                        err.code, _lost(f"HTTP {err.code}, {detail}", charged)
                    ) from None
                if 300 <= err.code < 400:
                    where = err.headers.get("Location") if err.headers else None
                    detail = f"the server redirects to {where}: check the URL (https?)"
                raise QHackError(err.code, detail) from None
            except (OSError, http.client.HTTPException) as err:
                raise ConnectionLost(0, _lost(f"{type(err).__name__}: {err}", charged)) from None
            try:
                return json.loads(raw)
            except ValueError:
                what = f"unexpected answer: {raw[:200]!r}"
                if charged:  # something answered, maybe not the server: the query may be charged
                    raise ConnectionLost(200, _lost(what, charged)) from None
                raise QHackError(200, what) from None


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Never follow a redirect: urllib would turn a POST into a GET, and send the key along."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # urllib then raises an HTTPError with the 3xx code


_OPENER = urllib.request.build_opener(_NoRedirect)


def _ops(ops) -> list:
    return [ops] if isinstance(ops, dict) else list(ops)  # one operation or a sequence


def _experiment(ops, measure, shots) -> dict:
    if isinstance(measure, (int, np.integer)):
        measure = [measure]
    return {"operations": _ops(ops), "measure": [int(q) for q in measure], "shots": int(shots)}


def _estimate(v) -> dict:
    if isinstance(v, dict):
        return v
    value, uncertainty = v
    return {"value": float(value), "uncertainty": float(uncertainty)}


def _jsonable(o):
    """Let NumPy numbers and arrays go into requests (json can't encode e.g. np.int64)."""
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"{type(o).__name__} is not JSON serializable")


def _detail(err: urllib.error.HTTPError) -> str:
    try:
        raw = err.read()
    except (OSError, http.client.HTTPException):  # the connection broke while the body came
        return str(err.reason)
    finally:
        err.close()
    try:
        body = json.loads(raw or b"null")
    except ValueError:
        return str(err.reason)
    detail = body.get("detail", body) if isinstance(body, dict) else body
    if isinstance(detail, list):  # request validation errors: where + what
        return "; ".join(
            ".".join(str(x) for x in e.get("loc", [])[1:]) + ": " + str(e.get("msg"))
            for e in detail
            if isinstance(e, dict)
        )
    return str(detail)


def _lost(what: str, charged: bool) -> str:
    msg = f"no answer from the server ({what})"
    if charged:
        return (
            msg + ". The request MAY have been charged: don't just retry. Check dev.last_queries():"
            " 'pending' = still running, look again later; 'ok' = done, and an experiment's result"
            " can be downloaded again for free with dev.result(query_number); 'error' = it failed"
            " and was not charged: you can send it again."
        )
    return msg + ". Nothing was charged: you can try again."
