"""Load test: teams hammering the server at once, as at the event. From the repo root, after building the image:

    docker build -f deploy/Dockerfile -t qhack .
    python deploy/load_test.py qhack                  # 5 teams x 4 users, the container limited to 2 CPUs
    python deploy/load_test.py qhack --cpus 4 --seconds 60 --env SIM_WORKERS=4

It starts the image with the physics and a device file mounted read-only from outside, as at the event (the dev
device; `--device` picks another), creates the teams and runs three phases.
In each phase every user sends requests back to back, like a script, and backs off on 429 like the participants'
client:
  early  characterisation: one-qubit points, a few two- and five-qubit circuits, calibration reports, free reads
  late   everybody on five-qubit circuits and task attempts
  heavy  like early, plus one user sending long pulses (the slowest simulations for their price: as many pulses of
         1000 ns as the server's time bound accepts, up to 20)
A probe asks /health and /status every half second: they must stay fast. At the end it checks that no request got a
server error and that every team's Q is exactly the sum of the costs it was told. Exit code 1 if not.

With the physics each answer waits until its time bound (the padding, src/qhack/platform/timing.py): the times are
what the teams see. To measure the server's capacity, turn the padding off: --env PADDING=0.

An already running server (careful: it charges the teams whose keys you give):
    python deploy/load_test.py --url https://example.org --keys KEY1,KEY2

Needs Docker for the first form. Python 3.9+, standard library only.
"""

from __future__ import annotations

import argparse
import json
import random
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEVICE = ROOT / "device_configs" / "physics_dev_device.yaml"  # stands in for the real device file

EARLY = {"1q": 50, "2q": 12, "5q": 5, "task": 2, "calibration": 4, "result again": 5, "free": 22}
PHASES = {  # request kind -> weight
    "early": EARLY,
    "late": {"1q": 5, "2q": 10, "5q": 45, "task": 25, "result again": 3, "free": 12},
    "heavy": EARLY,  # + one user sending "long pulses" only
}
KINDS = ["1q", "2q", "5q", "long pulses", "task", "calibration", "result again", "free"]
EXPERIMENTS = {"1q", "2q", "5q", "long pulses"}
CHARGED = EXPERIMENTS | {"task", "calibration"}


class Server:
    def __init__(self, url: str):
        self.url = url.rstrip("/")

    def call(self, method: str, path: str, body=None, key=None, timeout: float = 300):
        """(status, decoded JSON or None, seconds). Status 0: no answer (refused, reset, timeout)."""
        req = urllib.request.Request(self.url + path, method=method)
        if body is not None:
            req.data = json.dumps(body).encode()
            req.add_header("Content-Type", "application/json")
        if key:
            req.add_header("X-API-Key", key)
        t = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                status, data = r.status, r.read()
        except urllib.error.HTTPError as err:
            status, data = err.code, err.read()
        except OSError as err:  # URLError, timeouts and resets are OSErrors
            return 0, {"detail": str(err)}, time.perf_counter() - t
        dt = time.perf_counter() - t
        try:
            return status, json.loads(data), dt
        except ValueError:
            return status, None, dt


class Workload:
    """Requests like the teams' scripts send, built from the public device info only."""

    def __init__(self, device: dict):
        self.f = device["approx_frequencies_ghz"]
        self.n = device["n_qubits"]
        self.task = device["tasks"][0]["id"]
        self.params = device["calibration_parameters"]
        self.long = 20  # pulses of 1000 ns in a "long pulses" request (fit_long_pulses)
        self.ghz = (
            [self.pulse(q, 40, 0.3) for q in range(self.n)]
            + [{"op": "cz", "qubits": [q, q + 1]} for q in range(self.n - 1)]
            + [self.pulse(q, 40, 0.3) for q in range(self.n)]
        )

    def pulse(self, q: int, ns: float, amplitude: float) -> dict:
        return {
            "op": "pulse",
            "qubit": q,
            "amplitude": amplitude,
            "frequency_ghz": self.f[q],
            "duration_ns": ns,
        }

    def long_pulses(self) -> dict:
        return {"operations": [self.pulse(0, 1000, 0.05)] * self.long, "measure": [0], "shots": 100}

    def fit_long_pulses(self, srv: Server, key: str) -> None:
        """The most pulses, up to the starting number, that the server's time bound accepts (a longer request gets
        400): asks the free quote, halving the interval each time. A 429 waits and asks again."""
        fits, too_many = 0, self.long + 1  # fits: accepted (0: none yet); too_many: refused
        while too_many - fits > 1:
            self.long = (fits + too_many) // 2
            status = srv.call("POST", "/experiments/quote", self.long_pulses(), key=key)[0]
            while status == 429:
                time.sleep(1)
                status = srv.call("POST", "/experiments/quote", self.long_pulses(), key=key)[0]
            if status == 200:
                fits = self.long
            elif status == 400:
                too_many = self.long
            else:
                raise RuntimeError(
                    f"the quote of {self.long} long pulses got HTTP {status or 'no answer'}"
                )
        self.long = max(
            fits, 1
        )  # even 1 too long: its requests are refused, and the report says so

    def one_qubit(self, rnd: random.Random) -> dict:
        q = rnd.randrange(self.n)
        ops = [self.pulse(q, rnd.choice([20, 40, 80, 160]), round(rnd.uniform(-1, 1), 3))]
        if rnd.random() < 0.5:
            ops.append({"op": "idle", "duration_ns": round(rnd.uniform(10, 20_000), 1)})
        return {"operations": ops, "measure": [q], "shots": rnd.choice([200, 500])}

    def request(self, kind: str, rnd: random.Random, mine: list[int]):
        """(method, path, body) for one request of this kind."""
        if kind == "1q":
            return "POST", "/experiments", self.one_qubit(rnd)
        if kind == "2q":
            a, b = rnd.sample(range(self.n), 2)
            ops = [self.pulse(a, 40, 0.5), {"op": "cz", "qubits": [a, b]}, self.pulse(b, 40, 0.5)]
            return "POST", "/experiments", {"operations": ops, "measure": [a, b], "shots": 500}
        if kind == "5q":
            exp = {"operations": self.ghz, "measure": list(range(self.n)), "shots": 1000}
            return "POST", "/experiments", exp
        if (
            kind == "long pulses"
        ):  # up to 20 us of pulses: seconds of simulation for a few units of Q
            return "POST", "/experiments", self.long_pulses()
        if kind == "task":
            return "POST", "/submissions/task", {"task_id": self.task, "operations": self.ghz}
        if kind == "calibration":
            return "POST", "/calibration", {"parameter": rnd.choice(self.params)}
        if kind == "result again":
            return "GET", f"/experiments/{rnd.choice(mine)}/result", None
        return rnd.choice(
            [
                ("GET", "/status", None),
                ("POST", "/experiments/quote", self.one_qubit(rnd)),
                ("GET", f"/experiments?after={max(0, (mine or [0])[-1] - 20)}&limit=50", None),
                ("GET", "/leaderboard", None),
                ("GET", "/device", None),
            ]
        )


class Record:
    def __init__(self):
        self.lock = threading.Lock()
        self.answers = defaultdict(list)  # phase -> [(kind, status, seconds)]
        self.probes = defaultdict(list)  # phase -> [(path, status, seconds)]
        self.stats = defaultdict(list)  # phase -> [(cpu %, memory MiB)]
        self.too_many = Counter()  # phase -> 429 answers (retried)
        self.cost = Counter()  # team -> sum of the costs it was told
        self.phase = ""

    def answer(self, kind, status, dt, team, payload):
        with self.lock:
            self.answers[self.phase].append((kind, status, dt))
            if status == 200 and kind in CHARGED:
                self.cost[team] += payload["cost"]


def send(srv: Server, method, path, body, key, rec: Record, stop: threading.Event):
    """Like the participants' client: 429 is never charged, so wait and try again (1 s, 2 s, ... 15 s)."""
    pause = 1.0
    while True:
        answer = srv.call(method, path, body, key)
        if answer[0] != 429:
            return answer
        with rec.lock:
            rec.too_many[rec.phase] += 1
        if stop.wait(pause):
            return None  # the phase is over
        pause = min(pause * 2, 15.0)


def user(srv, work: Workload, key, team, weights, rec, stop, seed, only=None):
    rnd = random.Random(seed)
    kinds, w = zip(*weights.items())
    mine: list[int] = []  # this user's experiments, to download again
    while not stop.is_set():
        kind = only or rnd.choices(kinds, w)[0]
        if kind == "result again" and not mine:
            kind = "1q"
        answer = send(srv, *work.request(kind, rnd, mine), key, rec, stop)
        if answer is None:
            return
        status, payload, dt = answer
        rec.answer(kind, status, dt, team, payload)
        if status == 200 and kind in EXPERIMENTS:
            mine.append(payload["query_number"])


def q_of(srv: Server, key: str) -> float:
    """A team's Q. A 429 (its light limit, used by its load users and the probe too) waits and asks again."""
    for _ in range(60):
        status, data, _ = srv.call("GET", "/status", key=key)
        if status == 200:
            return data["query_cost_total"]
        if status != 429:
            raise RuntimeError(f"GET /status: HTTP {status or 'no answer'}: {data}")
        time.sleep(1)
    raise RuntimeError("GET /status: HTTP 429 for a minute")


def probe(srv: Server, key: str, rec: Record, done: threading.Event):
    while not done.wait(0.5):
        for path, k in (("/health", None), ("/status", key)):
            status, _, dt = srv.call("GET", path, None, k, timeout=60)
            with rec.lock:
                rec.probes[rec.phase].append((path, status, dt))


def mebibytes(text: str) -> float:
    units = {"KiB": 1 / 1024, "MiB": 1, "GiB": 1024, "B": 1 / 2**20}
    for unit, factor in units.items():
        if text.endswith(unit):
            return float(text[: -len(unit)]) * factor
    raise ValueError(text)


def sample(container: str, rec: Record, done: threading.Event):
    fmt = "{{.CPUPerc}}|{{.MemUsage}}"
    while not done.is_set():
        out = subprocess.run(
            ["docker", "stats", "--no-stream", "--format", fmt, container],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        ).stdout.strip()
        try:
            cpu, mem = out.split("|")
            point = (float(cpu.rstrip("%")), mebibytes(mem.split("/")[0].strip()))
        except ValueError:
            continue
        with rec.lock:
            rec.stats[rec.phase].append(point)


def pct(values: list[float], q: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, int(q * len(s)))]


def report(rec: Record, phase: str, users: int, seconds: float) -> list[str]:
    """Prints one phase; returns the problems found."""
    problems = []
    rows = rec.answers[phase]
    print(f"\n== {phase}: {users} users, {seconds:g} s ==")
    print(f"{'request':14s} {'ok':>6s} {'p50 ms':>8s} {'p95 ms':>8s} {'max ms':>8s}  other answers")
    for kind in KINDS:
        oks = [dt * 1000 for k, s, dt in rows if k == kind and s == 200]
        others = Counter(s for k, s, _ in rows if k == kind and s != 200)
        if not oks and not others:
            continue
        line = f"{kind:14s} {len(oks):6d} "
        line += f"{pct(oks, 0.5):8.0f} {pct(oks, 0.95):8.0f} {max(oks):8.0f}" if oks else " " * 26
        print(line + ("  " + dict(others).__repr__() if others else ""))
        problems += [
            f"{phase}: {kind} got {n} x HTTP {s or 'no answer'}" for s, n in others.items()
        ]
    for path in ("/health", "/status"):
        ok = [dt * 1000 for p, s, dt in rec.probes[phase] if p == path and s == 200]
        # the probe uses team 0's key, so a 429 is that team's limit, not the server failing to answer
        bad = [s for p, s, _ in rec.probes[phase] if p == path and s not in (200, 429)]
        limited = sum(1 for p, s, _ in rec.probes[phase] if p == path and s == 429)
        if limited > len(ok):  # mostly 429: too few answers to tell how fast it is
            problems.append(
                f"{phase}: probe {path} got 429 {limited} times and 200 {len(ok)} times: not measured"
            )
        if ok:
            print(
                f"probe {path:8s} {len(ok):6d} {pct(ok, 0.5):8.0f} {pct(ok, 0.95):8.0f} {max(ok):8.0f}"
            )
        problems += [f"{phase}: probe {path} got HTTP {s or 'no answer'}" for s in bad]
    charged = sum(1 for k, s, _ in rows if k in CHARGED and s == 200)
    line = f"charged requests answered: {charged / seconds:.1f}/s; 429 answers (retried): {rec.too_many[phase]}"
    print(line)
    if rec.stats[phase]:
        cpu = [c for c, _ in rec.stats[phase]]
        mem = max(m for _, m in rec.stats[phase])
        print(
            f"container: CPU {sum(cpu) / len(cpu):.0f} % on average, {max(cpu):.0f} % at most"
            f" (100 % = one core); memory up to {mem:.0f} MiB"
        )
    return problems


def docker(*args: str) -> str:
    out = subprocess.run(
        ["docker", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if out.returncode != 0:
        raise RuntimeError(f"docker {' '.join(args)} failed:\n{out.stderr}")
    return out.stdout


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start(args, name: str) -> Server:
    port = free_port()
    env = ["-e", "DEVICE_CONFIG=/secrets/device.yaml", "-e", "SIMULATOR=physics"]
    for extra in args.env:
        env += ["-e", extra]
    docker(
        "run", "-d", "--name", name, "--cpus", args.cpus, "-p", f"127.0.0.1:{port}:8000",
        "-v", f"{name}-data:/data",
        "--mount", f"type=bind,source={Path(args.device).resolve()},target=/secrets/device.yaml,readonly",
        *env, args.image,
    )  # fmt: skip
    srv = Server(f"http://127.0.0.1:{port}")
    deadline = time.monotonic() + 60
    while srv.call("GET", "/health", timeout=5)[0] != 200:
        if time.monotonic() > deadline:
            raise RuntimeError("the server did not start:\n" + docker("logs", name))
        time.sleep(0.5)
    return srv


def make_team(name: str, i: int) -> str:
    cli = ("exec", name, "python", "-m", "qhack.platform.cli")
    out = docker(*cli, "create-team", f"load-{i}", "--cap", "1e9")  # the test never hits the cap
    return out.split("(shown only once): ")[1].strip()


def run(args, srv: Server, keys: list[str], container: str | None) -> list[str]:
    status, device, _ = srv.call("GET", "/device", key=keys[0])
    if status != 200:
        raise RuntimeError(f"GET /device: HTTP {status}")
    work, rec, done = Workload(device), Record(), threading.Event()
    # with --url the teams may have spent before: compare what Q gains during the run
    q_before = [q_of(srv, key) for key in keys]
    work.fit_long_pulses(srv, keys[0])
    print(f"long pulses: {work.long} x 1000 ns per request")
    helpers = [threading.Thread(target=probe, args=(srv, keys[0], rec, done))]
    if container:
        helpers.append(threading.Thread(target=sample, args=(container, rec, done)))
    for h in helpers:
        h.start()
    problems = []
    try:
        names = args.phases.split(",")
        for i, phase in enumerate(names):
            # a phase that comes back (a long run) is counted on its own: "early 1", "early 2"
            label = f"{phase} {names[: i + 1].count(phase)}" if names.count(phase) > 1 else phase
            stop = threading.Event()
            with rec.lock:
                rec.phase = label
            threads = [
                threading.Thread(
                    target=user,
                    args=(srv, work, key, t, PHASES[phase], rec, stop, 1000 * t + u),
                )
                for t, key in enumerate(keys)
                for u in range(args.users)
            ]
            if phase == "heavy":
                threads.append(
                    threading.Thread(
                        target=user,
                        args=(srv, work, keys[0], 0, PHASES[phase], rec, stop, 99),
                        kwargs={"only": "long pulses"},
                    )
                )
            t0 = time.monotonic()
            for t in threads:
                t.start()
            stop.wait(args.seconds)
            stop.set()
            for t in threads:
                t.join()
            problems += report(rec, label, len(threads), time.monotonic() - t0)
    finally:
        done.set()
        for h in helpers:
            h.join()
    print()
    wrong_q = []
    for t, key in enumerate(keys):
        q = q_of(srv, key)
        if abs(q - q_before[t] - rec.cost[t]) > 0.01:
            wrong_q.append(
                f"team {t}: Q went from {q_before[t]} to {q}, but the answers' costs add up to"
                f" {rec.cost[t]:.3f}"
            )
    print(f"Q of every team = the sum of the costs it was told: {'FAIL' if wrong_q else 'ok'}")
    return problems + wrong_q


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("image", nargs="?", default="qhack")
    ap.add_argument("--cpus", default="2", help="CPU limit of the container (default 2)")
    ap.add_argument("--teams", type=int, default=5)
    ap.add_argument("--users", type=int, default=4, help="users per team (default 4)")
    ap.add_argument("--seconds", type=float, default=45, help="per phase (default 45)")
    ap.add_argument("--phases", default="early,late,heavy")
    ap.add_argument("--env", action="append", default=[], help="VAR=value for the container")
    ap.add_argument(
        "--device", default=str(DEVICE), help="the device file to mount (default: the dev device)"
    )
    ap.add_argument("--url", help="an already running server instead of the image")
    ap.add_argument("--keys", help="with --url: the teams' API keys, comma-separated")
    args = ap.parse_args()

    if args.url:
        keys = args.keys.split(",")
        print(f"server {args.url}: {len(keys)} teams x {args.users} users")
        problems = run(args, Server(args.url), keys, None)
    else:
        name = f"qhack-load-{uuid.uuid4().hex[:8]}"
        print(f"image {args.image}, {args.cpus} CPUs: {args.teams} teams x {args.users} users")
        try:
            srv = start(args, name)
            keys = [make_team(name, i) for i in range(args.teams)]
            problems = run(args, srv, keys, name)
            db = "sqlite3.connect('/data/qhack.db')"
            check = f"import sqlite3; print({db}.execute('PRAGMA integrity_check').fetchone()[0])"
            integrity = docker("exec", name, "python", "-c", check).strip()
            print(f"database integrity: {integrity}")
            if integrity != "ok":
                problems.append(f"database integrity: {integrity}")
        finally:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False)
            subprocess.run(
                ["docker", "volume", "rm", f"{name}-data"], capture_output=True, check=False
            )
    for p in problems:
        print("FAIL  " + p)
    raise SystemExit(1 if problems else 0)


if __name__ == "__main__":
    main()
