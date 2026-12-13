"""Smoke test of the Docker image. From the repo root, after building it:

    docker build -f deploy/Dockerfile -t qhack .
    python deploy/smoke_test.py qhack

It checks what only the built image can show: what is inside (the dev device files only, no secrets, not root); that
the server starts with a device file mounted from outside the image, as at the event; that it serves the client and
runs the physics, in worker processes; that Q and the results survive a restart and a new container on the same
volume; that the server stops cleanly; that a query cut off by a crash is refunded; and the backup, restore and
final-ranking steps of deploy/README.md. Needs Docker. Python 3.9+, standard library only.
"""

import json
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.client import HTTPException
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMAGE = sys.argv[1] if len(sys.argv) > 1 else "qhack"
NAME = f"qhack-smoke-{uuid.uuid4().hex[:8]}"
VOLUME = f"{NAME}-data"
# stands in for the real, secret device file
DEVICE = ROOT / "device_configs" / "physics_dev_device.yaml"
# stands in for the machine that keeps the backups
OFF_HOST = tempfile.mkdtemp(prefix="qhack-smoke-")
SECRETS = [
    "challenge_device*",
    "*grader_key*",
    "*.ipynb",
    "alien-quantum-computer-spec.md",
    "SYNC.md",
    "HANDOFF.md",
    "MESSAGES.md",
    "FILIPPO_NOTES.md",
    "BEFORE_THE_EVENT.md",
    "physics_model*",
    "physics_notes*",
    "playground_tour*",
    "qutip_reference*",
    "Per_Davide*",
    ".env",
]
# What the Dockerfile copies into /app by name; besides these, only the code (src/) and what installing it leaves.
APP_FILES = {
    "/app/pyproject.toml",
    "/app/deploy/constraints.txt",
    "/app/device_configs/dev_device.yaml",
    "/app/device_configs/physics_dev_device.yaml",
    "/app/client/qhack_client.py",
    "/app/client/rabi_sweep.py",
    "/app/client/rabi_sweep.ipynb",
    "/app/docs/participant_handout.md",  # public, served at /client/participant_handout.md
}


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


PORT = free_port()


def http(path: str, body=None, key=None):
    """JSON answers come back decoded, anything else as bytes."""
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}")
    if body is not None:
        req.data = json.dumps(body).encode()
        req.add_header("Content-Type", "application/json")
    if key:
        req.add_header("X-API-Key", key)
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
        return json.loads(data) if r.headers.get_content_type() == "application/json" else data


def check(label: str, ok: bool) -> None:
    print(("ok    " if ok else "FAIL  ") + label, flush=True)
    if not ok:
        raise SystemExit(1)


def wait_for(condition, seconds: float = 30) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > deadline:
            raise SystemExit("timed out")
        time.sleep(0.1)


def lost(path: str, body, key: str) -> None:
    """A request whose answer never comes: the server dies under it."""
    try:
        http(path, body, key)
    except (OSError, HTTPException):
        pass


def wait_up() -> None:
    deadline = time.monotonic() + 60
    while True:
        try:
            http("/health")
            return
        except (urllib.error.URLError, OSError):
            if time.monotonic() > deadline:
                print(docker("logs", NAME))
                raise
            time.sleep(0.5)


def start() -> None:
    """As at the event: the device file is mounted read-only from outside the image, DEVICE_CONFIG points to it."""
    docker(
        "run", "-d", "--name", NAME, "-p", f"127.0.0.1:{PORT}:8000", "-v", f"{VOLUME}:/data",
        "--mount", f"type=bind,source={DEVICE},target=/secrets/device.yaml,readonly",
        "-e", "DEVICE_CONFIG=/secrets/device.yaml", "-e", "SIMULATOR=physics", IMAGE,
    )  # fmt: skip
    wait_up()


def cli(*args: str) -> str:
    return docker("exec", NAME, "python", "-m", "qhack.platform.cli", *args)


def main() -> None:
    files = docker("run", "--rm", "--entrypoint", "ls", IMAGE, "/app/device_configs").split()
    check(
        f"only the dev device files in the image: {files}",
        files == ["dev_device.yaml", "physics_dev_device.yaml"],
    )
    names = [arg for pattern in SECRETS for arg in ("-o", "-name", pattern)][1:]
    found = docker(
        "run", "--rm", "--user", "0", "--entrypoint", "find", IMAGE, "/", "-xdev", *names
    ).split()
    # Notebooks are secret (the reference notebooks), except the participants' public example
    check("no secret file anywhere in the image", found == ["/app/client/rabi_sweep.ipynb"])
    # a COPY that brought in the docs, the tests or the notes would show up here, whatever their names
    app = docker("run", "--rm", "--entrypoint", "find", IMAGE, "/app", "-type", "f").split()
    extra = [
        f for f in app if f not in APP_FILES and not f.startswith(("/app/src/", "/app/build/"))
    ]
    check(
        f"nothing else in /app ({len(app)} files){f': {extra[:5]}' if extra else ''}", extra == []
    )
    uid = docker("run", "--rm", "--entrypoint", "id", IMAGE, "-u").strip()
    check(f"runs as a normal user (uid {uid})", uid != "0")

    start()
    client = (ROOT / "client" / "qhack_client.py").read_bytes()
    check("serves the client", http("/client/qhack_client.py") == client)
    notebook = (ROOT / "client" / "rabi_sweep.ipynb").read_bytes()
    check("serves the example notebook", http("/client/rabi_sweep.ipynb") == notebook)
    handout = (ROOT / "docs" / "participant_handout.md").read_bytes()
    check("serves the handout", http("/client/participant_handout.md") == handout)
    page = http("/handout").decode()
    check(
        "serves the handout as a web page",
        'id="1-quickstart-your-first-experiment-in-10-minutes"' in page and "<pre>" in page,
    )
    check("serves /llms.txt", b"/client/participant_handout.md" in http("/llms.txt"))
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=60) as r:
        check(
            "asks search engines not to list the site",
            r.headers["X-Robots-Tag"] == "noindex, nofollow",
        )
    key = cli("create-team", "smoke").split("(shown only once): ")[1].strip()
    f0 = http("/device", key=key)["approx_frequencies_ghz"][0]
    pulse = {"op": "pulse", "qubit": 0, "amplitude": 0.3, "frequency_ghz": f0, "duration_ns": 40}
    t = time.perf_counter()
    run = http("/experiments", {"operations": [pulse], "measure": [0, 1], "shots": 500}, key)
    ms = 1000 * (time.perf_counter() - t)
    check(
        f"runs the physics with the mounted device file ({ms:.0f} ms)",
        run["result"]["qubits"] == [0, 1],
    )
    count = (  # the needle is split so that this command's own line doesn't count
        "import glob; print(sum(b'spawn' + b'_main' in open(p, 'rb').read()"
        " for p in glob.glob('/proc/[0-9]*/cmdline')))"
    )
    workers = docker("exec", NAME, "python", "-c", count).strip()
    check(f"the simulations run in SIM_WORKERS processes ({workers})", workers == "2")
    score = http("/submissions/task", {"task_id": "ghz5", "operations": [pulse]}, key)
    check(f"scores a task (F' = {score['score']:.3f})", 0 <= score["score"] <= 1)
    stats = http("/stats")
    check(
        f"counts the event ({stats['experiments']} experiment, {stats['task_attempts']} task attempt)",
        stats["teams"] >= 1 and stats["experiments"] >= 1 and stats["task_attempts"] >= 1,
    )
    before = http("/status", key=key)

    docker("restart", NAME)
    wait_up()
    check("Q survives a restart", http("/status", key=key) == before)
    check("results survive a restart", http("/experiments/1/result", key=key) == run["result"])

    t = time.monotonic()
    docker("stop", NAME)
    stop_s = time.monotonic() - t
    check(f"stops cleanly on SIGTERM ({stop_s:.1f} s)", stop_s < 8)
    docker("rm", NAME)
    start()
    check("Q survives a new container on the same volume", http("/status", key=key) == before)

    # deploy/README.md, "Backups" and "Restore": back up, copy it off the server, lose data, restore it read-only
    check("backup", "backed up" in cli("backup", "/data/backups/smoke.db"))
    saved = Path(OFF_HOST) / "qhack-smoke.db"
    docker("cp", f"{NAME}:/data/backups/smoke.db", str(saved))
    http("/experiments", {"operations": [pulse], "measure": [0], "shots": 100}, key)
    check("a later query changes Q", http("/status", key=key) != before)
    docker("stop", NAME)
    docker(
        "run", "--rm", "-v", f"{VOLUME}:/data",
        "--mount", f"type=bind,source={saved},target=/restore/qhack.db,readonly",
        IMAGE, "python", "-m", "qhack.platform.cli", "restore", "/restore/qhack.db",
    )  # fmt: skip
    docker("start", NAME)
    wait_up()
    check("restore from a read-only copy brings Q back", http("/status", key=key) == before)

    # A crash in the middle of a simulation (killed, out of memory): the query is refunded when the server starts
    q = http("/status", key=key)
    n = q["queries"] + 1
    # Two 1000 ns pulses: a few seconds of simulation, then the padding keeps the query running until its time bound
    long = {"operations": [dict(pulse, duration_ns=1000)] * 2, "measure": [0], "shots": 100}
    seconds = http("/experiments/quote", long, key)["seconds"]
    check(f"the quote gives an experiment's time bound ({seconds} s)", 5 < seconds <= 120)
    threading.Thread(target=lost, args=("/experiments", long, key), daemon=True).start()

    def record():
        return next((r for r in http("/experiments", key=key) if r["query_number"] == n), None)

    wait_for(lambda: record() is not None)  # charged, and running
    docker("kill", NAME)
    docker("start", NAME)
    wait_up()
    cut = record()
    check(
        f"a query cut off by a crash is refunded at the restart ({cut['status']}: {cut['error']})",
        cut["status"] == "error"
        and cut["error"].startswith("interrupted")
        and http("/status", key=key)["query_cost_total"] == q["query_cost_total"],
    )
    check("every team's Q matches its query log (cli audit)", cli("audit").startswith("ok"))

    # deploy/README.md §9, Sunday: the reports out of the container, the bonuses in, the final ranking out
    estimate = {
        "q0.freq_ghz": {"value": 1.0, "uncertainty": 0.5}
    }  # a placeholder, not a real value
    http("/submissions/discovery", {"estimates": estimate}, key)
    cli("export-reports", "/data/final/reports.json", "--bonus-template", "/data/final/bonus.json")
    final = Path(OFF_HOST) / "final"
    docker("cp", f"{NAME}:/data/final", str(final))
    reports = json.loads((final / "reports.json").read_text(encoding="utf-8"))
    check(
        "exports the discovery reports",
        reports["smoke"]["report"]["estimates"] == estimate,
    )
    (final / "bonus.json").write_text(json.dumps({"smoke": 12.5}), encoding="utf-8")
    docker("cp", str(final / "bonus.json"), f"{NAME}:/data/final/bonus.json")
    cli("final-ranking", "--bonus", "/data/final/bonus.json", "--csv", "/data/final/ranking.csv")
    docker("cp", f"{NAME}:/data/final/ranking.csv", str(final / "ranking.csv"))
    row = (final / "ranking.csv").read_text(encoding="utf-8").splitlines()[1].split(",")
    final_score, live = float(row[2]), float(row[3])
    check(
        f"final ranking: live + the bonus given ({live:.2f} + 12.50 = {final_score:.2f})",
        row[1] == "smoke" and abs(final_score - live - 12.5) < 1e-6,
    )


if __name__ == "__main__":
    try:
        main()
    finally:
        for cleanup in (["rm", "-f", NAME], ["volume", "rm", VOLUME]):
            subprocess.run(["docker", *cleanup], capture_output=True, check=False)
        shutil.rmtree(OFF_HOST, ignore_errors=True)
    print("smoke test passed")
