"""What participants get: the client download, the handout's examples, and no hints anywhere."""

import json
import re
import shlex
import warnings

import matplotlib
import pytest
import yaml
from pydantic import TypeAdapter
from qhack_client import Device, QHackError, pulse
from sqlalchemy import update

from qhack.contracts import DiscoveryReport, Experiment, Operation
from qhack.platform import pricing
from qhack.platform.db import Team
from qhack.platform.scoring import efficiency
from qhack.platform.settings import REPO_ROOT, Settings
from qhack.platform.timing import TimeBounds

from ..platform.conftest import A, make_client
from .conftest import CLIENT_DIR

HANDOUT = (REPO_ROOT / "docs" / "participant_handout.md").read_text(encoding="utf-8")

# Words that would give away (or hint at) the hidden laws: spec §5 and §8.4. Never in public text.
HINTS = re.compile(
    r"\b(blockade|rydberg|memory|mirror|twin|two-level|tls|herring|markovian|non-markovian"
    r"|drive history|hidden mode|do-not-leak|secret_marker)\b",
    re.IGNORECASE,
)


def blocks(markdown: str, language: str) -> list[str]:
    return re.findall(rf"```{language}\n(.*?)```", markdown, flags=re.DOTALL)


def test_the_server_serves_the_client(tmp_path):
    c = make_client(tmp_path)
    for name in ("qhack_client.py", "rabi_sweep.py"):
        r = c.get(f"/client/{name}")
        assert r.status_code == 200 and r.content == (CLIENT_DIR / name).read_bytes()
        assert r.headers["content-type"].startswith("text/plain")
    r = c.get("/client/rabi_sweep.ipynb")
    assert r.status_code == 200 and r.content == (CLIENT_DIR / "rabi_sweep.ipynb").read_bytes()
    assert r.headers["content-type"] == "application/x-ipynb+json"
    assert r.headers["content-disposition"].startswith("attachment")  # a browser saves it
    for name in ("README.md", "settings.py", "..%2Fpyproject.toml", "%2e%2e"):
        assert c.get(f"/client/{name}").status_code == 404
    (tmp_path / "other").mkdir()
    empty = make_client(tmp_path / "other", client_dir=tmp_path / "nothing-here")
    assert empty.get("/client/qhack_client.py").status_code == 404


def test_the_server_serves_the_handout(tmp_path):
    c = make_client(tmp_path)
    r = c.get("/client/participant_handout.md")
    assert r.status_code == 200 and r.text.replace("\r\n", "\n") == HANDOUT
    assert r.headers["content-type"].startswith("text/markdown")
    (tmp_path / "other").mkdir()
    empty = make_client(tmp_path / "other", handout_path=tmp_path / "nothing-here.md")
    assert empty.get("/client/participant_handout.md").status_code == 404


def test_handout_python_examples_run_in_order(server, tmp_path, monkeypatch):
    """Every ```python block, in order. Blocks that can't run here (placeholder values, another service such as
    Lagrange) are tagged ```py instead."""
    monkeypatch.setenv("QHACK_URL", server.url)
    monkeypatch.setenv("QHACK_API_KEY", "key-alpha")
    monkeypatch.chdir(tmp_path)
    matplotlib.use("Agg")  # plt.show() must never open a window here
    namespace = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # "FigureCanvasAgg is non-interactive"
        for k, code in enumerate(blocks(HANDOUT, "python")):
            # our own handout's examples, run on purpose: that is the point of this test
            exec(compile(code, f"handout python block {k + 1}", "exec"), namespace)  # noqa: S102
    namespace["plt"].close("all")
    # what the handout's comments promise
    assert namespace["ack"] == {"status": "received", "n_estimates": 1, "n_claims": 1}
    assert namespace["res"].qubits == [1, 2] and namespace["res"].shots == 500
    assert (namespace["again"].iq == namespace["res"].iq).all()
    assert namespace["dev"].status()["query_cost_total"] > 0


NOTEBOOK = json.loads((CLIENT_DIR / "rabi_sweep.ipynb").read_text(encoding="utf-8"))
NOTEBOOK_CELLS = [c for c in NOTEBOOK["cells"] if c["cell_type"] == "code"]


def run_notebook(server, key: str, tmp_path, monkeypatch) -> dict:
    """The example notebook's code cells in order, as the team with this key: their variables at the end."""
    monkeypatch.setenv("QHACK_URL", server.url)
    monkeypatch.setenv("QHACK_API_KEY", key)
    monkeypatch.chdir(tmp_path)
    matplotlib.use("Agg")  # plt.show() must never open a window here
    namespace = {}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # "FigureCanvasAgg is non-interactive"
            for k, cell in enumerate(NOTEBOOK_CELLS):
                # our own example notebook, run on purpose: that is the point of these tests
                exec(compile("".join(cell["source"]), f"notebook cell {k + 1}", "exec"), namespace)  # noqa: S102
    finally:
        if "plt" in namespace:
            namespace["plt"].close("all")
    return namespace


def test_the_example_notebook_runs_in_order(server, tmp_path, monkeypatch):
    assert NOTEBOOK["nbformat"] == 4
    assert all(
        c["outputs"] == [] and c["execution_count"] is None for c in NOTEBOOK_CELLS
    )  # saved clean
    namespace = run_notebook(server, "key-alpha", tmp_path, monkeypatch)
    dev = namespace["dev"]
    assert namespace["iq"].shape == (21, 200)
    assert [h["kind"] for h in dev.history()] == ["experiment"] * 21
    assert dev.status()["query_cost_total"] == pytest.approx(
        namespace["estimate"]
    )  # the quote was right


def test_the_example_notebook_keeps_the_points_it_got(server, tmp_path, monkeypatch, capsys):
    """The cap stops the sweep after 2 of 21 points: the notebook goes on with those. When even the first point is
    refused, the notebook shows the server's answer itself."""
    one_point = Device(server.url, "key-alpha", verbose=False).quote(
        [pulse(0, 0.0, 5.1, 40.0)], [0], 200
    )
    with server.app.state.sessionmaker() as s:
        s.execute(update(Team).where(Team.name == "alpha").values(query_cost_cap=2.5 * one_point))
        s.execute(update(Team).where(Team.name == "beta").values(query_cost_cap=0.5 * one_point))
        s.commit()
    namespace = run_notebook(server, "key-alpha", tmp_path, monkeypatch)
    assert namespace["iq"].shape == (2, 200) and len(namespace["amps"]) == 2
    out = capsys.readouterr().out
    assert "goes past your cap" in out and "stopped after 2 of 21 points" in out
    assert "on the 2 points answered" in out
    with pytest.raises(QHackError) as e:
        run_notebook(server, "key-beta", tmp_path, monkeypatch)
    assert type(e.value) is QHackError and 400 <= e.value.status < 500


def filled(text: str) -> str:
    """The handout writes the qubits of a pair as letters (an example never shows a pair of the real chip). The
    contracts check only the structure (any labels >= 0): labels that no chip of ours has keep this file free of
    real qubits and pairs too."""
    return text.replace("[a, b]", "[7, 9]").replace('"qubit": a,', '"qubit": 7,')


def test_handout_json_examples_are_valid():
    shapes = {"operations": Experiment, "estimates": DiscoveryReport}
    examples = blocks(HANDOUT, "json")
    assert len(examples) == 2
    for text in examples:
        data = json.loads(filled(text))
        (model,) = [m for key, m in shapes.items() if key in data]
        model.model_validate(data)
    inline_ops = re.findall(r"`(\{\"op\": .*?\})`", HANDOUT)
    assert len(inline_ops) == 4  # the operations table
    for text in inline_ops:
        TypeAdapter(Operation).validate_python(json.loads(filled(text)))


def test_handout_curl_examples_work(tmp_path):
    c = make_client(tmp_path)
    calls = []
    for block in blocks(HANDOUT, "bash"):
        for line in block.replace("\\\n", " ").splitlines():
            if line.strip().startswith("curl"):
                calls.append(shlex.split(line))
    assert len(calls) == 7
    for argv in calls:
        url = next(a for a in argv if a.startswith(("$QHACK_URL/", "https://")))
        path = "/" + url.split("/", 3)[-1] if url.startswith("https") else url[len("$QHACK_URL") :]
        body = argv[argv.index("-d") + 1] if "-d" in argv else None
        method = argv[argv.index("-X") + 1] if "-X" in argv else ("POST" if body else "GET")
        headers = {}
        for k, a in enumerate(argv):
            if a == "-H":
                name, value = argv[k + 1].split(": ", 1)
                headers[name] = value.replace("$QHACK_API_KEY", A["X-API-Key"])
        r = c.request(method, path, headers=headers, content=body)
        assert r.status_code == 200, (argv, r.text)


def test_handout_numbers_follow_the_server(tmp_path, monkeypatch):
    """The handout's prices and examples, recomputed: when pricing or a default changes, so must the handout."""
    p = make_client(tmp_path).get("/pricing").json()
    formula = (
        f"max(shots / {p['reference_shots']}, {p['min_shot_factor']}) × (1 + T / {p['t0_ns']:g} ns)"
        f" × (1 + {p['extra_qubit']} × (measured qubits − 1))"
    )
    assert formula in HANDOUT
    assert f"{p['idle_weight']} × (idle durations)" in HANDOUT
    assert f"| Calibration report | {p['calibration_report_cost']:g} |" in HANDOUT
    assert f"| Task attempt | {p['task_submission_cost']:g} |" in HANDOUT

    def cost(ops, measure, shots):
        exp = {"operations": ops, "measure": measure, "shots": shots}
        return pricing.experiment_cost(Experiment.model_validate(exp), nominal_cz_ns=200)

    pulse = {"op": "pulse", "qubit": 0, "amplitude": 0.2, "frequency_ghz": 5.0, "duration_ns": 40}
    assert cost([pulse], [0], 500) == 1.04 and "1 × 1.04 × 1 = 1.04" in HANDOUT
    five_us = [pulse | {"duration_ns": 1000}] * 5
    assert cost(five_us, [0, 1, 2, 3, 4], 2000) == 48 and "4 × 6 × 2 = 48" in HANDOUT
    wait = [{"op": "idle", "duration_ns": 100_000}]
    assert cost(wait, [0], 500) == 3 and "multiplies the cost by 3" in HANDOUT
    assert cost([], [0], 1) == cost([], [0], 100) < cost([], [0], 101)  # "below 100 shots"

    monkeypatch.delenv("Q0", raising=False)
    monkeypatch.delenv("QUERY_COST_CAP", raising=False)
    defaults = Settings.from_env()
    q0, cap = defaults.q0, defaults.query_cost_cap
    assert f"Q0 = {q0:g}" in HANDOUT
    assert f"Q = {q0 / 2:g} and one at Q = {2 * q0:g}" in HANDOUT
    assert f"efficiencies {efficiency(q0 / 2, q0):.2f} and {efficiency(2 * q0, q0):.2f}" in HANDOUT
    assert f"(currently {cap:g})" in HANDOUT
    longest = TimeBounds().max  # the handout's "120 s", twice
    assert f"would\ntake more than {longest:g} s" in HANDOUT
    assert f"whose time is above {longest:g} s is refused" in HANDOUT
    assert f"Q = {cap:g} your efficiency is already {efficiency(cap, q0):.2f}" in HANDOUT


def test_the_handout_has_the_event_chips_points_and_law_bonus():
    """The task table (§2.6) and the largest law bonus (§4.3) as the server and the grader take them from the challenge
    device: a change of its points must change the handout too."""
    from qhack.platform import grading

    device = REPO_ROOT / "device_configs" / "challenge_device.yaml"
    tasks = yaml.safe_load(device.read_text(encoding="utf-8"))["public"]["tasks"]
    for t in tasks:
        row = rf"^\| `{t['id']}` \|.*\| {t['points']:g} \|$"
        assert re.search(row, HANDOUT, re.MULTILINE), t["id"]
    total = sum(t["points"] for t in tasks)
    bonus, percent = grading.BONUS_FRACTION * total, 100 * grading.BONUS_FRACTION
    one_line = " ".join(HANDOUT.split())  # wherever the lines break
    assert f"up to {bonus:g} points ({percent:g} % of the {total:g} task points)" in one_line


def test_participant_material_has_no_hints(tmp_path):
    texts = {"handout": HANDOUT, "client README": (CLIENT_DIR / "README.md").read_text("utf-8")}
    for name in ("qhack_client.py", "rabi_sweep.py", "rabi_sweep.ipynb"):
        texts[name] = (CLIENT_DIR / name).read_text(encoding="utf-8")
    c = make_client(tmp_path)
    pages = ("/", "/docs", "/handout", "/llms.txt", "/stats", "/openapi.json")
    styles = ("alien.css", "alien-docs.css", "handout.css", "handout.html", "landing.html")
    for path in (*pages, *(f"/static/{name}" for name in styles)):
        texts[path] = c.get(path).text
    for config in sorted((REPO_ROOT / "device_configs").glob("*.yaml")):  # incl. the real device
        public = yaml.safe_load(config.read_text(encoding="utf-8"))["public"]
        texts[f"{config.name} (public part)"] = json.dumps(public)
    found = {name: sorted(set(HINTS.findall(text))) for name, text in texts.items()}
    assert {name: words for name, words in found.items() if words} == {}


def test_the_landing_page_links_the_client(tmp_path):
    page = make_client(tmp_path).get("/").text
    assert 'href="/client/qhack_client.py"' in page and 'href="/client/rabi_sweep.ipynb"' in page
