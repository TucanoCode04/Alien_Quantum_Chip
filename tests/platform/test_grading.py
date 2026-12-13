"""The discovery grader: each team's last report → its law bonus (spec §7.3).

The key here is made up (the grader only compares claims with it; the real one is Davide's, N5). The true estimates
and coupled pairs come from the physics dev device, as they will from the challenge device.
"""

import copy
import json

import numpy as np
import pytest
import yaml

from qhack.contracts import Estimate
from qhack.physics import simulator as physics
from qhack.platform import cli, grading
from qhack.platform.discovery import EFFECT_TYPES
from qhack.platform.settings import REPO_ROOT
from qhack.platform.state import load_device

from .conftest import A, B, run

DEVICE = load_device(REPO_ROOT / "device_configs" / "physics_dev_device.yaml")
MAX = 50.0
KEY = {
    "effects": [
        {
            "name": "a shift on (1, 2)",
            "type": "frequency_shift",
            "qubits": [1, 2],
            "points": 2,
            "parameters": {"shift_mhz": {"value": 40.0, "tolerance": 2.0, "aliases": ["chi"]}},
            "note": "one qubit's line moves when the other is excited",
        },
        {"name": "decay on 3", "type": ["extra_decay", "dephasing"], "qubits": [3]},
        {
            "name": "readout on 4",
            "type": "readout",
            "qubits": [4],
            "parameters": {"lifetime_us": {"value": 4.0, "tolerance": 0.5}},
        },
        {"name": "a minor one", "type": "crosstalk", "qubits": [0, 1], "points": 0},
    ],
}


@pytest.fixture(autouse=True)
def fresh_parameters(monkeypatch):
    """device_params caches by id(device) (MESSAGES.md §1.0): each test starts empty."""
    monkeypatch.setattr(physics, "_params_cache", {})


@pytest.fixture
def key(tmp_path):
    path = tmp_path / "key.yaml"
    path.write_text(yaml.safe_dump(KEY), encoding="utf-8")
    return grading.load_key(path, DEVICE.public.n_qubits)


def perfect() -> dict:
    """Every true estimate with the reference error bar, every coupled pair, every effect of the key."""
    estimates = {
        name: {"value": true, "uncertainty": ref}
        for name, (true, ref) in grading.truths(DEVICE).items()
    }
    pairs = [list(p) for p in physics.device_params(DEVICE).cz_pairs]
    effects = [
        {
            "qubits": [2, 1],
            "type": "frequency_shift",
            "condition": "when the other is excited",
            "parameters": {"chi_mhz": {"value": 40.0, "uncertainty": 2.0}},
        },
        {"qubits": [3], "type": "dephasing"},
        {
            "qubits": [4],
            "type": "readout",
            "parameters": {"lifetime_us": {"value": 4.0, "uncertainty": 0.5}},
        },
    ]
    return {"estimates": estimates, "claims": {"coupled_pairs": pairs, "effects": effects}}


def grade(report, key):
    return grading.grade_report("team", report, DEVICE, key, MAX)


def test_estimate_score_keeps_the_handouts_promises():
    s = grading.estimate_score
    assert s(10.0, 1.0, 10.0, 1.0) == 1  # right, with the reference error bar
    assert s(10.0, 0.1, 10.0, 1.0) == 1  # sharper than the reference: no more than full
    assert s(13.0, 0.1, 10.0, 1.0) == -1  # wrong with a tiny error bar: costs the most
    assert s(13.0, 3.0, 10.0, 1.0) > 0  # the same value with an honest error bar earns a little
    assert 0 < s(10.0, 100.0, 10.0, 1.0) <= 0.01  # a huge error bar earns little
    assert s(float("nan"), 1.0, 10.0, 1.0) == 0


def test_the_true_estimates_are_what_the_calibration_reports_find():
    truths = grading.truths(DEVICE)
    assert set(truths) == {f"q{k}.{f}" for k in range(5) for f in ("freq_ghz", "t1_us", "t2_us")}
    sim = physics.PhysicsSimulator()
    for name in DEVICE.public.calibration_parameters:
        values = [
            sim.calibration_report(DEVICE, name, np.random.default_rng(seed)).value
            for seed in range(200)
        ]
        true, ref = truths[name]
        assert abs(np.mean(values) - true) < 4 * ref / np.sqrt(200)


def test_a_perfect_report_earns_the_whole_bonus(key):
    g = grade(perfect(), key)
    assert (g.estimates, g.pairs, g.effects) == (1, 1, 1)
    assert g.bonus == MAX


def test_no_report_or_an_empty_one_earns_nothing(key):
    assert grade(None, key).bonus == 0
    g = grade({}, key)
    assert (g.estimates, g.pairs, g.effects, g.bonus) == (0, 0, 0, 0)


def test_every_claim_the_key_doesnt_know_costs(key):
    base = grade(perfect(), key).effects
    for extra, costs in (
        ({"qubits": [1], "type": "leakage"}, True),  # nothing like it in the key
        ({"qubits": [3], "type": "frequency_shift"}, True),  # a real effect's qubit, the wrong type
        (
            {"qubits": [0, 1], "type": "crosstalk"},
            False,
        ),  # real but minor (0 points): neither earns nor costs
    ):
        report = perfect()
        report["claims"]["effects"].append(extra)
        assert (grade(report, key).effects < base) is costs


def test_claiming_everything_doesnt_pay(key):
    """30 claims and no knowledge: every type but `other` on every qubit."""
    spray = [{"qubits": [q], "type": t} for t in EFFECT_TYPES if t != "other" for q in range(5)]
    g = grade({"claims": {"effects": spray}}, key)
    assert g.effects == -1 and g.bonus == 0


def test_half_the_qubits_find_half_the_effect(key):
    report = perfect()
    report["claims"]["effects"][0]["qubits"] = [1]
    g = grade(report, key)
    points = sum(e.get("points", 1) for e in KEY["effects"])
    # found with overlap 0.5: 0.6 × 0.5 + 0.4 × its parameter, instead of 1, on 2 of the 4 points
    assert g.effects == pytest.approx(1 - 2 * (1 - (0.6 * 0.5 + 0.4)) / points)


def test_a_parameter_is_matched_by_its_kind_of_unit_and_converted(key):
    report = perfect()
    report["claims"]["effects"][0]["parameters"] = {
        "chi_khz": {"value": 40_000.0, "uncertainty": 2_000.0}
    }
    assert grade(report, key).effects == 1  # kHz → MHz
    report["claims"]["effects"][0]["parameters"] = {"time_us": {"value": 40.0, "uncertainty": 2.0}}
    assert grade(report, key).effects < 1  # a time can't answer a frequency


def test_a_parameter_is_compared_only_with_a_word_in_common():
    """Third blind test: by the unit alone, a correct period was compared with a decay time and lost a parameter."""
    effect = grading.KeyEffect(
        name="made up",
        type="other",
        qubits=[0],
        parameters={
            "line_freq_ghz": {"value": 5.0, "tolerance": 0.01},
            "width_mhz": {"value": 2.0, "tolerance": 0.5, "aliases": ["linewidth"]},
            "decay_us": {"value": 3.0, "tolerance": 0.3},
        },
    )
    given = {
        "linewidth_mhz": Estimate(
            value=2.0, uncertainty=0.5
        ),  # right, and an alias says what it is
        "period_ns": Estimate(value=120.0, uncertainty=5.0),  # a time, but not the decay
    }
    scores, lines = grading.grade_parameters(effect, given)
    assert scores == [
        0.0,
        pytest.approx(1.0),
        0.0,
    ]  # never the width against the line, the period against the decay
    assert lines[0] == "line_freq_ghz: none given (0)" and "period_ns" in lines[-1]
    # among several, the most words in common, whatever their order
    given = {
        "freq_offset_ghz": Estimate(value=9.0, uncertainty=0.01),
        "line_freq_ghz": Estimate(value=5.0, uncertainty=0.01),
    }
    assert grading.grade_parameters(effect, given)[0] == [pytest.approx(1.0), 0.0, 0.0]


def test_wrong_pairs_cost(key):
    report = perfect()
    true_pairs = {tuple(sorted(p)) for p in report["claims"]["coupled_pairs"]}
    wrong = next([a, b] for a in range(5) for b in range(a + 1, 5) if (a, b) not in true_pairs)
    report["claims"]["coupled_pairs"].append(wrong)
    assert grade(report, key).pairs == pytest.approx(1 - 1 / len(true_pairs))


def test_the_bonus_is_never_negative(key):
    report = {
        "estimates": {
            name: {"value": true * 2, "uncertainty": 1e-9}
            for name, (true, _) in grading.truths(DEVICE).items()
        },
        "claims": {
            "effects": [{"qubits": [0], "type": t} for t in ("crosstalk", "dephasing", "readout")]
        },
    }
    g = grade(report, key)
    assert g.estimates == -1 and g.effects < 0 and g.bonus == 0


def test_a_malformed_report_is_graded_zero(key):
    g = grade({"claims": {"note": "sent before the server checked the format"}}, key)
    assert g.bonus == 0 and "Malformed" in g.lines[0]


@pytest.mark.parametrize(
    ("change", "says"),
    [
        (lambda k: k["effects"][1].update(type="magic"), "types must be among"),
        (
            lambda k: k["effects"][0]["parameters"].update(shift={"value": 1, "tolerance": 1}),
            "unit",
        ),
        (lambda k: k["effects"][1].update(qubits=[9]), "outside"),
        (lambda k: [e.update(points=0) for e in k["effects"]], "points above 0"),
        (lambda k: k.update(clean_qubits=[1]), "clean_qubits"),  # an older format: refused, by name
    ],
)
def test_the_key_is_checked(tmp_path, change, says):
    bad = copy.deepcopy(KEY)
    change(bad)
    path = tmp_path / "key.yaml"
    path.write_text(yaml.safe_dump(bad), encoding="utf-8")
    with pytest.raises(ValueError, match=says):
        grading.load_key(path, 5)


def test_grade_reports_then_the_final_ranking(server, capsys, tmp_path):
    """deploy/README.md §9: export the reports, grade them, rank."""
    report = perfect()
    assert server.post("/submissions/discovery", json=report, headers=A).status_code == 200
    assert server.post("/submissions/discovery", json={}, headers=B).status_code == 200
    reports, bonus, review, key = (
        tmp_path / n for n in ("reports.json", "bonus.json", "review.md", "key.yaml")
    )
    key.write_text(yaml.safe_dump(KEY), encoding="utf-8")
    run(capsys, "export-reports", reports)
    out = run(
        capsys, "grade-reports", reports, "--device", REPO_ROOT / "device_configs" / "physics_dev_device.yaml",
        "--key", key, "--bonus", bonus, "--review", review,
    )  # fmt: skip
    # the default largest bonus: 35 % of the tasks' points (spec §7.3), ghz5's 250 here
    assert json.loads(bonus.read_text(encoding="utf-8")) == {"alpha": 87.5, "beta": 0.0}
    assert "alpha: 87.50" in out and "secret" in out
    text = review.read_text(encoding="utf-8")
    assert (
        text.startswith("# Discovery reports")
        and "SECRET" in text
        and "## beta: bonus 0.00" in text
    )
    ranking = run(capsys, "final-ranking", "--bonus", bonus)
    assert "alpha" in ranking and "87.50" in ranking


def test_the_largest_bonus_counts_every_task():
    """35 % of every task's points: with ghz5 and w5 at 250 each (as on the challenge device since 10 Dec), 175."""
    two_tasks = load_device(REPO_ROOT / "device_configs" / "dev_device.yaml")
    assert [t.points for t in two_tasks.public.tasks] == [250, 250]
    assert grading.default_max_bonus(two_tasks) == pytest.approx(175.0)


def test_a_wrong_key_stops_the_command_with_its_reason(tmp_path):
    reports, key = tmp_path / "reports.json", tmp_path / "key.yaml"
    reports.write_text("{}", encoding="utf-8")
    device = REPO_ROOT / "device_configs" / "physics_dev_device.yaml"
    for text, says in (("effects: [", "not valid YAML"), ("effects: []", "effects")):
        key.write_text(text, encoding="utf-8")
        argv = [reports, "--device", device, "--key", key, "--bonus", tmp_path / "b.json"]
        with pytest.raises(SystemExit, match=f"(?s)nothing graded: .*{says}"):
            cli.main(["grade-reports", *map(str, argv), "--review", str(tmp_path / "r.md")])
    assert not (tmp_path / "b.json").exists()
