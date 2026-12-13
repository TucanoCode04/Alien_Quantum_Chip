"""The discovery report's format is checked when a team sends it (handout §5): structurally, from public facts only."""

import copy

import pytest
from sqlalchemy import func, select

from qhack.contracts import DiscoveryReport
from qhack.platform import ranking
from qhack.platform.db import DiscoveryReportRow
from qhack.platform.discovery import ReportFormatError, check_report

from .conftest import A, B

GOOD = {
    "estimates": {
        "q0.t1_us": {"value": 40.0, "uncertainty": 3.0},
        "q4.freq_ghz": {"value": 5.1, "uncertainty": 0.001},
    },
    "claims": {
        "coupled_pairs": [[0, 3], [1, 2]],
        "effects": [
            {
                "qubits": [1],
                "type": "other",
                "condition": "when it shows up (free text)",
                "description": "what we observe",
                "parameters": {"some_rate_mhz": {"value": 1.0, "uncertainty": 0.2}},
                "evidence": [12, 57],
            }
        ],
    },
}


def changed(change) -> dict:
    report = copy.deepcopy(GOOD)
    change(report)
    return report


def test_a_good_report_is_received(client):
    r = client.post("/submissions/discovery", json=GOOD, headers=A)
    assert r.status_code == 200
    # n_claims: the coupled pairs and the effects
    assert r.json() == {"status": "received", "n_estimates": 2, "n_claims": 3}


def test_an_empty_report_is_received(client):
    r = client.post("/submissions/discovery", json={}, headers=A)
    assert r.json() == {"status": "received", "n_estimates": 0, "n_claims": 0}


def effect(**fields):
    return lambda r: r["claims"]["effects"][0].update(fields)


BAD = [
    (lambda r: r["claims"].update(note="x"), "claims.note", "Extra inputs"),
    (lambda r: r["claims"]["coupled_pairs"].append([2, 2]), "claims.coupled_pairs.2", "twice"),
    (
        lambda r: r["claims"]["coupled_pairs"].append([0, 5]),
        "claims.coupled_pairs.2",
        "qubit 5 does not exist",
    ),
    (
        lambda r: r["claims"]["coupled_pairs"].append([0, 1, 2]),
        "claims.coupled_pairs.2",
        "at most 2",
    ),
    (effect(type="magic"), "claims.effects.0.type", "crosstalk"),
    (effect(qubits=[]), "claims.effects.0.qubits", "at least 1"),
    (effect(qubits=[7]), "claims.effects.0.qubits", "qubit 7 does not exist"),
    (effect(colour="red"), "claims.effects.0.colour", "Extra inputs"),
    (effect(evidence=[0]), "claims.effects.0.evidence", "start at 1"),
    (
        effect(parameters={"": {"value": 1, "uncertainty": 1}}),
        "claims.effects.0.parameters.",
        "1 to 60",
    ),
    (
        effect(parameters={"x": {"value": 1, "uncertainty": 0}}),
        "claims.effects.0.parameters.x.uncertainty",
        "",
    ),
    (effect(description="x" * 2001), "claims.effects.0.description", "at most 2000"),
    (
        lambda r: r["claims"].update(effects=r["claims"]["effects"] * 31),
        "claims.effects",
        "at most 30",
    ),
    (
        lambda r: r["estimates"].update({"q9.t1_us": GOOD["estimates"]["q0.t1_us"]}),
        "estimates.q9.t1_us",
        "q<k>",
    ),
    (
        lambda r: r["estimates"].update({"q0.t1": GOOD["estimates"]["q0.t1_us"]}),
        "estimates.q0.t1",
        "unknown name",
    ),
]


@pytest.mark.parametrize(("change", "where", "says"), BAD)
def test_a_malformed_report_is_refused_and_the_last_one_stays(client, change, where, says):
    assert client.post("/submissions/discovery", json=GOOD, headers=A).status_code == 200
    r = client.post("/submissions/discovery", json=changed(change), headers=A)
    assert r.status_code == 422
    errors = r.json()["detail"]
    found = [e for e in errors if ".".join(map(str, e["loc"][1:])) == where]
    assert found and says in found[0]["msg"], errors
    with client.app.state.sessionmaker() as s:
        assert ranking.export_reports(s)["alpha"]["report"] == DiscoveryReport.model_validate(
            GOOD
        ).model_dump(mode="json")


def test_not_a_number_is_refused(client):
    body = '{"estimates": {"q0.t1_us": {"value": NaN, "uncertainty": 1.0}}}'
    r = client.post(
        "/submissions/discovery", content=body, headers=A | {"Content-Type": "application/json"}
    )
    assert r.status_code == 422 and "finite" in r.text


def test_the_check_reads_only_public_facts(client):
    """The same answers without the hidden part of the device: a refusal tells nothing about the chip."""
    device = client.app.state.platform.device
    blind = device.model_copy(update={"hidden": {}})
    for change, _, _ in BAD[:12]:
        rep = DiscoveryReport.model_validate(changed(change))
        with pytest.raises(ReportFormatError) as with_hidden:
            check_report(rep, device)
        with pytest.raises(ReportFormatError) as without:
            check_report(rep, blind)
        assert with_hidden.value.errors == without.value.errors


def test_only_the_latest_report_is_kept(client):
    """Free and up to 600 a minute: a team that kept every report could fill the disk."""
    for k in range(3):
        report = {"estimates": {"q0.t1_us": {"value": 40.0 + k, "uncertainty": 3.0}}}
        assert client.post("/submissions/discovery", json=report, headers=A).status_code == 200
    assert client.post("/submissions/discovery", json={}, headers=B).status_code == 200
    with client.app.state.sessionmaker() as s:
        rows = s.execute(
            select(DiscoveryReportRow.team_id, func.count()).group_by(DiscoveryReportRow.team_id)
        ).all()
        assert sorted(n for _, n in rows) == [1, 1]
        last = ranking.last_reports(s)
    assert last["alpha"][1]["estimates"]["q0.t1_us"]["value"] == 42.0
