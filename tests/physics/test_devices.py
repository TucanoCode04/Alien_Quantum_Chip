"""Design rules for every physics device file in device_configs/ (the dev device and the challenge device).

A device is a design, not just numbers: these rules keep it playable, fast and honest (spec §5, device file
headers). They run on every YAML with a physics `hidden` section, so a new or edited device is checked as soon
as it exists.
"""

import itertools
import math
import pathlib

import numpy as np
import pytest
import yaml

from qhack.physics.engine import ChipState, run_operations
from qhack.physics.params import BaseParams
from qhack.physics.simulator import measured_value

from .test_invariants import assert_density_matrix, random_circuit

ROOT = pathlib.Path(__file__).resolve().parents[2]
FILES = sorted(
    f.name
    for f in (ROOT / "device_configs").glob("*.yaml")
    if "qubits" in (yaml.safe_load(f.read_text(encoding="utf-8")).get("hidden") or {})
)


def load(name: str) -> dict:
    return yaml.safe_load((ROOT / "device_configs" / name).read_text(encoding="utf-8"))


def params(name: str) -> BaseParams:
    return BaseParams.model_validate(load(name)["hidden"])


def neighbours(p: BaseParams) -> dict[int, set[int]]:
    adj = {q: set() for q in range(p.n_qubits)}
    for a, b in p.cz_pairs:
        adj[a].add(b)
        adj[b].add(a)
    return adj


def pi_amp(p, q, T=40.0):
    return 1 / (2 * 0.535335 * T * p.qubits[q].drive_ghz_per_au)


def p1(p, ops, q):
    n = p.n_qubits
    rho = run_operations(p, ops).rho
    r = np.moveaxis(rho.reshape((3,) * (2 * n)), (q, n + q), (0, 1)).reshape(3, 3, 3 ** (n - 1), -1)
    return float(np.real(np.trace(r[1, 1])))


def pulse(p, q, f, amp=None, T=40.0):
    amp = pi_amp(p, q, T) if amp is None else amp
    return {"op": "pulse", "qubit": q, "amplitude": amp, "frequency_ghz": f, "duration_ns": T}


def test_both_devices_are_checked():
    assert "physics_dev_device.yaml" in FILES and "challenge_device.yaml" in FILES


@pytest.mark.parametrize("name", FILES)
def test_no_exchange_transition_is_near_at_flux_0(name):
    """For any blockade spectator in 0/1: else idles leak (real physics, but not a designed effect) and the
    simulator gets ~10× slower."""
    assert ChipState(params(name)).near == []


@pytest.mark.parametrize("name", FILES)
def test_qubits_sharing_a_neighbour_are_far_apart(name):
    """Effects through two couplings (~J²/Δ) are neglected by the engine (Notes §7.1.1): keep such qubits a, c
    ≥ 80 MHz apart, and their exchange-like transitions |11>↔|20>, |11>↔|02> ≥ 20 MHz off resonance, for any
    state (0/1) of the other qubits (blockade shifts)."""
    p = params(name)
    chi = {frozenset((i, j)): c for i, j, c in p.blockade}
    for m, adj in neighbours(p).items():
        for a, c in itertools.combinations(sorted(adj), 2):
            fa, fc = p.qubits[a].f_max_ghz, p.qubits[c].f_max_ghz
            assert abs(fa - fc) > 0.08, (m, a, c)
            others = [q for q in range(p.n_qubits) if q not in (a, c)]
            for bits in itertools.product((0, 1), repeat=len(others)):
                excited = [q for q, x in zip(others, bits, strict=True) if x]

                def f(q, excited=excited):
                    return p.qubits[q].f_max_ghz + sum(
                        chi.get(frozenset((q, e)), 0.0) for e in excited
                    )

                chi_ac = chi.get(frozenset((a, c)), 0.0)  # in |11> only
                for x, y in ((a, c), (c, a)):  # |2_x 0_y> vs |1_x 1_y>
                    assert abs(f(x) + p.qubits[x].alpha_ghz - f(y) - chi_ac) > 0.02, (
                        m,
                        x,
                        y,
                        excited,
                    )


@pytest.mark.parametrize("name", FILES)
def test_readout_clouds_are_separated(name):
    for q, qp in enumerate(params(name).qubits):
        c = np.array(qp.readout.centers)
        for a, b in ((0, 1), (0, 2), (1, 2)):
            assert np.linalg.norm(c[a] - c[b]) / qp.readout.sigma >= 2.5, (q, a, b)


@pytest.mark.parametrize("name", FILES)
def test_public_values(name):
    """Public frequencies only roughly right (spectroscopy is the first job); public CZ = hidden CZ;
    π-pulses (40 ns) reachable with |amplitude| < 1 on every qubit."""
    d = load(name)
    p = BaseParams.model_validate(d["hidden"])
    for q, approx in enumerate(d["public"]["approx_frequencies_ghz"]):
        off = abs(approx - measured_value(p, q, "freq_ghz")[0])
        assert 0.005 < off < 0.040, (q, off)
    assert d["public"]["nominal_cz_duration_ns"] == p.nominal_cz_ns
    assert all(pi_amp(p, q) < 1 for q in range(p.n_qubits))


@pytest.mark.parametrize("name", FILES)
def test_every_designed_effect_is_there_and_one_qubit_is_clean(name):
    """Spec §5: blockade and memory laws, the three anomalies (TLS, leakage, readout decay), a red herring."""
    p = params(name)
    involved = {
        "blockade": {q for a, b, _ in p.blockade for q in (a, b)},
        "memory": {p.memory.host} if p.memory else set(),
        "tls": {q for q, qp in enumerate(p.qubits) if qp.tls is not None},
        "leakage": {q for q, qp in enumerate(p.qubits) if qp.drive_ghz_per_au > 0.12},
        "readout decay": {q for q, qp in enumerate(p.qubits) if qp.readout.decay_us is not None},
    }
    assert all(involved.values()), involved
    cz = {frozenset(pr) for pr in p.cz_pairs}
    assert all(frozenset((a, b)) not in cz for a, b, _ in p.blockade)  # blockade ≠ the CZ layout
    clean = set(range(p.n_qubits)) - set().union(*involved.values())
    assert clean, "no red herring"


@pytest.mark.parametrize("name", FILES)
def test_blockade_misses_and_hits(name):
    """Spec §5.1 on the device itself, both directions of every blockade pair: with the partner in |1>, a selective
    π-pulse at the normal line misses, one at line + χ hits. Selective = long enough for its line width (~1/T) to
    sit well inside χ: T = max(40 ns, 1.6/χ). A small χ (the challenge chip's 20 MHz, 10 Dec) is designed so that a
    40 ns pulse still partly hits: that is the subtlety, not a defect."""
    p = params(name)
    for a, b, chi in p.blockade:
        T = max(40.0, 1.6 / chi)
        for i, j in ((a, b), (b, a)):
            fi, fj = (measured_value(p, q, "freq_ghz")[0] for q in (i, j))
            miss = p1(p, [pulse(p, j, fj), pulse(p, i, fi, T=T)], i)
            hit = p1(p, [pulse(p, j, fj), pulse(p, i, fi + chi, T=T)], i)
            assert miss < 0.05 and hit > 0.9, (i, j, miss, hit)


@pytest.mark.parametrize("name", FILES)
def test_random_circuits_keep_a_density_matrix(name):
    p = params(name)
    for seed in range(2):
        assert_density_matrix(run_operations(p, random_circuit(p, np.random.default_rng(seed))).rho)


def test_the_challenge_device_differs_from_the_dev_device():
    """The dev device ships in the Docker image and teams may have seen it in a demo: nothing structural may
    carry over (SYNC, Filippo 2026-12-08)."""
    dev, ch = params("physics_dev_device.yaml"), params("challenge_device.yaml")

    def roles(p):
        return {
            "cz": {frozenset(pr) for pr in p.cz_pairs},
            "blockade": {frozenset((a, b)) for a, b, _ in p.blockade},
            "memory": p.memory.host,
            "tls": {q for q, qp in enumerate(p.qubits) if qp.tls is not None},
            "leakage": {q for q, qp in enumerate(p.qubits) if qp.drive_ghz_per_au > 0.12},
            "decay": {q for q, qp in enumerate(p.qubits) if qp.readout.decay_us is not None},
        }

    rd, rc = roles(dev), roles(ch)
    for key in rd:
        assert rd[key] != rc[key], key
    for qd, qc in zip(dev.qubits, ch.qubits, strict=True):
        assert not math.isclose(qd.f_max_ghz, qc.f_max_ghz, abs_tol=0.02)
    assert dev.memory.chi_ghz != ch.memory.chi_ghz
    assert {c for *_, c in dev.blockade} != {c for *_, c in ch.blockade}


def test_the_challenge_seed_cannot_be_brute_forced():
    """Security pass of 9 Dec: every noise draw comes from default_rng([seed, team, query]); a 20-bit seed was found
    from two calibration reports in 15 CPU minutes. 128 random bits make that hopeless."""
    seed = load("challenge_device.yaml")["seed"]
    assert isinstance(seed, int) and seed.bit_length() >= 120


@pytest.mark.parametrize("name", FILES)
def test_simulation_work_does_not_depend_on_sitting_on_a_tls(name, monkeypatch):
    """Security pass of 9 Dec: the chunk sizes used to shrink on the defect, so a request there ran ~5× longer,
    inside a zone too narrow for the platform's time bounds to find (stopped and refunded = a free yes/no). The
    engine must do the same work on the defect and 2 MHz beside it (pulse and idle, after pulses everywhere)."""
    from scipy.optimize import brentq

    from qhack.physics import engine

    p = params(name)
    calls = {"n": 0}
    real = engine.ChipState._dissipate

    def counting(self, *args, **kwargs):
        calls["n"] += 1
        return real(self, *args, **kwargs)

    monkeypatch.setattr(engine.ChipState, "_dissipate", counting)
    for q, qp in enumerate(p.qubits):
        if qp.tls is None:
            continue
        work = []
        for f in (qp.tls.f_ghz, qp.tls.f_ghz + 0.002):
            flux = brentq(lambda x, f=f, qp=qp: qp.frequency_ghz(x) - f, 0.0, 0.5)
            ops = [
                pulse(p, k, measured_value(p, k, "freq_ghz")[0], amp=pi_amp(p, k) / 2)
                for k in range(p.n_qubits)
            ]
            ops += [
                {"op": "set_flux", "qubit": q, "flux": flux},
                pulse(p, q, f),
                {"op": "idle", "duration_ns": 500.0},
            ]
            calls["n"] = 0
            run_operations(p, ops)
            work.append(calls["n"])
        assert work[0] == work[1], (q, work)


@pytest.mark.parametrize("name", FILES)
def test_relabelling_permutes_rho_on_every_device(name):
    """Renaming the qubits (every index: blocks, pairs, spectators, memory host, TLS, readout) permutes ρ exactly.
    test_invariants.py does it on the dev device; here on every device file, the challenge one included."""
    from .test_invariants import permute_ops, permute_rho, permuted

    hidden = load(name)["hidden"]
    p = BaseParams.model_validate(hidden)
    rng = np.random.default_rng(77)
    perm = [int(x) for x in rng.permutation(p.n_qubits)]
    ops = random_circuit(p, rng, n_ops=8)
    rho = run_operations(p, ops).rho
    rho2 = run_operations(
        BaseParams.model_validate(permuted(hidden, perm)), permute_ops(ops, perm)
    ).rho
    assert np.abs(permute_rho(rho, perm, p.n_qubits) - rho2).max() < 1e-9


def test_grader_key_matches_the_challenge_device():
    """grader_key.yaml (N5) describes THIS chip: every law and anomaly of the hidden parameters has
    its entry, on the right qubits, with the true values; and the grader ranks an ideal report far above a report
    that claims everything (spammer: 0). Fails if the chip changes and the key isn't updated."""
    from qhack.contracts import DeviceConfig
    from qhack.platform.grading import default_max_bonus, grade_report, load_key

    data = load("challenge_device.yaml")
    device = DeviceConfig.model_validate(data)
    p = BaseParams.model_validate(data["hidden"])
    key = load_key(ROOT / "grader_key.yaml", p.n_qubits)
    by_name = {e.name.split(" ")[0]: e for e in key.effects if e.points > 0}

    (a, b, chi), *more = p.blockade
    assert not more and sorted(by_name["blockade"].qubits) == sorted([a, b])
    assert by_name["blockade"].parameters["shift_mhz"].value == pytest.approx(chi * 1e3)
    m = p.memory
    assert by_name["memory"].qubits == [m.host]
    assert by_name["memory"].parameters["shift_mhz"].value == pytest.approx(m.chi_ghz * 1e3)
    assert by_name["memory"].parameters["decay_us"].value == pytest.approx(m.t1_us)
    (tq,) = [k for k, q in enumerate(p.qubits) if q.tls]
    assert by_name["TLS"].qubits == [tq]
    assert by_name["TLS"].parameters["tls_freq_ghz"].value == pytest.approx(p.qubits[tq].tls.f_ghz)
    (rq,) = [k for k, q in enumerate(p.qubits) if q.readout.decay_us]
    assert by_name["readout"].qubits == [rq]
    assert by_name["readout"].parameters["readout_decay_us"].value == pytest.approx(
        p.qubits[rq].readout.decay_us
    )
    lq = by_name["leakage"].qubits[0]
    assert lq == max(range(p.n_qubits), key=lambda k: p.qubits[k].drive_ghz_per_au)
    assert by_name["leakage"].parameters["anharmonicity_mhz"].value == pytest.approx(
        p.qubits[lq].alpha_ghz * 1e3
    )
    assert by_name["exchange"].parameters["j_mhz"].value == pytest.approx(p.exchange[0][2] * 1e3)

    def claim(t, qs, params):
        return {
            "qubits": qs,
            "type": t,
            "condition": "c",
            "description": "d",
            "evidence": [1],
            "parameters": {k: {"value": v, "uncertainty": u} for k, (v, u) in params.items()},
        }

    def report(effects):
        return {"estimates": {}, "claims": {"coupled_pairs": [], "effects": effects}}

    ideal = [
        claim(e.type[0], e.qubits, {n: (kp.value, kp.tolerance) for n, kp in e.parameters.items()})
        for e in key.effects
        if e.points > 0
    ]
    spam = [
        claim(t, [q], {}) for q in range(p.n_qubits) for t in ("dephasing", "leakage", "readout")
    ]
    B = default_max_bonus(device)
    g_ideal = grade_report("ideal", report(ideal), device, key, B)
    g_spam = grade_report("spam", report(spam), device, key, B)
    assert g_ideal.effects == pytest.approx(1.0)
    assert g_spam.effects < 0 and g_spam.bonus == 0.0
