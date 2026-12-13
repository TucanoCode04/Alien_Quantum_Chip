"""Smoke tests for the physics playground (tools/playground): every computation runs on the dev device and
agrees with the textbook where it should. Guards the tool against changes in the engine."""

import math
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "playground"))
analysis = pytest.importorskip("analysis")

HIDDEN = yaml.safe_load(
    (ROOT / "device_configs" / "physics_dev_device.yaml").read_text(encoding="utf-8")
)["hidden"]


def test_rabi_sweep_matches_two_level_formula():
    r = analysis.sweep(HIDDEN, "rabi_amp", 0, [0.0, 0.2, 0.38], {}, True)
    assert r["p1"] == pytest.approx(r["theory"]["p1"], abs=0.01)


def test_pulse_trajectory_ends_where_the_engine_ends():
    q = HIDDEN["qubits"][0]
    pulse = {
        "op": "pulse",
        "qubit": 0,
        "amplitude": 0.38,
        "frequency_ghz": q["f_max_ghz"],
        "duration_ns": 40,
    }
    lab = analysis.pulse_lab(HIDDEN, [], pulse)
    sim = analysis.simulate(HIDDEN, [pulse], [], 1, 0)
    # the trajectory has no decoherence during the pulse: equal to ~1e-3
    assert lab["trajectory"]["pops"][-1][1] == pytest.approx(sim["qubits"][0]["pops"][1], abs=2e-3)
    assert lab["waveform"]["area_rad"] == pytest.approx(math.pi, rel=0.01)


def test_flux_map_peaks_on_the_tuning_curve():
    q = analysis.parse_params(HIDDEN).qubits[0]
    f = q.frequency_ghz(0.3)
    r = analysis.flux_map(HIDDEN, 0, [0.3], [f, f + 0.2], analysis.pi_amplitude(q, 16), 16)
    assert r["z"][0][0] > 0.95 and r["z"][0][1] < 0.05


def test_transmon_picture_reproduces_f01_and_alpha():
    r = analysis.transmon_picture(HIDDEN, 1, 0.2)
    e = [lvl["energy"] for lvl in r["levels"]]
    p = analysis.parse_params(HIDDEN).qubits[1]
    assert e[1] == pytest.approx(p.frequency_ghz(0.2), abs=1e-6)
    assert e[2] - 2 * e[1] == pytest.approx(p.alpha_ghz, abs=1e-6)
    assert r["ratio"] > 30  # still a transmon


def test_other_views_run():
    assert analysis.readout(HIDDEN, 0, 50, 1)["assignment"][0][0] > 0.8
    assert len(analysis.chip_info(HIDDEN)["qubits"]) == 5
    assert len(analysis.resonator_picture(HIDDEN, 0)["iq"]) == 3
    ghz = analysis.sweep(HIDDEN, "cz_phase", 2, [0.0, 100.0], {"control": 0}, True)
    assert (
        ghz["control_1"][1] - ghz["control_0"][1] > 0.4
    )  # conditional phase π/2 at 100 ns on a coupled pair


def test_blockade_sweep_moves_the_line_by_chi():
    import numpy as np

    f2 = HIDDEN["qubits"][2]["f_max_ghz"]
    x = list(np.linspace(f2 - 0.02, f2 + 0.08, 26))  # 4 MHz steps
    r = analysis.sweep(HIDDEN, "blockade", 2, x, {"control": 3}, True)
    assert x[int(np.argmax(r["control_0"]))] == pytest.approx(f2, abs=0.003)
    assert x[int(np.argmax(r["control_1"]))] == pytest.approx(f2 + r["chi_ghz"], abs=0.003)


def test_swap_sweep_follows_the_exchange_formula():
    r = analysis.sweep(HIDDEN, "swap", 0, [0.0, 70.0, 141.0], {"control": 2}, True)
    assert r["control_p1"] == pytest.approx(r["swap_theory"], abs=0.03)


def test_chip_map_lists_the_couplings_without_conditional_collisions():
    c = analysis.chip_info(HIDDEN)["couplings"]
    assert len(c) == len(HIDDEN["exchange"])
    assert not any(t["near"] for pair in c for t in pair["transitions"])


def test_memory_sweeps_show_the_law_on_the_host_only():
    host = HIDDEN["memory"]["host"]
    other = 0 if host != 0 else 1
    r = analysis.sweep(HIDDEN, "memory", host, [1, 2, 4], {}, True)  # π-pulses
    assert r["memory"] is not None
    assert (
        abs(r["with_memory"][2] - r["no_memory"][2]) > 0.01
    )  # the 4th pulse sees the shifted host
    r = analysis.sweep(HIDDEN, "memory", other, [1, 2, 4], {}, True)
    assert r["memory"] is None and r["with_memory"] == pytest.approx(r["no_memory"], abs=1e-12)
    r = analysis.sweep(HIDDEN, "memory_fade", host, [0.0, 20000.0], {}, True)
    assert r["no_memory"][0] - r["with_memory"][0] > 0.05  # shifted right after the pump
    assert r["with_memory"][1] == pytest.approx(r["probe_only"], abs=0.01)  # faded after ~7 T1_g
    assert analysis.chip_info(HIDDEN)["memory"]["host"] == host


def test_t1_vs_freq_shows_the_tls_dip_on_q1_only():
    import numpy as np

    x = list(np.linspace(5.27, 5.29, 21))  # 1 MHz steps around the defect
    r = analysis.sweep(HIDDEN, "t1_vs_freq", 1, x, {}, True)
    assert r["tls"] is not None
    assert x[int(np.argmin(r["t1_p1"]))] == pytest.approx(r["tls"]["f_ghz"], abs=0.0015)
    assert r["t1_p1"] == pytest.approx(r["t1_theory"], abs=0.02)
    f0 = HIDDEN["qubits"][0]["f_max_ghz"]
    r0 = analysis.sweep(HIDDEN, "t1_vs_freq", 0, [f0 - 0.05, f0 - 0.02, f0], {}, True)
    assert r0["tls"] is None and min(r0["t1_p1"]) > 0.97


def test_textbook_preset_is_the_scorers_circuit_on_any_layout():
    """The circuit tab's GHZ button loads simulator.textbook_circuit, whose fidelity is the YAML f_base: also
    on the challenge device's T layout (the old button assumed a chain)."""
    for name in ("physics_dev_device.yaml", "challenge_device.yaml"):
        hidden = yaml.safe_load((ROOT / "device_configs" / name).read_text(encoding="utf-8"))[
            "hidden"
        ]
        r = analysis.textbook(hidden)
        sim = analysis.simulate(hidden, r["operations"], [], 0, 1)
        assert sim["ghz_fidelity"] == pytest.approx(r["f_base_yaml"], abs=1e-3)
        info = analysis.chip_info(hidden)
        assert all(q["report_t1_us"] > 0 for q in info["qubits"])


def test_page_script_parses(tmp_path):
    """A syntax error anywhere in the page's script leaves the whole page blank: check it with Node."""
    import re
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js not installed")
    page = (ROOT / "tools" / "playground" / "index.html").read_text(encoding="utf-8")
    js = tmp_path / "page.js"
    js.write_text(
        "\n".join(re.findall(r"<script(?![^>]*src)[^>]*>(.*?)</script>", page, re.DOTALL)),
        encoding="utf-8",
    )
    r = subprocess.run([node, "--check", str(js)], check=False, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
