"""The discovery grader (spec §7.3): each team's last discovery report → its law bonus.

It runs after the end, on an organiser's machine that has the secret files, never on the server (deploy/README.md
§9):

    cli export-reports reports.json                 (in the container; then copy the file out)
    cli grade-reports reports.json --device challenge_device.yaml --key grader_key.yaml \\
        --bonus bonus.json --review review.md
    (read review.md; change bonus.json by hand where the free text deserves it)
    cli final-ranking --bonus bonus.json

What it grades, out of the largest bonus B (by default 35 % of the tasks' points, spec §7.3):
- ESTIMATES (WEIGHTS["estimates"]): every standard parameter (q<k>.freq_ghz, q<k>.t1_us, q<k>.t2_us) and every
  public calibration parameter, against what a careful measurement at flux 0 finds (`simulator.measured_value`, the
  values the calibration reports are centred on). Each estimate scores `estimate_score` in [-1, 1]: accurate and
  sharp earns, a wrong value with a tiny error bar costs, a huge error bar earns little. A missing one scores 0.
- COUPLED PAIRS (WEIGHTS["pairs"]): the pairs where CZ entangles. (right - wrong) / (number of coupled pairs).
- EFFECTS (WEIGHTS["effects"]): each effect of the KEY (below) found or not. A claim finds a key effect if its type is
  one of the effect's types and its qubits overlap the effect's by at least half (Jaccard index); it earns
  points × (FOUND × overlap + PARAMETERS × the mean score of its parameters). A claim that finds no effect of the key
  is a false positive and costs FALSE_POSITIVE × the mean points (the handout: a wrong claim costs points), so that
  claiming everything doesn't pay. review.md lists every false positive, for the organisers to check by hand.
The free text (condition, description) is not graded here: review.md shows it next to the key's note.
bonus = B × Σ weight × part, never below 0.

THE KEY (secret, like the device file; Davide's, N5: `grader_key.yaml` in the repo root, never in device_configs/,
whose files must all be devices), a YAML file. It lists EVERY real effect of the chip, minor ones included: a claim
of an effect it doesn't list costs as a false positive. Between < >: to fill in.

    effects:
      - name: <a short name, for review.md>
        type: <one of EFFECT_TYPES>      # or a list of them: any of them is right
        qubits: [<k>, ...]
        points: <its weight>             # default 1; 0 for a real but minor effect: claiming it neither earns
                                         # nor costs
        parameters:                      # optional; the unit at the end of the name, as the teams write them
          <name>_<unit>: {value: <the true value>, tolerance: <an error bar that earns fully>, aliases: [<words>]}
        note: <what a right condition or description says, for the organisers>

A team's parameter answers a key parameter if it has the same kind of unit (a frequency or a time) and its name
shares a word with the key's name or aliases (the pairs sharing the most words first, each parameter used once):
so the aliases should hold the words a team would use. One sharing none is not compared (review.md lists it).
Its value, in the key's unit, is scored like an estimate with the key's tolerance as the reference error bar.
"""

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
)

from qhack.contracts import DeviceConfig, DiscoveryReport
from qhack.physics.simulator import CALIBRATION_REL_NOISE, device_params, measured_value

from .discovery import EFFECT_TYPES, STANDARD_FIELDS, Claims, ReportFormatError, check_report

BONUS_FRACTION = (
    0.35  # the largest law bonus, as a fraction of the tasks' points (spec §7.3, decided 9 Dec)
)
WEIGHTS = {"estimates": 0.3, "pairs": 0.2, "effects": 0.5}  # agreed with Davide, 10 Dec (N5)
FOUND = 0.6  # of an effect's points: finding it (type and qubits)
PARAMETERS = 0.4  # of an effect's points: its parameters (FOUND alone if the key gives none)
FALSE_POSITIVE = 0.5  # what a false positive costs, times the mean points of the key's effects
MIN_OVERLAP = 0.5  # the least Jaccard index of the qubits for a claim to find an effect

# Units a team may write at the end of a parameter's name: (kind, factor to the base unit: GHz or µs)
UNITS = {
    "ghz": ("frequency", 1.0),
    "mhz": ("frequency", 1e-3),
    "khz": ("frequency", 1e-6),
    "hz": ("frequency", 1e-9),
    "s": ("time", 1e6),
    "ms": ("time", 1e3),
    "us": ("time", 1.0),
    "ns": ("time", 1e-3),
}
_UNIT = re.compile(r"(?:^|_)(ghz|mhz|khz|hz|ms|us|ns|s)$", re.IGNORECASE)


def unit_of(name: str) -> tuple[str, float] | None:
    """(kind, factor to GHz or µs) of a parameter's name, from its last word; None if it has no known unit, or if
    it is a rate ("..._per_us")."""
    m = _UNIT.search(name)
    if m is None or re.search(r"(?:^|_)per_[a-z]+$", name, re.IGNORECASE):
        return None
    return UNITS[m.group(1).lower()]


def words(name: str) -> set[str]:
    return {w for w in re.split(r"[^a-z0-9]+", name.lower()) if w and w not in UNITS}


def estimate_score(value: float, uncertainty: float, true: float, reference: float) -> float:
    """In [-1, 1]: sharpness × (1 - z²/4), with z = (value - true) / uncertainty and sharpness =
    min(1, reference / uncertainty). Right within 2 error bars earns, beyond costs; an error bar as small as
    `reference` (a calibration report's) earns fully, a huge one earns little."""
    if not (math.isfinite(value) and math.isfinite(uncertainty)) or uncertainty <= 0:
        return 0.0
    z = (value - true) / uncertainty
    sharp = min(1.0, reference / uncertainty)
    return max(-1.0, min(1.0, sharp * (1 - z * z / 4)))


# ----- the key -----


class KeyParameter(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: float
    tolerance: float = Field(gt=0)
    aliases: list[str] = Field(default_factory=list)


def _known_types(v: list[str]) -> list[str]:
    unknown = [t for t in v if t not in EFFECT_TYPES]
    if unknown or not v:
        raise ValueError(f"types must be among {', '.join(EFFECT_TYPES)}: {unknown}")
    return v


# one type or a list of them: any of them is right
Types = Annotated[
    list[str],
    BeforeValidator(lambda v: [v] if isinstance(v, str) else v),
    AfterValidator(_known_types),
]


class KeyEffect(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    type: Types
    qubits: list[int] = Field(min_length=1)
    points: float = Field(default=1.0, ge=0)
    parameters: dict[str, KeyParameter] = Field(default_factory=dict)
    note: str = ""

    @field_validator("parameters")
    @classmethod
    def _units(cls, v):
        for name in v:
            if unit_of(name) is None:
                raise ValueError(
                    f"parameter {name!r}: end its name with a unit ({', '.join(UNITS)})"
                )
        return v


class Key(BaseModel):
    model_config = ConfigDict(extra="forbid")
    effects: list[KeyEffect] = Field(min_length=1)

    @field_validator("effects")
    @classmethod
    def _some_points(cls, v):
        if not any(e.points > 0 for e in v):
            raise ValueError("at least one effect must have points above 0")
        return v


def load_key(path: Path, n_qubits: int) -> Key:
    """The key, checked. Raises ValueError if it is wrong (pydantic's ValidationError is one)."""
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: not valid YAML: {exc}") from None
    key = Key.model_validate(data)
    for e in key.effects:
        if not all(0 <= q < n_qubits for q in e.qubits):
            raise ValueError(f"{path}: a qubit outside 0..{n_qubits - 1} in {e.name!r}")
    return key


# ----- grading one report -----


@dataclass
class Grade:
    """One team's grade: the three parts in [-1, 1], the bonus, and what review.md shows."""

    team: str
    estimates: float = 0.0
    pairs: float = 0.0
    effects: float = 0.0
    bonus: float = 0.0
    lines: list[str] = field(default_factory=list)


def truths(device: DeviceConfig) -> dict[str, tuple[float, float]]:
    """{estimate name: (true value, reference error bar)}: every standard parameter and every public calibration
    parameter with a finite value. The reference error bar is a calibration report's: absolute for frequencies,
    CALIBRATION_REL_NOISE of the value for times."""
    params = device_params(device)
    names = [f"q{q}.{f}" for q in range(params.n_qubits) for f in STANDARD_FIELDS]
    names += [n for n in device.public.calibration_parameters if n not in names]
    out = {}
    for name in names:
        label, _, f = name.partition(".")
        true, abs_noise = measured_value(params, int(label.removeprefix("q")), f)
        if math.isfinite(true):
            out[name] = (
                true,
                abs_noise if abs_noise is not None else abs(true) * CALIBRATION_REL_NOISE,
            )
    return out


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)


def grade_report(
    team: str,
    report: dict | None,
    device: DeviceConfig,
    key: Key,
    max_bonus: float,
    true_values: dict | None = None,
) -> Grade:
    g = Grade(team)
    if report is None:
        g.lines.append("No report: bonus 0.")
        return g
    true_values = true_values if true_values is not None else truths(device)
    try:
        rep = DiscoveryReport.model_validate(report)
        claims = check_report(rep, device)
    except (ValidationError, ReportFormatError) as exc:
        g.lines.append(f"Malformed report, graded 0: {exc}")
        return g

    # estimates
    given = sum(name in rep.estimates for name in true_values)
    g.lines.append(
        f"Estimates, {given} of {len(true_values)} given (value ± error bar | true | score):"
    )
    scores = []
    for name, (true, ref) in sorted(true_values.items()):
        est = rep.estimates.get(name)
        s = 0.0 if est is None else estimate_score(est.value, est.uncertainty, true, ref)
        scores.append(s)
        if est is not None:
            g.lines.append(
                f"- {name}: {est.value:.6g} ± {est.uncertainty:.3g} | {true:.6g} | {s:+.2f}"
            )
    g.estimates = sum(scores) / len(scores) if scores else 0.0

    # coupled pairs
    true_pairs = {tuple(sorted(p)) for p in device_params(device).cz_pairs}
    claimed = {tuple(sorted(p)) for p in claims.coupled_pairs}
    right, wrong = claimed & true_pairs, claimed - true_pairs
    if true_pairs:
        g.pairs = max(-1.0, min(1.0, (len(right) - len(wrong)) / len(true_pairs)))
    g.lines.append(
        f"Coupled pairs: right {sorted(right)}, wrong {sorted(wrong)}, missed {sorted(true_pairs - claimed)}"
    )

    # effects
    g.effects, effect_lines = grade_effects(claims, key)
    g.lines += effect_lines

    total = sum(WEIGHTS[k] * getattr(g, k) for k in WEIGHTS)
    g.bonus = round(max(0.0, max_bonus * total), 2)
    return g


def grade_effects(claims: Claims, key: Key) -> tuple[float, list[str]]:
    lines = ["Effects:"]
    candidates = []
    for i, e in enumerate(key.effects):
        for j, c in enumerate(claims.effects):
            overlap = jaccard(e.qubits, c.qubits) if c.type in e.type else 0.0
            if overlap >= MIN_OVERLAP:  # the best overlaps first; then the effects worth more
                candidates.append((overlap, e.points, -i, -j, i, j))
    match: dict[int, tuple[int, float]] = {}  # key effect → (claim, overlap)
    used = set()
    for overlap, _, _, _, i, j in sorted(candidates, reverse=True):
        if i not in match and j not in used:
            match[i] = (j, overlap)
            used.add(j)

    total_points = sum(e.points for e in key.effects)
    earned = 0.0
    for i, e in enumerate(key.effects):
        if i not in match:
            lines.append(f"- {e.name} ({'/'.join(e.type)} on {e.qubits}): not found")
            continue
        j, overlap = match[i]
        c = claims.effects[j]
        if e.parameters:
            p_scores, p_lines = grade_parameters(e, c.parameters)
            credit = e.points * (FOUND * overlap + PARAMETERS * sum(p_scores) / len(p_scores))
        else:
            p_lines, credit = [], e.points * overlap
        earned += credit
        lines.append(
            f"- {e.name} ({'/'.join(e.type)} on {e.qubits}): found by claim {j} ({c.type} on {c.qubits}, "
            f"overlap {overlap:.2f}): {credit:+.2f} of {e.points:g} points"
        )
        lines += [f"  - {x}" for x in p_lines]
        lines.append(f"  - condition: {c.condition!r}")
        lines.append(f"  - description: {c.description!r}")
        lines.append(f"  - key's note: {e.note!r}")

    cost = FALSE_POSITIVE * total_points / sum(e.points > 0 for e in key.effects)
    penalty = 0.0
    for j, c in enumerate(claims.effects):
        if j in used:
            continue
        penalty += cost
        lines.append(
            f"- claim {j} ({c.type} on {c.qubits}): finds no effect of the key, a false positive: {-cost:+.2f}"
        )
        lines.append(f"  - condition: {c.condition!r}; description: {c.description!r}")
    score = max(-1.0, min(1.0, (earned - penalty) / total_points))
    return score, lines


def grade_parameters(effect: KeyEffect, given: dict) -> tuple[list[float], list[str]]:
    """Each key parameter's score (0 if no team parameter answers it), and review.md's lines.

    A team parameter answers a key parameter when it has the same kind of unit and its name shares a word with the
    key's name or aliases: the pairs sharing the most words first, each parameter used once. By the unit alone, a
    team's lone time was compared with whatever time the key had: in the third blind test (10 Dec) a correct period
    was compared with a decay time, and the claim lost a whole parameter for a right number."""
    want = {
        n: words(n) | {w for a in kp.aliases for w in words(a)}
        for n, kp in effect.parameters.items()
    }
    pairs = []
    for i, name in enumerate(effect.parameters):
        kind = unit_of(name)[0]
        for k, n in enumerate(given):
            unit = unit_of(n)
            shared = len(want[name] & words(n))
            if unit is not None and unit[0] == kind and shared:
                pairs.append((-shared, i, k, name, n))
    match: dict[str, str] = {}  # key parameter → the team's
    for _, _, _, name, n in sorted(pairs):
        if name not in match and n not in match.values():
            match[name] = n
    scores, lines = [], []
    for name, kp in effect.parameters.items():
        if (n := match.get(name)) is None:
            scores.append(0.0)
            lines.append(f"{name}: none given (0)")
            continue
        factor, u_factor = unit_of(name)[1], unit_of(n)[1]
        value = given[n].value * u_factor / factor
        sigma = given[n].uncertainty * u_factor / factor
        s = estimate_score(value, sigma, kp.value, kp.tolerance)
        scores.append(s)
        lines.append(
            f"{name}: {n} = {value:.4g} ± {sigma:.3g} (true {kp.value:g} ± {kp.tolerance:g}): {s:+.2f}"
        )
    if rest := [n for n in given if n not in match.values()]:
        lines.append(
            "not compared (no unit, or no word in common with a true parameter of its kind; check by hand): "
            + ", ".join(rest)
        )
    return scores, lines


# ----- every report -----


def grade_all(
    reports: dict[str, Any], device: DeviceConfig, key: Key, max_bonus: float
) -> list[Grade]:
    """reports: what `cli export-reports` writes, {team: {"sent", "report"} or None}."""
    true_values = truths(device)
    return [
        grade_report(team, (entry or {}).get("report"), device, key, max_bonus, true_values)
        for team, entry in reports.items()
    ]


def default_max_bonus(device: DeviceConfig) -> float:
    return BONUS_FRACTION * sum(t.points for t in device.public.tasks)


def review(grades: list[Grade], max_bonus: float) -> str:
    out = [
        "# Discovery reports: the grader's review",
        "",
        "SECRET: this file holds the answers. Never share it, not even after the event.",
        "",
        f"Largest bonus {max_bonus:g}; weights {WEIGHTS}. Each part is in [-1, 1].",
        "",
    ]
    for g in grades:
        out += [
            f"## {g.team}: bonus {g.bonus:.2f}",
            "",
            f"estimates {g.estimates:+.2f}, coupled pairs {g.pairs:+.2f}, effects {g.effects:+.2f}",
            "",
            *g.lines,
            "",
        ]
    return "\n".join(out)


def write_outputs(
    grades: list[Grade], bonus_path: Path, review_path: Path, max_bonus: float
) -> None:
    bonus_path.write_text(
        json.dumps({g.team: g.bonus for g in grades}, indent=2) + "\n", encoding="utf-8"
    )
    review_path.write_text(review(grades, max_bonus), encoding="utf-8")
