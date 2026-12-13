"""The hidden parameters of the chip: what every physical knob is, with units and limits.

ROLE IN THE PACKAGE
    device_configs/*.yaml  ──(section `hidden:`)──▶  params.py (BaseParams)  ──▶  engine.py, readout.py, simulator.py

    The platform loads the YAML into `DeviceConfig`; its `hidden` part is a plain dict. `simulator.py` turns it
    into a `BaseParams` object here, which checks every value (types, signs, ranges) once, so the rest of the
    physics code can trust it. Nothing in this file is ever shown to participants.

WHERE THE PHYSICS IS EXPLAINED
    docs/physics_notes.pdf (source: docs/physics_notes.tex), cited below as "Notes §N".
    The short list of conventions shared with the QuTiP tests: docs/physics_model.md.

A NOTE ON THE PYDANTIC SYNTAX
    `Field(gt=0)` means "must be > 0" (gt = greater than), `ge` = greater or equal, `lt` = less than,
    `le` = less or equal. These are input checks, not physics. A bad YAML value raises an error at startup.

UNITS
    Frequencies in GHz (ordinary frequency f, not angular ω = 2πf); times in µs for T1/T2 (human units), ns
    everywhere else; rates returned by the properties below are in 1/ns, ready for the engine.
"""

import math

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ReadoutParams(BaseModel):
    """How one qubit looks in the IQ plane (Notes §10).

    Physically: the readout is a microwave tone sent through a resonator coupled to the qubit. The resonator's
    frequency depends on the qubit's level, so the transmitted tone comes out with a different amplitude and phase.
    Demodulating and integrating it over the readout window gives ONE complex number per shot, I + iQ.
    For a qubit in level ℓ these numbers scatter around a mean point `centers[ℓ]`, with Gaussian noise of
    width `sigma` (amplifier noise, finite integration time). So: centres and spread of the integrated readout
    signal, one cloud per level.
    """

    # (I, Q) mean point of level |0>, |1>, |2>, arbitrary units. Far apart = easy to classify
    centers: list[tuple[float, float]] = Field(
        default=[(1.0, 0.0), (-1.0, 0.2), (-0.3, -1.0)], min_length=3, max_length=3
    )
    # standard deviation of the noise, in I and in Q (same units as the centres)
    sigma: float = Field(default=0.35, gt=0)
    # ANOMALY "readout decay" (spec §5.4, Notes §15.2): lifetime (µs) of |1> (and |2>) WHILE it is being read.
    # A shot that decays at time τ inside the window integrates the |1> centre for τ and the |0> centre after:
    # its point lies on the line between the clouds (a "streak"). None = no decay during readout.
    decay_us: float | None = Field(default=None, gt=0)
    # integration window of the readout, ns (only matters with decay_us)
    window_ns: float = Field(default=1000.0, gt=0)


class TLSParams(BaseModel):
    """ANOMALY "TLS defect" (spec §5.4, Notes §15.1): a lossy two-level defect at a fixed frequency.

    A qubit tuned near it relaxes faster: extra rate γ(f) = γ_peak / (1 + (2(f − f_tls)/FWHM)²), a Lorentzian
    of full width FWHM, with γ_peak = 1/t1_us_at_peak. Applied to each transition at its own frequency
    (0→1 at f01, 1→2 at f01 + α)."""

    f_ghz: float = Field(gt=0)
    fwhm_mhz: float = Field(gt=0)
    t1_us_at_peak: float = Field(gt=0)

    def gamma(self, f_ghz: float) -> float:
        """Extra relaxation rate (1/ns) of a transition at frequency f_ghz."""
        x = 2 * (f_ghz - self.f_ghz) * 1e3 / self.fwhm_mhz
        return 1.0 / (self.t1_us_at_peak * 1e3) / (1 + x * x)


class QubitParams(BaseModel):
    """One flux-tunable transmon (Notes §2–3, §5, §8)."""

    # extra keys allowed: future per-qubit keys (anomalies) don't break loading
    model_config = ConfigDict(extra="allow")

    # 0→1 transition frequency at flux 0, in GHz. It is the MAXIMUM: flux can only tune the qubit down
    # (to f_min > 0 at flux ±0.5, see `frequency_ghz`). Also the qubit's reference frame (Notes §4).
    f_max_ghz: float = Field(gt=0)
    # Anharmonicity α = f_12 − f_01 in GHz (negative for a transmon, typically −0.2 … −0.35).
    # Physically α ≈ −E_C/h, the charging energy of the qubit's total capacitance (Notes §2).
    # It makes |1>→|2> a different frequency from |0>→|1>, so we can address the qubit as a two-level system.
    alpha_ghz: float = Field(lt=0)
    # SQUID junction asymmetry d = (E_J1 − E_J2)/(E_J1 + E_J2), between 0 and 1 (Notes §3).
    # It sets how far the qubit can be tuned: f_min is reached at flux ±0.5. d → 0 would let the frequency go to ~0.
    asym: float = Field(gt=0, lt=1)
    # Drive strength: Rabi frequency (in GHz, i.e. Ω/2π) at the PEAK of a pulse of amplitude 1 (Notes §5).
    # Hidden on purpose: teams must calibrate the amplitude of a π-pulse with a Rabi experiment.
    drive_ghz_per_au: float = Field(gt=0)
    # Energy relaxation time T1 in µs (|1> decays to |0>). None = no relaxation (infinite T1).
    t1_us: float | None = Field(default=None, gt=0)
    # Coherence time T2 in µs (decay of superpositions). Must satisfy T2 <= 2·T1. None = no pure dephasing.
    t2_us: float | None = Field(default=None, gt=0)
    readout: ReadoutParams = ReadoutParams()
    # ANOMALY "TLS defect" (hidden): a lossy defect this qubit meets when tuned to f_ghz. None = none.
    tls: TLSParams | None = None

    def frequency_ghz(self, flux: float) -> float:
        """0→1 frequency at a given flux (Notes §3, eq. "flux"):
        f(φ) = (f_max − α)·[cos²(πφ) + d² sin²(πφ)]^(1/4) + α.
        At φ = 0 it gives f_max; at φ = ±0.5 the minimum (f_max − α)·√d + α."""
        c, s = math.cos(math.pi * flux), math.sin(math.pi * flux)
        return (self.f_max_ghz - self.alpha_ghz) * (c * c + self.asym**2 * s * s) ** 0.25 + (
            self.alpha_ghz
        )

    @model_validator(mode="after")
    def _t2_within_2t1(self):
        # checked when the device loads (code review, 10 Dec): before, a file breaking it started and then failed
        # every request on that qubit. T2 = None (no pure dephasing) with any T1 is fine.
        if self.t2_us is not None:
            _ = (
                self.gamma_phi
            )  # raises ValueError if T2 > 2 T1 (T1 = None: 1/(2T1) = 0, always fine)
        return self

    @property
    def gamma1(self) -> float:
        """γ1 = 1/T1 in 1/ns: the rate of the relaxation jump L1 = √γ1 · b (Notes §8). 0 if no T1.
        Used in engine._liouvillian (multiplies the dissipator of b)."""
        return 0.0 if self.t1_us is None else 1.0 / (self.t1_us * 1e3)

    @property
    def gamma_phi(self) -> float:
        """Γφ = 1/T2 − 1/(2T1) in 1/ns: the pure-dephasing rate (Notes §8). 0 if no T2.
        Used in engine._liouvillian as the dissipator of n with rate 2Γφ, so that the 0–1 coherence decays at
        γ1/2 + Γφ = 1/T2 exactly. Negative would be unphysical, hence the T2 <= 2·T1 rule."""
        if self.t2_us is None:
            return 0.0
        g = 1.0 / (self.t2_us * 1e3) - self.gamma1 / 2
        if g < -1e-15:
            raise ValueError("T2 must be <= 2 T1")
        return max(g, 0.0)


class MemoryParams(BaseModel):
    """MEMORY LAW (hidden, spec §5.2, Notes §14.2): a hidden two-level mode g on one host qubit.

    Every pulse on the host (any frequency, phase) excites g with probability ε = 1 − exp(−κ·|A|·T); g never
    holds a superposition. While g is excited the host's frequency is shifted by χ_g (a term χ_g·n_host·n_g).
    g decays back with its own T1. Everything resets at the start of a shot."""

    host: int = Field(ge=0)
    chi_ghz: float  # χ_g/2π, GHz: the host's frequency shift while g is excited
    absorb_per_au_ns: float = Field(ge=0)  # κ: ε = 1 − exp(−κ·|amplitude|·duration_ns)
    t1_us: float | None = Field(default=None, gt=0)  # the mode's lifetime; None = never decays

    @property
    def gamma(self) -> float:
        """Decay rate of g, 1/ns (0 if no T1)."""
        return 0.0 if self.t1_us is None else 1.0 / (self.t1_us * 1e3)

    def absorb(self, amplitude: float, duration_ns: float) -> float:
        """ε: probability that one pulse on the host excites g."""
        return 1.0 - math.exp(-self.absorb_per_au_ns * abs(amplitude) * duration_ns)


class BaseParams(BaseModel):
    """The whole chip (base physics). The hidden laws will add their own keys next to these."""

    model_config = ConfigDict(extra="allow")  # law / task keys live in the same dict, ignored here

    # Levels kept per transmon: 3 = |0>, |1>, |2> (|2> is needed for leakage and for realistic pulses).
    n_levels: int = Field(default=3, ge=2, le=3)
    # one entry per qubit; its index in the list = the qubit's (scrambled) label
    qubits: list[QubitParams] = Field(min_length=1)
    # Pairs that are physically coupled: only these get a conditional phase from `cz` (Notes §7).
    # This IS the secret layout: never shown to teams; `cz` is accepted on any pair.
    cz_pairs: list[tuple[int, int]] = Field(default_factory=list)
    # Duration (ns) of a CZ that gives exactly a π conditional phase. A CZ of another duration T gives
    # θ = π·T/nominal (a "partial CZ"). Public as `nominal_cz_duration_ns`.
    nominal_cz_ns: float = Field(default=200.0, gt=0)
    # Static, always-on ZZ interactions [i, j, zz_ghz]: the energy of |1>_i|1>_j is shifted by zz (GHz).
    # Real coupled transmons have a small residual one (~0.1 MHz); the blockade law will be a giant one (Notes §7).
    zz: list[tuple[int, int, float]] = Field(default_factory=list)
    # BLOCKADE LAW (hidden, spec §5.1): [i, j, χ_ghz]. A giant conditional shift χ·n_i·n_j (tens of MHz, larger
    # than the spectral width of a pulse): when one qubit is excited, the other's line moves by χ and a pulse at
    # its normal frequency misses. Same mechanism as `zz`, different scale and meaning. Pairs ≠ the CZ layout.
    blockade: list[tuple[int, int, float]] = Field(default_factory=list)
    # Exchange coupling J (Notes §7.1): [i, j, J_ghz] (J/2π in GHz) on physically coupled pairs, which must be in
    # `cz_pairs`. Near resonance it is propagated exactly (swaps, avoided crossings); far from resonance only its
    # dispersive part is kept (frequency shifts + a flux-dependent static ZZ). Consistency with the abstract CZ:
    # T_nom = π/(√2·J), i.e. J ≈ 1.77 MHz for 200 ns.
    exchange: list[tuple[int, int, float]] = Field(default_factory=list)
    # "Near resonance" = a transition within exchange_cut·J of resonance. Error of the cut ≤ (1/cut)².
    exchange_cut: float = Field(default=20.0, gt=1)
    # MEMORY LAW (hidden, spec §5.2): a hidden mode on one host qubit that remembers the drive history. None = off.
    memory: MemoryParams | None = None

    @model_validator(mode="after")
    def _check_pairs(self):
        """Every qubit index must exist; exchange only on coupled pairs; no pair coupled to itself."""
        n = len(self.qubits)
        for name in ("cz_pairs", "zz", "blockade", "exchange"):
            for entry in getattr(self, name):
                i, j = entry[0], entry[1]
                if not (0 <= i < n and 0 <= j < n) or i == j:
                    raise ValueError(f"{name}: bad pair {entry[:2]}")
        if self.memory is not None and self.memory.host >= n:
            raise ValueError("memory: bad host")
        for i, j, _ in self.exchange:
            if not self.is_coupled(i, j):
                raise ValueError(f"exchange pair ({i}, {j}) is not in cz_pairs")
        return self

    @property
    def n_qubits(self) -> int:
        """Number of qubits on the chip."""
        return len(self.qubits)

    def is_coupled(self, a: int, b: int) -> bool:
        """True if a CZ on (a, b) really entangles (the pair is in the hidden `cz_pairs`, in any order)."""
        return any({a, b} == {i, j} for i, j in self.cz_pairs)
