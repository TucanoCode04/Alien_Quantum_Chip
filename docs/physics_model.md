# Physics model: conventions of the simulated chip

> The exact conventions of the simulated chip **without the hidden laws** (spec §5).
> Two independent implementations follow this file: the fast simulator (`src/qhack/physics/`) and the QuTiP
> reference used only in tests (`tests/physics/`). If they agree, the base physics is right.
>
> The full derivations (Hamiltonians, RWA, the pulse propagator, Lindblad, exact free evolution) are in
> [`physics_notes.pdf`](physics_notes.pdf) (source `physics_notes.tex`). This file is the compact contract.
>
> Parts marked **(public)** feed the handout's "Physics background" (N4). Everything else stays internal:
> in particular **which pairs are coupled** and every numeric parameter.

## 1. Units and basis

- Time in **ns**, frequencies in **GHz**. Angular frequencies `ω = 2π f` in rad/ns. ħ = 1.
- `N` qubits (5 on the real chip), each a transmon truncated to **3 levels** |0⟩, |1⟩, |2⟩.
- Ladder operator `b` (3×3): `b|n⟩ = √n |n−1⟩`; number operator `n = b†b`.
- **Tensor order:** qubit 0 is the **leftmost** factor (QuTiP's `tensor(op_0, op_1, …)` order). The basis index of
  |n_0 n_1 … n_{N−1}⟩ is `Σ_q n_q · 3^(N−1−q)`.
- Initial state of every shot: |00…0⟩, every flux = 0, time t = 0. **(public)**

## 2. Static Hamiltonian, frame and flux

Per qubit q, parameters: `f_max` (GHz, frequency at flux 0), `alpha` (GHz, anharmonicity, negative),
`asym` (SQUID asymmetry d, 0 < d < 1).

**Flux → frequency (public: the shape, not the numbers)**, flux φ ∈ [−0.5, 0.5]:
```
f_q(φ) = (f_max − alpha) · [cos²(πφ) + d² sin²(πφ)]^(1/4) + alpha
```
so f_q(0) = f_max, and the frequency only goes down as |φ| grows.

**Frame:** each qubit is described in a frame rotating at its own **reference frequency** `f_ref,q = f_max,q`
(its zero-flux frequency), fixed for the whole shot. Every state and density matrix in this file is in this frame.

**Static Hamiltonian in the frame:**
```
H_0 = Σ_q [ Δ_q(t) · n_q + (ω_alpha,q / 2) · n_q (n_q − 1) ]  +  Σ_{(i,j)} ω_zz,ij · n_i n_j
Δ_q(t)     = 2π (f_q(φ_q(t)) − f_ref,q)       (0 while the flux is 0)
ω_alpha,q  = 2π · alpha_q
ω_zz,ij    = 2π · zz_ij                       (optional static ZZ terms, default none)
```

## 3. Operations (public: the definitions; hidden: the numbers)

Operations run **one after another**; time t advances through pulses, CZs and idles (never through `set_flux`).

### set_flux(q, φ)
Instantly sets φ_q. It stays until changed. Nothing else happens.

### pulse(q, amplitude, frequency_ghz, phase_rad, duration_ns, drag)
Starts at time t_s, lasts T = duration_ns. Envelope: a **lifted Gaussian**, peak 1, σ = T/4:
```
g(τ) = [exp(−(τ − T/2)² / (2σ²)) − e0] / (1 − e0),   e0 = exp(−(T/2)² / (2σ²)),   0 ≤ τ ≤ T
ġ(τ) = dg/dτ   (analytic)
```
Complex envelope (DRAG on the quadrature, `drag` in ns):
```
E(τ) = 2π · K_q · amplitude · [ g(τ) + i · drag · ġ(τ) ]
```
`K_q` (GHz per amplitude unit) is a hidden per-qubit drive strength. Drive Hamiltonian in the frame, with absolute
time t = t_s + τ and drive detuning `δ = 2π (frequency_ghz − f_ref,q)`:
```
H_d(t) = ½ [ E(τ) · e^{−i(δ t − phase_rad)} · b_q†  +  E*(τ) · e^{+i(δ t − phase_rad)} · b_q ]
```
(This is the rotating-wave form of a lab drive ∝ cos(ω_d t − phase_rad). Check: resonant, real E, phase π/2 gives
½E(i b† − i b) = ½E σ_y on the 0–1 subspace, i.e. a rotation about +Y.)
Consequences (all **public**): phase 0 rotates about +X, phase π/2 about +Y; the phase reference is the absolute
time since the start of the shot (a phase-continuous oscillator for each drive frequency); a resonant drive with
`∫ 2π K_q · amplitude · g dτ = π` is a π-pulse on the 0–1 transition (ignoring the |2⟩ level).
During the pulse every qubit keeps evolving under H_0 and decoherence. Only qubit q is driven.

### cz(a, b, duration)
T = duration (or the nominal CZ duration if omitted). Modelled as:
```
free evolution for T/2  →  instant conditional phase  →  free evolution for T/2
```
The conditional phase multiplies every basis state with **n_a = 1 and n_b = 1** by `e^{iθ}`,
`θ = π · T / T_nominal`. States where a or b is in |2⟩ are untouched.
**Only physically coupled pairs** (hidden list) get the phase. On any other pair the CZ is just free evolution for T.

### idle(T)
Free evolution for T (H_0 + decoherence).

## 4. Decoherence (public: the model; hidden: the numbers)

Lindblad master equation, `dρ/dt = −i[H, ρ] + Σ_k (L_k ρ L_k† − ½ {L_k† L_k, ρ})`, with per qubit q:
```
L_1,q = √(1/T1_q) · b_q                   (energy relaxation)
L_φ,q = √(2 Γφ_q) · n_q,   Γφ_q = 1/T2_q − 1/(2 T1_q)   (pure dephasing; requires T2 ≤ 2 T1)
```
T1, T2 are given in µs in the parameters (×1000 for ns). For the 0–1 coherence this gives the textbook
decay rate 1/T2. Decoherence acts on all qubits at all times (pulses, CZs, idles).
Inside a pulse the simulator interleaves decoherence with the drive (operator splitting, chunks of a fraction of a
Rabi turn): ≲ 1e-4 against the exact Lindblad on ordinary pulses, ≲ 1e-3 on a 1000 ns full-amplitude pulse
(~170 turns). The drive itself is integrated with 0.5 ns steps (at least 80 per pulse): far off resonance its tiny
residual excitation is approximate (−0.8 % at 100 MHz detuning, −3 % at 200 MHz; 3e-7 instead of 2e-9 at GHz).

## 5. Readout (public)

At the end, each measured qubit is projected onto its level basis (all measured qubits in the same shot, so
correlations are kept). The outcome levels are sampled from the diagonal of ρ (the joint distribution over the
measured qubits). Each outcome level ℓ of qubit q gives one IQ point drawn from a 2D Gaussian centred at
`c_q[ℓ]` (a complex number, hidden) with standard deviation `σ_q` in I and in Q (hidden).

## 6. Parameter dictionary

Used by both implementations' entry points (and as the base part of `hidden` in the device YAML):
```python
params = {
    "n_levels": 3,
    "qubits": [  # one per qubit, index = label
        {
            "f_max_ghz": 5.10,
            "alpha_ghz": -0.21,
            "asym": 0.35,
            "drive_ghz_per_au": 0.05,
            "t1_us": 60.0,
            "t2_us": 40.0,
        },
        ...,
    ],
    "cz_pairs": [[0, 1], [1, 2]],  # physically coupled pairs (unordered)
    "nominal_cz_ns": 200.0,
    "zz": [[0, 1, 0.0002]],  # optional: [i, j, zz_ghz]
}
```
`t1_us` / `t2_us` may be `null` (= no decoherence of that kind, i.e. infinite). Precisely: null T1 → no
relaxation and Γφ = 1/T2; null T2 → Γφ = 0 (the 0–1 coherence then decays at 1/(2T1) from relaxation alone);
T2 > 2 T1 is invalid (error). Absent or null `cz_pairs` / `zz` mean none; `n_levels` defaults to 3. A CZ on the
same qubit twice is invalid (rejected by the API's structural validation).
Sign check: a CZ phase θ on |11⟩ is equivalent to a static ZZ with ω_zz · t = −θ.

Operations are dicts in the API format (`src/qhack/contracts/experiment.py`), e.g.
`{"op": "pulse", "qubit": 0, "amplitude": 0.3, "frequency_ghz": 5.1, "phase_rad": 0.0, "duration_ns": 40, "drag": 0.0}`,
`{"op": "cz", "qubits": [0, 1], "duration_ns": None}`, `{"op": "idle", "duration_ns": 500}`,
`{"op": "set_flux", "qubit": 0, "flux": 0.1}`. Missing optional fields take the API defaults
(`phase_rad` 0, `drag` 0, CZ `duration_ns` None).

## 7. Entry points compared in the tests

- Fast simulator: `qhack.physics.engine.simulate_density_matrix(params, operations) -> np.ndarray`
  returns the final density matrix (3^N × 3^N, complex, frame of §2, order of §1).
- QuTiP reference: `tests/physics/qutip_reference.py::reference_density_matrix(params, operations) -> np.ndarray`,
  same signature and output. Built from this file only.
- Agreement target: trace distance ≤ 2e-3 on every comparison case.

## 8. Beyond the base chip: exchange, hidden laws, anomalies (INTERNAL, never public)

Everything in this section is secret (spec §5). Same conventions as above. New optional keys of the parameter
dictionary are given with each item; absent or null = off.

### 8.1 Exchange coupling J
`"exchange": [[a, b, j_ghz], ...]` (only on pairs in `cz_pairs`), `"exchange_cut": c` (default 20).
Physics: a capacitive coupling between transmons a and b, in the RWA and **in the frames of §2**:
```
H_J(t) = J · ( b_a† b_b · e^{+i(ω_ref,a − ω_ref,b) t}  +  h.c. ),     J = 2π · j_ghz
```
(t = absolute time; the phase appears because each qubit has its own frame.) It is ON AT ALL TIMES, during pulses,
CZs and idles. The CZ of §3 stays the abstract instant phase.

**Basis convention of the returned ρ (the "dressed basis").** The simulator reports ρ in a basis that follows the
off-resonant part of the exchange, like a real readout, which distinguishes energy eigenstates. Precisely:
- Let `E_x` be the TRUE (lab) diagonal energy of basis state x: Σ_q 2π f_q(φ_q) n_q + anharmonicity + all the
  diagonal terms of §8.2–8.3 that apply (ZZ, blockade; the memory mode's +χ_g·n_host is neglected in S).
- An off-diagonal element ⟨x'|H_J|x⟩ (x' = x with one excitation moved between a and b) is **near** if
  `|E_x − E_x'| < c · J`, **far** otherwise.
  A transition is near if this holds for ANY state of the other qubits in |0> or |1> (spectators in |2> never
  make a transition near).
- `H_far` = diag(E) + all far elements (lab frame, static matrix with element J·√(x_a+1)·√x_b). Diagonalise it
  (the simulator does it PAIR BY PAIR, 9×9 per pair and per spectator configuration, S = the product; the mixing
  between two pairs that share a qubit is fourth order, ~60 Hz on a ZZ of ~70 kHz on the challenge chip);
  assign each eigenvector to the basis state it overlaps most; fix its phase so that that overlap is real positive.
  These eigenvectors, as columns, form the lab-frame unitary S_lab (the "dressing"). In the frames of §2 at time t:
  `S(t) = D(t) S_lab D(t)†`, D(t) = diag(e^{+i Σ_q ω_ref,q n_q t}).
- The returned ρ is `S† ρ_bare S`, with S computed at the final fluxes and time.
- **Flux changes follow the dressing adiabatically:** at `set_flux`, the state expressed in the old dressed basis is
  carried over unchanged to the new dressed basis: `ρ_bare → S_new S_old† ρ_bare S_old S_new†`.
- The abstract CZ phase multiplies the dressed basis states with n_a = n_b = 1 (i.e. apply it as
  `S P S†` to ρ_bare).
Near-resonant transitions are therefore NOT dressed (they swap for real).

### 8.2 Blockade law
`"blockade": [[i, j, chi_ghz], ...]`: a diagonal term `2π·chi_ghz · n_i n_j`, exactly like `zz` (only larger, ~50 MHz).

### 8.3 Memory law
`"memory": {"host": h, "chi_ghz": χ, "absorb_per_au_ns": κ, "t1_us": T}` (T may be null = no decay).
A hidden two-level system g (levels |0⟩_g, |1⟩_g), starting in |0⟩_g, never measured (trace it out at the end).
- Coupling: `2π·χ · n_h · n_g` (diagonal).
- Decay: jump operator `√(1/T) · |0⟩⟨1|_g` (T in µs → ns).
- Pump: when a pulse **on the host** ends (any frequency, phase, amplitude sign), apply the Kraus map
  `K0 = √(1−ε)|0⟩⟨0|_g + |1⟩⟨1|_g`, `K1 = √ε |1⟩⟨0|_g`, with `ε = 1 − exp(−κ · |amplitude| · duration_ns)`.
  Pulses on other qubits do not pump.

### 8.4 TLS defect (anomaly)
Per qubit: `"tls": {"f_ghz": f_t, "fwhm_mhz": W, "t1_us_at_peak": T_p}`. Extra relaxation through a lossy defect:
```
γ(f) = (1/T_p) / (1 + (2 (f − f_t) · 1000 / W)²)          (1/ns if T_p in ns)
L_a = √γ(f01) · |0⟩⟨1|,   L_b = √(2 γ(f01 + alpha)) · |1⟩⟨2|      (two separate jump operators on that qubit)
```
f01 = the qubit's current DRESSED line: f_q(φ) of §2 plus the far-exchange shift of §8.1 (tens of kHz, ~1 % of the
rate on the flanks of a 3 MHz defect; the simulator uses the dressed line).

### 8.5 Readout decay (anomaly)
Per qubit inside `readout`: `"decay_us": T_r`, `"window_ns": w` (default 1000). During the readout window the
measured qubit, starting from the sampled level ℓ, decays ℓ → ℓ−1 at rate ℓ/T_r (a continuous-time Markov chain,
|2⟩ → |1⟩ → |0⟩). The IQ point of the shot is the **time-average of the level centres over the window**, plus the
Gaussian noise of §5:  `z = (1/w) ∫_0^w c_q[ℓ(t)] dt + noise`. Without `decay_us` the point is `c_q[ℓ] + noise`.
Entry point: `qhack.physics.readout.sample_iq(rho, params, measure, shots, rng) -> (I, Q)`, arrays of shape
(len(measure), shots).

### 8.6 Entry points
`qhack.physics.engine.simulate_density_matrix(params, operations)` accepts all of the keys above (params as a dict)
and returns the final ρ (3^N × 3^N, dressed basis of §8.1, memory mode traced out). Agreement target with an
independent implementation of THIS file: trace distance ≤ 2e-3 on every case, using dev-like J (≲ 2 MHz) and
avoiding next-nearest-neighbour resonances (f_a ≈ f_c or f_a ≈ f_c + alpha_c for qubits two couplings apart), which
the simulator neglects by design, and **conditional collisions**: a transition near for some states of a blockade
partner and far for others (e.g. a pair tuned into resonance while a blockade partner of one of them, with χ > c·J,
may be excited). The simulator then treats the transition as near (bare) in every configuration, while a
per-configuration reading dresses it where it is far; the two bases differ by O(J/χ), and so do the states carried
through a flux step. This is a convention at the level of the (idealised, instantaneous) flux step's own
non-adiabaticity, not a physics error. Likewise the simulator does not make S depend on the memory mode (the
host's +χ_g changes the admixtures by O(J·χ_g/Δ²)); a reading where S follows g and jumps at each pump differs by
that much per pump.
