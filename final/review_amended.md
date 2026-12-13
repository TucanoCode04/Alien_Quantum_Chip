# Discovery reports: the grader's review

SECRET: this file holds the answers. Never share it, not even after the event.

Largest bonus 175; weights {'estimates': 0.3, 'pairs': 0.2, 'effects': 0.5}. Each part is in [-1, 1].

## Pretty Entangled Tardigrades: bonus 93.63

estimates +0.28, coupled pairs +1.00, effects +0.50

Estimates, 14 of 15 given (value ± error bar | true | score):
- q0.freq_ghz: 5.45834 ± 5e-05 | 5.45832 | +0.97
- q0.t1_us: 53.9 ± 8.6 | 51 | +0.29
- q0.t2_us: 7.4 ± 2.5 | 41 | -1.00
- q1.freq_ghz: 5.17159 ± 2e-05 | 5.17159 | +0.99
- q1.t1_us: 68.9 ± 17.8 | 66 | +0.18
- q2.freq_ghz: 5.06139 ± 2e-05 | 5.06139 | +0.98
- q2.t1_us: 55.1 ± 9.8 | 58 | +0.29
- q2.t2_us: 11.6 ± 7.4 | 47 | -1.00
- q3.freq_ghz: 5.30975 ± 5e-05 | 5.30971 | +0.86
- q3.t1_us: 40.2 ± 5.8 | 41.6501 | +0.35
- q3.t2_us: 54.5 ± 25.1 | 32.8915 | +0.05
- q4.freq_ghz: 4.93019 ± 1.5e-05 | 4.93019 | +0.94
- q4.t1_us: 86.4 ± 16.8 | 74 | +0.19
- q4.t2_us: 34.7 ± 20.5 | 60 | +0.09
Coupled pairs: right [(0, 1), (0, 2), (0, 4), (3, 4)], wrong [], missed []
Effects:
- blockade (0,3) (frequency_shift/crosstalk/other on [0, 3]): found by claim 0 (frequency_shift on [0, 3], overlap 1.00): +2.95 of 3 points
  - shift_mhz: zz_shift_mhz = 20.1 ± 0.25 (true 20 ± 0.5): +0.96
  - not compared (no unit, or no word in common with a true parameter of its kind; check by hand): g_03_xy_mhz
  - condition: "Whenever Q0 and Q3 are both in |1> at flux 0 (exciting Q0 shifts Q3's 0->1 transition, and exciting Q3 shifts Q0's 0->1 transition symmetrically); transverse XY exchange at resonance (phi=0.1115) is absent (g_03 ~ 0)."
  - description: 'Strong symmetric static ZZ interaction between Q0 and Q3: H_ZZ = 2*pi*zeta_03 |11><11|. Exciting Q0 from |0> to |1> shifts Q3 from 5.309746 +/- 0.000043 GHz to 5.329844 +/- 0.000197 GHz (+20.10 +/- 0.20 MHz, q#47-66), enabling a 70 ns selective CNOT(0->3) at 99.4% flip fidelity (q#359-362). Symmetrically, exciting Q3 to |1> shifts Q0 from its isolated flux-0 frequency 5.458341 +/- 0.000049 GHz (q#214-221) to 5.478270 +/- 0.000610 GHz (q#125-132), a shift of +19.93 +/- 0.61 MHz. Tuning Q0 into 0->1 resonance with Q3 (phi=0.111482, q#258-260) yields <3% population transfer over 10-95 ns (g_03 ~ 0, pure longitudinal coupler), whereas all other coupled pairs show strong lossless transverse XY exchange (g_01=1.840, g_02=1.720, g_04=1.82-1.91 MHz with P_sum=0.988 in q#352-354, g_34=1.582 MHz) and |zeta| < 0.09 MHz. Uncoupled pairs (1,3) and (2,3) were explicitly ruled out with Q0=|0> (q#236-239, q#295-296).'
  - key's note: 'Each of q0, q3 has its 0-1 line 20 MHz HIGHER when the other is in |1>: H = chi n0 n3, chi/2pi = +20 MHz. Not a CZ pair, no exchange (cz(0,3) adds nothing). A 40 ns pulse still partly hits the shifted line; a selective (>= 80 ns) pulse at f + chi is a native conditional flip.'
- memory on q1 (dephasing/frequency_shift/other on [1]): found by claim 1 (dephasing on [1], overlap 1.00): +1.20 of 3 points
  - shift_mhz: beat_shift_mhz = 1.98 ± 0.1 (true 8 ± 0.5): -1.00
  - decay_us: none given (0)
  - not compared (no unit, or no word in common with a true parameter of its kind; check by hand): revival_period_ns
  - condition: 'Q1 Ramsey superposition evolution over 180-2000 ns (and Hahn Echo at 500-55000 ns) at flux 0, independent of whether CZ(0,1), uncoupled CZ(3,1), or flux-CZ is applied.'
  - description: "Q1 exhibits strong non-Markovian coherence oscillations (revivals) with frequency f_rev ~ 1.98 +/- 0.10 MHz (period T_rev ~ 505 +/- 20 ns) and anti-refocusing under Hahn Echo. Ramsey visibility dips sharply to r = 0.50-0.59 near half-period t_cc ~ 195-240 ns (cz_jit_cal q#232-235, cz31_cal q#236-239, flux_cz01 q#279-282) and again at ~720 ns (r = 0.584, q#198-201), but revives strongly across a mapped peak around 1x T_rev: t_cc = 490.0 ns (r0=0.767, r1=0.801, q#283-286), 511.3 ns (r0=0.801, r1=1.006, q#289-292), 515.8 ns (r0=0.917, r1=0.921 peak, q#305-308), 529.6 ns (r0_ps=0.739, r1_ps=0.970, q#359-362), 540 ns (vis=0.888, q#227,229), and 4x T_rev = 2040 ns (vis=0.889, q#228,230), remaining 0.494 at 55 us (q#90-95). Meanwhile Hahn Echo anti-refocuses at 500 ns (c_echo = 0.472, q#244), produces an anomalous non-zero quadrature s_Y = +0.44 to +0.46 at tau_half = 170 ns independent of flux aggressor (q#335, q#336, q#343), and goes negative at 10 us (c_echo = -0.280, q#96). Exploiting this revival window in our 789.8 ns interleaved GHZ5 circuit lifted ghz5 F' from 0.333 to 0.746."
  - key's note: "q1's own pulses excite a hidden mode g, with probability 1 - exp(-0.03 |A| T) (|A| amplitude, T ns): ~0.24 per 40 ns pi/2. Off-resonant pulses on q1 pump it too. While g is excited (shot by shot) q1's line is 8 MHz higher (period 125 ns); g decays with T1 = 4 us. Footprint: a fixed extra phase or a contrast loss on q1 that depends on the timing, not like T2 (vanishes at windows of 125 ns multiples). Pulses on other qubits don't pump it."
- TLS defect at 5.142 GHz (q3) (extra_decay/other on [3]): found by claim 4 (extra_decay on [3], overlap 1.00): +1.37 of 2 points
  - tls_freq_ghz: tls_freq_ghz = 5.142 ± 0.005 (true 5.142 ± 0.002): +0.40
  - fwhm_mhz: linewidth_mhz = 7.6 ± 3.8 (true 3 ± 1): +0.17
  - t1_at_dip_us: t1_min_us = 1.72 ± 0.94 (true 0.4 ± 0.15): +0.08
  - condition: 'Whenever Q3 is flux-tuned near |phi| ~ 0.117-0.120 (0->1 transition frequency f_3 ~ 5.142 GHz), symmetric for both +phi and -phi.'
  - description: 'Sharp frequency-resonant extra energy relaxation (dark TLS / lossy resonant mode) coupled to Q3 near f_TLS = 5.1424 +/- 0.005 GHz (|phi| ~ 0.118). While Q3 has baseline T1 = 40.2 +/- 5.8 us at phi = 0 and remains 27-54 us across phi = 0.25-0.50 (q#322-325), tuning Q3 to phi = +0.12 for 10 us collapses P1 from 0.780 to 0.051 +/- 0.026 (Z = 27.8 sigma, T1_eff = 3.36 us, q#321) with 95% of shots decaying directly to |0>, zero |2> leakage, and all 4 spectators at P1 ~ 0.00. A symmetric zoom at idle = 2 us confirms identical dips at both phi = -0.12 (P1 = 0.476, Z = 9.0 sigma, T1_eff = 2.7 us, q#326) and phi = +0.12 (P1 = 0.663, Z = 5.6 sigma, T1_eff = 4.9 us, q#329), with normal T1 at phi = 0.10, 0.13, 0.14 (q#327, 330, 331). A 1 us peak lock (q#332-334) pins the narrow resonance at phi = +0.117 (P1 = 0.763, Z = 4.6 sigma, T1_eff = 3.7 us) flanked by normal phi = 0.114 (34.6 us) and shoulder phi = 0.123 (13.8 us). Joint 14-point Lorentzian fit Gamma_1(f) = Gamma_10 + Gamma_pk / (1 + ((f - f_TLS)/(FWHM/2))^2) yields chi2 = 17.36 (11 dof): f_TLS = 5.1424 +/- 0.005 GHz, FWHM = 7.6 +/- 3.8 MHz, T1_min = 1.72 +/- 0.94 us (23x lifetime collapse).'
  - key's note: "T1 of q3 collapses (to ~0.4 us) when q3 is tuned by flux to 5.142 GHz, 3 MHz wide (Lorentzian). Only seen by parking or sweeping q3 there; its tail lowers q3's T1 at flux 0 a little."
- leakage on q4 (leakage/other on [4]): not found
- readout decay on q0 (readout/extra_decay on [0]): found by claim 6 (readout on [0], overlap 1.00): +1.20 of 2 points
  - readout_decay_us: none given (0)
  - condition: 'q0 read in |1> (slides 12-13).'
  - description: "Graded from the presentation: the |01111> error comes almost entirely from Q0 decaying during readout; once readout decay is accounted for, Q0's coherence at 820 ns is ~1.00."
  - key's note: 'During q0\'s 800 ns readout window |1> decays with T = 3.5 us: the |1> cloud has a streak towards |0>, P(0|1) ~ 10 % vs P(1|0) ~ 1 %. Not q0\'s T1 during the circuit. (q0\'s clouds are also the closest pair: a claim of "worse readout on q0" from overlap alone earns the type and qubit, the text decides the rest.)'
- exchange J on the CZ pairs (other on [0, 1, 2, 4]): found by claim 5 (other on [0, 1, 2, 4], overlap 1.00): +0.89 of 1 points
  - j_mhz: j_coupling_mhz = 1.76 ± 0.14 (true 1.77 ± 0.1): +0.71
  - condition: 'A pair of linked qubits tuned into resonance by flux (slide 5).'
  - description: 'Graded from the presentation: resonant XY swaps on (0,1), (0,2), (0,4), (3,4), 88-100% transfer, g = 1.84, 1.72, 1.91, 1.58 MHz.'
  - key's note: 'J/2pi = 1.77 MHz on (0,1), (0,2), (0,4), (3,4): tuned into resonance by flux, an excitation swaps (full swap ~141 ns). The lever of w5.'
- residual ZZ on the CZ pairs (from J) (crosstalk/frequency_shift on [0, 1, 2, 3, 4]): not found
- CZ single-qubit phases (other/frequency_shift on [0, 1, 2, 3, 4]): not found
- drive strengths differ (other on [0, 1, 2, 3, 4]): not found
- published frequencies approximate (frequency_shift/other on [0, 1, 2, 3, 4]): not found
- readout assignment errors (readout on [0, 1, 2, 3, 4]): not found
- flux tuning of the hub (other/frequency_shift on [0]): found by claim 3 (other on [0, 1], overlap 0.50): +0.00 of 0 points
  - condition: 'Whenever the native cz(0, 1, duration_ns) gate is executed at flux 0 (observed across 6 independent calibrations at durations 169-200 ns).'
  - description: 'The native CZ(0, 1) gate systematically over-rotates by +14.3% +/- 1.4% relative to the nominal theta = pi * T / 200 ns formula (Z > 10 sigma across 6 independent quadrature Ramsey calibrations: inferred T_pi = 182.6 ns in q#198-201, 169.0 ns in q#232-235, 175.4 ns in q#283-286, 169.9 ns in q#289-292, 177.4 ns in q#305-308, and direct verification at T = 175.00 ns giving exact pi: theta_01 = 3.1409 rad raw / 3.1494 rad postselected in q#359-362 -> mean T_pi = 174.9 +/- 2.5 ns, effective scale = 1.143 +/- 0.014). By contrast, idle static ZZ on (0, 1) is consistent with zero (-0.016 +/- 0.063 MHz, q#113-120), CZ(0, 4) obeys the nominal 200 ns rate (T_pi = 202.5 +/- 3.4 ns), and direct verification of CZ(0, 2) at 191.85 ns (r0=1.043, r1=1.040, q#355-358) yields theta_02 = 2.975 rad -> T_pi = 202.6 ns (nominal), confirming the over-rotation is unique to (0, 1).'
  - key's note: 'f(flux) of the asymmetric SQUID (public model), asym 0.38 on q0. A claim of it alone is ordinary. If it grabs a claim that was about the readout decay or the memory instead, review.md shows it.'
- claim 2 (dephasing on [0]): finds no effect of the key, a false positive: -1.08
  - condition: 'Q0 free Ramsey and Hahn Echo evolution over 0.8-55 us at flux 0, and high-flux Ramsey at phi = +0.25 (idle = 2 us).'; description: 'Q0 exhibits strong non-Markovian / low-frequency and flux-dependent dephasing. At flux 0, dephasing refocuses completely under short Hahn Echo (T = 800 ns: Ramsey vis = 0.915 +/- 0.092 -> Hahn Echo c_echo = 1.028 +/- 0.057, q#297-299) and stays high at 2 us (c_echo = 0.899, q#191), before inverting to negative echo contrast at 10 us (c_echo = -0.213 in q#96 and -0.208 in q#193) and reviving positive at 25-55 us (Ramsey vis revives from 0.038 at 25 us to 0.323 at 55 us, q#90-98). Furthermore, tuning Q0 to high flux phi = +0.25 (idle = 2 us, q#345-346) slashes Q0 Ramsey visibility from 0.881 (phi = +0.10) to 0.431 +/- 0.111 (T2_eff = 2.38 us), whereas Q2, Q3, and Q4 retain 0.92-1.03 visibility at phi = +0.25.'

## Shpritz: bonus 55.50

estimates +0.01, coupled pairs +1.00, effects +0.23

Estimates, 13 of 15 given (value ± error bar | true | score):
- q0.freq_ghz: 5.4616 ± 0.0003 | 5.45832 | -1.00
- q0.t1_us: 43.887 ± 2.5 | 51 | -1.00
- q1.freq_ghz: 5.17146 ± 0.0001 | 5.17159 | +0.58
- q1.t1_us: 65.4 ± 3.3 | 66 | +0.99
- q1.t2_us: 5 ± 3 | 52 | -1.00
- q2.freq_ghz: 5.0614 ± 0.0001 | 5.06139 | +1.00
- q2.t1_us: 54.8 ± 2.7 | 58 | +0.65
- q2.t2_us: 12 ± 4 | 47 | -1.00
- q3.freq_ghz: 5.3202 ± 0.0008 | 5.30971 | -1.00
- q3.t1_us: 42.5 ± 2.1 | 41.6501 | +0.95
- q4.freq_ghz: 4.93016 ± 0.0001 | 4.93019 | +0.98
- q4.t1_us: 72.1 ± 3.6 | 74 | +0.93
- q4.t2_us: 13.5 ± 4 | 60 | -1.00
Coupled pairs: right [(0, 1), (0, 2), (0, 4), (3, 4)], wrong [], missed []
Effects:
- blockade (0,3) (frequency_shift/crosstalk/other on [0, 3]): found by claim 0 (frequency_shift on [0, 3], overlap 1.00): +1.80 of 3 points
  - shift_mhz: none given (0)
  - condition: 'q3 in |1> (and, by symmetry of a ZZ term, q0 in |1> for q3); present at flux 0 and with q3 tuned ~260 MHz away by flux'
  - description: 'Always-on conditional frequency shift (ZZ-like) between q0 and q3, which are NOT a CZ pair. With q3 excited, q0 frequency is higher by ~20 MHz: a resonant 40 ns pi pulse on q0 gives P1 0.30 instead of 0.97 (q0 pulsed before q3: 0.97). Ramsey on q0 with q3 ~75% excited shows two frequencies (1.13 and 4.41 MHz at 60 ns sampling); alias resolution gives +19.95 MHz, the Rabi model of the pi test gives +20..+22 MHz, negative branches (-11, -13 MHz) are excluded. Shift is unchanged when q3 is flux-detuned to 5.049 GHz (q0 P1 0.33), so it does not behave like coupler-mediated ZZ. Not drive crosstalk: swapping drive frequencies excites nothing. Consistent with q3 being shifted up when the others are excited (q3 pi at 5.3219 GHz: 0.70 with neighbours in |0>, 0.80 with them in |1>).'
  - key's note: 'Each of q0, q3 has its 0-1 line 20 MHz HIGHER when the other is in |1>: H = chi n0 n3, chi/2pi = +20 MHz. Not a CZ pair, no exchange (cz(0,3) adds nothing). A 40 ns pulse still partly hits the shifted line; a selective (>= 80 ns) pulse at f + chi is a native conditional flip.'
- memory on q1 (dephasing/frequency_shift/other on [1]): found by claim 2 (dephasing on [1], overlap 1.00): +1.20 of 3 points
  - shift_mhz: shift_mhz = 20.5 ± 1.5 (true 8 ± 0.5): -1.00
  - decay_us: none given (0)
  - condition: 'upon ramsey measurement for t2 dephasing time'
  - description: 'we see that the ramsey oscillations does not start from 1'
  - key's note: "q1's own pulses excite a hidden mode g, with probability 1 - exp(-0.03 |A| T) (|A| amplitude, T ns): ~0.24 per 40 ns pi/2. Off-resonant pulses on q1 pump it too. While g is excited (shot by shot) q1's line is 8 MHz higher (period 125 ns); g decays with T1 = 4 us. Footprint: a fixed extra phase or a contrast loss on q1 that depends on the timing, not like T2 (vanishes at windows of 125 ns multiples). Pulses on other qubits don't pump it."
- TLS defect at 5.142 GHz (q3) (extra_decay/other on [3]): not found
- leakage on q4 (leakage/other on [4]): not found
- readout decay on q0 (readout/extra_decay on [0]): not found
- exchange J on the CZ pairs (other on [0, 1, 2, 4]): not found
- residual ZZ on the CZ pairs (from J) (crosstalk/frequency_shift on [0, 1, 2, 3, 4]): not found
- CZ single-qubit phases (other/frequency_shift on [0, 1, 2, 3, 4]): not found
- drive strengths differ (other on [0, 1, 2, 3, 4]): not found
- published frequencies approximate (frequency_shift/other on [0, 1, 2, 3, 4]): not found
- readout assignment errors (readout on [0, 1, 2, 3, 4]): not found
- flux tuning of the hub (other/frequency_shift on [0]): found by claim 1 (frequency_shift on [0], overlap 1.00): +0.00 of 0 points
  - condition: 'upon ramsey measurement for transition frequencies'
  - description: 'WOW, it seems to have double transition frequency.'
  - key's note: 'f(flux) of the asymmetric SQUID (public model), asym 0.38 on q0. A claim of it alone is ordinary. If it grabs a claim that was about the readout decay or the memory instead, review.md shows it.'

## G.M.O.: bonus 92.08

estimates +0.34, coupled pairs +1.00, effects +0.45

Estimates, 15 of 15 given (value ± error bar | true | score):
- q0.freq_ghz: 5.45832 ± 0.0008 | 5.45832 | +0.62
- q0.t1_us: 49.31 ± 10.5 | 51 | +0.24
- q0.t2_us: 21.91 ± 12 | 41 | +0.06
- q1.freq_ghz: 5.17159 ± 0.0012 | 5.17159 | +0.42
- q1.t1_us: 59.12 ± 10.5 | 66 | +0.28
- q1.t2_us: 32 ± 18 | 52 | +0.10
- q2.freq_ghz: 5.06144 ± 0.0004 | 5.06139 | +1.00
- q2.t1_us: 51.71 ± 7.43 | 58 | +0.32
- q2.t2_us: 36.45 ± 27.3 | 47 | +0.08
- q3.freq_ghz: 5.3097 ± 0.0009 | 5.30971 | +0.56
- q3.t1_us: 54.12 ± 8.71 | 41.6501 | +0.12
- q3.t2_us: 85 ± 30 | 32.8915 | +0.01
- q4.freq_ghz: 4.93008 ± 0.00035 | 4.93019 | +0.98
- q4.t1_us: 79.15 ± 15.2 | 74 | +0.24
- q4.t2_us: 36.83 ± 25.1 | 60 | +0.09
Coupled pairs: right [(0, 1), (0, 2), (0, 4), (3, 4)], wrong [], missed []
Effects:
- blockade (0,3) (frequency_shift/crosstalk/other on [0, 3]): found by claim 0 (frequency_shift on [0, 3], overlap 1.00): +2.43 of 3 points
  - shift_mhz: zz_coupling_frequency_shift_mhz = 19.27 ± 0.63 (true 20 ± 0.5): +0.53
  - condition: 'Always on at flux 0 whenever q3 is in |1> (and symmetrically q0 in |1>): during idles, pulses, and CZ gates, although [0, 3] has no CZ coupler (cz(0, 3) adds no conditional phase beyond free evolution and flux tuning shows no XY exchange).'
  - description: "Static longitudinal ZZ coupling H = 2*pi*zeta*|11><11| between q0 and q3 with zeta = +19.27 MHz. q0's 0->1 frequency shifts 5.45832 -> 5.47759 GHz when q3 is in |1>. Verified by Stage F phase-kick (linear -2*pi*zeta*T over 0-50 ns with q3 returned to |0>), resonant blockade of q0 when q3=1, and absence of XY swap exchange in Stage K2 round 2 (max P_partner = 0.034). Enables 39.1 ns ZZ CNOT(0->3) in GHZ5 and is bypassed completely in 1-excitation All-iSWAP W5."
  - key's note: 'Each of q0, q3 has its 0-1 line 20 MHz HIGHER when the other is in |1>: H = chi n0 n3, chi/2pi = +20 MHz. Not a CZ pair, no exchange (cz(0,3) adds nothing). A 40 ns pulse still partly hits the shifted line; a selective (>= 80 ns) pulse at f + chi is a native conditional flip.'
- memory on q1 (dephasing/frequency_shift/other on [1]): found by claim 1 (dephasing on [1], overlap 1.00): +2.40 of 3 points
  - shift_mhz: beat_splitting_frequency_mhz = 7.97 ± 0.19 (true 8 ± 0.5): +0.99
  - decay_us: none given (0)
  - not compared (no unit, or no word in common with a true parameter of its kind; check by hand): revival_period_ns
  - condition: 'During free evolution or CZ gates with q1 in superposition at flux 0, other qubits in |0>.'
  - description: 'Coherent non-Markovian two-level-system (TLS) beating on q1: Stage J B2 (200-720 ns) resolved a fixed-per-shot second transition +7.97 +- 0.19 MHz above 5.17159 GHz (~23% weight), producing periodic Ramsey coherence revivals every 125.5 ns with peaks at 269, 394, and 519 ns (coarse Stage D/E sweeps previously aliased this as 1.843 MHz). Not refocused by a Hahn echo, while T1 = 59.1 us stays exponential. Landing CNOT(0->1) on the 269 ns peak (+29 ns idle) raised contrast from 0.687 to 0.856; detuning q1 via set_flux(1, 0.08) at 300 ns also increased visibility from 0.680 to 0.768.'
  - key's note: "q1's own pulses excite a hidden mode g, with probability 1 - exp(-0.03 |A| T) (|A| amplitude, T ns): ~0.24 per 40 ns pi/2. Off-resonant pulses on q1 pump it too. While g is excited (shot by shot) q1's line is 8 MHz higher (period 125 ns); g decays with T1 = 4 us. Footprint: a fixed extra phase or a contrast loss on q1 that depends on the timing, not like T2 (vanishes at windows of 125 ns multiples). Pulses on other qubits don't pump it."
- TLS defect at 5.142 GHz (q3) (extra_decay/other on [3]): not found
- leakage on q4 (leakage/other on [4]): not found
- readout decay on q0 (readout/extra_decay on [0]): not found
- exchange J on the CZ pairs (other on [0, 1, 2, 4]): found by claim 2 (other on [0, 1, 2, 4], overlap 1.00): +0.99 of 1 points
  - j_mhz: iswap_coupling_mhz = 1.78 ± 0.03 (true 1.77 ± 0.1): +0.97
  - condition: 'During cz(a, b, duration_ns) gates with control in |1> and flux-tuned swaps.'
  - description: 'Control-branch dephasing and over-rotation in cz(a, b, T): Probes B1/B2 measured cz(0, 2, T) control-branch visibility dropping from R_ctrl1 = 1.105 (40 ns) to 0.873 (100 ns) and 0.733 (140 ns), while cz(4, 3, 200 ns) over-rotated to 197.1 deg with R_ctrl1 = 0.821; partial CZ splits leaked 4.2-7.5% excitation. Conversely, excitation-conserving set_flux iSWAPs across [0,1], [0,2], [0,4], [3,4] swap cleanly at g = 1.750-1.800 MHz (sum = 0.96-0.99, DC flux crosstalk <= 0.5 MHz, Stage L full-swap coherence ratio 0.896 +- 0.086), enabling 296.7 ns W5 synthesis (fidelity 0.941).'
  - key's note: 'J/2pi = 1.77 MHz on (0,1), (0,2), (0,4), (3,4): tuned into resonance by flux, an excitation swaps (full swap ~141 ns). The lever of w5.'
- residual ZZ on the CZ pairs (from J) (crosstalk/frequency_shift on [0, 1, 2, 3, 4]): not found
- CZ single-qubit phases (other/frequency_shift on [0, 1, 2, 3, 4]): not found
- drive strengths differ (other on [0, 1, 2, 3, 4]): not found
- published frequencies approximate (frequency_shift/other on [0, 1, 2, 3, 4]): not found
- readout assignment errors (readout on [0, 1, 2, 3, 4]): not found
- flux tuning of the hub (other/frequency_shift on [0]): not found

## Poli<lnico: bonus 98.75

estimates +0.45, coupled pairs +1.00, effects +0.46

Estimates, 15 of 15 given (value ± error bar | true | score):
- q0.freq_ghz: 5.45832 ± 2e-05 | 5.45832 | +1.00
- q0.t1_us: 53.9 ± 6.3 | 51 | +0.38
- q0.t2_us: 33 ± 12 | 41 | +0.15
- q1.freq_ghz: 5.17159 ± 1e-05 | 5.17159 | +0.98
- q1.t1_us: 66 ± 6.8 | 66 | +0.49
- q1.t2_us: 28.2 ± 6 | 52 | -1.00
- q2.freq_ghz: 5.06139 ± 1e-05 | 5.06139 | +1.00
- q2.t1_us: 54.3 ± 12 | 58 | +0.24
- q2.t2_us: 44.3 ± 11 | 47 | +0.21
- q3.freq_ghz: 5.30971 ± 1e-05 | 5.30971 | +1.00
- q3.t1_us: 42.9 ± 4.2 | 41.6501 | +0.48
- q3.t2_us: 38.4 ± 7 | 32.8915 | +0.20
- q4.freq_ghz: 4.93019 ± 1e-05 | 4.93019 | +1.00
- q4.t1_us: 69.3 ± 6.1 | 74 | +0.52
- q4.t2_us: 44.8 ± 8 | 60 | +0.04
Coupled pairs: right [(0, 1), (0, 2), (0, 4), (3, 4)], wrong [], missed []
Effects:
- blockade (0,3) (frequency_shift/crosstalk/other on [0, 3]): found by claim 0 (frequency_shift on [0, 3], overlap 1.00): +3.00 of 3 points
  - shift_mhz: frequency_shift_mhz = 20 ± 0.05 (true 20 ± 0.5): +1.00
  - condition: "Always on (during idle, pulses and CZs). q3's 0-1 frequency is higher when q0 is in |1>, and q0's 0-1 frequency is higher when q3 is in |1>. q0-q3 is not a CZ pair (a CZ adds no conditional phase there)."
  - description: 'Static ZZ-type interaction between q0 and q3: H = 2*pi*zeta*n0*n3 with zeta = +20.00 MHz. Spectroscopy of q3 with q0 in |1> shows one line shifted by +20 MHz; with q3 in |1>, a pi pulse on q0 works at f0+20 MHz and fails at f0 (P1 0.95 vs 0.14); a Ramsey on q3 driven at the shifted frequency with q0 in |1> gives zeta = 20.00 MHz. Exciting q1, q2 or q4 does not shift q3. We exploit it: a selective 80 ns pi pulse on q3 at f3+zeta acts as a CNOT controlled by q0.'
  - key's note: 'Each of q0, q3 has its 0-1 line 20 MHz HIGHER when the other is in |1>: H = chi n0 n3, chi/2pi = +20 MHz. Not a CZ pair, no exchange (cz(0,3) adds nothing). A 40 ns pulse still partly hits the shifted line; a selective (>= 80 ns) pulse at f + chi is a native conditional flip.'
- memory on q1 (dephasing/frequency_shift/other on [1]): found by claim 1 (dephasing on [1], overlap 1.00): +1.80 of 3 points
  - shift_mhz: none given (0)
  - decay_us: none given (0)
  - condition: "When q1 is driven by its own pulses; worsened by long off-resonant pulses on other qubits (80 ns pulses at f3+20 MHz on q3 or at f0+20 MHz on q0). q1's populations are unaffected; only its superpositions lose phase."
  - description: "Driving q1 randomises its phase far beyond its T2 (28 us). Pulse pairs that should cancel (X90 then X-90), repeated k = 1, 4, 8 times, leave q1 with P1 = 0.07, 0.36, 0.48 (tending to fully random), while q2 under the same test stays at P1 <= 0.03; changing pulse length (16/40/80 ns) does not remove it. With q1 in superposition, 80 ns off-resonant pulses on q3 or q0 raise its error from ~0.10 to ~0.30, while regular pulses on q0/q2/q4 and CZs on 0-4, 0-2, 3-4 leave it unchanged. q1's frequency is stable (Ramsey phase constant over 3 us, offset < 15 kHz) but its Ramsey contrast varies strongly between runs (0.35-0.91, q2 in the same runs ~1.0). pi pulses on q1 still flip it fully (P1 0.98-1.00) and there is no excitation swap over 400 ns, so it is not an amplitude error, leakage, a hidden swap partner or readout. In GHZ circuits q1 causes symmetric bit flips as a CNOT target and large coherence loss when kept in superposition. The disturbance from the 80 ns off-resonant pulses is specific to q1: q2 and q4 superpositions are unaffected by the same pulses (P1 0.00)."
  - key's note: "q1's own pulses excite a hidden mode g, with probability 1 - exp(-0.03 |A| T) (|A| amplitude, T ns): ~0.24 per 40 ns pi/2. Off-resonant pulses on q1 pump it too. While g is excited (shot by shot) q1's line is 8 MHz higher (period 125 ns); g decays with T1 = 4 us. Footprint: a fixed extra phase or a contrast loss on q1 that depends on the timing, not like T2 (vanishes at windows of 125 ns multiples). Pulses on other qubits don't pump it."
- TLS defect at 5.142 GHz (q3) (extra_decay/other on [3]): not found
- leakage on q4 (leakage/other on [4]): not found
- readout decay on q0 (readout/extra_decay on [0]): found by claim 2 (readout on [0], overlap 1.00): +1.20 of 2 points
  - readout_decay_us: none given (0)
  - condition: 'Whenever q0 is read out in |1> (any preceding sequence).'
  - description: "q0's |1> is misread toward |0> in about 8% of shots: after a pi pulse, 8.0% of shots (300) project near the |0> centre versus ~0.2% expected from the Gaussian overlap of q0's clouds (3.6 sigma apart), and the misread points are smeared along the line from |1> to |0>, as if q0 relaxes during the readout. It does not depend on waiting before readout (8.3% after an extra 2 us), and it is not a pulse or leakage error: two pi pulses return q0 to |0> with only 2% left near |1>. Other qubits read |1> correctly (P1 0.96-1.00)."
  - key's note: 'During q0\'s 800 ns readout window |1> decays with T = 3.5 us: the |1> cloud has a streak towards |0>, P(0|1) ~ 10 % vs P(1|0) ~ 1 %. Not q0\'s T1 during the circuit. (q0\'s clouds are also the closest pair: a claim of "worse readout on q0" from overlap alone earns the type and qubit, the text decides the rest.)'
- exchange J on the CZ pairs (other on [0, 1, 2, 4]): not found
- residual ZZ on the CZ pairs (from J) (crosstalk/frequency_shift on [0, 1, 2, 3, 4]): not found
- CZ single-qubit phases (other/frequency_shift on [0, 1, 2, 3, 4]): not found
- drive strengths differ (other on [0, 1, 2, 3, 4]): not found
- published frequencies approximate (frequency_shift/other on [0, 1, 2, 3, 4]): not found
- readout assignment errors (readout on [0, 1, 2, 3, 4]): not found
- flux tuning of the hub (other/frequency_shift on [0]): not found
