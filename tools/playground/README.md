# Physics playground (local, development only)

A web page to see and check the physics of the chip, running the **real** simulator (`src/qhack/physics`).
It shows HIDDEN parameters: never expose it to participants.

```powershell
.venv\Scripts\python tools\playground\server.py                 # dev device, opens http://127.0.0.1:8765
.venv\Scripts\python tools\playground\server.py device_configs\other.yaml --port 8800 --no-browser
```

Tabs: chip map (layout with exchange J and blockade χ, tuning curves, levels, couplings at a flux: which
exchange transitions are near/far, dispersive ZZ, conditional collisions), the qubit (exact transmon potential, wavefunctions, charge
basis), drive pulse lab (envelope, DRAG, lab-frame wave, spectrum vs transitions, populations and Bloch
trajectory during the pulse), experiments (Rabi, spectroscopy, Ramsey, T1, echo, DRAG, CZ phase, blockade
spectroscopy with the control in |0>/|1>, exchange swap at resonance, memory: k identical pulses and fading after a pump, T1 vs frequency (TLS defect), each with the textbook curve overlaid;
deep link: `http://127.0.0.1:8765/?sweep=blockade&q=2`, add `&run=1` to run it), flux spectroscopy map, readout (IQ clouds, assignment matrix, resonator illustration),
circuit on the full chip (same JSON as the API, presets incl. textbook GHZ5).

Edit parameters in the left panel; the device file is never written. To keep a change: "Export YAML", copy the
values into the device file and add a line under `CHANGES` (what, why, what you saw).

Files: `server.py` (FastAPI, localhost only) → `analysis.py` (all computations) → `qhack.physics`.
Physics: `docs/physics_notes.pdf`. Plotly is loaded from its CDN (internet needed the first time).
