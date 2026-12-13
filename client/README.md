# qhack client

A small Python client for **The Alien Quantum Chip**. One file, `qhack_client.py`: Python ≥ 3.9 and NumPy.
The example `rabi_sweep.py` also needs matplotlib. The full rules and the API are in the participant handout.

```python
# Set QHACK_URL and QHACK_API_KEY first (environment variables), or pass them to Device(url, key).
from qhack_client import Device, pulse, cz, idle, set_flux

dev = Device()
info = dev.info()  # what you may know about the chip (free)
f0 = info["approx_frequencies_ghz"][0]
ops = [pulse(0, amplitude=0.3, frequency_ghz=f0, duration_ns=40)]
dev.quote(ops, measure=[0], shots=500)  # price it (free)
res = dev.run(ops, measure=[0], shots=500)  # run it: its cost is added to your Q
res[0]  # complex IQ points of qubit 0, one per shot: I + 1j*Q
dev.status()  # Q, efficiency, scores
```

| Charged (adds to Q) | Free |
|---|---|
| `run`, `calibration`, `submit_task` | `info`, `pricing`, `quote`, `quote_time`, `status`, `history`, `last_queries`, `result`, `leaderboard`, `submit_discovery` |

- **Lost the answer to a charged call?** Don't just retry: you could pay twice. Look at `dev.last_queries()`.
  `pending` means it's still running: look again later. `ok` means it's done: download an experiment's result
  again for free with `dev.result(n)` (calibration reports and task scores are in the history itself). `error`
  means it failed and was not charged: you can send it again.
- **"429 too many requests"** is never charged: the client waits and retries by itself (up to 60 s).
- NumPy numbers and arrays can go straight into the operations. NaN or infinity is refused before sending.

Example: `python rabi_sweep.py --qubit 0 --points 21 --shots 200` prices the sweep, asks, runs it and saves a plot
of the raw IQ points. `rabi_sweep.ipynb` is the same example as a Jupyter notebook, one step per cell.
