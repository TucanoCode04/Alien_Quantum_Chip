# Artifact X-5: The Alien Quantum Chip

![Artifact X-5](docs/images/title.png)

The **QubiTO** student team's challenge for **QuTOHack 2026** (Turin, 12–13 December 2026, 24 hours non-stop).

Teams got remote access to a **simulated 5-qubit superconducting chip** and nothing else: no wiring diagram, scrambled
qubit labels, approximate frequencies. They operated it like a real lab, sending pulse sequences and getting back raw
readout data, and had to **work out how the chip behaves, then make it prepare two entangled states**. Every
experiment cost points.

The twist: besides ordinary, textbook physics, the chip follows a few **"alien" hidden laws** that no textbook (and no
AI assistant) knows about. Teams that discovered them could use them to beat the textbook circuits.

## How it works

Teams drive the chip with four operations, in hardware units, and read every qubit at the end:

![Four operations, then readout](docs/images/operations.png)

The readout gives raw IQ points, one per shot: teams build their own classifiers, as in a real lab.

![Raw IQ points, not bits](docs/images/iq_readout.png)

Two target tasks, with unlimited attempts:

![Two tasks, 500 points](docs/images/tasks.png)

Every query costs query units `Q`, which shrink the score: `live_score = Σ points × F′ × 1/(1 + Q/600)`, where `F′`
measures how far a team beats the textbook circuit. At the end, a **discovery report** (the hidden laws, the coupled
pairs, the chip's parameters with error bars) adds a **law bonus** of up to 175 points.

![Understanding pays at the end](docs/images/scoring.png)

## Spoilers: the chip, revealed

<details>
<summary>The layout and the hidden laws (click to open)</summary>

![The chip, revealed](docs/images/chip_revealed.png)

![The hidden laws, and who found them](docs/images/hidden_laws.png)

The full design, with every law, is in [alien-quantum-computer-spec.md](alien-quantum-computer-spec.md) (§5); the
physics, derived step by step, in [docs/physics_notes.pdf](docs/physics_notes.pdf); the chip itself in
[device_configs/challenge_device.yaml](device_configs/challenge_device.yaml); a full solution in
[notebooks/reference_solution.ipynb](notebooks/reference_solution.ipynb).

</details>

## Results

![The final leaderboard](docs/images/final_leaderboard.png)

| # | Team | Q | Live | Law bonus | Lagrange | Final |
|---|---|---|---|---|---|---|
| 1 | Pretty Entangled Tardigrades | 175.7 | 308.36 | 93.63 | +8 | **409.99** |
| 2 | G.M.O. | 189.4 | 307.85 | 92.08 | – | **399.93** |
| 3 | Poli<lnico | 158.1 | 266.45 | 98.75 | – | **365.20** |
| 4 | Shpritz | 421.5 | 190.72 | 58.12 | – | **248.84** |

The Lagrange column is a bonus for also running the circuits on PoliTO's real quantum computer, Lagrange. The graded
reports and the grader's review are in [final/](final/).

## What's in this repository

| Path | What it is |
|---|---|
| [alien-quantum-computer-spec.md](alien-quantum-computer-spec.md) | The design: the chip, the hidden laws, the scoring, what was decided and why |
| [src/qhack/physics/](src/qhack/physics/) | The simulator: transmons, flux, CZ, decoherence, IQ readout and the hidden laws, checked against QuTiP |
| [src/qhack/platform/](src/qhack/platform/) | The FastAPI server: teams, keys, query cost, live leaderboard, discovery reports, grading, admin CLI |
| [src/qhack/contracts/](src/qhack/contracts/) | The API's data models (Pydantic), shared by the server and the client |
| [client/](client/) | The participant client and a first experiment (Rabi sweep), as a script and a notebook |
| [docs/participant_handout.md](docs/participant_handout.md) | Everything the teams were given |
| [device_configs/](device_configs/) | The challenge chip and two development chips |
| [grader_key.yaml](grader_key.yaml) | The key the discovery reports were graded with |
| [notebooks/](notebooks/) | The reference solution: proof the challenge is solvable |
| [deploy/](deploy/) | The Docker image, the runbook, the smoke test and the load test |
| [presentations/](presentations/) | The briefing and results decks |
| [tests/](tests/) | 466 tests, the physics checked against two independent QuTiP references |

## Run it yourself

With Docker, on a development chip with real physics and one hidden law (http://localhost:8000):

```bash
docker build -f deploy/Dockerfile -t qhack .
docker run -d --name qhack -p 8000:8000 -v qhdata:/data \
  -e SIMULATOR=physics -e DEVICE_CONFIG=/app/device_configs/physics_dev_device.yaml qhack
docker exec qhack python -m qhack.platform.cli create-team "My team"   # prints the team's key
```

To play the real challenge, mount [device_configs/challenge_device.yaml](device_configs/challenge_device.yaml) into the
container and point `DEVICE_CONFIG` at it (see [deploy/README.md](deploy/README.md) §2). Then follow the handout's
quickstart with `http://localhost:8000` as the server (the event's server will not stay online).

For development, with Python 3.12:

```bash
python -m venv .venv && .venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e . --group dev
.venv/bin/python -m pytest
.venv/bin/uvicorn qhack.platform.main:app --reload
```

[GUIDE.md](GUIDE.md) walks through everything step by step; [PLAN.md](PLAN.md) describes the code.

## Credits

Built by **Davide Donati** (the physics) and **Filippo Barattero** (the platform) for QubiTO, the quantum student team
of Politecnico di Torino. Thanks to the four teams who spent 24 hours on the chip.

## Licence

MIT: see [LICENSE](LICENSE). The teams' discovery reports in [final/](final/) are their own work.
