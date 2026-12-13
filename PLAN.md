# Project Plan: Codebase and Status

> What & why: [`alien-quantum-computer-spec.md`](alien-quantum-computer-spec.md). This file covers **how it's built**.
> Two people, ~3–4 days. No schedule: just the parts and their status.

## 1. Architecture

```text
participants ──HTTPS──▶  platform/ (FastAPI)  ──▶  Simulator  ──▶  IQ points
                              │                      ▲
                              ▼                      │  stub (now) / physics (next)
                 DB: teams, query log, reports    device_configs/*.yaml (public + HIDDEN)
```

The two halves meet at **one shared folder, `src/qhack/contracts/`**:
- the **platform** only knows the `Simulator` / `Scorer` interfaces and works today with the **stub**;
- the **physics** implements them as a pure Python library;
- switching = env var `SIMULATOR=physics`.

**Rule:** changes to `contracts/` need both of us to agree.

## 2. Layout and status

```text
src/qhack/
├── contracts/                 ◆ SHARED                                         ✅ done
│   ├── experiment.py          Experiment, ops (SetFlux, Pulse, CZ, Idle), MeasurementResult (IQ),
│   │                          circuit_duration_ns
│   ├── device.py              DeviceConfig = public + hidden; TaskSpec; NO layout in public
│   ├── submissions.py         CalibrationRequest/Report, TaskSubmission, TaskScore (F, F'),
│   │                          DiscoveryReport (claims + estimates with error bars)
│   ├── simulator.py           Simulator / Scorer protocols, query_rng (deterministic)
│   └── stub.py                StubSimulator (random IQ clouds), validate_basic (structural only)
│
├── platform/                  ■ MIDDLEWARE                                     ✅ v1 + polish (P1)
│   ├── app.py                 create_app(settings): the single entry point, wires everything
│   ├── state.py               Platform (device, simulator, scorer, DB, rate limiters, caches)
│   ├── deps.py                dependencies: DB session, team from API key, rate limits, admin
│   ├── services.py            charged(...) (the ONLY place where Q grows), status, leaderboard
│   ├── routes/                endpoints: meta, device, experiments, account, submissions, admin
│   ├── schemas.py             response models
│   ├── middleware.py          request-size limit (413) + JSON access log
│   ├── logs.py                JSON logs on stdout (never API keys)
│   ├── settings.py            env vars → Settings
│   ├── db.py                  Team (Q, cap), Query (log), DiscoveryReportRow
│   ├── auth.py                hashed API keys, admin key
│   ├── pricing.py             query-cost formula (spec §7.2; constants TBD)
│   ├── accounting.py          atomic charge/refund of Q (cap holds under parallel requests), audit
│   ├── scoring.py             efficiency, best F' per task, live_score
│   ├── ratelimit.py           per-team limits: per minute, and at once (in memory → 1 uvicorn worker)
│   ├── simpool.py             simulations in SIM_WORKERS processes, fair share of worker time per team
│   ├── timing.py              how long a request may take: the 200 µs cap, the time bound from public facts (spec §8.4)
│   ├── finite.py              only finite numbers in operations, checked before anything is charged
│   ├── time_bounds.py         `cli time-bounds`: measures the bounds on the event's server
│   ├── ui.py + static/        landing page at / (live ranking) and the console at /docs
│   ├── main.py                uvicorn entry point (sets up the JSON logs)
│   ├── ranking.py             the final ranking: live score + law bonus (Sunday, deploy/README.md §9)
│   ├── discovery.py           the discovery report's format (handout §5), checked when a team sends it
│   ├── grading.py             the discovery grader: reports + the secret key → law bonuses (`cli grade-reports`)
│   ├── organisers.py          teams (keys, block, rename, delete), the logs export, our errors
│   └── cli.py                 the organiser commands: teams, audit, refund, errors, export-logs, backup, restore, grading, final ranking
│
└── physics/                   ● PHYSICS (conventions: docs/physics_model.md)   🔄 base chip done (M1+M2)
    ├── params.py              pydantic model of `hidden` (base chip)
    ├── engine.py              density matrix: flux, pulses, CZ, idle, decoherence (checked against QuTiP)
    ├── readout.py             populations → IQ clouds
    ├── simulator.py           PhysicsSimulator + PhysicsScorer (F, F_base, F'), calibration reports
    └── (next)                 the laws (blockade ✅, memory ✅, mirror in reserve), anomalies ✅ (leakage, TLS, readout decay), red herring ✅

device_configs/dev_device.yaml        dev device for the stub (hidden = a leak-test marker)
device_configs/physics_dev_device.yaml  base chip for SIMULATOR=physics (no laws)       ✅
device_configs/challenge_device.yaml  ✅ the real device (secret, written with the physics; mounted, never in the image)
deploy/Dockerfile                     one image, runs anywhere; no secrets inside     ✅
deploy/README.md                      runbook: run, HTTPS, backups, restore, backup server ✅
deploy/smoke_test.py                  checks the built image (run it before a deploy) ✅
deploy/load_test.py                   5 teams × 4 users on the image; sizes the server ✅
deploy/constraints.txt                the image's exact package versions              ✅
.dockerignore                         allowlist: what the image build may see         ✅
client/qhack_client.py                participant client: 1 file, stdlib + NumPy     ✅
client/rabi_sweep.py                  example: prices, asks, runs, plots raw IQ      ✅
client/rabi_sweep.ipynb               the same example as a notebook (a test runs it) ✅
tests/contracts, platform, client     81 tests green (client vs a real HTTP server)  ✅
tests/physics                         QuTiP comparison + playground (52 tests) ✅, one signature test per law ⬜
notebooks/                            reference solutions (proof it's solvable)      ⬜
docs/participant_handout.md           public spec, API, rules (draft, placeholders)  🔄
```

## 3. API (implemented)

| Endpoint | Auth | What it does |
|---|---|---|
| `GET /health` | none | uptime check |
| `GET /pricing` | none | cost formula + constants + Q0 |
| `GET /leaderboard` | none | live score, best F' per task, Q (no law bonus, no raw fidelity) |
| `GET /stats` | none | the whole event's counters: teams, experiments, calibration reports, task attempts, total Q (recomputed at most every 30 s) |
| `GET /handout` | none | the handout as a web page (contents, copy buttons, print); `GET /llms.txt`: where an AI assistant finds the rest |
| `GET /client/{name}` | none | the participants' client: `qhack_client.py`, `rabi_sweep.py` (whitelist, from `CLIENT_DIR`) |
| `GET /device` | team | public info: story, approximate frequencies, tasks (never the hidden part or layout) |
| `POST /experiments/quote` | team | price an experiment, free |
| `POST /experiments` | team | validate (invalid = free) → charge → simulate → log → IQ result |
| `GET /experiments` | team | own query history, oldest first, paged (`after`, `limit` ≤ 100); shows calibration reports and task scores again (never the raw fidelity) |
| `GET /experiments/{n}/result` | team | re-download a past result (recomputed deterministically, free); 410 if the simulator changed since |
| `POST /calibration` | team | buy a noisy reading of one standard parameter |
| `GET /status` | team | Q, efficiency, best F' per task, live score |
| `POST /submissions/task` | team | task attempt, unlimited, costs query units → F' |
| `POST /submissions/discovery` | team | structured law claims + estimates, free; only the latest is kept, and counts; format checked (422) |
| `GET /admin/teams` | admin | every team's status |
| `GET /admin/teams/{id}/log` | admin | full log + discovery reports of a team |

Key choices:
- **IQ data is not stored:** results are deterministic (`query_rng(device, team, query_number)`), so we log requests only and can recompute anything.
- **Q is charged atomically** in one SQL statement that also reserves the query number, and the query is recorded as `pending` in the same transaction; refunded if the simulator fails. If the server dies in the middle, the pending queries are refunded when it starts again. So Q is always the sum of the logged costs, minus the organisers' refunds (`cli audit` checks it).
- **Unexpected errors return "internal error"**, never a stack trace; the traceback goes to our JSON logs.
- **CZ is accepted on any pair** (the layout is hidden; see spec §8.4).
- **The event's hours** (`EVENT_START`, `EVENT_END`): outside them, the four requests that change a team's state (experiments, calibration, task attempts, discovery reports) get 403; everything free keeps working. A test fails if a new state-changing route isn't guarded.
- **Simulations in worker processes** (`SIM_WORKERS`, `simpool.py`): one server process can use only one CPU core for them (Python's GIL), and parallel simulations in it slow each other down. The next free worker goes to the waiting team that has used the least worker time, so one team's long or parallel requests can't take the others' share. Each worker gets the device once (the physics caches per device object); every request brings its `query_rng`, so results are the same as in the server process. A dead worker is replaced; the requests it was running fail and are refunded.
- **Two per-team rate limits:** `RATE_LIMIT_PER_MINUTE` for endpoints that charge or simulate, `RATE_LIMIT_LIGHT_PER_MINUTE` for every other team endpoint (against runaway scripts). Plus at most `MAX_PARALLEL_PER_TEAM` simulating requests per team at once, so that a burst can't take every server thread.
- **Time bounds and padding** (`TIME_BOUNDS`, `PADDING`, `timing.py`, spec §8.4): each request that simulates has a bound computed from public facts only (its operations and durations, whether a flux is not 0). Above 2 minutes it is refused before it is charged (400); otherwise its answer waits until the bound, counted from when its simulation starts, so the answer's time shows nothing of the chip. `/experiments/quote` gives the bound (`seconds`). `cli time-bounds` measures the bounds on the server (deploy/README.md §2). With workers (`SIM_WORKERS` > 0), a team's next request doesn't start on a worker before its previous answer from it is due (other teams use the worker meanwhile), and a simulation past twice its bound is stopped (its worker process killed and replaced, the query refunded): `simpool.py`.
- **Request bodies over `MAX_REQUEST_BYTES` get 413** (also chunked ones), before any parsing or charging.
- **The public leaderboard is cached** for `LEADERBOARD_CACHE_S` seconds (the landing page polls it).
- **Logs:** one JSON line per request (`request`: method, path, status, ms, team id) and per charged query (`query`: team, number, kind, cost, status, ms). Never API keys or bodies. At startup, `platform_ready` gives the engine version: a hash of the simulator, the physics and contracts code, the device file and NumPy/SciPy. Each query saves it too (column `engine`), so a fix to the physics during the event leaves old results explainable.
- **New columns** (no migrations tool): `db.add_new_columns` adds the nullable columns a newer version brought to an existing database, at startup.

## 4. Running it

```powershell
py -3.12 -m venv .venv; .venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -e . --group test            # pytest, httpx2, ruff (pinned), qutip
.venv\Scripts\python -m pytest                                   # 414 tests, ~4 min (physics uses QuTiP)
.venv\Scripts\python -m qhack.platform.cli create-team "Team A"  # prints an API key once
$env:ADMIN_KEY = "a-long-local-admin-key-123"                    # optional: enables /admin
.venv\Scripts\uvicorn qhack.platform.main:app --reload           # open http://localhost:8000
```

Local tests from Python: use `http://127.0.0.1:8000`, not `localhost`. On Filippo's PC (IPv6 disabled) every request through `localhost` loses ~2 s, because Python tries IPv6 (`::1`) first; browsers don't have the problem.

Env vars: `DATABASE_URL`, `DEVICE_CONFIG`, `SIMULATOR` (`stub`|`physics`), `ADMIN_KEY` (≥ 16 chars), `QUERY_COST_CAP` (5000), `Q0` (600; 300 until 10 Dec), `RATE_LIMIT_PER_MINUTE` (120), `RATE_LIMIT_LIGHT_PER_MINUTE` (600), `MAX_REQUEST_BYTES` (524288), `LEADERBOARD_CACHE_S` (5), `CLIENT_DIR` (`client/`, served at `/client/qhack_client.py`), `EVENT_START` / `EVENT_END` (ISO 8601 with a UTC offset; unset = no limit), `SIM_WORKERS` (0 = in the server process; the image: 2), `MAX_PARALLEL_PER_TEAM` (8), `LOG_LEVEL` (INFO).

## 5. What's left

> Detailed, live status (who's doing what, open questions, messages): [`SYNC.md`](SYNC.md).

**Physics** (next, the big part)
- [x] Ideal 5-transmon simulator (flux, pulses, CZ, idle, IQ readout), checked against QuTiP
- [x] Decoherence
- [x] Exchange J (near/far, brute-force checked) + blockade law (M3, `tests/physics/test_m3.py`)
- [x] Memory law (M4): hidden mode on one host, incoherent pump, two exact branches; brute-force + signature tests (`tests/physics/test_m4.py`)
- [x] Anomalies (M5): leakage (q2, strong drive), TLS defect (q1, T1 dip at 5.280 GHz), readout decay (q3, streaks); red herring q0 clean; tests in `tests/physics/test_m5.py`
- [x] `challenge_device.yaml` with final parameters (M7; design rules checked for every device file in `tests/physics/test_devices.py`)
  - Readout: check every qubit's IQ centre separations (playground, Readout tab): all pairs >= ~2.5 σ, except
    a deliberately weak |1>/|2> on one qubit if we choose it as a realistic anomaly (M5 candidate).
  - Couplings: NO conditional collision at flux 0 (`ChipState(p).near == []`, like the dev-device test): blockade
    χ must not bring a CZ pair's |11>↔|20>/|02> within exchange_cut·J of resonance. Also avoid next-nearest-
    neighbour collisions (f_a ≈ f_c or f_a ≈ f_c + α_c along a–b–c): the engine neglects them (notes §7.1.1).
- [ ] Scorer: F, F_base (textbook circuit), F' per task; calibration reports (base chip done)
- [ ] Performance: p95 < 1 s per query (base chip: 0.03–0.4 s; recheck with the laws)
- [ ] Reference notebooks (spectroscopy → readout → Rabi → coherence → laws → GHZ)

**Platform** (see `HANDOFF.md`)
- [x] CI (removed on 10 Dec: the same checks on our PCs before a merge)
- [x] Code polish (P1): split app, size limits, rate limits everywhere, JSON logs, leaderboard cache
- [x] Participant client (P5): `client/`, see its README
- [ ] Participant handout: draft done (`docs/participant_handout.md`), placeholders for the organisers
- [ ] Deploy: image, smoke test, backups and runbook done (`deploy/README.md`); the real hosting after QCentroid
- [x] Load test (P6): `deploy/load_test.py`; it led to the worker processes (numbers in `deploy/README.md` §1)
- [x] Final ranking (`ranking.py`, `cli export-reports` / `final-ranking`): the law bonuses come from a JSON file, written by the grader or by hand
- [x] Discovery grader: the format checked at submission (`discovery.py`, PR #35), the grading (`grading.py`, `cli grade-reports`, PR #36). Davide's key and his OK on the weights: N5
- [x] Crash-safe charging, `cli audit` (Q = the logged costs), `cli refund` (recorded): P7, part 1
- [x] Organiser commands (P7, part 2): `new-key`, `block-team`, `rename-team`, `delete-team`, `errors`, `export-logs` (`deploy/README.md` §10)
- [ ] An admin web page (P7): not planned. The CLI and `/admin/...` cover it; to do only if the hosting doesn't let us run commands (N2)

**Together**
- [ ] QCentroid answers (spec §8.0, especially interactive vs. batch)
- [ ] Blind AI test, then tune Q0, costs and laws
