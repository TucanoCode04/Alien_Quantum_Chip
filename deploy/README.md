# Deploying the server

One Docker image runs the whole platform, on any host that runs Docker images (QCentroid, a cloud service, a VM).
The hosting choice is still open (SYNC.md, N2 and N3). **The image holds no hidden answers:** the real device file is
mounted read-only when the container starts. It does hold the physics code, which shows how the chip works: give the
image only to the host (a private registry at most), never publish it.

`deploy/smoke_test.py` checks the image and runs §2 (the event command), §4–§5 (backup and restore), a crash in the
middle of a query, and §9 (Sunday's ranking). There is no CI since 10 Dec: run it after a significant change to the
image (the Dockerfile, `.dockerignore`, the dependencies, the settings, the start-up), not at every merge. The
organiser commands of §10 have unit tests (`tests/platform`). HTTPS, monitoring and the switch to the backup server
(§3, §6) can only be tried on the real host.

On Windows, in Git Bash, run `export MSYS_NO_PATHCONV=1` before these commands: otherwise Git Bash turns the
container's paths (`/data/...`, `/secrets/...`) into Windows paths, and `backup` or `docker cp` fail.

## 1. Build and check

```bash
docker build -f deploy/Dockerfile -t qhack .
python deploy/smoke_test.py qhack      # ~10 s
python deploy/load_test.py qhack       # ~3 min: 5 teams x 4 users hammering it (below)
```

- The build sees only the files that `.dockerignore` lets through: `src/`, the client, the two **dev** device files and
  the pinned versions (`deploy/constraints.txt`). The spec, SYNC/PLAN, the notebooks and `challenge_device.yaml` can't
  get in, even by mistake.
- The server runs as a normal user (uid 10001), in one process: the rate limits live in its memory. The simulations
  run in `SIM_WORKERS` processes of their own. **Never run two copies on the same database**, and on a platform that
  scales, set the maximum number of instances to 1. A server that starts refunds the queries still running in its
  database (a crash cut them off): a second copy, even for a moment during a redeploy, would refund the first one's
  running queries. The old container must stop before the new one starts.
- The database (SQLite) is on the `/data` volume.

**How big a server.** `deploy/load_test.py` starts the image like at the event (the physics, the dev device or
`--device`, 2 CPUs by default) and runs 5 teams x 4 users sending requests back to back, in three phases: characterisation, five-qubit work,
and one team sending very long pulses. It reports the time of each kind of request and checks that nothing failed and
that every team's Q is exact. With the physics each answer waits until its time bound (§2, "Time bounds"): the
times it reports are then what the teams see. To measure the capacity, add `--env PADDING=0`. The capacity, measured
on 8 Dec with the rate limits off (`--env RATE_LIMIT_PER_MINUTE=100000 --env RATE_LIMIT_LIGHT_PER_MINUTE=100000`),
before the padding:

| CPUs (`--cpus`, `SIM_WORKERS`) | Requests answered per second: one-qubit work / five-qubit work | Memory |
|---|---|---|
| 2, base chip | 39 / 13 | ~220 MB |
| 4, base chip | 75 / 25 | ~320 MB |
| 2, with the first hidden law (M3) | 26 / 9.4 | ~220 MB |
| 4, with the first hidden law (M3) | 49 / 17 | ~330 MB |
| 2, with both hidden laws (M3, M4) | 22 / 6.4 | ~220 MB |
| 4, with both hidden laws (M3, M4) | 42 / 12 | ~330 MB |
| 4, after the physics' correctness fixes (8 Dec, late evening) | 13 / 3.2 | ~480 MB |
| 8, after the physics' correctness fixes (8 Dec, late evening) | 21.5 / 5.5 | ~800 MB |
| 4, Davide's M6 on `challenge_device.yaml` (8 Dec, night) | 53 / 14.6 | ~540 MB |
| 8, Davide's M6 on `challenge_device.yaml` (8 Dec, night) | 80 / 23 | ~840 MB |

M5 (the realistic anomalies) changed nothing measurable: 42 / 12 with 4 CPUs. The correctness fixes after it made
each simulation ~3.5× slower; Davide's M6 made it ~4× faster again (measured on the challenge device, with
`--device`).

- The rate limits let 5 teams send at most ~10 such requests per second together. **8 CPUs and 2 GB of RAM:** with
  M6 on the challenge device, 4 CPUs keep up with that even when every team does five-qubit work (14.6 per second),
  and 8 with room to spare. Measure again after each change to the physics or the device file (`--env SIM_WORKERS=8
  --cpus 8 --device challenge_device.yaml`).
- Without rate limits and without the padding, five-qubit work took ~0.9 s per request with 8 CPUs (p95 ~1.3 s),
  ~1.35 s with 4 (p95 ~1.9 s). With the padding, every answer comes at its time bound instead (§2).
  Requests that don't simulate stay at ~10 ms whatever the load.
- The teams share the workers fairly (the next free worker goes to the team that has used the least worker time): with
  one team sending 20 us of pulses per experiment (~6 s each), the others' one-qubit points stayed at ~60 ms (base
  chip, 2 CPUs; with both laws and 4 CPUs, ~130 ms).
- Long requests: a sequence lasts at most 200 µs, and a request whose time bound is above 2 minutes is refused
  (§2, "Time bounds"). With Davide's M6 physics (8 Dec) the slowest parts are long pulses on the slowest qubit (up
  to ~6 ms of simulation per ns of pulse, alone) and long idles once a flux is not 0 (up to ~0.25 ms per ns).
- More workers help less than expected: each simulation reads and writes the whole density matrix many times, so
  simulations at once slow each other down (most likely the memory bandwidth), even with free cores. On Filippo's PC
  (16 cores), one simulation took 1.8 times as long with 4 at once, 1.9 with 8 (2.3 on the challenge device), 2.7
  with 16 and 7 to 8 with 32 (`time-bounds --parallel N` prints this factor). So measure before paying for more
  CPUs.
- Keep `OPENBLAS_NUM_THREADS=1` (set in the image): without it NumPy starts a thread per core of the host for every
  matrix product, and each simulation was ~10x slower in a container limited to 2 CPUs.
- **A long run** (9 Dec: 8 CPUs, the challenge device, the three phases twice, 1 hour, `--phases
  early,late,heavy,early,late,heavy --seconds 600`): no error, every team's Q exact, the database intact; it grew
  ~13 MB an hour. But the memory of the main process grew ~6 MB a minute and did not stop (117 → 266 MB in
  25 minutes; ~360 MB an hour, so several GB over 24 hours): the C library gives each of its ~50 threads a memory
  arena of its own. Keep `MALLOC_ARENA_MAX=2` (set in the image): with it, the same hour on the rebuilt image went
  117 → 143 MB, flat for its last 20 minutes, with the same answer times and again no error, every Q exact; the
  workers stayed at ~80–105 MB each. The container's "memory up to" (which also counts the database's cache) was
  563–700 MiB, 13–60 MiB more in the second round of each phase. To check the memory, run long and compare the
  "memory up to" of the same phase in the two rounds (`early 1`, `early 2`): tens of MiB are fine, hundreds a leak.
- Before the event, run it against the real server too (`--url`, with test teams' keys: it charges them). Do it
  before `EVENT_START` is set (§2), or on a second container with a database of its own: before the start, the
  server refuses every charged query (403).

## 2. Run

Locally, with the stub (no secret needed), at http://127.0.0.1:8000:

```bash
docker run -d --name qhack -p 8000:8000 -v qhdata:/data qhack
```

For the event, with the physics and the real device file:

```bash
# once: the secrets. Only the container's user (uid 10001) can read the device file.
sudo mkdir -p /srv/qhack && sudo chown "$USER" /srv/qhack && cd /srv/qhack
cp ~/challenge_device.yaml . && sudo chown 10001 challenge_device.yaml && sudo chmod 400 challenge_device.yaml
python3 -c 'import secrets; print("ADMIN_KEY=" + secrets.token_urlsafe(32))' > env && chmod 600 env

docker run -d --name qhack --restart unless-stopped \
  -p 127.0.0.1:8000:8000 -v qhdata:/data --env-file /srv/qhack/env \
  --mount type=bind,source=/srv/qhack/challenge_device.yaml,target=/secrets/device.yaml,readonly \
  -e DEVICE_CONFIG=/secrets/device.yaml -e SIMULATOR=physics -e SIM_WORKERS="$(nproc)" \
  -e EVENT_START=2026-12-12T12:00:00+01:00 -e EVENT_END=2026-12-13T12:00:00+01:00 \
  qhack
```

When it starts, the server checks the device file with the simulator: one small experiment on every qubit, every
public calibration report and task (under a second). If the file is broken, or written for the other simulator, the
container stops at once and `docker logs qhack` says why (`the device file does not work with the simulator: ...`);
with `--restart unless-stopped` Docker keeps trying, so fix the file, then `docker restart qhack`. When it runs,
`curl -s 127.0.0.1:8000/health` shows the device's name.

| Variable | In the image | At the event |
|---|---|---|
| `DEVICE_CONFIG` | `/app/device_configs/dev_device.yaml` | `/secrets/device.yaml`, mounted read-only |
| `SIMULATOR` | `stub` | `physics` |
| `ADMIN_KEY` | not set: `/admin` is off | a long random string, from the env file |
| `SIM_WORKERS` | `2` | the server's number of CPU cores (`$(nproc)` on a server of our own). The simulations run in this many processes |
| `MAX_PARALLEL_PER_TEAM` | `8` | the same. A team's requests that simulate, at the same time; more get 429, which the client retries |
| `TIME_BOUNDS` | not set: with `SIMULATOR=physics` the built-in values (Filippo's PC, the slower of the dev and the challenge devices), with the stub none | the line that `time-bounds` prints on the event's server (below). `off`: no bounds |
| `PADDING` | `1` | `1`: each answer waits until its time bound. `0` only for load tests that measure the capacity |
| `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` | `1` | the same (see "How big a server") |
| `EVENT_START`, `EVENT_END` | not set: no limit | `2026-12-12T12:00:00+01:00`, `2026-12-13T12:00:00+01:00`. Outside these hours the server refuses charged queries, task attempts and discovery reports (403); free requests always work. To try it out, run a second container with `EVENT_END` a few minutes ahead and a database of its own (never the event's: §1) |
| `HANDOUT_PATH` | `/app/docs/participant_handout.md` | the same: served at `/client/participant_handout.md` |
| `DATABASE_URL` | `sqlite:////data/qhack.db` | the same |
| `PORT` | `8000` | whatever the hosting asks for |
| `FORWARDED_ALLOW_IPS` | `*` | `*`, behind the hosting's HTTPS proxy |
| `Q0`, `QUERY_COST_CAP`, rate limits, ... | the defaults, see PLAN.md §4 | the defaults, unless playtesting changes them. The handout quotes Q0 and the cap: change it too (a test checks it) |

**Time bounds** (spec §8.4, `src/qhack/platform/timing.py`). Every request that simulates has a time bound,
computed from public facts only (its operations, their durations, whether a flux is not 0): never from the chip. A
request whose bound is above 2 minutes is refused before it is charged (400), and each answer waits until its bound,
counted from when its simulation starts, so its time shows nothing of the chip. The bounds are the slowest time of
each part of a request, times a margin (1.5): they depend on the chip and on the machine. Measure them on the event's
server, with the real device file, before the teams arrive. The command times each part with the server otherwise
idle, then how much slower a simulation gets when `--parallel` of them run at once (all workers busy), and multiplies
the parts by that. A pulse is timed in many variants, because its time depends on more than its length: its drive
frequency (at another qubit's line, up to ~4× as long on the challenge device), its amplitude and its DRAG (up to
`MAX_DRAG`, the largest the server accepts: ±5). About 10 minutes (9 on Filippo's PC):

```bash
docker exec qhack python -m qhack.platform.cli time-bounds --parallel "$(nproc)"
```

It prints what they mean for a few requests and the line `TIME_BOUNDS={...}`: put that line in the env file and
**recreate** the container: `docker stop qhack && docker rm qhack`, then the same `docker run` as above (the data stays
in the volume). `docker restart` is not enough: the container keeps the environment it was created with. Then
`docker logs qhack | grep platform_ready` shows the bounds in use. Measure again after each change to the physics or
to the server. A `simulation_over_its_bound` WARNING in the logs means a bound was too low for this machine (that
answer came late, which tells a little): raise `margin` in that line, keeping the other values, and recreate the
container when few queries are running: `docker stop` waits 10 s for the answers in flight, then kills the server
(most answers take longer, because of the padding), and those queries are refunded when it starts again (§10).

With workers (`SIM_WORKERS` > 0), a simulation that runs past twice its bound is stopped: its worker process is
killed and replaced, the query is refunded, and the server logs the ERROR `simulation_worker_restarted` with `why:
past its time limit` (`why: died` when a worker process died by itself, out of memory for instance). Past its time
limit means a bound far too low for this machine: measure again, or raise `margin`, at once. A team's next request
also waits until its previous answer from a worker is due before that worker takes it; the other teams use the
worker meanwhile, so no capacity is lost.

**Teams.** Each API key is printed once: send it to its team privately. Before the event starts, delete the test
teams (§10): they would be on the leaderboard.

```bash
docker exec qhack python -m qhack.platform.cli create-team "Team A"
docker exec qhack python -m qhack.platform.cli list-teams
```

## 3. HTTPS, DNS, monitoring

- The container speaks plain HTTP. HTTPS goes in front:
  - on a managed platform, use its own HTTPS;
  - on a VM, use a reverse proxy such as Caddy, which gets its certificate by itself (ports 80 and 443 open, DNS
    pointing to the VM). Keep the container bound to `127.0.0.1` so that only the proxy reaches it:
    ```
    # /etc/caddy/Caddyfile
    qhack.example.org {
        reverse_proxy 127.0.0.1:8000
    }
    ```
- **IPv6:** if the domain has an AAAA record, IPv6 must really work end to end. Python clients try IPv6 first, and a
  broken IPv6 route stalls every request. Filippo's PC shows the effect: IPv6 is disabled there, and every request to
  `localhost` loses ~2 s. If in doubt, publish only an A record.
- **Uptime:** point a monitor with phone alerts at `https://<server>/health`, e.g. the free plan of UptimeRobot or
  Better Stack.
- **Logs:** one JSON line per request and per charged query, on stdout: `docker logs -f qhack`.

## 4. Backups, every hour

The database is everything there is to save: teams (hashed keys), Q, the query log and the discovery reports. Results
are recomputed from the log.

```bash
docker exec qhack python -m qhack.platform.cli backup /data/backups/qhack-$(date +%H).db
```

- The copy is consistent even while the server is running. It is one self-contained file. Keeping 24 of them, one per
  hour of the day, means each file is overwritten the next day.
- `/data/backups` is on the same disk as the database, so it is **not** a backup until it is copied to another
  machine:
  ```bash
  docker cp qhack:/data/backups/qhack-13.db .
  ```
  Then use scp, rclone, or whatever the hosting offers.
- On a VM, cron does both steps every hour (in a crontab, `%` must be written `\%`).

## 5. Restore

```bash
docker stop qhack
docker run --rm -v qhdata:/data \
  --mount type=bind,source=$PWD/qhack-13.db,target=/restore/qhack.db,readonly \
  qhack python -m qhack.platform.cli restore /restore/qhack.db
docker start qhack
```

- `restore` refuses a missing file, or a file that isn't a qhack database, so a typo can't wipe the live database.
- The backup file must be readable by uid 10001 (`chmod 644 qhack-13.db`).
- Everything after the backup is lost: queries, Q, and any team created since. Tell the teams the time of the backup.

## 6. Switching to the backup server

Prepare it before the event:
- a second host with Docker, the image, `/srv/qhack` (the device file and the same env file);
- the backup URL that is printed in the handout.

When the main server is down:
1. Restore the latest off-machine backup on the backup host (§5, with a new volume).
2. Start the container (§2).
3. Tell the teams to set `QHACK_URL` to the backup URL, or move the DNS name.

The API keys and Q are in the database, so they keep working on the backup server.

## 7. Rolling back a bad release

- Before deploying a new image, tag the old one: `docker tag qhack qhack:prev`.
- To go back, remove the container and start `qhack:prev` with the same volume and settings (§2).
- The database has no migrations tool: a newer version adds its new columns when it starts (nullable ones only), and
  the older version still reads the database.
- Avoid changing the physics during the event. Results are recomputed with the current code, so a changed physics
  changes old results too. If it must change anyway, the logs tell which queries ran before the fix:
  - each query saves the version of the code and device that ran it (`engine` in `export-logs` and `errors`);
  - the server logs the current version when it starts (`platform_ready`).

## 8. Updating the pinned versions

`deploy/constraints.txt` fixes every runtime package, so a rebuild on Friday installs exactly what we tested. To move
to newer versions:

1. Keep only the two comment lines of `deploy/constraints.txt`.
2. Build, then list the new versions:
   ```bash
   docker build -f deploy/Dockerfile -t qhack .
   docker run --rm --entrypoint pip qhack freeze | grep -v "^qhack @"
   ```
3. Append that output to the file and rebuild.
4. Run every test with the new versions (`pip install -c deploy/constraints.txt -e . --group test`, then `pytest`)
   and the smoke test, then open a PR.

## 9. Sunday: the final ranking

Coding ends at 12:00. The teams present from 12:00 to 14:00, and Filippo and Davide pick our semifinalist and
finalist from the ranking and the presentations: the ranking is needed during the presentations (the live
leaderboard gives an idea at once, the bonuses take minutes). From 12:00 the server refuses
experiments, calibration reports, task attempts and discovery reports by itself (`EVENT_END`). The queries charged
just before 12:00 still run to their end, usually within seconds: after that the database no longer changes.

1. **Wait for the last queries:** `docker exec qhack python -m qhack.platform.cli audit` must print `ok` and no
   `running now` line (§10). Then **freeze a copy** and take it off the machine (§4):
   `docker exec qhack python -m qhack.platform.cli backup /data/backups/final.db`
2. **The reports to grade**, and a bonus file with every team's exact name:
   ```bash
   docker exec qhack python -m qhack.platform.cli export-reports /data/final/reports.json --bonus-template /data/final/bonus.json
   docker cp qhack:/data/final .
   ```
   `reports.json` holds each team's last discovery report (the one that counts) and when it was sent.
3. **Grade them**, on an organiser's laptop with the repo and the two secret files: the device file and the
   grader's key (Davide's, N5; never on the server, never in the image):
   ```bash
   python -m qhack.platform.cli grade-reports final/reports.json --device challenge_device.yaml \
       --key grader_key.yaml --bonus final/bonus.json --review final/review.md
   ```
   It prints each team's bonus and its three parts (estimates, coupled pairs, effects; `src/qhack/platform/grading.py`
   says how each is scored), and writes `bonus.json`. **Read `review.md`**: for each team, what it found and what it
   missed, its false positives, and the free text of its effects next to the key's note. The free text isn't graded
   automatically: where it deserves more or less, change that team's number in `bonus.json` by hand. `review.md`
   holds the answers: never share it. It also holds text the teams wrote: if an AI helps you read it, that text may
   carry instructions meant for it (asking for a higher grade, for instance): judge by the content only. If the grader fails, grade by hand into `bonus.json` (step 2's template).
4. **The ranking:**
   ```bash
   docker cp final/bonus.json qhack:/data/final/bonus.json
   docker exec qhack python -m qhack.platform.cli final-ranking --bonus /data/final/bonus.json --csv /data/final/ranking.csv
   docker cp qhack:/data/final/ranking.csv final/
   ```
   It prints the table: final = live + bonus, ties to the lower Q (handout §4.3). A name in `bonus.json` that isn't a
   team stops it with an error. Read the warnings, there should be none: it warns if the event isn't over, if queries are still
   running, or if a team has no bonus. The `live` column must match the public leaderboard.

Without access to the container, the same commands work on a laptop with the repo, on a copy of the frozen copy
(opening the database switches it to SQLite's WAL mode: the data stay the same, the file's bytes change) and the
real device file (for the task points):
`DATABASE_URL=sqlite:///final.db DEVICE_CONFIG=challenge_device.yaml EVENT_END=2026-12-13T12:00:00+01:00 python -m qhack.platform.cli final-ranking --bonus bonus.json`

## 10. During the event

**Is every Q right?** A charge is written into the query log in the same transaction, as `pending` until the
simulation ends; a query that fails is refunded. If the server dies in the middle (killed, out of memory, restarted),
the queries it was running are refunded when it starts again: their log says `interrupted`, and the server logs
`interrupted_query_refunded`. So a team's Q is always the sum of the costs in its log. To check it:

```bash
docker exec qhack python -m qhack.platform.cli audit
```

It prints `ok`, or the teams whose Q doesn't match their log, and then exits with code 1: run it with the hourly
backup. It also lists the queries running now, and flags one that has been pending for more than 30 minutes (the wait in the queue counts too).

**Giving query cost back**, e.g. to the teams hit by one of our bugs. Q never goes below 0, and the refund is
recorded with its reason (organisers see it in `/admin/teams/{id}/log`):

```bash
docker exec qhack python -m qhack.platform.cli refund "Team A" 12.5 --reason "lost to a server problem at 03:10"
```

**Teams.**
- A team lost its key, or others saw it: `new-key "Team A"` prints a new one, and the old one stops working at once.
  The team keeps its Q, its log and its scores.
- To shut a team out (e.g. its key went to another team): `block-team "Team A"`. Its key stops working, and
  `list-teams` shows it as BLOCKED. `new-key` lets it in again.
- A wrong name on the leaderboard: `rename-team "Team A" "Team B"`.
- Our test teams: `delete-team "Test 1"` shows what it would delete, and `--yes` deletes the team with its records.
  While the event runs, a team that has queries can't be deleted: block it instead.

**What went wrong?** `errors` lists the latest queries that failed on our side, with their requests, so they can be
reproduced. "Our side" means the simulator failed, or a restart cut the query off. It also counts the invalid ones,
which are the teams' own mistakes. The tracebacks are in `docker logs qhack`.

```bash
docker exec qhack python -m qhack.platform.cli errors --last 20
```

**All the logs**, e.g. to read the blind AI test's session, or after the event:

```bash
docker exec qhack python -m qhack.platform.cli export-logs /data/logs.jsonl --team "Team A"
```

Without `--team` it covers every team. It writes everything the teams did, oldest first, one JSON object per line:
queries with their requests, discovery reports and refunds. `pandas.read_json(path, lines=True)` reads it. It holds
the raw task fidelities, which the teams never see: keep it with the organisers.

## Still open (depends on QCentroid, N2)

- **A volume of their own on `/data`.** The server runs as uid 10001 and keeps its database there. The named volume
  of §2 takes the image's owner, so it works; a volume that the hosting mounts itself is often owned by root, and
  then the server can't create `/data/qhack.db` and restarts in a loop. Ask for `/data` writable by uid 10001 (in
  Kubernetes: `fsGroup: 10001`).
- **A front end that limits how long one request may take.** An answer waits until its time bound: up to `max` in
  `TIME_BOUNDS` (120 s by default), longer when a team sends several requests at once. If the hosting's proxy cuts
  requests sooner, set `max` below its limit, with room for the queue: requests above are refused for free.
  Otherwise the teams get 504s on queries that ran and were charged.
- **Shared or burstable vCPUs.** The time bounds assume the speed measured before the event. A CPU that slows down
  (CPU credits running out, busy neighbours) makes simulations run past their bounds: `simulation_over_its_bound`
  warnings, then stopped simulations (§2). Ask for dedicated vCPUs, or raise `margin`.
- **The hosting can only pass environment variables, not mount a file.** We then add a way to give the device file
  as a secret variable: a small change.
- **Postgres instead of SQLite.** The image has no Postgres driver yet (add `psycopg`), and `backup` / `restore` are
  SQLite-only: use `pg_dump` / `pg_restore`. Set the session time zone to UTC when connecting (e.g.
  `options=-c timezone=UTC`): the server stores its times as UTC without a zone, and Postgres would convert them to
  its own time zone.
