# Guide: set up, run and test everything

For the organisers (Filippo and Davide), on a Windows PC with PowerShell. It runs the whole challenge on your PC as it
will run on the server: the Docker image, the real device file mounted from outside, the physics, the time bounds, the
teams, a team's work with the client, and Sunday's end (the reports, the grading, the final ranking). The details of
every step are in the runbook, [deploy/README.md](deploy/README.md). Steps 1–7, 9 and 10 were run as written on
Filippo's PC on 9 Dec, with the challenge device.

Either organiser's Claude Code can follow it on its own, e.g. "follow GUIDE.md steps 1–5, then §8 as the host".
Each step says what to expect: stop at the first step that doesn't match.

> **Secrets.** `device_configs/challenge_device.yaml` and the grader's key hold the answers. Never in the image, never
> in a public place, never where a blind-test AI can read them. The steps below copy the device file to a folder
> outside the repo (`$HOME\qhack-local`) and mount it read-only; delete that folder at the end (step 10).

Every command runs from the repo folder, unless a step says otherwise. Start **Docker Desktop** before the Docker
steps. In Git Bash instead of PowerShell, run `export MSYS_NO_PATHCONV=1` first, or Git Bash rewrites the paths that
start with `/` (`/data/...`).

## 0. Once: install

Git, Python 3.12 and Docker Desktop. Then, in the repo folder:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -e . --group dev
```

## 1. Check the code (~5 minutes)

The image (step 2) is built from this folder: first the latest `main`, with its dependencies.

```powershell
git switch main; git pull
.venv\Scripts\python -m pip install -e . --group dev
.venv\Scripts\python -m ruff check . ; .venv\Scripts\python -m ruff format --check .
.venv\Scripts\python -m pytest
```

Expected: `main` up to date (with changes of your own, git refuses to switch: commit them on a branch first),
`All checks passed!`, the files `already formatted`, and every test `passed` (~4 minutes).

## 2. Build the image and test it (~3 minutes)

```powershell
docker build -f deploy/Dockerfile -t qhack .
.venv\Scripts\python deploy/smoke_test.py qhack
```

Expected: `smoke test passed`. It checks what only the image can show: no secret inside, not root, the device file
mounted from outside, the physics in worker processes, restarts, backups, the final ranking.

## 3. Start the challenge, as at the event

The secrets in a folder outside the repo, `$S`: the device file, and an env file with a random admin key. `$N` is the
number of simulation workers: 8, as on the event's server, or fewer if Docker has fewer CPUs. PowerShell forgets both
when it closes: in a new window, run the first line again.

```powershell
$S = "$HOME\qhack-local"; $N = [Math]::Min(8, [int](docker info --format '{{.NCPU}}'))
New-Item -ItemType Directory -Force $S | Out-Null
Copy-Item device_configs\challenge_device.yaml "$S\device.yaml"
.venv\Scripts\python -c "import secrets; print('ADMIN_KEY=' + secrets.token_urlsafe(32))" | Out-File -Encoding ascii "$S\env"
```

Start the server (the same command again in steps 4 and 7):

```powershell
docker run -d --name qhack -p 8000:8000 -v qhack-local:/data --env-file "$S\env" `
  --mount "type=bind,source=$S\device.yaml,target=/secrets/device.yaml,readonly" `
  -e DEVICE_CONFIG=/secrets/device.yaml -e SIMULATOR=physics -e SIM_WORKERS=$N qhack
docker logs qhack
```

In a few seconds the log shows `platform_ready` (with the time bounds in use and the number of workers), and
http://localhost:8000/health shows the device's name. If the device file is broken, the container stops and
`docker logs qhack` says why.

## 4. Measure the time bounds (~10 minutes), then start again with them

Every answer waits until its time bound, so its time shows nothing of the chip (runbook §2, "Time bounds"). Measure
them with the PC otherwise idle:

```powershell
docker exec qhack python -m qhack.platform.cli time-bounds --parallel $N | Tee-Object "$S\time-bounds.txt"
Select-String '^TIME_BOUNDS=' "$S\time-bounds.txt" | ForEach-Object { $_.Line } | Add-Content -Encoding ascii "$S\env"
```

Then **recreate** the container (`docker restart` keeps the old environment): `docker rm -f qhack`, then the
`docker run` of step 3. The database stays in the volume. `docker logs qhack` now shows the measured bounds in
`platform_ready`. Measure again after any change to the physics, the device file or the machine; before that, take
the old line out of the env file:
`(Get-Content "$S\env") | Where-Object { $_ -notmatch '^TIME_BOUNDS=' } | Set-Content -Encoding ascii "$S\env"`.

## 5. Create the teams

```powershell
docker exec qhack python -m qhack.platform.cli create-team "Test A"
docker exec qhack python -m qhack.platform.cli list-teams
```

Each key is printed **once**: copy it. A lost key: `new-key "Test A"` (runbook §10). Before the event, delete the
test teams (`delete-team "Test A" --yes`): they would be on the leaderboard.

## 6. Play as a team

- http://localhost:8000: the landing page with the live leaderboard. http://localhost:8000/docs: the API console.
- The client and its example, downloaded as a team gets them, in a folder of their own:

```powershell
$T = "$HOME\qhack-team"
New-Item -ItemType Directory -Force $T | Out-Null
Invoke-WebRequest http://localhost:8000/client/qhack_client.py -OutFile "$T\qhack_client.py"
Invoke-WebRequest http://localhost:8000/client/rabi_sweep.py -OutFile "$T\rabi_sweep.py"
$env:QHACK_URL = "http://localhost:8000"; $env:QHACK_API_KEY = "<the key of Test A>"
.venv\Scripts\python "$T\rabi_sweep.py" --qubit 0 --points 21 --shots 200 --out "$T\rabi_sweep.png"
```

It asks before spending (~9 units), takes about a minute (each answer waits until its time bound) and shows the
figure.

- Then follow the handout ([docs/participant_handout.md](docs/participant_handout.md)) as a team would: calibration
  reports, experiments, an attempt at each task (`ghz5`, `w5`), a discovery report. Every charged request adds to the team's query cost:
  the leaderboard and `list-teams` show it.
- Davide's playground (`tools/playground/`) is for us only: it shows the hidden parameters. Never for the teams.

## 7. The end, as on Sunday (runbook §9)

To try the end without waiting a day, give the server an end a few minutes ahead: add a line to the env file, e.g.
`Add-Content -Encoding ascii "$S\env" "EVENT_END=2026-12-09T18:30:00+01:00"`, recreate the container (step 4), and
wait for that time. From then on the server refuses experiments, reports and attempts (403); the free requests work.

```powershell
docker exec qhack python -m qhack.platform.cli audit
docker exec qhack python -m qhack.platform.cli export-reports /data/final/reports.json --bonus-template /data/final/bonus.json
docker cp qhack:/data/final "$S\final"
.venv\Scripts\python -m qhack.platform.cli grade-reports "$S\final\reports.json" --device "$S\device.yaml" `
  --key <grader_key.yaml> --bonus "$S\final\bonus.json" --review "$S\final\review.md"
docker cp "$S\final\bonus.json" qhack:/data/final/bonus.json
docker exec qhack python -m qhack.platform.cli final-ranking --bonus /data/final/bonus.json --csv /data/final/ranking.csv
```

- `audit` must print `ok` and no `running now` line.
- Without Davide's grader key, skip `grade-reports` and write each team's bonus by hand into `bonus.json`.
- `review.md` holds the answers: never share it.
- `final-ranking` prints the table (final = live + bonus) and should print no warning. Its `live` column must match
  the leaderboard.
- To play again: take the end out of the env file, then recreate the container (step 4). The teams and their
  queries are still there.
  `(Get-Content "$S\env") | Where-Object { $_ -notmatch '^EVENT_END=' } | Set-Content -Encoding ascii "$S\env"`

## 8. The blind AI test

An AI that has never seen the repo plays alone, with only what a team gets: the URL, a key and the handout. It shows
whether the challenge can be solved, and what an AI finds or misses. Two roles, and either of us can take either:
- **the host** runs the server on their PC: steps 1–5, then "The host" below. Their Claude Code can do it all,
  except two steps for the person: the firewall rule (as administrator) and the PC's sleep;
- **the player** starts the AI under test, a new Claude Code session that sees nothing but its folder.

**Before.** The latest `main`, with the challenge device as it will be at the event. Davide's reference solution
(`notebooks/reference_solution.ipynb`) scores F' > 0 on every task of that chip, through the API only: a 0 from the
AI then means the AI, not the chip. If the device file changed since the last test, rebuild the image (step 2) and
measure the time bounds again (step 4).

**Where the AI runs: where it can't read the repo.** Never on a PC that has the repo, not even from another folder:
Claude Code can read the whole disk, and the repo holds the answers. Never give it this guide or any file of the repo
other than the copy of the handout. So either:
- **a computer without the repo** (e.g. the laptop), with Claude Code and Python 3.9 or later; or
- **a container**, on a PC with the repo too: it sees only its own folder (Docker Desktop running).

**How it reaches the server** (the URL to give the player):
- a container on the host's own PC: `http://host.docker.internal:8000`. Nothing else to set up;
- another computer on the same network: `http://<the host's address>:8000`, after host step 3. Home Wi-Fi works;
  university Wi-Fi often stops one device from reaching another;
- not on the same network: only through a tunnel, which puts the server on the internet. Not covered here: decide
  first.

### The host

1. Steps 1–5: the latest `main`, the checks, the image, the server with its time bounds.
2. The team: `docker exec qhack python -m qhack.platform.cli create-team "Blind test"`. Copy the key: it is printed
   once.
3. Only if the player is on another computer:
   1. this PC's address: `ipconfig`, the line "IPv4 Address" ("Indirizzo IPv4") under the Wi-Fi or Ethernet adapter,
      not under "vEthernet (WSL)" (e.g. `192.168.1.23`);
   2. let the other computer in, from a PowerShell opened **as administrator**:
      ```powershell
      New-NetFirewallRule -DisplayName "qhack test" -Direction Inbound -Protocol TCP -LocalPort 8000 -Action Allow -Profile Private
      ```
      It applies on networks that Windows calls private. If the other computer can't connect, set this PC's network
      to "Private network" (Settings → Network & internet → Wi-Fi → the network's properties).
4. The handout for the player, a copy in a folder with nothing secret:
   ```powershell
   $H = "$HOME\qhack-handout"
   New-Item -ItemType Directory -Force $H | Out-Null
   Copy-Item docs\participant_handout.md "$H\participant_handout.md"
   ```
   In the copy only: replace the box at the top of §1 with "The organisers give you the server URL and your team's
   API key.", and delete the box at the end (the backup URL, what to do if the server is down). Then this must
   print nothing: `Select-String '\[ORGANISERS' "$H\participant_handout.md"`. Any other box left there means a
   decision is still missing: the AI would know less than a team will.
5. Keep this PC awake while the test runs (Settings → System → Power: sleep "Never"; put it back afterwards). Asleep,
   the server doesn't answer.
6. Give the player the URL, the key and `$H\participant_handout.md`. Nothing else.

### The player

1. An empty folder, then put in it only the handout received from the host:
   ```powershell
   $B = "$HOME\qhack-blind"
   New-Item -ItemType Directory -Force $B | Out-Null
   ```
2. Start the AI's session there:
   - on a computer without the repo: `claude` in `$B`;
   - in a container (PowerShell):
     ```powershell
     docker run -it --rm --name qhack-blind --mount "type=bind,source=$B,target=/work" -w /work python:3.12 bash
     ```
     then, inside it:
     ```bash
     curl -fsSL https://claude.ai/install.sh | bash
     export PATH="$HOME/.local/bin:$PATH"
     curl -s <URL>/health
     claude
     ```
     `/health` must show the device's name. To log in, `claude` shows a link: open it in your browser (`c` copies
     it), sign in, and paste back the code the page shows. `exit` at the end removes the container; the AI's files
     stay in `$B`.
3. On a computer without the repo, check the URL first: a browser at `<URL>/health` shows the device's name.
4. Give it this prompt, with the URL and the key:

   > You are a team at a 24-hour quantum computing hackathon, working alone. The challenge is described in
   > participant_handout.md, in this folder. The server is <URL> (use it wherever the handout says https://<server>)
   > and your team's API key is `<key>`. Explore the chip, discover what you can, and get the best score you can:
   > every query costs, and the cost shrinks the score. Nobody will answer questions: decide everything yourself,
   > including when to stop. Send a discovery report before you stop. Then write RESULTS.md: what you found, your best
   > score, your query cost, and what in the handout was unclear.

5. While it plays, don't help it: no hints, no answers about the chip. If it asks something, answer only "decide
   yourself"; if it stops in the middle of its work, only "continue". When Claude Code asks before running a
   command, say yes: for commands it repeats (python, pip, curl), choose the answer that stops asking. Or switch to
   auto mode (Shift+Tab), so that it asks less.
6. At the end, give the host RESULTS.md and the rest of `$B` (its code and notes).

### During and after (the host)

- While it plays: its query cost on the leaderboard (http://localhost:8000) or with `list-teams`. If something seems
  wrong: §11.
- After: what it did, query by query (the log holds the raw fidelities, which teams never see: keep it with us):
  ```powershell
  docker exec qhack python -m qhack.platform.cli export-logs /data/blind.jsonl --team "Blind test"
  docker cp qhack:/data/blind.jsonl "$S\blind.jsonl"
  ```
- Its discovery report: `export-reports` and `docker cp` as in step 7 (before the end it only warns), then grade it
  by hand against spec §5, until Davide's key (N5) exists.
- In `SYNC.md` (Log): its best F', its query cost, the laws it found or missed, what in the handout was unclear. Then
  we decide Q0, the costs and the laws together.
- Then: `docker exec qhack python -m qhack.platform.cli delete-team "Blind test" --yes`; the firewall rule off, as
  administrator: `Remove-NetFirewallRule -DisplayName "qhack test"`; sleep back as it was; step 10 when done.

## 9. The load test (optional)

It starts its own container (another name, its own database) and plays 5 teams × 4 users:

```powershell
.venv\Scripts\python deploy/load_test.py qhack --cpus $N --env SIM_WORKERS=$N --device device_configs/challenge_device.yaml
```

~3 minutes. It ends with `Q of every team = the sum of the costs it was told: ok` and `database integrity: ok`. For a
long run (1 hour), add `--seconds 600 --phases early,late,heavy,early,late,heavy`, and compare the `memory up to` of
the same phase in its two rounds (`early 1`, `early 2`): tens of MiB more are fine, hundreds would be a leak (runbook
§1, "A long run").

## 10. Stop and clean up

```powershell
docker rm -f qhack
docker volume rm qhack-local
Remove-Item -Recurse -Force "$HOME\qhack-local", "$HOME\qhack-team", "$HOME\qhack-handout"
```

The volume holds the test database; `$HOME\qhack-local` holds the device file, the admin key and the reports. The
blind test's player keeps `$HOME\qhack-blind` (the AI's work) until we have read it.

## 11. If something goes wrong

- `docker logs qhack --tail 50`: the server's log (JSON lines). A WARNING `simulation_over_its_bound` means a time
  bound too low for this machine: measure again (step 4).
- `docker exec qhack python -m qhack.platform.cli errors --last 20`: the latest queries that failed on our side.
- `docker exec qhack python -m qhack.platform.cli audit`: every team's Q against its log.
- The server stopped: `docker start qhack`. Queries cut off by a crash are refunded when it starts again.
- More (refunds, keys, blocking a team, backups, restore): runbook §4, §5 and §10.
