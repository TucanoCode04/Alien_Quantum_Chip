"""Organiser commands (inside the container: `docker exec qhack python -m qhack.platform.cli ...`).
deploy/README.md says when to use each one.

Teams:
    create-team "Team A" [--cap 8000]     prints its API key ONCE
    list-teams
    set-cap "Team A" 8000
    new-key "Team A"                      a new key (lost, or seen by others); the old one stops working at once
    block-team "Team A"                   its key stops working; new-key lets it in again
    rename-team "Team A" "Team B"
    delete-team "Team A" --yes            with everything it did: for test teams. Without --yes it only counts.
                                          Refused during the event for a team that has queries: block it
During the event:
    audit                                 every team's Q matches its query log; the queries running now
    refund "Team A" 12.5 --reason "lost to a server problem"
    errors [--last 20]                    the queries that failed on our side, with their requests
    export-logs /data/logs.jsonl [--team "Team A"]
    backup /data/backups/qhack-13.db      a consistent copy, safe while the server runs
    restore /data/backups/qhack-13.db     puts a backup back: stop the server first
After the end (ranking.py, grading.py, deploy/README.md §9):
    export-reports /data/final/reports.json --bonus-template /data/final/bonus.json
    grade-reports reports.json --device challenge_device.yaml --key grader_key.yaml --bonus bonus.json \
        --review review.md                (on an organiser's machine: the key is secret, never on the server)
    final-ranking --bonus /data/final/bonus.json --csv /data/final/ranking.csv
Before the event, on the event's server (timing.py, deploy/README.md §1):
    time-bounds --parallel 8              measures TIME_BOUNDS for this chip and machine (a few minutes, every CPU)
"""

import argparse
import json
import math
import sqlite3
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime, tzinfo
from pathlib import Path

from sqlalchemy import make_url, select
from sqlalchemy.orm import Session

from . import accounting, organisers, ranking
from .db import Team, make_engine, make_sessionmaker
from .organisers import OrganiserError, find_team
from .settings import Settings
from .state import load_device
from .timing import TimeBounds


def sqlite_file(database_url: str) -> Path:
    url = make_url(database_url)
    if url.get_backend_name() != "sqlite" or url.database in (None, "", ":memory:"):
        raise SystemExit(
            "backup and restore need a SQLite file database (Postgres: pg_dump / pg_restore)"
        )
    return Path(url.database)


def _open_ours(path: Path, readonly: bool = False) -> sqlite3.Connection:
    """Open an existing qhack database. Never creates one: a typo in a path must not wipe anything."""
    if not path.is_file():
        raise SystemExit(f"no database file at {path}")
    if readonly:
        conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    else:
        conn = sqlite3.connect(path)
    try:
        conn.execute("SELECT count(*) FROM teams").fetchone()
    except sqlite3.DatabaseError as exc:  # not SQLite, not our tables, or unreadable
        conn.close()
        raise SystemExit(f"{path} can't be used as a qhack database: {exc}") from None
    return conn


def _copy(src: sqlite3.Connection, dest: Path) -> None:
    """SQLite's online backup API: a consistent copy, even while the server writes."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    dst = sqlite3.connect(dest)
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()


def backup(live: Path, dest: Path) -> None:
    _copy(_open_ours(live), dest)
    copy = sqlite3.connect(dest)
    try:  # one self-contained file (the live one is in WAL mode): opens anywhere, even read-only
        copy.execute("PRAGMA journal_mode=DELETE")
    finally:
        copy.close()


def restore(backup_file: Path, live: Path) -> None:
    _copy(_open_ours(backup_file, readonly=True), live)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="qhack", description="Organiser commands: see deploy/README.md"
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create-team", help="a new team; prints its API key once")
    c.add_argument("name")
    c.add_argument(
        "--cap", type=float, default=None, help="its safety cap (default: QUERY_COST_CAP)"
    )
    sub.add_parser("list-teams", help="every team: Q, cap, queries; BLOCKED if it is")
    s = sub.add_parser("set-cap", help="change a team's safety cap")
    s.add_argument("name")
    s.add_argument("cap", type=float)
    k = sub.add_parser("new-key", help="a new API key for a team; the old one stops working")
    k.add_argument("name")
    k = sub.add_parser("block-team", help="the team's key stops working, until new-key")
    k.add_argument("name")
    n = sub.add_parser("rename-team", help="change a team's name")
    n.add_argument("name")
    n.add_argument("new_name")
    d = sub.add_parser("delete-team", help="a team and everything it did (test teams)")
    d.add_argument("name")
    d.add_argument("--yes", action="store_true", help="really delete (without it: only count)")
    sub.add_parser("audit", help="check that every team's Q matches its query log")
    g = sub.add_parser("refund", help="give query cost back to a team (recorded, with the reason)")
    g.add_argument("name")
    g.add_argument("amount", type=float)
    g.add_argument("--reason", required=True)
    e = sub.add_parser("errors", help="the queries that failed on our side")
    e.add_argument("--last", type=int, default=20, help="how many to show (default 20)")
    x = sub.add_parser("export-logs", help="everything the teams did, oldest first (JSON lines)")
    x.add_argument("file", type=Path)
    x.add_argument("--team", help="only this team")
    b = sub.add_parser("backup", help="copy the live database to FILE (safe while the server runs)")
    b.add_argument("file", type=Path)
    r = sub.add_parser(
        "restore", help="replace the live database with the backup FILE (stop the server first)"
    )
    r.add_argument("file", type=Path)
    e = sub.add_parser("export-reports", help="every team's last discovery report, to grade (JSON)")
    e.add_argument("file", type=Path)
    e.add_argument(
        "--bonus-template", type=Path, help="also write {team: 0, ...}, to fill in with the bonuses"
    )
    g = sub.add_parser(
        "grade-reports", help="the law bonuses from the exported reports (needs the secret key)"
    )
    g.add_argument("reports", type=Path, help="what export-reports wrote")
    g.add_argument("--device", type=Path, required=True, help="the device file the event ran on")
    g.add_argument(
        "--key", type=Path, required=True, help="the grader's key (secret, like the device)"
    )
    g.add_argument(
        "--bonus", type=Path, required=True, help='where to write {"Team name": bonus, ...}'
    )
    g.add_argument("--review", type=Path, required=True, help="where to write the review (secret)")
    g.add_argument(
        "--max-bonus", type=float, help="the largest bonus (default: 35%% of the tasks' points)"
    )
    f = sub.add_parser("final-ranking", help="final score = live score + law bonus")
    f.add_argument("--bonus", type=Path, help='the graded law bonuses: {"Team name": bonus, ...}')
    f.add_argument("--csv", type=Path, help="also write the ranking to this CSV file")
    t = sub.add_parser(
        "time-bounds",
        help="measure TIME_BOUNDS on this machine (before the event: it uses every CPU)",
    )
    t.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="simulations at once, to measure how much slower they get: the number of workers (SIM_WORKERS)",
    )
    t.add_argument("--margin", type=float, default=None, help="the margin (default: as now, 1.5)")
    return p


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    if args.cmd == "grade-reports":  # files only: no settings, no database
        grade_reports(args)
        return
    settings = Settings.from_env()
    if args.cmd == "backup":
        backup(sqlite_file(settings.database_url), args.file)
        print(f"backed up to {args.file}")
        return
    if args.cmd == "restore":
        live = sqlite_file(settings.database_url)
        restore(args.file, live)
        print(f"restored {args.file} into {live}")
        return
    if args.cmd == "time-bounds":
        time_bounds(settings, args)
        return
    sessions = make_sessionmaker(make_engine(settings.database_url))
    with sessions() as session:
        try:
            COMMANDS[args.cmd](session, settings, args)
        except OrganiserError as exc:
            raise SystemExit(str(exc)) from None


# --- One function per command: (session, settings, args). An OrganiserError stops it with its message.


def create_team(session: Session, settings: Settings, args) -> None:
    cap = args.cap if args.cap is not None else settings.query_cost_cap
    key = organisers.create_team(session, args.name, cap)
    print(f"team: {args.name}\nsafety cap: {cap}\nAPI key (shown only once): {key}")


def list_teams(session: Session, settings: Settings, args) -> None:
    for t in session.scalars(select(Team).order_by(Team.id)):
        print(
            f"{t.id:3d}  {t.name:30s}  Q={t.query_cost_total:10.3f}  "
            f"cap={t.query_cost_cap:g}  queries={t.query_counter}"
            + ("  BLOCKED" if organisers.is_blocked(t) else "")
        )


def set_cap(session: Session, settings: Settings, args) -> None:
    t = find_team(session, args.name)
    organisers.set_cap(session, t, args.cap)
    print(f"{t.name}: cap {t.query_cost_cap:g}")


def new_key(session: Session, settings: Settings, args) -> None:
    t = find_team(session, args.name)
    key = organisers.new_key(session, t)
    print(f"team: {t.name}\nnew API key (shown only once): {key}\nthe old key no longer works")


def block_team(session: Session, settings: Settings, args) -> None:
    t = find_team(session, args.name)
    organisers.block(session, t)
    print(f"{t.name} is blocked: its key no longer works. To let it in again: new-key")


def rename_team(session: Session, settings: Settings, args) -> None:
    t = find_team(session, args.name)
    organisers.rename(session, t, args.new_name)
    print(f"{args.name} is now {t.name}")


def delete_team(session: Session, settings: Settings, args) -> None:
    t = find_team(session, args.name)
    counts = organisers.records(session, t)
    if counts["queries"] and _event_running(settings):
        raise OrganiserError(
            f"the event is running and {t.name} has queries: it can't be deleted (block-team shuts it out)"
        )
    if running := organisers.running_queries(session, t):
        raise OrganiserError(
            f"{t.name} still has queries running ({running}): wait until they end, then delete it"
        )
    if not args.yes:
        print(
            f"{t.name}: Q {t.query_cost_total:.3f}; records: {_counted(counts)}. "
            "Nothing deleted: add --yes to delete the team and its records"
        )
        return
    gone = organisers.delete_team(session, t)
    print(f"deleted {args.name} and its records ({_counted(gone)})")


def grade_reports(args) -> None:
    """No database: the reports file, the device file and the key. On an organiser's machine (deploy/README.md §9)."""
    from . import grading  # it needs the physics: only here

    device = load_device(args.device)
    try:
        key = grading.load_key(args.key, device.public.n_qubits)
        reports = json.loads(args.reports.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"nothing graded: {exc}") from None
    max_bonus = args.max_bonus if args.max_bonus is not None else grading.default_max_bonus(device)
    grades = grading.grade_all(reports, device, key, max_bonus)
    grading.write_outputs(grades, args.bonus, args.review, max_bonus)
    for g in grades:
        print(
            f"{g.team}: {g.bonus:.2f} (estimates {g.estimates:+.2f}, coupled pairs {g.pairs:+.2f}, "
            f"effects {g.effects:+.2f})"
        )
    print(f"wrote {args.bonus}, and {args.review}: read it, it is secret (it holds the answers)")


def time_bounds(settings: Settings, args) -> None:
    """Measure the slowest time of each part of a request, print TIME_BOUNDS to set and what it means."""
    # NumPy and the physics: imported only for this command
    from .time_bounds import describe, measure_bounds

    start = settings.time_bounds or TimeBounds()
    if args.margin is not None:
        start = replace(start, margin=args.margin)
    print(f"measuring with SIMULATOR={settings.simulator}: about 10 minutes...", flush=True)
    bounds, factor = measure_bounds(
        settings.simulator, settings.device_config, args.parallel, start
    )
    if args.parallel > 1:
        print(
            f"with {args.parallel} at once, a simulation took {factor:.2f} times as long as alone"
        )
    device = load_device(settings.device_config)
    n = len(device.public.approx_frequencies_ghz)
    for line in describe(bounds, device.public.nominal_cz_duration_ns, n):
        print(line)
    print()
    print("Set it (in the env file):")
    print(f"TIME_BOUNDS={bounds.as_json()}")


def _counted(counts: Counter | dict[str, int]) -> str:
    return ", ".join(f"{what}: {n}" for what, n in counts.items())


def audit(session: Session, settings: Settings, args) -> None:
    result = accounting.audit(session)
    for line in result.pending:
        print(f"running now: {line}")
    for line in result.problems:
        print(f"PROBLEM: {line}")
    if result.problems:
        raise SystemExit(f"audit: {len(result.problems)} problem(s)")
    print("ok: every team's Q matches its query log")


def refund(session: Session, settings: Settings, args) -> None:
    t = find_team(session, args.name)
    if not 0 < args.amount < math.inf:
        raise OrganiserError("the amount must be a positive number")
    try:
        accounting.refund(session, t.id, args.amount, args.reason)
    except accounting.RefundTooLarge as exc:
        running = f", {exc.running:.3f} of it for queries still running" if exc.running else ""
        raise OrganiserError(
            f"Q can't go below 0: {t.name}'s Q is {exc.q:.3f}{running}, so at most "
            f"{max(exc.q - exc.running, 0.0):.3f} can be refunded now"
        ) from None
    session.refresh(t)
    print(f"{t.name}: refunded {args.amount:g}, Q is now {t.query_cost_total:.3f}")


def errors(session: Session, settings: Settings, args) -> None:
    counts, ours = organisers.errors(session, args.last)
    print(
        f"failed queries. internal errors: {counts['internal']}, interrupted by a restart: "
        f"{counts['interrupted']}, invalid (the teams' own mistakes): {counts['invalid']}"
    )
    tz = _event_tz(settings)
    for q, name in ours:
        when = organisers._utc(q.created_at).astimezone(tz)
        print(
            f"{when:%a %H:%M:%S}  {name} (team id {q.team_id}) #{q.number} {q.kind}"
            f" on {q.engine}: {q.error}"
        )
        print("    " + json.dumps(q.request_json, separators=(",", ":")))
    if counts["internal"]:
        print(
            'Their tracebacks are in the server\'s log: the "query" lines with "status": "error".'
        )


def export_logs(session: Session, settings: Settings, args) -> None:
    team = find_team(session, args.team) if args.team else None
    args.file.parent.mkdir(parents=True, exist_ok=True)
    counts: Counter = Counter()
    with args.file.open("w", encoding="utf-8", newline="\n") as f:
        for line in organisers.export_logs(session, team):
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
            counts[line["type"]] += 1
    print(
        f"written to {args.file}. queries: {counts['query']}, discovery reports: "
        f"{counts['discovery_report']}, refunds: {counts['refund']}"
    )
    print("It holds hidden values (raw task fidelities): keep it with the organisers.")


def export_reports(session: Session, settings: Settings, args) -> None:
    _warn(ranking.not_over(settings.event_end, datetime.now(UTC)))
    reports = ranking.export_reports(session)
    _write_json(args.file, reports)
    sent = sum(r is not None for r in reports.values())
    print(f"{sent} of {len(reports)} teams sent a discovery report: {args.file}")
    if args.bonus_template:
        _write_json(args.bonus_template, dict.fromkeys(reports, 0))
        print(f"bonus template: {args.bonus_template}")


def final_ranking(session: Session, settings: Settings, args) -> None:
    tasks = load_device(settings.device_config).public.tasks
    teams = list(session.scalars(select(Team.name).order_by(Team.id)))
    warnings = ranking.not_over(settings.event_end, datetime.now(UTC))
    warnings += ranking.still_running(session)
    bonus = {}
    if args.bonus is None:
        warnings.append("no --bonus file: every law bonus is 0")
    else:
        try:
            bonus, more = ranking.read_bonus(args.bonus, teams)
        except ranking.BonusFileError as exc:
            raise SystemExit(str(exc)) from None
        warnings += more
    rows = ranking.final_ranking(session, tasks, settings.q0, bonus)
    _warn(warnings)
    print(ranking.table(rows, tasks, _event_tz(settings)))
    if args.csv:
        ranking.write_csv(rows, tasks, args.csv)
        print(f"written to {args.csv}")


COMMANDS = {
    "create-team": create_team,
    "list-teams": list_teams,
    "set-cap": set_cap,
    "new-key": new_key,
    "block-team": block_team,
    "rename-team": rename_team,
    "delete-team": delete_team,
    "audit": audit,
    "refund": refund,
    "errors": errors,
    "export-logs": export_logs,
    "export-reports": export_reports,
    "final-ranking": final_ranking,
}


def _event_running(settings: Settings) -> bool:
    """Within the event's hours. Without any (a test server) it never runs; with only EVENT_END, until then."""
    now = datetime.now(UTC)
    start, end = settings.event_start, settings.event_end
    if start is None and end is None:
        return False
    return (start is None or start <= now) and (end is None or now < end)


def _event_tz(settings: Settings) -> tzinfo:
    """The event's time zone, for the times we print."""
    moment = settings.event_end or settings.event_start
    return moment.tzinfo if moment and moment.tzinfo else UTC


def _warn(warnings: list[str]) -> None:
    for w in warnings:
        print(f"WARNING: {w}")


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
