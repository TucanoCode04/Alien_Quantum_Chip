"""The final ranking (spec §7): final score = live score at the end + law bonus.

The law bonus is graded from each team's last discovery report, outside the server: by the grader, or by hand if the
grader isn't ready or fails. So on Sunday, after the end (deploy/README.md §9):

    cli export-reports reports.json --bonus-template bonus.json    # every team's last report, to grade
    (grade them: fill in bonus.json, {"Team name": law bonus, ...})
    cli final-ranking --bonus bonus.json --csv ranking.csv

A name in bonus.json that isn't a team is an error (a typo would leave a team without its bonus); a team missing from
it gets 0, with a warning. Ties: the lower Q (as the handout says, §4.3).
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime, tzinfo
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from qhack.contracts import TaskSpec

from . import accounting, scoring
from .db import DiscoveryReportRow, Query, Team


@dataclass
class FinalRow:
    team: str
    query_cost: float
    efficiency: float
    best_scores: dict[str, float]  # best F' per task
    task_points: float
    live_score: float
    law_bonus: float
    report_sent: datetime | None  # when its last discovery report was sent (None: never)
    rank: int = 0

    @property
    def final_score(self) -> float:
        return self.live_score + self.law_bonus


class BonusFileError(ValueError):
    """The bonus file can't be right: nothing is ranked with it."""


def _utc(t: datetime) -> datetime:
    return t if t.tzinfo else t.replace(tzinfo=UTC)  # stored in UTC; SQLite drops the time zone


def last_reports(session: Session) -> dict[str, tuple[datetime, dict] | None]:
    """Every team's last discovery report (the one that counts) and when it was sent; None if it sent none."""
    last: dict[str, tuple[datetime, dict] | None] = {
        name: None for name in session.scalars(select(Team.name).order_by(Team.id))
    }
    rows = session.execute(
        select(Team.name, DiscoveryReportRow.created_at, DiscoveryReportRow.payload_json)
        .join(Team, Team.id == DiscoveryReportRow.team_id)
        .order_by(DiscoveryReportRow.id)
    )
    for name, sent, payload in rows:  # in the order they arrived: the last one stays
        last[name] = (_utc(sent), payload)
    return last


def export_reports(session: Session) -> dict:
    """JSON-ready: {team: {"sent": ISO time, "report": its last report}, or None if it sent none}."""
    return {
        name: None if last is None else {"sent": last[0].isoformat(), "report": last[1]}
        for name, last in last_reports(session).items()
    }


def read_bonus(path: Path, teams: list[str]) -> tuple[dict[str, float], list[str]]:
    """The graded law bonuses and the warnings about them."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise BonusFileError(f"can't read {path}: {exc}") from None
    if not isinstance(data, dict):
        raise BonusFileError(f'{path}: expected {{"Team name": bonus, ...}}')
    unknown = sorted(set(data) - set(teams))
    if unknown:
        raise BonusFileError(f"{path}: these are not teams: {unknown}. The teams: {teams}")
    bonus = {}
    for name, value in data.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
        ):
            raise BonusFileError(f"{path}: the bonus of {name!r} is not a number: {value!r}")
        bonus[name] = float(value)
    missing = [t for t in teams if t not in bonus]
    return bonus, [f"no law bonus for {', '.join(missing)}: counted as 0"] if missing else []


def not_over(event_end: datetime | None, now: datetime) -> list[str]:
    """Warnings when the ranking can still change."""
    if event_end is None:
        return ["EVENT_END is not set: is the event over? Queries and reports may still arrive"]
    if now < event_end:
        return [f"the event is open until {event_end.isoformat()}: this ranking is NOT final"]
    return []


def still_running(session: Session) -> list[str]:
    """A warning while queries charged before the end are still running: their cost is in Q, their scores not yet.
    On a copy frozen too early they stay pending for ever (only the server refunds them, when it starts)."""
    n = session.scalar(
        select(func.count()).select_from(Query).where(Query.status == accounting.PENDING)
    )
    if not n:
        return []
    return [
        f"queries charged before the end and still running: {n}. This ranking doesn't count their task "
        + "scores: wait until `cli audit` lists none, then run it again (on a frozen copy: freeze a new one)"
    ]


def final_ranking(
    session: Session, tasks: list[TaskSpec], q0: float, bonus: dict[str, float]
) -> list[FinalRow]:
    reports = last_reports(session)
    rows = []
    for team in session.scalars(select(Team).order_by(Team.id)):
        best = scoring.best_scores(session, team.id, tasks)
        q = team.query_cost_total
        last = reports[team.name]
        rows.append(
            FinalRow(
                team=team.name,
                query_cost=q,
                efficiency=scoring.efficiency(q, q0),
                best_scores=best,
                task_points=scoring.task_points(best, tasks),
                live_score=scoring.live_score(best, tasks, q, q0),
                law_bonus=bonus.get(team.name, 0.0),
                report_sent=None if last is None else last[0],
            )
        )
    # ties: the lower Q (handout §4.3), on the final score as the table shows it (2 decimals): digits nobody sees
    # must not decide
    rows.sort(key=lambda r: (-round(r.final_score, 2), r.query_cost, r.team))
    for i, row in enumerate(rows, start=1):
        row.rank = i
    return rows


def table(rows: list[FinalRow], tasks: list[TaskSpec], tz: tzinfo = UTC) -> str:
    head = ["#", "team", "final", "live", "bonus", "Q", "efficiency"]
    head += [f"F' {t.id}" for t in tasks] + ["last report"]
    body = [
        [
            str(r.rank),
            r.team,
            f"{r.final_score:.2f}",
            f"{r.live_score:.2f}",
            f"{r.law_bonus:.2f}",
            f"{r.query_cost:.2f}",
            f"{r.efficiency:.3f}",
            *(f"{r.best_scores[t.id]:.3f}" for t in tasks),
            r.report_sent.astimezone(tz).strftime("%a %H:%M") if r.report_sent else "none",
        ]
        for r in rows
    ]
    widths = [max(len(line[i]) for line in [head, *body]) for i in range(len(head))]
    return "\n".join(
        "  ".join(
            cell.ljust(w) if i == 1 else cell.rjust(w)
            for i, (cell, w) in enumerate(zip(line, widths))
        )
        for line in [head, *body]
    )


def write_csv(rows: list[FinalRow], tasks: list[TaskSpec], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            ["rank", "team", "final_score", "live_score", "law_bonus", "task_points", "query_cost"]
            + ["efficiency", *(f"best_{t.id}" for t in tasks), "last_report_utc"]
        )
        for r in rows:
            w.writerow(
                [r.rank, r.team, *(round(x, 6) for x in (r.final_score, r.live_score, r.law_bonus))]
                + [round(r.task_points, 6), round(r.query_cost, 6), round(r.efficiency, 6)]
                + [round(r.best_scores[t.id], 6) for t in tasks]
                + [r.report_sent.isoformat() if r.report_sent else ""]
            )
