"""Live score (spec §7):

    live_score  = task_points × efficiency
    task_points = Σ_t P_t × F'_t         (F'_t = best submitted score for task t)
    efficiency  = 1 / (1 + Q / Q0)       (Q = total query cost)

final_score = live_score + law_bonus, where law_bonus is graded from the discovery report
at the final reveal (not implemented here: hidden during the event).
"""

from sqlalchemy import select
from sqlalchemy.orm import Session

from qhack.contracts import TaskSpec

from .db import Query

# F' keeps 3 decimals (agreed 9 Dec): rounded once, where the platform gets it from the scorer, so every place that
# shows it (the answer, the history, the status, the leaderboard, the final ranking) has only these digits, and no
# team can tune a circuit against a noise-free number.
SCORE_DECIMALS = 3


def shown_score(score: float) -> float:
    return round(score, SCORE_DECIMALS)


def efficiency(q: float, q0: float) -> float:
    return 1.0 / (1.0 + max(q, 0.0) / q0)


def best_scores(session: Session, team_id: int, tasks: list[TaskSpec]) -> dict[str, float]:
    best = {t.id: 0.0 for t in tasks}
    rows = session.scalars(
        select(Query.summary_json).where(
            Query.team_id == team_id, Query.kind == "task", Query.status == "ok"
        )
    )
    for s in rows:
        if s and s.get("task_id") in best:
            best[s["task_id"]] = max(best[s["task_id"]], float(s["score"]))
    return best


def task_points(best: dict[str, float], tasks: list[TaskSpec]) -> float:
    return sum(t.points * best.get(t.id, 0.0) for t in tasks)


def live_score(best: dict[str, float], tasks: list[TaskSpec], q: float, q0: float) -> float:
    return task_points(best, tasks) * efficiency(q, q0)
