"""Numbers in a request's operations: finite, and a pulse's DRAG within ±MAX_DRAG (spec §8.4: structural checks,
before anything is charged).

Python's JSON parser reads NaN and Infinity. Since N15 (3b8a598) the contracts refuse them in every operation
(`_FINITE`, a 422), so the finite-number check here no longer fires: it stays as a second line of defence. Without
either, the simulator would fail on them after the query was charged, and the query would be refunded: free
computing time, free entries in the history.

The contracts accept any DRAG. A large one only makes the simulation slower (the engine cuts a stronger drive into
more pieces): a DRAG of 1000 took up to ~2.5x as long as 0 (9 Dec), beyond the time bounds measured by
`cli time-bounds`, so the answer could come late and its time say something about the chip. A transmon's textbook
DRAG, 1/(2π|α|), is around 1 ns or less: MAX_DRAG leaves room to explore, and `cli time-bounds` measures up to it.
"""

import math

from fastapi import HTTPException

MAX_DRAG = 5.0  # ns


def check_operations(operations) -> None:
    """422, in FastAPI's error format, for every number that isn't finite and every DRAG beyond ±MAX_DRAG."""
    errors = [
        {
            "loc": ["body", "operations", k, name],
            "msg": "must be a finite number",
            "type": "finite_number",
        }
        for k, op in enumerate(operations)
        for name, value in op.model_dump().items()
        if isinstance(value, float) and not math.isfinite(value)
    ]
    errors += [
        {
            "loc": ["body", "operations", k, "drag"],
            "msg": f"must be between -{MAX_DRAG:g} and {MAX_DRAG:g}",
            "type": "drag_range",
        }
        for k, op in enumerate(operations)
        if op.op == "pulse" and math.isfinite(op.drag) and abs(op.drag) > MAX_DRAG
    ]
    if errors:
        raise HTTPException(422, errors)
