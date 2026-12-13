"""Database models. Works with SQLite (a file) or Postgres, chosen by DATABASE_URL.

We store every request but NOT the IQ data: results are deterministic
(see contracts.query_rng), so any result can be recomputed from the logged request.
"""

from datetime import UTC, datetime

from sqlalchemy import JSON, ForeignKey, String, create_engine, event, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker


def _now() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class Team(Base):
    __tablename__ = "teams"
    # SQLite would give a deleted team's id to the next new team, and the server remembers teams by id (the
    # workers' fair share, the rate limits). Postgres never reuses ids.
    __table_args__ = ({"sqlite_autoincrement": True},)

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100), unique=True)
    api_key_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    query_cost_total: Mapped[float] = mapped_column(default=0.0)  # Q in the scoring formula
    query_cost_cap: Mapped[float]  # safety cap
    query_counter: Mapped[int] = mapped_column(default=0)
    created_at: Mapped[datetime] = mapped_column(default=_now)


class Query(Base):
    """One charged request: an experiment, a calibration report or a task submission. Recorded when it is charged,
    as pending until it ends (accounting.py)."""

    __tablename__ = "queries"

    id: Mapped[int] = mapped_column(primary_key=True)
    team_id: Mapped[int] = mapped_column(ForeignKey("teams.id"), index=True)
    number: Mapped[int]  # per-team query number, also the RNG key
    kind: Mapped[str] = mapped_column(String(20))  # experiment | calibration | task
    request_json: Mapped[dict] = mapped_column(JSON)
    summary_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)  # small results only
    cost: Mapped[float]
    status: Mapped[str] = mapped_column(String(10))  # pending | ok | error (then refunded: cost 0)
    error: Mapped[str | None] = mapped_column(String(500), nullable=True)
    duration_ms: Mapped[int | None] = mapped_column(nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=_now)
    # the code and device that ran it (state.engine_version): which queries ran before a fix to the physics
    engine: Mapped[str | None] = mapped_column(String(40), nullable=True)


class DiscoveryReportRow(Base):
    """The structured law claim. Free, the latest one counts, graded only at the final reveal."""

    __tablename__ = "discovery_reports"

    id: Mapped[int] = mapped_column(primary_key=True)
    team_id: Mapped[int] = mapped_column(ForeignKey("teams.id"), index=True)
    payload_json: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(default=_now)


class Refund(Base):
    """Query cost given back by the organisers (cli refund): the team's Q went down by `amount`."""

    __tablename__ = "refunds"

    id: Mapped[int] = mapped_column(primary_key=True)
    team_id: Mapped[int] = mapped_column(ForeignKey("teams.id"), index=True)
    amount: Mapped[float]
    reason: Mapped[str] = mapped_column(String(500))
    created_at: Mapped[datetime] = mapped_column(default=_now)


def make_engine(url: str) -> Engine:
    if url.startswith("sqlite"):
        engine = create_engine(url, connect_args={"check_same_thread": False, "timeout": 30})

        @event.listens_for(engine, "connect")
        def _sqlite_pragmas(conn, _):
            cur = conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA foreign_keys=ON")
            cur.close()

        return engine
    return create_engine(url, pool_pre_ping=True)


def make_sessionmaker(engine: Engine) -> sessionmaker:
    Base.metadata.create_all(engine)
    add_new_columns(engine)
    return sessionmaker(engine, expire_on_commit=False)


def add_new_columns(engine: Engine) -> list[str]:
    """create_all makes the missing tables, not the missing columns: add those a newer version brought to an
    existing database (we have no migrations tool, so a new column must be nullable). The older version still reads
    the database: it doesn't ask for the new columns. Returns the columns added."""
    tables = inspect(engine).get_table_names()
    added = []
    with engine.begin() as conn:
        for table in Base.metadata.sorted_tables:
            if table.name not in tables:
                continue
            have = {c["name"] for c in inspect(conn).get_columns(table.name)}
            for column in table.columns:
                if column.name in have:
                    continue
                if not column.nullable:
                    raise RuntimeError(
                        f"can't add the column {table.name}.{column.name}: not nullable"
                    )
                kind = column.type.compile(engine.dialect)
                conn.execute(text(f'ALTER TABLE "{table.name}" ADD COLUMN "{column.name}" {kind}'))
                added.append(f"{table.name}.{column.name}")
    return added
