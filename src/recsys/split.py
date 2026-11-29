"""Temporal folds, targets and ground truth for evaluation.

A fold has a cutoff. A model may only see events before it (``history``) and
is graded on events in ``[cutoff, end)`` (``window``). The test fold's history
includes the validation period: the final model retrains on train + val.

Functions take and return DataFrames; only ``main()`` reads files, so tests can
run on a small in-memory fixture.

Run: uv run python -m recsys.split   (prints the step-3 checkpoint)
"""

from dataclasses import dataclass
from datetime import UTC, datetime

import polars as pl

from recsys.data import EVENTS_PARQUET

# Day boundaries at 03:00 UTC = midnight in the data's UTC+3 timezone.
VAL_START = datetime(2015, 8, 21, 3, tzinfo=UTC)
TEST_START = datetime(2015, 9, 4, 3, tzinfo=UTC)
END = datetime(2015, 9, 18, 3, tzinfo=UTC)

# Step-2 rule: a bot has at least this many events in one local day and no
# purchases. Heavy users who buy are kept.
BOT_DAILY_EVENTS = 100

TARGETS: dict[str, pl.Expr] = {
    "primary": (pl.col("event") == "addtocart") | (pl.col("event") == "transaction"),
    "business": pl.col("event") == "transaction",
}

SEGMENT = pl.Enum(["returning", "new"])


@dataclass(frozen=True)
class Fold:
    name: str
    cutoff: datetime
    end: datetime
    history: pl.DataFrame  # events before cutoff: the ONLY input a model may see
    window: pl.DataFrame  # events in [cutoff, end): only for ground truth


def _busy_users(events: pl.DataFrame) -> pl.DataFrame:
    """Users with >= BOT_DAILY_EVENTS events in at least one local day."""
    local_day = (pl.col("timestamp") - pl.duration(hours=3)).dt.date().alias("day")
    return (
        events.group_by("user_id", local_day)
        .len()
        .group_by("user_id")
        .agg(pl.col("len").max().alias("max_daily"))
        .filter(pl.col("max_daily") >= BOT_DAILY_EVENTS)
        .select("user_id")
    )


def _buyers(events: pl.DataFrame) -> pl.DataFrame:
    return events.filter(pl.col("event") == "transaction").select("user_id").unique()


def drop_bots(events: pl.DataFrame) -> pl.DataFrame:
    """Remove users with >= BOT_DAILY_EVENTS events in one local day and no purchase.

    Uses the whole period, test window included. Accepted: it stands in for a
    production bot filter on live traffic, and bots never buy.
    """
    bots = _busy_users(events).join(_buyers(events), on="user_id", how="anti")
    return events.join(bots, on="user_id", how="anti")


def heavy_buyers(history: pl.DataFrame) -> pl.DataFrame:
    """Users with >= BOT_DAILY_EVENTS events in one local day who also bought.

    Pass a fold's history only: a burst inside the graded window must not
    flag anyone (that would use the future). Every flagged user therefore has
    history, i.e. is "returning". Column ``user_id``, sorted.
    """
    return (
        _busy_users(history)
        .join(_buyers(history), on="user_id", how="semi")
        .sort("user_id")
    )


def make_fold(
    events: pl.DataFrame, name: str, cutoff: datetime, end: datetime
) -> Fold:
    """Split events into what a model may see and what it is graded on."""
    ts = pl.col("timestamp")
    return Fold(
        name=name,
        cutoff=cutoff,
        end=end,
        history=events.filter(ts < cutoff),  # strict: 03:00:00.000 is in the window
        window=events.filter((ts >= cutoff) & (ts < end)),
    )


def folds(events: pl.DataFrame) -> tuple[Fold, Fold]:
    """Validation fold (tune on it) and test fold (report on it)."""
    return (
        make_fold(events, "val", VAL_START, TEST_START),
        make_fold(events, "test", TEST_START, END),
    )


def ground_truth(fold: Fold, target: str) -> pl.DataFrame:
    """One row per user with a target event in the window.

    Columns: ``user_id``, ``relevant`` (distinct item ids, sorted),
    ``segment`` ("returning" if the user has any event in history, else "new").
    Sorted by user_id so downstream bootstraps are reproducible.
    """
    history_users = (
        fold.history.select("user_id")
        .unique()
        .with_columns(pl.lit("returning").alias("segment"))
    )
    return (
        fold.window.filter(TARGETS[target])
        .group_by("user_id")
        .agg(pl.col("item_id").unique().sort().alias("relevant"))
        .join(history_users, on="user_id", how="left")
        .with_columns(pl.col("segment").fill_null("new").cast(SEGMENT))
        .sort("user_id")
    )


def cold_item_share(fold: Fold, truth: pl.DataFrame) -> float:
    """Share of (user, item) target pairs whose item never appears in history.

    No model trained on history can recommend those items: a recall ceiling.
    """
    known = fold.history.select("item_id").unique()
    pairs = truth.select("user_id", pl.col("relevant").alias("item_id")).explode(
        "item_id"
    )
    cold = pairs.join(known, on="item_id", how="anti").height
    return cold / pairs.height if pairs.height else float("nan")


def main() -> None:
    raw = pl.read_parquet(EVENTS_PARQUET)
    events = drop_bots(raw)
    n_bots = raw["user_id"].n_unique() - events["user_id"].n_unique()
    print(f"Dropped {n_bots:,} bots ({raw.height - events.height:,} events)")

    for fold in folds(events):
        h = fold.history
        span = f"[{fold.cutoff:%Y-%m-%d %H:%M}, {fold.end:%Y-%m-%d %H:%M}) UTC"
        print(f"\n{fold.name} fold: {span}")
        print(
            f"   history  rows {h.height:,}  users {h['user_id'].n_unique():,}"
            f"  items {h['item_id'].n_unique():,}"
        )
        print(f"   window   rows {fold.window.height:,}")

        rows = []
        for target in TARGETS:
            truth = ground_truth(fold, target)
            returning = truth.filter(pl.col("segment") == "returning").height
            rows.append(
                {
                    "target": target,
                    "users": truth.height,
                    "returning": returning,
                    "new": truth.height - returning,
                    "pairs": truth["relevant"].list.len().sum(),
                    "cold_items_pct": 100 * cold_item_share(fold, truth),
                }
            )
        print(pl.DataFrame(rows))


if __name__ == "__main__":
    main()
