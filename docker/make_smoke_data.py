"""Tiny synthetic data for the container smoke test. Test-only: never a result.

Writes the two files the entrypoint looks for, so the container skips the
download and runs the real `serve train` and the real server on them:
    data/processed/events.parquet           same columns and dtypes as the real one
    data/processed/item_categories.parquet  item_id, timestamp, category_id

Contents (docker/smoke_test.py hard-codes these numbers):
    30 users (1..30), 20 items (100..119), 4 events per user on 14-16 Sep 2015
    (before the export's end), so 120 events, plus one transaction for users
    10, 20 and 30: 123 events in all, 30 known users. No user is near the bot
    limit of 100 events a day.
    user u, step s (0..3): item 100 + (3u + 7s) mod 20, day 14 + (u + s) mod 3.
    Step 3 is an add-to-cart for even users and a view for odd users.
    Example, user 1: items 103, 110, 117, 104 (all views).
    All 20 items appear, so the 3-day popularity fill always has 10 or more.

Run inside the image: python /scripts/make_smoke_data.py
"""

from datetime import UTC, datetime

import polars as pl

from recsys.catalog import CATEGORIES_PARQUET
from recsys.config import PROCESSED_DIR
from recsys.data import EVENT_TYPE, EVENTS_PARQUET

USERS = range(1, 31)
FIRST_ITEM = 100
ITEM_COUNT = 20
STEPS = 4


def build_events() -> pl.DataFrame:
    rows = []
    for user in USERS:
        for step in range(STEPS):
            item = FIRST_ITEM + (user * 3 + step * 7) % ITEM_COUNT
            day = 14 + (user + step) % 3
            moment = datetime(2015, 9, day, 9 + step, tzinfo=UTC)
            last_step = step == STEPS - 1
            kind = "addtocart" if last_step and user % 2 == 0 else "view"
            rows.append((moment, user, item, kind, None))
            if last_step and user % 10 == 0:
                rows.append(
                    (moment.replace(hour=14), user, item, "transaction", 9000 + user)
                )
    frame = pl.DataFrame(
        rows,
        schema=["timestamp", "user_id", "item_id", "event", "transaction_id"],
        orient="row",
    )
    return frame.select(
        pl.col("timestamp").cast(pl.Datetime("ms", "UTC")),
        pl.col("user_id").cast(pl.Int64),
        pl.col("item_id").cast(pl.Int64),
        pl.col("event").cast(EVENT_TYPE),
        pl.col("transaction_id").cast(pl.Int64),
    ).sort("timestamp")


def build_categories() -> pl.DataFrame:
    items = range(FIRST_ITEM, FIRST_ITEM + ITEM_COUNT)
    return pl.DataFrame(
        {
            "item_id": list(items),
            "timestamp": [datetime(2015, 8, 1, tzinfo=UTC)] * ITEM_COUNT,
            "category_id": [1 + item % 5 for item in items],
        },
        schema={
            "item_id": pl.Int64,
            "timestamp": pl.Datetime("ms", "UTC"),
            "category_id": pl.Int64,
        },
    )


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    events = build_events()
    events.write_parquet(EVENTS_PARQUET)
    build_categories().write_parquet(CATEGORIES_PARQUET)
    print(f"Wrote {events.height} events, {events['user_id'].n_unique()} users")


if __name__ == "__main__":
    main()
