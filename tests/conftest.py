"""Tiny in-code event fixtures for tests. Test-only data: never used for results.

Same columns and dtypes as data/processed/events.parquet. Each user is built
to exercise one rule:

| user | events                                   | tests                         |
|------|------------------------------------------|-------------------------------|
| 1    | view (train), 2 carts (val), buy (test)  | returning; distinct relevant  |
| 2    | view + buy, both in the val window       | new in val, returning in test |
| 3    | 100 views in one local day, no purchase  | dropped as a bot              |
| 4    | 99 views + 1 purchase in one local day   | heavy buyer, kept             |
| 5    | view 1 ms before VAL_START, cart at it   | cutoff boundary               |
| 6    | cart in the test window only             | new in test                   |
"""

from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from recsys.data import EVENT_TYPE
from recsys.split import VAL_START

COLUMNS = ["timestamp", "user_id", "item_id", "event", "transaction_id"]
CANARY_ITEM = 999


def at(month: int, day: int, hour: int = 12) -> datetime:
    """A 2015 timestamp in UTC (12:00 UTC is mid-day in the data's UTC+3)."""
    return datetime(2015, month, day, hour, tzinfo=UTC)


def build_events(rows: list[tuple]) -> pl.DataFrame:
    """Rows of (timestamp, user_id, item_id, event, transaction_id) -> events."""
    frame = pl.DataFrame(rows, schema=COLUMNS, orient="row")
    return frame.select(
        pl.col("timestamp").cast(pl.Datetime("ms", "UTC")),
        pl.col("user_id").cast(pl.Int64),
        pl.col("item_id").cast(pl.Int64),
        pl.col("event").cast(EVENT_TYPE),
        pl.col("transaction_id").cast(pl.Int64),
    ).sort("timestamp")


@pytest.fixture
def events() -> pl.DataFrame:
    one_ms = timedelta(milliseconds=1)
    rows = [
        # user 1: returning
        (at(8, 1), 1, 100, "view", None),
        (at(8, 25), 1, 101, "addtocart", None),
        (at(8, 25, 13), 1, 101, "addtocart", None),  # repeat: relevant stays [101]
        (at(9, 10), 1, 100, "transaction", 9001),
        # user 2: new in the val window
        (at(8, 26), 2, 102, "view", None),
        (at(8, 26, 13), 2, 102, "transaction", 9002),
        # user 5: cutoff boundary
        (VAL_START - one_ms, 5, 103, "view", None),  # history
        (VAL_START, 5, 103, "addtocart", None),  # window: cutoff is inclusive
        # user 6: new in the test window
        (at(9, 12), 6, 104, "addtocart", None),
    ]
    # user 3: bot, 100 views in one local day, no purchase
    rows += [
        (at(8, 10, 10) + timedelta(seconds=i), 3, 200 + i, "view", None)
        for i in range(100)
    ]
    # user 4: heavy buyer, 99 views + 1 purchase in one local day
    rows += [
        (at(8, 11, 10) + timedelta(seconds=i), 4, 300 + i, "view", None)
        for i in range(99)
    ]
    rows.append((at(8, 11, 12), 4, 300, "transaction", 9004))
    return build_events(rows)


@pytest.fixture
def canary_item() -> int:
    return CANARY_ITEM


@pytest.fixture
def canary_events(events: pl.DataFrame) -> pl.DataFrame:
    """``events`` plus an item that exists ONLY in the test window.

    Five users buy it there, so it is by far the most popular item of the
    window. A model that never saw the window cannot know it exists.
    """
    rows = [
        (at(9, 8) + timedelta(minutes=user), user, CANARY_ITEM, "transaction", 9900 + user)
        for user in (1, 2, 5, 6, 7)
    ]
    return pl.concat([events, build_events(rows)]).sort("timestamp")
