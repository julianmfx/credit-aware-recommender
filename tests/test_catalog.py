"""Point-in-time item -> category on a tiny hand-built set of snapshots."""

from datetime import UTC, datetime

import polars as pl

from recsys.catalog import categories_at
from recsys.split import VAL_START  # 2015-08-21 03:00 UTC


def snapshots(rows: list[tuple[int, datetime, int]]) -> pl.DataFrame:
    """Rows of (item_id, timestamp, category_id), same dtypes as the parquet."""
    frame = pl.DataFrame(
        rows, schema=["item_id", "timestamp", "category_id"], orient="row"
    )
    return frame.select(
        pl.col("item_id").cast(pl.Int64),
        pl.col("timestamp").cast(pl.Datetime("ms", "UTC")),
        pl.col("category_id").cast(pl.Int64),
    )


def day(month: int, day: int) -> datetime:
    return datetime(2015, month, day, 3, tzinfo=UTC)


def as_dict(categories: pl.DataFrame) -> dict[int, int]:
    return dict(zip(categories["item_id"], categories["category_id"], strict=True))


def test_latest_snapshot_before_the_cutoff_wins():
    """The module docstring example: item 7 -> 491, item 9 has no category."""
    rows = [
        (7, day(7, 5), 1338),
        (7, day(8, 16), 491),
        (7, day(8, 23), 1338),  # after the cutoff: the future
        (9, day(9, 6), 250),  # only snapshot is after the cutoff
    ]
    assert as_dict(categories_at(snapshots(rows), VAL_START)) == {7: 491}


def test_a_snapshot_exactly_at_the_cutoff_is_excluded():
    rows = [(7, day(8, 16), 491), (7, VAL_START, 1338)]
    assert as_dict(categories_at(snapshots(rows), VAL_START)) == {7: 491}


def test_one_row_per_item():
    rows = [(item, day(8, d), 100 + d) for item in (1, 2, 3) for d in (1, 2, 3)]
    categories = categories_at(snapshots(rows), VAL_START)
    assert categories.height == 3
    assert as_dict(categories) == {1: 103, 2: 103, 3: 103}
