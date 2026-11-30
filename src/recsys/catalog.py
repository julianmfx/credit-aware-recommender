"""Item -> category, point in time (step 8a).

``item_properties`` stores dated snapshots, not one category per item, and an
item's category can change between snapshots. A model fit on a fold may only
use the latest snapshot strictly before the fold's cutoff, the same rule as
``split.make_fold`` applies to events.

Example, cutoff 2015-08-21 03:00 UTC:
    item 7: 2015-07-05 -> 1338, 2015-08-16 -> 491, 2015-08-23 -> 1338
            => 491 (latest before the cutoff; the 08-23 snapshot is the future)
    item 9: 2015-09-06 -> 250
            => no category (its only snapshot is after the cutoff)

``build`` reads files; ``categories_at`` takes and returns DataFrames, so tests
run on a small in-memory fixture.

Run: uv run python -m recsys.catalog   (builds the parquet once, prints coverage)
"""

from datetime import datetime

import polars as pl

from recsys.config import PROCESSED_DIR, RAW_DIR
from recsys.data import EVENTS_PARQUET
from recsys.split import drop_bots, folds

PROPERTIES_CSVS = (
    RAW_DIR / "item_properties_part1.csv",
    RAW_DIR / "item_properties_part2.csv",
)
CATEGORIES_PARQUET = PROCESSED_DIR / "item_categories.parquet"


def build() -> pl.DataFrame:
    """Keep only the categoryid snapshots and write ``item_id, timestamp, category_id``."""
    # value mixes numbers and hashed text, so read it as text; categoryid rows
    # hold plain integers and are cast after filtering.
    scans = [
        pl.scan_csv(path, schema_overrides={"value": pl.String})
        for path in PROPERTIES_CSVS
    ]
    snapshots = (
        pl.concat(scans)
        .filter(pl.col("property") == "categoryid")
        .select(
            pl.col("itemid").cast(pl.Int64).alias("item_id"),
            # Epoch MILLISECONDS, as in events.csv.
            pl.from_epoch("timestamp", time_unit="ms")
            .dt.replace_time_zone("UTC")
            .alias("timestamp"),
            pl.col("value").cast(pl.Int64).alias("category_id"),
        )
        .unique()  # the two parts could repeat a snapshot
        .sort("item_id", "timestamp")
        .collect()
    )
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    snapshots.write_parquet(CATEGORIES_PARQUET)
    return snapshots


def categories_at(snapshots: pl.DataFrame, cutoff: datetime) -> pl.DataFrame:
    """Each item's latest category strictly before ``cutoff``: ``item_id, category_id``.

    Items whose only snapshots are at or after the cutoff are left out; the
    caller decides their default (step 8b: median price and commission).
    """
    return (
        snapshots.filter(pl.col("timestamp") < cutoff)  # strict, like make_fold
        .sort("item_id", "timestamp")
        .group_by("item_id", maintain_order=True)
        .agg(pl.col("category_id").last())
    )


def main() -> None:
    if CATEGORIES_PARQUET.exists():
        snapshots = pl.read_parquet(CATEGORIES_PARQUET)
        print(f"Read {CATEGORIES_PARQUET.name}")
    else:
        snapshots = build()
        print(f"Built {CATEGORIES_PARQUET.name}")

    changed = (
        snapshots.group_by("item_id")
        .agg(pl.col("category_id").n_unique().alias("categories"))
        .filter(pl.col("categories") > 1)
        .height
    )
    items = snapshots["item_id"].n_unique()
    print(f"categoryid snapshots: {snapshots.height:,}")
    print(f"Items with a snapshot: {items:,}")
    print(f"Items whose category changes over time: {changed:,} ({changed / items:.1%})")

    events = drop_bots(pl.read_parquet(EVENTS_PARQUET))
    val, _ = folds(events)
    known = categories_at(snapshots, val.cutoff)
    history_items = val.history.select("item_id").unique()
    covered_items = history_items.join(known, on="item_id", how="semi").height
    covered_events = val.history.join(known, on="item_id", how="semi").height
    print(f"\nVal fold, category known before {val.cutoff:%Y-%m-%d %H:%M} UTC:")
    print(
        f"   items:  {covered_items:,} of {history_items.height:,}"
        f" ({covered_items / history_items.height:.1%})"
    )
    print(
        f"   events: {covered_events:,} of {val.history.height:,}"
        f" ({covered_events / val.history.height:.1%})"
    )
    print(f"   distinct categories in use: {known['category_id'].n_unique():,}")


if __name__ == "__main__":
    main()
