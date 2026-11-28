"""Load RetailRocket events, clean them, and save them as Parquet.

Run: uv run python -m recsys.data
"""

import polars as pl

from recsys.config import PROCESSED_DIR, RAW_DIR

EVENTS_CSV = RAW_DIR / "events.csv"
EVENTS_PARQUET = PROCESSED_DIR / "events.parquet"

# Funnel order; an Enum fails loudly on any unexpected value, unlike Categorical.
EVENT_TYPE = pl.Enum(["view", "addtocart", "transaction"])


def load_events() -> pl.DataFrame:
    """Read events.csv, clean it, write events.parquet, return the frame."""
    raw = pl.read_csv(EVENTS_CSV, schema_overrides={"transactionid": pl.Int64})

    events = raw.select(
        # Epoch MILLISECONDS; the default unit (seconds) gives dates ~47,000 AD.
        pl.from_epoch("timestamp", time_unit="ms")
        .dt.replace_time_zone("UTC")
        .alias("timestamp"),
        pl.col("visitorid").alias("user_id"),
        pl.col("itemid").alias("item_id"),
        pl.col("event").cast(EVENT_TYPE),
        pl.col("transactionid").alias("transaction_id"),
    )

    # Sanity: transaction_id is set on transaction rows and only on them.
    bad = events.filter(
        (pl.col("event") == "transaction") != pl.col("transaction_id").is_not_null()
    ).height
    assert bad == 0, f"{bad} rows with transaction_id inconsistent with event type"

    n_before = events.height
    events = events.unique(maintain_order=True).sort("timestamp")
    print(f"Removed {n_before - events.height:,} exact duplicate rows")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    events.write_parquet(EVENTS_PARQUET)
    return events


def summarize(events: pl.DataFrame) -> None:
    """Print the step-1 checkpoint."""
    print("\n1. Rows by event type")
    print(events.group_by("event").len().sort("event"))

    print("\n2. Time range")
    print(f"   {events['timestamp'].min()}  ->  {events['timestamp'].max()}")

    print("\n3. Unique users / items")
    print(f"   users {events['user_id'].n_unique():,}")
    print(f"   items {events['item_id'].n_unique():,}")

    per_user = events.group_by("user_id").len()
    print("\n4. Events per user")
    for q in (0.5, 0.9, 0.99):
        print(f"   q{q:<5} {per_user['len'].quantile(q):,.0f}")
    print(f"   max    {per_user['len'].max():,}")

    print("\n5. Top 5 users by event count (bot check)")
    print(per_user.sort("len", descending=True).head(5))

    # Count transactions, not rows: one transaction spans one row per item.
    per_buyer = (
        events.filter(pl.col("event") == "transaction")
        .group_by("user_id")
        .agg(pl.col("transaction_id").n_unique().alias("n_txn"))
    )
    print(f"\n6. Buyers (>=1 transaction): {per_buyer.height:,}")

    print("\n7. Transactions per buyer")
    print(f"   median {per_buyer['n_txn'].median():,.0f}")
    print(f"   q0.9   {per_buyer['n_txn'].quantile(0.9):,.0f}")

    firsts = (
        events.group_by("user_id")
        .agg(
            pl.col("timestamp").min().alias("first_any"),
            pl.col("timestamp")
            .filter(pl.col("event") == "transaction")
            .min()
            .alias("first_txn"),
        )
        .filter(pl.col("first_txn").is_not_null())
    )
    n_prior = firsts.filter(pl.col("first_any") < pl.col("first_txn")).height
    print("\n8. Buyers with any event before their first transaction")
    print(f"   {n_prior:,} of {firsts.height:,} ({n_prior / firsts.height:.1%})")


if __name__ == "__main__":
    summarize(load_events())
