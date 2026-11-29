"""Step-2 analysis: signal noise, bot cap, split windows, eval users, seen share.

One-off exploration, not part of the pipeline. It prints the numbers that fix
the ALS weights, the bot cap, the split windows and the targets.

Run: uv run python -m recsys.explore
"""

from datetime import UTC, datetime

import polars as pl

from recsys.data import EVENTS_PARQUET

# Day boundaries at 03:00 UTC = midnight in the data's UTC+3 timezone.
VAL_START = datetime(2015, 8, 21, 3, tzinfo=UTC)
TEST_START = datetime(2015, 9, 4, 3, tzinfo=UTC)
END = datetime(2015, 9, 18, 3, tzinfo=UTC)

BOT_THRESHOLDS = (100, 200, 500)  # candidate caps: max events in one local day

# Bot = at least BOT_THRESHOLD events in one local day AND no purchases.
# Heavy users who do buy are kept: their purchases are real demand.
BOT_THRESHOLD = 100
IS_HEAVY = pl.col("max_daily") >= BOT_THRESHOLD
BUYS = pl.col("transactions") > 0
IS_BOT = IS_HEAVY & ~BUYS

USER_GROUP = pl.Enum(["bot", "heavy buyer", "other buyer"])

SPLIT = pl.Enum(["train", "val", "test"])  # Enum so tables sort in time order

TARGETS = {
    "primary (cart or transaction)": (pl.col("event") == "addtocart")
    | (pl.col("event") == "transaction"),
    "business (transaction)": pl.col("event") == "transaction",
}


def _ratio(label: str, num: int, den: int) -> None:
    share = num / den if den else float("nan")
    print(f"   {label:<46} {num:>10,} / {den:>10,} = {share:6.1%}")


def signal_noise(events: pl.DataFrame) -> None:
    """How well each signal predicts a later purchase of the same item."""
    print("\na. Signal noise (per user-item pair)")

    def first(event: str) -> pl.Expr:
        return pl.col("timestamp").filter(pl.col("event") == event).min()

    pairs = events.group_by("user_id", "item_id").agg(
        first("view").alias("first_view"),
        first("addtocart").alias("first_cart"),
        first("transaction").alias("first_transaction"),
    )

    view = pl.col("first_view")
    cart = pl.col("first_cart")
    transaction = pl.col("first_transaction")

    # Strict ">": a null on either side gives null, which sum() skips.
    # Events in the same millisecond count as "not preceded" (rare).
    c = pairs.select(
        view.is_not_null().sum().alias("has_view"),
        cart.is_not_null().sum().alias("has_cart"),
        transaction.is_not_null().sum().alias("has_transaction"),
        (cart > view).sum().alias("cart_after_view"),
        (transaction > view).sum().alias("transaction_after_view"),
        (transaction > cart).sum().alias("transaction_after_cart"),
    ).row(0, named=True)

    after_view = c["transaction_after_view"]
    after_cart = c["transaction_after_cart"]
    print(f"   pairs: {pairs.height:,}")
    _ratio("P(cart | view)", c["cart_after_view"], c["has_view"])
    _ratio("P(transaction | view): precision of a view", after_view, c["has_view"])
    _ratio("P(transaction | cart): precision of a cart", after_cart, c["has_cart"])
    _ratio("purchases preceded by a view: recall", after_view, c["has_transaction"])
    _ratio("purchases preceded by a cart: recall", after_cart, c["has_transaction"])


def user_profile(events: pl.DataFrame) -> pl.DataFrame:
    """One row per user: daily peak, activity, funnel counts and two ratios."""
    local_day = (pl.col("timestamp") - pl.duration(hours=3)).dt.date().alias("day")
    daily = (
        events.group_by("user_id", local_day)
        .len()
        .group_by("user_id")
        .agg(
            pl.col("len").max().alias("max_daily"),
            pl.len().alias("active_days"),  # one row per (user, day) above
        )
    )
    return (
        events.group_by("user_id")
        .agg(
            pl.len().alias("events"),
            pl.col("item_id").n_unique().alias("items"),
            (pl.col("event") == "view").sum().alias("views"),
            (pl.col("event") == "addtocart").sum().alias("carts"),
            # drop_nulls: n_unique would count the null of non-purchase rows.
            pl.col("transaction_id").drop_nulls().n_unique().alias("transactions"),
        )
        .join(daily, on="user_id")
        .with_columns(
            # Crawler signature: every page opened once, so close to 1.
            (pl.col("items") / pl.col("events")).alias("items_per_event"),
            # Reseller / B2B signature: several orders per active day.
            (pl.col("transactions") / pl.col("active_days")).alias(
                "transactions_per_day"
            ),
        )
    )


def bot_stats(profile: pl.DataFrame) -> pl.DataFrame:
    """Print the daily-activity distribution; return users flagged as bots."""
    print("\nb. Bot cap (max events per user in one local day)")

    for q in (0.99, 0.999, 0.9999):
        print(f"   q{q:<7} {profile['max_daily'].quantile(q):,.0f}")
    print(f"   max     {profile['max_daily'].max():,}")

    total_events = profile["events"].sum()
    total_transactions = profile["transactions"].sum()

    rows = []
    for t in BOT_THRESHOLDS:
        flagged = profile.filter(pl.col("max_daily") >= t)
        n_transactions = flagged["transactions"].sum()
        rows.append(
            {
                "threshold": t,
                "users": flagged.height,
                "no_purchases": flagged.filter(~BUYS).height,
                "events_pct": 100 * flagged["events"].sum() / total_events,
                "transactions": n_transactions,
                "transactions_pct": 100 * n_transactions / total_transactions,
            }
        )
    print(pl.DataFrame(rows))

    bots = profile.filter(IS_BOT).select("user_id")
    print(
        f"   dropping {bots.height:,} bots: "
        f">= {BOT_THRESHOLD} events in one day and no purchases"
    )
    return bots


def bot_profile(profile: pl.DataFrame) -> None:
    """Compare bots, heavy buyers and ordinary buyers on two signatures."""
    print("\nb2. Bots vs heavy buyers vs other buyers")

    # Non-buyers below the threshold are left out: most have one event, so
    # their items_per_event is 1 by construction and says nothing.
    group = (
        pl.when(IS_BOT)
        .then(pl.lit("bot"))
        .when(IS_HEAVY)
        .then(pl.lit("heavy buyer"))
        .when(BUYS)
        .then(pl.lit("other buyer"))
        .cast(USER_GROUP)
        .alias("group")
    )
    grouped = profile.with_columns(group).drop_nulls("group")
    per_day = pl.col("transactions_per_day")

    columns = [
        "user_id", "max_daily", "active_days", "events", "items", "views",
        "carts", "transactions", "items_per_event", "transactions_per_day",
    ]  # fmt: skip
    # Show every row and column; default display truncates both.
    with pl.Config(
        tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200, float_precision=2
    ):
        print(
            grouped.group_by("group")
            .agg(
                pl.len().alias("users"),
                ((pl.col("carts") == 0) & ~BUYS).sum().alias("views_only"),
                pl.col("transactions").sum(),
                pl.col("items_per_event").mean().alias("mean_items_per_event"),
                per_day.mean().alias("mean_transactions_per_day"),
                per_day.median().alias("median_transactions_per_day"),
                per_day.max().alias("max_transactions_per_day"),
            )
            .sort("group")
        )
        print("   heavy buyers, top 15 by transactions per active day (resellers?)")
        print(
            grouped.filter(pl.col("group") == "heavy buyer")
            .sort("transactions_per_day", descending=True)
            .select(columns)
            .head(15)
        )
        print("   bots, top 10 by events")
        print(
            grouped.filter(pl.col("group") == "bot")
            .sort("events", descending=True)
            .select(columns)
            .head(10)
        )


def windows(events: pl.DataFrame) -> pl.DataFrame:
    """Add a train/val/test "split" column and print per-split sizes."""
    print("\nc. Split windows (bots already removed)")

    events = events.with_columns(
        pl.when(pl.col("timestamp") < VAL_START)
        .then(pl.lit("train"))
        .when(pl.col("timestamp") < TEST_START)
        .then(pl.lit("val"))
        .otherwise(pl.lit("test"))
        .cast(SPLIT)
        .alias("split")
    )

    late = events.filter(pl.col("timestamp") >= END).height
    if late:
        print(f"   warning: {late:,} rows at or after END")

    print(
        events.group_by("split")
        .agg(
            pl.len().alias("rows"),
            pl.col("user_id").n_unique().alias("users"),
            pl.col("item_id").n_unique().alias("items"),
        )
        .sort("split")
    )
    print(
        events.group_by("split", "event")
        .len()
        .pivot(on="event", index="split", values="len")
        .sort("split")
    )
    return events


def eval_users(events: pl.DataFrame) -> None:
    """Users with a target event per window, split into returning and new."""
    print("\nd. Evaluation users per window x target")

    rows = []
    # Test history includes val: the final model trains on train + val.
    for window, start in (("val", VAL_START), ("test", TEST_START)):
        history = events.filter(pl.col("timestamp") < start).select("user_id").unique()
        in_window = events.filter(pl.col("split") == window)
        for target, is_target in TARGETS.items():
            users = in_window.filter(is_target).select("user_id").unique()
            returning = users.join(history, on="user_id", how="semi").height
            rows.append(
                {
                    "window": window,
                    "target": target,
                    "returning": returning,
                    "new": users.height - returning,
                    "total": users.height,
                }
            )
    print(pl.DataFrame(rows))


def seen_share(events: pl.DataFrame) -> None:
    """Share of test target pairs the user had already touched."""
    print("\ne. Already-seen share (test window, distinct user-item target pairs)")

    prior = (
        events.filter(pl.col("timestamp") < TEST_START)
        .select("user_id", "item_id")
        .unique()
        .with_columns(pl.lit(True).alias("seen_before"))
    )
    test = events.filter(pl.col("split") == "test")

    for target, is_target in TARGETS.items():
        pairs = (
            test.group_by("user_id", "item_id")
            .agg(
                pl.col("timestamp").filter(is_target).min().alias("first_target"),
                pl.col("timestamp").min().alias("first_any"),
            )
            .filter(pl.col("first_target").is_not_null())
            .join(prior, on=["user_id", "item_id"], how="left")
            .with_columns(
                pl.col("seen_before").fill_null(False),
                # Any event with the item earlier in the window, before the target.
                (pl.col("first_any") < pl.col("first_target")).alias("seen_within"),
            )
        )
        c = pairs.select(
            pl.col("seen_before").sum(),
            pl.col("seen_within").sum(),
            (pl.col("seen_before") | pl.col("seen_within")).sum().alias("either"),
        ).row(0, named=True)

        print(f"   {target}: {pairs.height:,} pairs")
        _ratio("  seen before TEST_START (batch can know)", c["seen_before"], pairs.height)
        _ratio("  seen earlier in window (real-time only)", c["seen_within"], pairs.height)
        _ratio("  either", c["either"], pairs.height)


def main() -> None:
    events = pl.read_parquet(EVENTS_PARQUET)
    signal_noise(events)
    profile = user_profile(events)
    bots = bot_stats(profile)
    bot_profile(profile)
    clean = windows(events.join(bots, on="user_id", how="anti"))
    eval_users(clean)
    seen_share(clean)


if __name__ == "__main__":
    main()
