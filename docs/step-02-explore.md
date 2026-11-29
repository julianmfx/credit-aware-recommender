# Step 2: `src/recsys/explore.py`

A **one-off analysis script, not part of the pipeline** (about 45 minutes). It prints the numbers that fix four decisions before any model code is written.

| Section | Decision it fixes |
|---|---|
| a. Signal noise | ALS confidence weights per event type (step 6) |
| b. Bot cap | Which users to drop from training and evaluation |
| c. Windows | Train / validation / test boundaries |
| d. Evaluation users | Whether each target has enough users for tight confidence intervals |
| e. Already-seen share | Whether to allow recommending items the user already saw |

## Skeleton

```python
"""Step-2 analysis: signal noise, bot cap, split windows, eval users, seen share.

Run: uv run python -m recsys.explore
"""

from datetime import UTC, datetime

import polars as pl

from recsys.data import EVENTS_PARQUET

# Day boundaries at 03:00 UTC = midnight in the data's UTC+3 timezone.
VAL_START = datetime(2015, 8, 21, 3, tzinfo=UTC)
TEST_START = datetime(2015, 9, 4, 3, tzinfo=UTC)
END = datetime(2015, 9, 18, 3, tzinfo=UTC)


def signal_noise(events: pl.DataFrame) -> None: ...
def bot_stats(events: pl.DataFrame) -> pl.DataFrame: ...   # returns flagged users
def windows(events: pl.DataFrame) -> pl.DataFrame: ...     # adds a "split" column
def eval_users(events: pl.DataFrame) -> None: ...
def seen_share(events: pl.DataFrame) -> None: ...


def main() -> None:
    events = pl.read_parquet(EVENTS_PARQUET)
    ...


if __name__ == "__main__":
    main()
```

Read the Parquet file, not the CSV.

## a. `signal_noise`: how wrong each signal is

For each `(user_id, item_id)` pair, get the first time of each event type in one `group_by`:

```python
pairs = events.group_by("user_id", "item_id").agg(
    pl.col("timestamp").filter(pl.col("event") == "view").min().alias("first_view"),
    # same for "addtocart" -> first_cart, "transaction" -> first_transaction
)
```

Print, treating each signal as a predictor of a purchase of the same item:

| Metric | Numerator | Denominator |
|---|---|---|
| P(cart \| view) | pairs where `first_cart > first_view` | pairs with a view |
| P(transaction \| view), precision of a view | pairs where `first_transaction > first_view` | pairs with a view |
| P(transaction \| cart), precision of a cart | pairs where `first_transaction > first_cart` | pairs with a cart |
| Purchases preceded by a view, recall of a view | pairs where `first_view < first_transaction` | pairs with a purchase |
| Purchases preceded by a cart, recall of a cart | pairs where `first_cart < first_transaction` | pairs with a purchase |

Use strict comparisons. Precision says how much a signal is worth; recall says how many purchases you'd miss by ignoring it.

## b. `bot_stats`: bot cap

1. Local day: `(pl.col("timestamp") - pl.duration(hours=3)).dt.date()`.
2. Count events per `(user_id, day)`, then each user's maximum daily count.
3. Print quantiles 0.99, 0.999, 0.9999 and the max of that column.
4. For candidate thresholds of 100, 200 and 500 events in a day, print: users flagged, % of all events they account for, transactions they made.

Return the flagged users for the chosen threshold (start with 200). If bots carry a meaningful share of purchases, revisit the threshold.

## c. `windows`: split

Drop flagged users first: `events.join(bots, on="user_id", how="anti")`.

Add a `split` column with `pl.when(...).then(...)`: `train` if `timestamp < VAL_START`, `val` if `< TEST_START`, else `test`.

Print rows, unique users and unique items per split, and rows per split x event type.

## d. `eval_users`: is each target viable?

For each window (val, test) and each target:

- Primary: `event` in `addtocart` or `transaction`.
- Business: `event == "transaction"`.

count users with at least one target event in the window, split into:

- **Returning:** any event of any type before the window start (val: before `VAL_START`; test: before `TEST_START`, since the final model trains on train + val).
- **New:** no events before the window.

Use a semi join against users with history before the window start. Output: a window x target x (returning, new) table.

## e. `seen_share`: already-seen items

For the test window and each target, take distinct `(user, item)` target pairs. Print the share where the user had any event with that item before `TEST_START`.

Optional: the share seen earlier within the same window, before the target event. That's what a real-time "recently viewed" feature captures and a nightly batch model misses (the batch vs. real-time question).

## Run

```bash
cd ~/Documents/julian/recommender-system-container/main
uv run ruff check src/recsys/explore.py
uv run python -m recsys.explore
```

## Checkpoint to paste

1. The five signal-noise numbers.
2. Bot quantiles and the 100 / 200 / 500 threshold table.
3. Rows, users and items per split.
4. The window x target x returning/new table.
5. The already-seen share (plus the optional within-window share).

These fix the bot cap, the windows and the targets. Then step 3: `split.py`, `metrics.py`, bootstrap, leakage test.
