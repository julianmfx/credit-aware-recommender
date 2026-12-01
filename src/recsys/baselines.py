"""Non-personalized and history-based baselines (step 4) and the val comparison.

``main()`` scores the baselines and every later model on the val fold. The
bar is recently viewed with a 3-day popularity fill; each new model is
compared with it by a paired bootstrap.

Run: uv run python -m recsys.baselines   (val-fold scores; never the test fold)
"""

from collections.abc import Sequence
from datetime import timedelta
from typing import Self

import numpy as np
import polars as pl

from recsys.als import ALS
from recsys.data import EVENTS_PARQUET
from recsys.item_item import ItemItem
from recsys.metrics import (
    METRICS,
    K,
    bootstrap_ci,
    evaluate,
    paired_bootstrap,
    summarize,
)
from recsys.recommender import Recommender, WithFallback
from recsys.split import TARGETS, drop_bots, folds, ground_truth, heavy_buyers


class Popularity:
    """Every user gets the same items: those the most distinct users touched.

    Counts distinct users per item, not events, so one user viewing an item
    many times counts once. Ties go to the smaller item_id (a convention that
    keeps results identical on every run).

    ``lookback_days``: count only the last N days of history (recent
    popularity). None counts all of it. The last day is the latest event in
    the history, so the model never needs to be told the cutoff.
    """

    def __init__(self, lookback_days: int | None = None) -> None:
        self.lookback_days = lookback_days
        self.name = (
            "popularity"
            if lookback_days is None
            else f"popularity_last_{lookback_days}_days"
        )

    def params(self) -> dict[str, object]:
        return {f"{self.name}.lookback_days": self.lookback_days}

    def fit(self, history: pl.DataFrame) -> Self:
        if self.lookback_days is not None:
            start = history["timestamp"].max() - timedelta(days=self.lookback_days)
            history = history.filter(pl.col("timestamp") >= start)
        self.ranking: list[int] = (
            history.group_by("item_id")
            .agg(pl.col("user_id").n_unique().alias("users"))
            .sort(["users", "item_id"], descending=[True, False])["item_id"]
            .to_list()
        )
        return self

    def recommend(self, user_ids: Sequence[int], k: int) -> pl.DataFrame:
        top_k = self.ranking[:k]
        return pl.DataFrame(
            {"user_id": list(user_ids), "items": [top_k] * len(user_ids)},
            schema={"user_id": pl.Int64, "items": pl.List(pl.Int64)},
        )


class RecentlyViewed:
    """Each user gets back their own history items, most recently touched first.

    Uses every event type: a cart or a purchase also means the user saw the
    item. Two items touched at the same moment go smaller item_id first.
    Users with no history are left out; ``evaluate`` scores them 0.

    Lookup (step 10, for serving speed; same lists as the step-4 join): the
    lists are sorted by user_id, so a binary search finds a user's row
    instead of joining against every user. Example: ids [3, 8, 15];
    user 15 -> position 2, ids[2] == 15 -> row 2; user 9 -> position 2,
    ids[2] is 15, not 9 -> left out.
    """

    name = "recently_viewed"

    def params(self) -> dict[str, object]:
        return {}  # no settings

    def fit(self, history: pl.DataFrame) -> Self:
        self.lists = (
            history.group_by("user_id", "item_id")
            .agg(pl.col("timestamp").max().alias("last_seen"))
            .sort(["user_id", "last_seen", "item_id"], descending=[False, True, False])
            .group_by("user_id", maintain_order=True)
            .agg(pl.col("item_id").alias("items"))
            .sort("user_id")  # already in this order; explicit for the search
        )
        self._user_ids = self.lists["user_id"].to_numpy()
        return self

    def recommend(self, user_ids: Sequence[int], k: int) -> pl.DataFrame:
        requested = np.asarray(list(user_ids), dtype=np.int64)
        if requested.size == 0 or self._user_ids.size == 0:
            return pl.DataFrame(
                schema={"user_id": pl.Int64, "items": pl.List(pl.Int64)}
            )
        positions = np.searchsorted(self._user_ids, requested)
        positions = np.minimum(positions, self._user_ids.size - 1)  # past the end
        found = self._user_ids[positions] == requested
        # Rows in the requested order; unknown users are left out.
        return self.lists.select(
            pl.col("user_id").gather(positions[found]),
            pl.col("items").gather(positions[found]).list.head(k),
        )


def baselines() -> list[Recommender]:
    """Step-4 baselines: shown in tables for context."""
    return [Popularity(lookback_days=3), Popularity(), RecentlyViewed()]


def bar() -> Recommender:
    """The bar from step 4 (the step-7 champion); every new model is paired against it."""
    return WithFallback(RecentlyViewed(), Popularity(lookback_days=3))


def challengers() -> list[Recommender]:
    """Steps 5 and 6, each in two shapes."""
    return [
        # Step 5 as decided: neighbours first, popularity fills the rest.
        WithFallback(ItemItem(), Popularity(lookback_days=3)),
        # Recently viewed first, neighbours fill its empty slots, then popularity.
        WithFallback(
            WithFallback(RecentlyViewed(), ItemItem()), Popularity(lookback_days=3)
        ),
        # Step 6, add-to-cart weight 30 (tuned in recsys.als): same two shapes.
        WithFallback(ALS(), Popularity(lookback_days=3)),
        WithFallback(
            WithFallback(RecentlyViewed(), ALS()), Popularity(lookback_days=3)
        ),
    ]


def _table(scored: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """One summarize() block per model, stacked, with a model column."""
    return pl.concat(
        summarize(per_user).select(pl.lit(name).alias("model"), pl.all())
        for name, per_user in scored.items()
    )


def _heavy_buyer_check(
    scored: dict[str, pl.DataFrame], flagged: pl.DataFrame
) -> pl.DataFrame:
    """Returning users' scores with and without heavy buyers, one row per metric.

    Only returning users can be flagged (the flag uses history), so the new
    segment never changes and only returning users are compared.

    with / ci_lo / ci_hi: mean and 95% CI on all returning users.
    without: mean after removing heavy buyers. change: without - with.
    heavy_buyers: mean of the removed users alone (why the mean moved).
    within_ci: the without value falls inside the with CI (our decision rule).
    """
    rows = []
    for name, per_user in scored.items():
        returning = per_user.filter(pl.col("segment") == "returning")
        heavy = returning.join(flagged, on="user_id", how="semi")
        rest = returning.join(flagged, on="user_id", how="anti")
        for metric in METRICS:
            mean, lo, hi = bootstrap_ci(returning[metric].to_numpy())
            without = rest[metric].mean()
            rows.append(
                {
                    "model": name,
                    "metric": metric,
                    "with": mean,
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "without": without,
                    "change": without - mean,
                    "heavy_buyers": heavy[metric].mean(),
                    "within_ci": lo <= without <= hi,
                }
            )
    return pl.DataFrame(rows)


def main() -> None:
    pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=3)

    events = drop_bots(pl.read_parquet(EVENTS_PARQUET))
    val, _ = folds(events)  # the test fold is never used while developing

    # Baselines are shown for context, not paired; challengers are paired with the bar.
    the_bar, new_models = bar(), challengers()
    models = [*baselines(), the_bar, *new_models]

    # Robustness check: flagged on history only, so every flagged user is returning.
    flagged = heavy_buyers(val.history)

    print(f"Val fold: fit on {val.history.height:,} history events")
    print(f"Heavy buyers flagged in val history: {flagged.height}")
    for model in models:
        model.fit(val.history)
        if isinstance(model, Popularity):
            print(f"   {model.name:<26} top {K}: {model.ranking[:K]}")

    for target in TARGETS:
        truth = ground_truth(val, target)
        users = truth["user_id"].to_list()
        scored = {m.name: evaluate(m.recommend(users, K), truth) for m in models}

        print(f"\n{target} target: recall@{K} and ndcg@{K}, 95% CIs")
        print(_table(scored))

        print(f"Paired difference, model - {the_bar.name}")
        for challenger in new_models:
            for segment in ("all", "returning"):
                a, b = scored[challenger.name], scored[the_bar.name]
                if segment != "all":
                    a = a.filter(pl.col("segment") == segment)
                    b = b.filter(pl.col("segment") == segment)
                for metric in METRICS:
                    mean, lo, hi = paired_bootstrap(a, b, metric)
                    print(
                        f"   {challenger.name:<50} {segment:<10} {metric:<6}"
                        f" {mean:+.3f}  [{lo:+.3f}, {hi:+.3f}]"
                    )

        # Same scores, heavy buyers removed from grading. No refit: popularity
        # counts each user once, so ~100 of 1.15M users barely change it.
        # Item-item is not refit either: their co-occurrences stay in the
        # neighbours, so this checks grading only, not training.
        returning = truth.filter(pl.col("segment") == "returning")
        heavy_count = returning.join(flagged, on="user_id", how="semi").height
        print(
            f"Heavy-buyer check, returning users: {returning.height} with,"
            f" {returning.height - heavy_count} without"
            f" ({heavy_count} heavy buyers removed)"
        )
        check = _heavy_buyer_check(scored, flagged)
        print(check)
        if check["within_ci"].all():
            print("Verdict: robust. Every 'without' value is inside the 95% CI.")
        else:
            print("Verdict: NOT robust. Some 'without' values leave the 95% CI.")


if __name__ == "__main__":
    main()
