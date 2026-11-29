"""Non-personalized and history-based baselines (step 4).

Every later model must beat these on the val fold.

Run: uv run python -m recsys.baselines   (val-fold scores; never the test fold)
"""

from collections.abc import Sequence
from datetime import timedelta
from typing import Self

import polars as pl

from recsys.data import EVENTS_PARQUET
from recsys.metrics import METRICS, K, evaluate, paired_bootstrap, summarize
from recsys.split import TARGETS, drop_bots, folds, ground_truth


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


def main() -> None:
    pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=3)

    events = drop_bots(pl.read_parquet(EVENTS_PARQUET))
    val, _ = folds(events)  # the test fold is never used while developing

    reference = Popularity()
    challengers = [Popularity(lookback_days=days) for days in (3, 7, 14, 21)]
    models = [reference, *challengers]

    print(f"Val fold: fit on {val.history.height:,} history events")
    for model in models:
        model.fit(val.history)
        print(f"   {model.name:<26} top {K}: {model.ranking[:K]}")

    for target in TARGETS:
        truth = ground_truth(val, target)
        users = truth["user_id"].to_list()
        scored = {m.name: evaluate(m.recommend(users, K), truth) for m in models}

        print(f"\n{target} target: recall@{K} and ndcg@{K}, 95% CIs")
        print(
            pl.concat(
                summarize(per_user).select(pl.lit(name).alias("model"), pl.all())
                for name, per_user in scored.items()
            )
        )

        print(f"Paired difference, model - {reference.name} (all users)")
        for challenger in challengers:
            for metric in METRICS:
                mean, lo, hi = paired_bootstrap(
                    scored[challenger.name], scored[reference.name], metric
                )
                print(
                    f"   {challenger.name:<26} {metric:<6}"
                    f" {mean:+.3f}  [{lo:+.3f}, {hi:+.3f}]"
                )


if __name__ == "__main__":
    main()
