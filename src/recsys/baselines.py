"""Non-personalized and history-based baselines (step 4).

Every later model must beat these on the val fold.
"""

from collections.abc import Sequence
from typing import Self

import polars as pl


class Popularity:
    """Every user gets the same items: those the most distinct users touched.

    Counts distinct users per item, not events, so one user viewing an item
    many times counts once. Ties go to the smaller item_id (a convention that
    keeps results identical on every run).
    """

    name = "popularity"

    def fit(self, history: pl.DataFrame) -> Self:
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
