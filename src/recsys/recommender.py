"""The interface every recommender implements (steps 4-7).

``fit`` sees only a fold's history; ``recommend`` returns one ranked list per
user. One shape for all models lets ``metrics.evaluate`` and the leakage test
treat popularity, item-item and ALS the same way.
"""

from collections.abc import Sequence
from typing import Protocol, Self, runtime_checkable

import polars as pl


@runtime_checkable
class Recommender(Protocol):
    name: str  # short label for results tables and MLflow runs

    def fit(self, history: pl.DataFrame) -> Self:
        """Learn from ``fold.history`` only (events before the cutoff)."""
        ...

    def recommend(self, user_ids: Sequence[int], k: int) -> pl.DataFrame:
        """Return ``user_id`` and ``items`` (up to k distinct item ids, best first).

        One row per requested user. Users the model knows nothing about still
        get a row (e.g. a popularity fallback) or are left out; ``evaluate``
        scores a missing user as 0 either way.
        """
        ...

    def params(self) -> dict[str, object]:
        """Settings to log in MLflow, keyed ``<name>.<argument>``.

        Example: ``{"popularity_last_3_days.lookback_days": 3}``. A model with
        no settings returns ``{}``.
        """
        ...


class WithFallback:
    """Fill each user's list from ``primary``, then top it up from ``fallback``.

    Fallback items already in the list are skipped. Users the primary model
    leaves out get the fallback list alone. Reused in later steps: item-item
    and ALS with a popularity fill, and the API's popularity fallback.
    """

    def __init__(self, primary: Recommender, fallback: Recommender) -> None:
        self.primary = primary
        self.fallback = fallback
        self.name = f"{primary.name}+{fallback.name}"

    def fit(self, history: pl.DataFrame) -> Self:
        self.primary.fit(history)
        self.fallback.fit(history)
        return self

    def params(self) -> dict[str, object]:
        # Keys already carry each part's name, so the two dicts never collide.
        return self.primary.params() | self.fallback.params()

    def recommend(self, user_ids: Sequence[int], k: int) -> pl.DataFrame:
        user_ids = list(user_ids)
        primary = self.primary.recommend(user_ids, k)
        # 2k: at most k primary items can collide with fallback items, so
        # 2k fallback items always leave at least k distinct ones.
        fallback = self.fallback.recommend(user_ids, 2 * k)
        first = dict(zip(primary["user_id"], primary["items"].to_list(), strict=True))
        backup = dict(
            zip(fallback["user_id"], fallback["items"].to_list(), strict=True)
        )
        # dict.fromkeys keeps the first occurrence of each item, in order.
        merged = [
            list(dict.fromkeys(first.get(user, []) + backup.get(user, [])))[:k]
            for user in user_ids
        ]
        return pl.DataFrame(
            {"user_id": user_ids, "items": merged},
            schema={"user_id": pl.Int64, "items": pl.List(pl.Int64)},
        )
