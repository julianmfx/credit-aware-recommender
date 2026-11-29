"""The interface every recommender implements (steps 4-6).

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
