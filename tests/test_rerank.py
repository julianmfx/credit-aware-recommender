"""Credit re-ranking with a fixed fake base model and a flat fake risk model."""

import math
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Self

import numpy as np
import polars as pl

from recsys.recommender import Recommender
from recsys.rerank import SNAPSHOT_SCHEMA, CreditRerank, realized_metrics
from recsys.split import SEGMENT

BASE_ORDER = [1, 2, 3, 4]
USERS = [7, 8]

# fit() only reads the last timestamp of the history (the stand-in cutoff).
HISTORY = pl.DataFrame(
    {"timestamp": [datetime(2015, 8, 20, tzinfo=UTC)]},
    schema={"timestamp": pl.Datetime("ms", "UTC")},
)
# Each item in its own category, all known before the cutoff.
SNAPSHOTS = pl.DataFrame(
    {
        "item_id": BASE_ORDER,
        "timestamp": [datetime(2015, 8, 1, tzinfo=UTC)] * 4,
        "category_id": [101, 102, 103, 104],
    },
    schema=SNAPSHOT_SCHEMA,
)


class Fixed:
    """Fake base model: the same ranked list for every user."""

    name = "fixed"

    def fit(self, history: pl.DataFrame) -> Self:
        return self

    def recommend(self, user_ids: Sequence[int], k: int) -> pl.DataFrame:
        return pl.DataFrame(
            {"user_id": list(user_ids), "items": [BASE_ORDER[:k]] * len(user_ids)},
            schema={"user_id": pl.Int64, "items": pl.List(pl.Int64)},
        )

    def params(self) -> dict[str, object]:
        return {}


class FlatRisk:
    """Fake RiskModel: one credit line and one P(default) for everyone."""

    def __init__(self, line: float, p: float = 0.0) -> None:
        self.line, self.p = line, p

    def credit_line(self, user_ids: np.ndarray) -> np.ndarray:
        return np.full(len(user_ids), self.line, dtype=np.float64)

    def p_default(
        self, user_ids: np.ndarray, item_ids: np.ndarray, prices: np.ndarray
    ) -> np.ndarray:
        return np.full(len(user_ids), self.p, dtype=np.float64)


def items_of(model: CreditRerank, k: int = 4) -> list[list[int]]:
    return model.recommend(USERS, k)["items"].to_list()


def test_weight_zero_without_filter_returns_the_base_lists():
    # A line of 0 would drop everything, so identical lists prove the filter is off.
    model = CreditRerank(Fixed(), SNAPSHOTS, FlatRisk(0.0), use_filter=False)
    assert isinstance(model, Recommender)
    assert items_of(model.fit(HISTORY), k=3) == [[1, 2, 3]] * 2


def test_a_credit_line_of_zero_empties_every_list():
    model = CreditRerank(Fixed(), SNAPSHOTS, FlatRisk(0.0)).fit(HISTORY)
    assert model.recommend(USERS, 4).height == 0  # users left out; evaluate scores 0


def test_filter_drops_items_above_the_line_and_keeps_the_base_order():
    risk = FlatRisk(math.inf)
    model = CreditRerank(Fixed(), SNAPSHOTS, risk).fit(HISTORY)
    looked_up = model.pricing.lookup(BASE_ORDER)
    price = dict(looked_up.select("item_id", "price").iter_rows())
    risk.line = sorted(price.values())[1]  # only the two cheapest items fit
    affordable = [item for item in BASE_ORDER if price[item] <= risk.line]
    assert len(affordable) == 2
    assert items_of(model) == [affordable] * 2


def test_empty_catalog_uses_the_default_price_and_ties_keep_the_base_order():
    # No snapshots: every item costs the default, so profits tie at weight 1.
    model = CreditRerank(Fixed(), risk=FlatRisk(math.inf), weight=1.0).fit(HISTORY)
    assert items_of(model) == [BASE_ORDER] * 2


def test_weight_one_sorts_by_price_times_commission():
    model = CreditRerank(Fixed(), SNAPSHOTS, FlatRisk(math.inf, p=0.0), weight=1.0)
    looked_up = model.fit(HISTORY).pricing.lookup(BASE_ORDER)
    profit = looked_up.select(
        "item_id", (pl.col("price") * pl.col("commission")).alias("profit")
    )
    expected = profit.sort("profit", descending=True)["item_id"].to_list()
    assert items_of(model) == [expected] * 2


def test_realized_metrics_cover_every_segment():
    # Users 1, 2 returning; 3, 4 new. Only user 1's profit differs (4 vs 1).
    def per_user(profits: list[float]) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "user_id": [1, 2, 3, 4],
                "segment": ["returning", "returning", "new", "new"],
                "realized_profit": profits,
            },
            schema={
                "user_id": pl.Int64,
                "segment": SEGMENT,
                "realized_profit": pl.Float64,
            },
        )

    logged = realized_metrics(
        per_user([4.0, 0.0, 2.0, 0.0]),  # credit model
        per_user([1.0, 0.0, 2.0, 0.0]),  # champion
    )
    assert logged["sim_realized_profit_all"] == 1.5  # (4 + 0 + 2 + 0) / 4
    assert logged["sim_realized_profit_returning"] == 2.0  # (4 + 0) / 2
    assert logged["sim_realized_profit_new"] == 1.0  # (2 + 0) / 2
    assert logged["sim_paired_realized_profit_returning"] == 1.5  # (3 + 0) / 2
    # New users' lists did not change: the difference is exactly 0, CI included.
    assert logged["sim_paired_realized_profit_new"] == 0.0
    assert logged["sim_paired_realized_profit_new_lo"] == 0.0
    assert logged["sim_paired_realized_profit_new_hi"] == 0.0
