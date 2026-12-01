"""SIMULATED credit stub for the re-ranking stage (step 8b).

Everything in this module is SIMULATED: RetailRocket has no prices we can
read, no allies (merchants), no credit lines and no defaults, and the client's
real values are not public. The numbers only make the re-ranking mechanics
concrete. They never enter training features or the main results table.

Two pieces:

- ``Pricing``: each category gets a price (lognormal, median 60), one of 20
  allies, and that ally's commission (0.05 to 0.25). Items with no category
  before the cutoff get the median price and the median commission.
- ``StubRisk`` (a ``RiskModel``): each user gets a credit tier; the tier sets
  the credit line and a base risk, and P(default) grows with the share of the
  line an item uses:

      P(default) = base x (1 + price / line), capped at 1

Example: user with u = 0.55 -> tier 2 (0.40 <= u < 0.70) -> line 150, base
0.07. Item price 80: P(default) = 0.07 x (1 + 80/150) = 0.107. With
commission 0.10, expected profit = 80 x (0.10 - 0.107) = -0.56: affordable,
but the risk eats the commission.

Every value comes from a hash of the id (``_uniform``), so it is identical
in every run and in any order, and needs no file.

Run: uv run python -m recsys.risk   (SIMULATED summary on the val fold)
"""

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np
import polars as pl
from scipy.special import ndtri

from recsys.catalog import CATEGORIES_PARQUET, categories_at
from recsys.data import EVENTS_PARQUET
from recsys.split import drop_bots, folds, ground_truth

SEED = 42

# Pricing (SIMULATED)
MEDIAN_PRICE = 60.0
PRICE_SIGMA = 1.0  # log-scale spread: p10 ~ 17, p90 ~ 216
ALLIES = 20
COMMISSION_MIN, COMMISSION_MAX = 0.05, 0.25

# Credit tiers (SIMULATED), tier 1 = riskiest, smallest line
TIER_WEIGHTS = (0.40, 0.30, 0.20, 0.10)
CREDIT_LINES = (50.0, 150.0, 400.0, 1000.0)
BASE_RISK = (0.12, 0.07, 0.04, 0.02)

# One salt per drawn quantity, so the same id gives independent draws.
SALT_TIER, SALT_PRICE, SALT_ALLY, SALT_COMMISSION = 1, 2, 3, 4

_TO_UNIT = 2.0**-53  # top 53 bits of a uint64 -> [0, 1)


def _mix(z: np.ndarray) -> np.ndarray:
    """splitmix64 finalizer: scrambles every bit of a uint64 (wraps on overflow)."""
    z = z ^ (z >> np.uint64(30))
    z = z * np.uint64(0xBF58476D1CE4E5B9)
    z = z ^ (z >> np.uint64(27))
    z = z * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def _uniform(
    ids: Sequence[int] | np.ndarray, salt: int, seed: int = SEED
) -> np.ndarray:
    """A number in [0, 1) per id; depends only on (id, salt, seed), never on order."""
    with np.errstate(over="ignore"):
        key = _mix(np.array([seed * 1_000_003 + salt], dtype=np.uint64))
        z = _mix(np.asarray(ids, dtype=np.int64).astype(np.uint64) + key)
    return (z >> np.uint64(11)).astype(np.float64) * _TO_UNIT


class Pricing:
    """SIMULATED price and commission per item, set by the item's category.

    ``categories``: ``item_id, category_id`` (output of ``catalog.categories_at``).
    """

    def __init__(self, categories: pl.DataFrame, seed: int = SEED) -> None:
        category_ids = categories["category_id"].unique().sort().to_numpy()
        # Clip so ndtri never sees exactly 0 (-> price 0) or 1 (-> infinity).
        u_price = np.clip(_uniform(category_ids, SALT_PRICE, seed), 1e-12, 1 - 1e-12)
        u_ally = _uniform(category_ids, SALT_ALLY, seed)
        allies = np.floor(u_ally * ALLIES).astype(np.int64)
        commission = COMMISSION_MIN + (COMMISSION_MAX - COMMISSION_MIN) * _uniform(
            allies, SALT_COMMISSION, seed
        )
        self.by_category = pl.DataFrame(
            {
                "category_id": category_ids,
                "ally": allies,
                "price": MEDIAN_PRICE * np.exp(PRICE_SIGMA * ndtri(u_price)),
                "commission": commission,
            },
            schema={
                "category_id": pl.Int64,
                "ally": pl.Int64,
                "price": pl.Float64,
                "commission": pl.Float64,
            },
        )
        self.items = categories.select("item_id", "category_id").join(
            self.by_category, on="category_id"
        )
        # Defaults for items with no category; an empty catalog falls back to
        # the distribution's centre, so the stub still works (e.g. in tests).
        if self.by_category.is_empty():
            self.default_price = MEDIAN_PRICE
            self.default_commission = (COMMISSION_MIN + COMMISSION_MAX) / 2
        else:
            self.default_price = float(self.by_category["price"].median())
            self.default_commission = float(self.by_category["commission"].median())
        # Sorted arrays for lookup (one row per item, as categories_at returns).
        ordered = self.items.sort("item_id")
        self._item_ids = ordered["item_id"].to_numpy()
        self._prices = ordered["price"].to_numpy()
        self._commissions = ordered["commission"].to_numpy()

    def lookup(self, item_ids: Sequence[int]) -> pl.DataFrame:
        """``item_id, price, commission``, in the order given.

        Unknown items get the default price and commission. A binary search
        over the sorted item ids (step 10, for serving speed) replaces the
        step-8 join against every priced item; the values are the same.
        """
        requested = np.asarray(list(item_ids), dtype=np.int64)
        price = np.full(requested.size, self.default_price, dtype=np.float64)
        commission = np.full(requested.size, self.default_commission, dtype=np.float64)
        if requested.size and self._item_ids.size:
            positions = np.searchsorted(self._item_ids, requested)
            positions = np.minimum(positions, self._item_ids.size - 1)  # past the end
            found = self._item_ids[positions] == requested
            price[found] = self._prices[positions[found]]
            commission[found] = self._commissions[positions[found]]
        return pl.DataFrame(
            {"item_id": requested, "price": price, "commission": commission},
            schema={"item_id": pl.Int64, "price": pl.Float64, "commission": pl.Float64},
        )


@runtime_checkable
class RiskModel(Protocol):
    """Where the credit team's model plugs in. Arrays are aligned pair by pair."""

    def credit_line(self, user_ids: np.ndarray) -> np.ndarray:
        """Maximum financed price per user."""
        ...

    def p_default(
        self, user_ids: np.ndarray, item_ids: np.ndarray, prices: np.ndarray
    ) -> np.ndarray:
        """Probability the user defaults if they finance this item at this price."""
        ...


class StubRisk:
    """SIMULATED risk: tier from a hash of user_id; risk grows with line usage."""

    def __init__(self, seed: int = SEED) -> None:
        self.seed = seed
        self._edges = np.cumsum(TIER_WEIGHTS)[:-1]  # 0.40, 0.70, 0.90
        self._lines = np.array(CREDIT_LINES)
        self._base = np.array(BASE_RISK)

    def tier(self, user_ids: np.ndarray) -> np.ndarray:
        """1 to 4; u in [0, 0.40) -> 1, [0.40, 0.70) -> 2, [0.70, 0.90) -> 3, else 4."""
        u = _uniform(user_ids, SALT_TIER, self.seed)
        return np.searchsorted(self._edges, u, side="right") + 1

    def credit_line(self, user_ids: np.ndarray) -> np.ndarray:
        return self._lines[self.tier(user_ids) - 1]

    def p_default(
        self, user_ids: np.ndarray, item_ids: np.ndarray, prices: np.ndarray
    ) -> np.ndarray:
        # item_ids is unused by the stub; a real model could use the category.
        index = self.tier(user_ids) - 1
        usage = np.asarray(prices, dtype=np.float64) / self._lines[index]
        return np.minimum(self._base[index] * (1 + usage), 1.0)


def main() -> None:
    print("SIMULATED credit stub: illustrative numbers, not client data\n")
    events = drop_bots(pl.read_parquet(EVENTS_PARQUET))
    val, _ = folds(events)
    known = categories_at(pl.read_parquet(CATEGORIES_PARQUET), val.cutoff)
    pricing = Pricing(known)

    prices = pricing.by_category["price"]
    commissions = pricing.by_category["commission"]
    print(f"Categories priced: {pricing.by_category.height:,}")
    print(
        f"   price      median {prices.median():.1f}"
        f"  p10 {prices.quantile(0.10):.1f}  p90 {prices.quantile(0.90):.1f}"
        "   (expected ~60, ~17, ~216)"
    )
    print(
        f"   commission min {commissions.min():.3f}  max {commissions.max():.3f}"
        f"  median {commissions.median():.3f}   (expected inside [0.05, 0.25])"
    )
    print(f"   allies used: {pricing.by_category['ally'].n_unique()} of {ALLIES}")

    history_items = val.history.select("item_id").unique()
    on_default = history_items.join(pricing.items, on="item_id", how="anti").height
    print(
        f"Val-history items on the default price: {on_default:,} of"
        f" {history_items.height:,} ({on_default / history_items.height:.1%})"
        "   (expected 20.9%)"
    )

    users = ground_truth(val, "primary")["user_id"].to_numpy()
    risk = StubRisk()
    tiers = risk.tier(users)
    print(
        f"\nTiers of the {users.size:,} primary-target val users"
        " (expected ~40/30/20/10%):"
    )
    for tier, (line, base) in enumerate(zip(CREDIT_LINES, BASE_RISK, strict=True), 1):
        share = float((tiers == tier).mean())
        print(f"   tier {tier}: {share:5.1%}  line {line:>6.0f}  base risk {base:.2f}")


if __name__ == "__main__":
    main()
