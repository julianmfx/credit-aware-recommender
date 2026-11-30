"""The SIMULATED credit stub: deterministic, right proportions, right formula."""

import numpy as np
import polars as pl

from recsys.risk import (
    BASE_RISK,
    COMMISSION_MAX,
    COMMISSION_MIN,
    CREDIT_LINES,
    TIER_WEIGHTS,
    Pricing,
    RiskModel,
    StubRisk,
)


def categories(pairs: list[tuple[int, int]]) -> pl.DataFrame:
    """Rows of (item_id, category_id), same dtypes as ``categories_at``."""
    return pl.DataFrame(
        pairs, schema={"item_id": pl.Int64, "category_id": pl.Int64}, orient="row"
    )


def test_tier_does_not_depend_on_order():
    risk = StubRisk()
    assert isinstance(risk, RiskModel)
    ids = np.arange(10_000, 10_100)
    assert (risk.tier(ids) == risk.tier(ids[::-1])[::-1]).all()


def test_tier_shares_match_the_weights():
    tiers = StubRisk().tier(np.arange(100_000))
    for tier, weight in enumerate(TIER_WEIGHTS, 1):
        assert abs((tiers == tier).mean() - weight) < 0.01


def test_p_default_follows_the_formula_and_is_capped():
    risk = StubRisk()
    users = np.arange(1_000)
    index = risk.tier(users) - 1
    lines, base = np.array(CREDIT_LINES)[index], np.array(BASE_RISK)[index]

    prices = np.full(users.size, 80.0)
    expected = base * (1 + 80.0 / lines)  # tier 2: 0.07 x (1 + 80/150) = 0.107
    assert np.allclose(risk.p_default(users, users, prices), expected)

    huge = np.full(users.size, 1e6)  # far above every line
    assert (risk.p_default(users, users, huge) == 1.0).all()


def test_unknown_item_gets_the_median_price_and_commission():
    pricing = Pricing(categories([(1, 10), (2, 20), (3, 30)]))
    looked_up = pricing.lookup([99, 1])
    assert looked_up["item_id"].to_list() == [99, 1]  # order kept
    assert looked_up["price"][0] == pricing.by_category["price"].median()
    assert looked_up["commission"][0] == pricing.by_category["commission"].median()


def test_commissions_in_range_and_one_price_per_category():
    pricing = Pricing(categories([(item, item % 500) for item in range(2_000)]))
    commission = pricing.by_category["commission"]
    assert commission.min() >= COMMISSION_MIN
    assert commission.max() <= COMMISSION_MAX
    per_category = pricing.items.group_by("category_id").agg(
        pl.col("price").n_unique()
    )
    assert (per_category["price"] == 1).all()
