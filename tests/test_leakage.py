"""Leakage test: no model may recommend an item that exists only in the future.

The canary item (see conftest) appears only in the test window, where it is the
most popular item. A model fit on ``fold.history`` cannot know it exists, so
if it is ever recommended, the model saw events after the cutoff.
"""

import polars as pl
import pytest

from recsys.als import ALS
from recsys.baselines import Popularity, RecentlyViewed
from recsys.item_item import ItemItem
from recsys.recommender import Recommender, WithFallback
from recsys.rerank import CreditRerank
from recsys.split import Fold, drop_bots, folds

# One zero-argument factory per model scored in baselines.main().
MODELS = [
    pytest.param(Popularity, id="popularity"),
    pytest.param(lambda: Popularity(lookback_days=3), id="popularity_last_3_days"),
    pytest.param(RecentlyViewed, id="recently_viewed"),
    pytest.param(
        lambda: WithFallback(RecentlyViewed(), Popularity(lookback_days=3)),
        id="recently_viewed+popularity_last_3_days",
    ),
    pytest.param(
        lambda: WithFallback(ItemItem(), Popularity(lookback_days=3)),
        id="item_item+popularity_last_3_days",
    ),
    pytest.param(
        lambda: WithFallback(
            WithFallback(RecentlyViewed(), ItemItem()), Popularity(lookback_days=3)
        ),
        id="recently_viewed+item_item+popularity_last_3_days",
    ),
    pytest.param(
        lambda: WithFallback(ALS(), Popularity(lookback_days=3)),
        id="als_cart_30+popularity_last_3_days",
    ),
    pytest.param(
        lambda: WithFallback(
            WithFallback(RecentlyViewed(), ALS()), Popularity(lookback_days=3)
        ),
        id="recently_viewed+als_cart_30+popularity_last_3_days",
    ),
    # Step 8: credit re-rank on the champion (empty catalog: default prices).
    pytest.param(
        lambda: CreditRerank(
            WithFallback(RecentlyViewed(), Popularity(lookback_days=3)), weight=0.5
        ),
        id="recently_viewed+popularity_last_3_days+credit_w0.5",
    ),
]


def recommended_items(model: Recommender, fold: Fold, k: int = 10) -> set[int]:
    users = fold.window["user_id"].unique().to_list()
    return set(model.recommend(users, k)["items"].explode().drop_nulls().to_list())


@pytest.mark.parametrize("make_model", MODELS)
def test_models_follow_the_interface(make_model):
    assert isinstance(make_model(), Recommender)


@pytest.mark.parametrize("make_model", MODELS)
def test_model_never_recommends_an_item_from_the_future(
    make_model, canary_events, canary_item
):
    _, test = folds(drop_bots(canary_events))
    assert canary_item not in test.history["item_id"].to_list()  # fixture sanity
    model = make_model().fit(test.history)
    assert canary_item not in recommended_items(model, test)


def test_a_leaky_model_is_caught(canary_events, canary_item):
    """Negative control: fitting on history + window must surface the canary.

    If this ever fails, the canary no longer detects leakage and the test
    above proves nothing.
    """
    _, test = folds(drop_bots(canary_events))
    leaky = Popularity().fit(pl.concat([test.history, test.window]))
    assert canary_item in recommended_items(leaky, test)
