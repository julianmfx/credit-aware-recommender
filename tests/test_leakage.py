"""Leakage test: no model may recommend an item that exists only in the future.

The canary item (see conftest) appears only in the test window, where it is the
most popular item. A model fit on ``fold.history`` cannot know it exists, so
if it is ever recommended, the model saw events after the cutoff.
"""

from collections.abc import Sequence
from typing import Self

import polars as pl
import pytest

from recsys.recommender import Recommender
from recsys.split import Fold, drop_bots, folds


class MostPopularStub:
    """Minimal stand-in until step 4: every user gets the items with most users."""

    name = "most_popular_stub"

    def fit(self, history: pl.DataFrame) -> Self:
        self.ranking = (
            history.group_by("item_id")
            .agg(pl.col("user_id").n_unique().alias("users"))
            .sort(["users", "item_id"], descending=[True, False])["item_id"]
            .to_list()
        )
        return self

    def recommend(self, user_ids: Sequence[int], k: int) -> pl.DataFrame:
        return pl.DataFrame(
            {"user_id": list(user_ids), "items": [self.ranking[:k]] * len(user_ids)},
            schema={"user_id": pl.Int64, "items": pl.List(pl.Int64)},
        )


# Step 4 onward: add each real model class here (popularity, item-item, ALS).
MODELS = [MostPopularStub]


def recommended_items(model: Recommender, fold: Fold, k: int = 10) -> set[int]:
    users = fold.window["user_id"].unique().to_list()
    return set(model.recommend(users, k)["items"].explode().drop_nulls().to_list())


@pytest.mark.parametrize("model_class", MODELS)
def test_models_follow_the_interface(model_class):
    assert isinstance(model_class(), Recommender)


@pytest.mark.parametrize("model_class", MODELS)
def test_model_never_recommends_an_item_from_the_future(
    model_class, canary_events, canary_item
):
    _, test = folds(drop_bots(canary_events))
    assert canary_item not in test.history["item_id"].to_list()  # fixture sanity
    model = model_class().fit(test.history)
    assert canary_item not in recommended_items(model, test)


def test_a_leaky_model_is_caught(canary_events, canary_item):
    """Negative control: fitting on history + window must surface the canary.

    If this ever fails, the canary no longer detects leakage and the test
    above proves nothing.
    """
    _, test = folds(drop_bots(canary_events))
    leaky = MostPopularStub().fit(pl.concat([test.history, test.window]))
    assert canary_item in recommended_items(leaky, test)
