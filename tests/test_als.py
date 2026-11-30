"""ALS on tiny hand-built histories.

Confidence stored per user-item pair = 1 + sum of event weights
(view 1, add-to-cart ``addtocart_weight``, purchase 30).
"""

import polars as pl

from recsys.als import ALS
from recsys.data import EVENT_TYPE
from recsys.recommender import Recommender

A, B, C, D = 10, 11, 12, 13
UNKNOWN_USER = 999


def history(rows: list[tuple[int, int, str]]) -> pl.DataFrame:
    """Rows of (user_id, item_id, event) -> the columns ALS reads."""
    frame = pl.DataFrame(
        rows, schema={"user_id": pl.Int64, "item_id": pl.Int64, "event": pl.String},
        orient="row",
    )
    return frame.with_columns(pl.col("event").cast(EVENT_TYPE))


def confidence(model: ALS, user: int, item: int) -> float:
    column = int((model.item_ids == item).nonzero()[0][0])
    return float(model.user_items[model.user_row[user], column])


def test_follows_the_interface():
    assert isinstance(ALS(), Recommender)


def test_event_weights_are_summed_per_pair():
    events = history(
        [
            (1, A, "view"),
            (1, A, "view"),
            (1, A, "addtocart"),
            (2, B, "view"),
        ]
    )
    # 1 + (1 + 1 + 30) = 33; a single view: 1 + 1 = 2.
    model = ALS(factors=2).fit(events)
    assert confidence(model, 1, A) == 33
    assert confidence(model, 2, B) == 2
    # The add-to-cart weight is the tuned argument: 1 + (1 + 1 + 5) = 8.
    assert confidence(ALS(addtocart_weight=5, factors=2).fit(events), 1, A) == 8


def test_user_gets_items_shared_by_similar_users():
    # Users 1-5 touch A and B; users 6-10 touch C and D; user 11 only A.
    rows = [(user, item, "view") for user in range(1, 6) for item in (A, B)]
    rows += [(user, item, "view") for user in range(6, 11) for item in (C, D)]
    rows.append((11, A, "view"))
    model = ALS(factors=2).fit(history(rows))

    ranked = model.recommend([11], 4)["items"].to_list()[0]
    # B comes from users like user 11; C and D come from the other group.
    assert ranked.index(B) < ranked.index(C)
    assert ranked.index(B) < ranked.index(D)


def test_unknown_users_are_left_out():
    model = ALS(factors=2).fit(history([(1, A, "view"), (2, B, "view")]))
    assert model.recommend([1, UNKNOWN_USER], 2)["user_id"].to_list() == [1]
    assert model.recommend([UNKNOWN_USER], 2).height == 0
