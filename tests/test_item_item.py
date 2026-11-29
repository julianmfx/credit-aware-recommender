"""Item-item cosine on a hand-checked example.

| user | items   |      users per item: A 4 (Ana, Ben, Dani, Eve)
|------|---------|                      B 2 (Ana, Ben)
| Ana  | A, B    |                      C 2 (Ben, Caro)
| Ben  | A, B, C |                      D 2 (Caro, Eve)
| Caro | C, D    |                      E 1 (Finn)
| Dani | A       |
| Eve  | A, D    |
| Finn | E       |

cos = users who touched both / sqrt(users of i * users of j):

    A-B 2/sqrt(8) = 0.707   A-C 1/sqrt(8) = 0.354   A-D 1/sqrt(8) = 0.354
    B-C 1/sqrt(4) = 0.500   C-D 1/sqrt(4) = 0.500   B-D 0
    E has no shared users: 0 with every item.
"""

import polars as pl
import pytest

from recsys.item_item import ItemItem
from recsys.recommender import Recommender

ANA, BEN, CARO, DANI, EVE, FINN = 1, 2, 3, 4, 5, 6
A, B, C, D, E = 10, 11, 12, 13, 14
UNKNOWN_USER = 999

HISTORY = {
    ANA: [A, B],
    BEN: [A, B, C],
    CARO: [C, D],
    DANI: [A],
    EVE: [A, D],
    FINN: [E],
}


@pytest.fixture
def model() -> ItemItem:
    history = pl.DataFrame(
        [(user, item) for user, items in HISTORY.items() for item in items],
        schema={"user_id": pl.Int64, "item_id": pl.Int64},
        orient="row",
    )
    return ItemItem().fit(history)


def recommended(model: ItemItem, user: int, k: int = 10) -> list[int]:
    return model.recommend([user], k)["items"].to_list()[0]


def test_follows_the_interface():
    assert isinstance(ItemItem(), Recommender)


def test_one_history_item_ranks_its_neighbours(model):
    # Dani has A: B 0.707, C 0.354, D 0.354 (tie -> smaller id first).
    # A itself is not returned: its only vote came from A (self-similarity).
    assert recommended(model, DANI) == [B, C, D]


def test_every_history_item_votes(model):
    # Eve has A and D:
    #   C = A-C + D-C = 0.354 + 0.500 = 0.854
    #   B = A-B + D-B = 0.707 + 0     = 0.707
    #   A = D-A = 0.354, D = A-D = 0.354 (tie -> smaller id first)
    # D's vote lifts C above B, which Dani (A only) ranks first.
    assert recommended(model, EVE) == [C, B, A, D]
    assert recommended(model, EVE, k=2) == [C, B]


def test_items_with_no_neighbours_are_never_recommended(model):
    # Finn's only item E shares no user with any other item: nothing to vote
    # for, so Finn gets an empty list (WithFallback fills it).
    assert recommended(model, FINN) == []
    others = model.recommend([ANA, BEN, CARO, DANI, EVE], 10)
    assert E not in others["items"].explode().to_list()


def test_unknown_users_are_left_out(model):
    recs = model.recommend([DANI, UNKNOWN_USER], 10)
    assert recs["user_id"].to_list() == [DANI]
    assert model.recommend([UNKNOWN_USER], 10).height == 0
