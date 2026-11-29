"""Bot rule, fold boundaries and ground truth, on the conftest fixture."""

from datetime import UTC, datetime

import polars as pl
import pytest

from recsys.split import cold_item_share, drop_bots, folds, ground_truth, heavy_buyers


def as_dict(truth: pl.DataFrame) -> dict[int, tuple[list[int], str]]:
    return {r["user_id"]: (r["relevant"], r["segment"]) for r in truth.to_dicts()}


def test_drop_bots_removes_the_bot_and_keeps_the_heavy_buyer(events):
    kept = set(drop_bots(events)["user_id"].to_list())
    assert 3 not in kept  # 100 views in a day, never bought
    assert 4 in kept  # 100 events in a day, but bought
    assert {1, 2, 5, 6} <= kept


def test_heavy_buyers_flags_only_users_who_bought_in_a_busy_day(events):
    val, _ = folds(drop_bots(events))
    assert heavy_buyers(val.history)["user_id"].to_list() == [4]


def test_heavy_buyers_ignores_a_busy_day_outside_the_history_passed_in(events):
    val, _ = folds(drop_bots(events))
    before_the_busy_day = datetime(2015, 8, 11, tzinfo=UTC)  # user 4 bursts that day
    history = val.history.filter(pl.col("timestamp") < before_the_busy_day)
    assert heavy_buyers(history).is_empty()


@pytest.mark.parametrize("index", [0, 1], ids=["val", "test"])
def test_history_and_window_do_not_overlap(events, index):
    fold = folds(events)[index]
    assert fold.history["timestamp"].max() < fold.cutoff
    assert fold.window["timestamp"].min() >= fold.cutoff
    assert fold.window["timestamp"].max() < fold.end
    # together they hold every event before the end, each exactly once
    before_end = events.filter(pl.col("timestamp") < fold.end).height
    assert fold.history.height + fold.window.height == before_end


def test_event_at_the_cutoff_goes_to_the_window(events):
    val, _ = folds(events)
    user_5 = pl.col("user_id") == 5
    assert val.history.filter(user_5)["event"].to_list() == ["view"]  # 1 ms before
    assert val.window.filter(user_5)["event"].to_list() == ["addtocart"]  # at cutoff


def test_test_fold_history_includes_the_val_period(events):
    val, test = folds(events)
    assert test.history.height == val.history.height + val.window.height


def test_ground_truth_val_primary(events):
    val, _ = folds(drop_bots(events))
    assert as_dict(ground_truth(val, "primary")) == {
        1: ([101], "returning"),  # two carts of 101 -> one relevant item
        2: ([102], "new"),  # the view is not a target, the purchase is
        5: ([103], "returning"),  # the view 1 ms before the cutoff counts as history
    }


def test_ground_truth_val_business(events):
    val, _ = folds(drop_bots(events))
    assert as_dict(ground_truth(val, "business")) == {2: ([102], "new")}


def test_ground_truth_test_primary(events):
    _, test = folds(drop_bots(events))
    assert as_dict(ground_truth(test, "primary")) == {
        1: ([100], "returning"),
        6: ([104], "new"),
    }


def test_ground_truth_is_sorted_by_user(events):
    val, _ = folds(drop_bots(events))
    assert ground_truth(val, "primary")["user_id"].is_sorted()


def test_cold_item_share(events):
    val, _ = folds(drop_bots(events))
    # 101 and 102 first appear in the window; 103 was viewed in history
    assert cold_item_share(val, ground_truth(val, "primary")) == pytest.approx(2 / 3)
