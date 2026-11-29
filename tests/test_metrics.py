"""Metric formulas, evaluate/summarize rules and the bootstrap."""

import math

import numpy as np
import polars as pl
import pytest

from recsys.metrics import (
    bootstrap_ci,
    evaluate,
    ndcg_at_k,
    paired_bootstrap,
    recall_at_k,
    summarize,
)
from recsys.split import SEGMENT

# --- one user ---------------------------------------------------------------


def test_worked_example():
    # relevant {1, 2} found at positions 1 and 3 (0-based)
    expected_ndcg = (1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3))
    assert recall_at_k([9, 1, 8, 2], {1, 2}) == 1.0
    assert ndcg_at_k([9, 1, 8, 2], {1, 2}) == pytest.approx(expected_ndcg)
    assert expected_ndcg == pytest.approx(0.651, abs=1e-3)


def test_perfect_order_scores_one():
    assert ndcg_at_k([1, 2, 9], {1, 2}) == pytest.approx(1.0)


def test_no_hits_scores_zero():
    assert recall_at_k([7, 8], {1}) == 0.0
    assert ndcg_at_k([7, 8], {1}) == 0.0


def test_recall_denominator_is_capped_at_k():
    # 15 relevant items, a perfect top 10: the best a list of 10 can do
    relevant = set(range(15))
    assert recall_at_k(list(range(10)), relevant, k=10) == 1.0
    assert ndcg_at_k(list(range(10)), relevant, k=10) == pytest.approx(1.0)


def test_only_the_top_k_counts():
    recommended = list(range(100, 110)) + [1]  # the hit is at position 10
    assert recall_at_k(recommended, {1}, k=10) == 0.0


def test_duplicate_items_are_rejected():
    with pytest.raises(ValueError):
        recall_at_k([1, 1], {1})
    with pytest.raises(ValueError):
        ndcg_at_k([1, 1], {1})


def test_empty_relevant_is_rejected():
    with pytest.raises(ValueError):
        recall_at_k([1], set())


# --- all users ---------------------------------------------------------------


@pytest.fixture
def truth() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "user_id": [1, 2, 3],
            "relevant": [[10, 20], [30], [40]],
            "segment": ["returning", "new", "new"],
        },
        schema={"user_id": pl.Int64, "relevant": pl.List(pl.Int64), "segment": pl.String},
    ).with_columns(pl.col("segment").cast(SEGMENT))


def make_recs(rows: dict[int, list[int]]) -> pl.DataFrame:
    return pl.DataFrame(
        {"user_id": list(rows), "items": list(rows.values())},
        schema={"user_id": pl.Int64, "items": pl.List(pl.Int64)},
    )


def test_evaluate_keeps_users_without_recs_and_ignores_extra_users(truth):
    # user 3 gets nothing; user 4 is not in truth
    recs = make_recs({1: [99, 10, 98, 20], 2: [30, 31], 4: [50, 51]})
    per_user = evaluate(recs, truth)
    assert per_user["user_id"].to_list() == [1, 2, 3]
    assert per_user["recall"].to_list() == [1.0, 1.0, 0.0]
    assert per_user["ndcg"].to_list() == pytest.approx([0.6509, 1.0, 0.0], abs=1e-4)


def test_evaluate_with_no_recs_scores_every_user_zero(truth):
    per_user = evaluate(make_recs({}), truth)
    assert per_user.height == truth.height
    assert per_user["recall"].sum() == 0.0


def test_evaluate_rejects_duplicate_users(truth):
    recs = pl.concat([make_recs({1: [10]}), make_recs({1: [20]})])
    with pytest.raises(ValueError):
        evaluate(recs, truth)


def test_summarize_means_per_segment(truth):
    recs = make_recs({1: [99, 10, 98, 20], 2: [30, 31]})
    summary = {row["segment"]: row for row in summarize(evaluate(recs, truth)).to_dicts()}
    assert summary["all"]["users"] == 3
    assert summary["all"]["recall"] == pytest.approx(2 / 3)
    assert summary["returning"]["recall"] == 1.0  # user 1
    assert summary["new"]["recall"] == 0.5  # users 2 (hit) and 3 (no recs)


# --- bootstrap ---------------------------------------------------------------


def test_bootstrap_is_reproducible_with_the_same_seed():
    values = np.random.default_rng(0).integers(0, 2, size=300)
    assert bootstrap_ci(values) == bootstrap_ci(values)


def test_bootstrap_interval_contains_the_mean():
    values = np.random.default_rng(1).integers(0, 2, size=300)
    mean, lo, hi = bootstrap_ci(values)
    assert lo <= mean <= hi
    assert lo < hi


def test_bootstrap_of_constant_values_collapses_to_a_point():
    assert bootstrap_ci(np.ones(50)) == (1.0, 1.0, 1.0)


def test_bootstrap_of_nothing_is_nan():
    assert all(math.isnan(x) for x in bootstrap_ci(np.array([])))


def test_paired_bootstrap_of_a_model_against_itself_is_zero(truth):
    scored = evaluate(make_recs({1: [10], 2: [31]}), truth)
    assert paired_bootstrap(scored, scored) == (0.0, 0.0, 0.0)


def test_paired_bootstrap_rejects_different_users(truth):
    scored = evaluate(make_recs({1: [10]}), truth)
    with pytest.raises(ValueError):
        paired_bootstrap(scored, scored.filter(pl.col("user_id") != 3))
