"""Top-K ranking metrics, scored per user.

Recall@K and NDCG@K with binary relevance (an item is relevant or not).
``evaluate`` returns one row per ground-truth user; users a model gave no
recommendations score 0, never dropped. ``summarize`` averages per user
(each user counts once), overall and per segment.

Run: uv run python -m recsys.metrics   (sanity checkpoint on the val fold)
"""

import math
from collections.abc import Sequence

import polars as pl

from recsys.data import EVENTS_PARQUET
from recsys.split import drop_bots, folds, ground_truth

K = 10


def _top_k(recommended: Sequence[int], k: int) -> Sequence[int]:
    """First k items; a duplicate would count one hit twice, so it is an error."""
    if len(set(recommended)) != len(recommended):
        raise ValueError("recommended list contains duplicate items")
    return recommended[:k]


def _discount(position: int) -> float:
    """Weight of a hit at a 0-based position: 1, 0.63, 0.5, 0.43, ..."""
    return 1 / math.log2(position + 2)


def recall_at_k(recommended: Sequence[int], relevant: set[int], k: int = K) -> float:
    """Hits in the top k / min(k, number of relevant items)."""
    if not relevant:
        raise ValueError("relevant is empty; such users have nothing to grade")
    hits = sum(item in relevant for item in _top_k(recommended, k))
    # min(): a user with 50 relevant items can still score 1.0 with 10 slots.
    return hits / min(k, len(relevant))


def ndcg_at_k(recommended: Sequence[int], relevant: set[int], k: int = K) -> float:
    """DCG of the top k / best possible DCG; hits ranked higher count more."""
    if not relevant:
        raise ValueError("relevant is empty; such users have nothing to grade")
    dcg = sum(
        _discount(i)
        for i, item in enumerate(_top_k(recommended, k))
        if item in relevant
    )
    ideal = sum(_discount(i) for i in range(min(k, len(relevant))))
    return dcg / ideal


def evaluate(recs: pl.DataFrame, truth: pl.DataFrame, k: int = K) -> pl.DataFrame:
    """Score every ground-truth user.

    recs:  ``user_id``, ``items`` (ranked list of item ids), one row per user.
    truth: output of ``split.ground_truth`` (``user_id``, ``relevant``, ``segment``).

    Returns ``user_id``, ``segment``, ``recall``, ``ndcg``, one row per truth
    user, sorted by user_id. Users in recs but not in truth are ignored.
    """
    if recs["user_id"].is_duplicated().any():
        raise ValueError("recs has more than one row for some user_id")

    # Left join FROM truth: every graded user stays, missing recs become null.
    joined = truth.join(
        recs.select("user_id", "items"), on="user_id", how="left"
    ).sort("user_id")

    recall, ndcg = [], []
    for items, relevant in zip(
        joined["items"].to_list(), joined["relevant"].to_list(), strict=True
    ):
        ranked = items or []  # no recommendations -> empty list -> score 0
        relevant_set = set(relevant)
        recall.append(recall_at_k(ranked, relevant_set, k))
        ndcg.append(ndcg_at_k(ranked, relevant_set, k))

    return joined.select("user_id", "segment").with_columns(
        pl.Series("recall", recall),
        pl.Series("ndcg", ndcg),
    )


def summarize(per_user: pl.DataFrame) -> pl.DataFrame:
    """Mean recall and ndcg with user counts: all users, then each segment."""
    stats = (
        pl.len().alias("users"),
        pl.col("recall").mean(),
        pl.col("ndcg").mean(),
    )
    overall = per_user.select(pl.lit("all").alias("segment"), *stats)
    by_segment = (
        per_user.group_by("segment")
        .agg(*stats)
        .sort("segment")
        .with_columns(pl.col("segment").cast(pl.String))
    )
    return pl.concat([overall, by_segment])


def main() -> None:
    print("1. Worked example: relevant {1, 2}, recommended [9, 1, 8, 2], K = 10")
    recommended, relevant = [9, 1, 8, 2], {1, 2}
    print(f"   recall {recall_at_k(recommended, relevant):.3f}  (expected 1.000)")
    print(f"   ndcg   {ndcg_at_k(recommended, relevant):.3f}  (expected 0.651)")

    events = drop_bots(pl.read_parquet(EVENTS_PARQUET))
    val, _ = folds(events)
    truth = ground_truth(val, "primary")

    # Two fake "models" that bound the range: plumbing check, not results.
    oracle = truth.select("user_id", pl.col("relevant").alias("items"))
    nothing = oracle.head(0)
    for name, recs, expected in (
        ("oracle (recommends the answers)", oracle, "1.0"),
        ("no recommendations", nothing, "0.0"),
    ):
        print(f"\n2. Val fold, primary target, {name}: expect {expected} everywhere")
        print(summarize(evaluate(recs, truth)))


if __name__ == "__main__":
    main()
