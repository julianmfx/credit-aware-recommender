"""Top-K ranking metrics, scored per user.

Recall@K and NDCG@K with binary relevance (an item is relevant or not).
``evaluate`` returns one row per ground-truth user; users a model gave no
recommendations score 0, never dropped. ``summarize`` averages per user
(each user counts once), overall and per segment, with bootstrap CIs.
``paired_bootstrap`` gives the CI of the per-user difference between two
models: the basis of the champion gate (the CI must exclude zero).

Run: uv run python -m recsys.metrics   (sanity checkpoint on the val fold)
"""

import math
from collections.abc import Sequence

import numpy as np
import polars as pl

from recsys.data import EVENTS_PARQUET
from recsys.split import SEGMENT, drop_bots, folds, ground_truth

K = 10
METRICS = ("recall", "ndcg")

N_BOOT = 1000  # resamples of users
ALPHA = 0.05  # 95% interval
SEED = 42  # fixed: identical numbers on every run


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
    joined = truth.join(recs.select("user_id", "items"), on="user_id", how="left").sort(
        "user_id"
    )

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


def bootstrap_ci(
    values: np.ndarray, n_boot: int = N_BOOT, alpha: float = ALPHA, seed: int = SEED
) -> tuple[float, float, float]:
    """Mean of per-user values and its percentile bootstrap CI: (mean, lo, hi).

    Draws n_boot samples of n users with replacement, takes each sample's
    mean, and cuts alpha/2 off each end of those means.
    """
    values = np.asarray(values, dtype=float)
    n = values.size
    if n == 0:
        return math.nan, math.nan, math.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))  # each row is one resample
    means = values[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(values.mean()), float(lo), float(hi)


def paired_bootstrap(
    a: pl.DataFrame,
    b: pl.DataFrame,
    metric: str = "recall",
    n_boot: int = N_BOOT,
    alpha: float = ALPHA,
    seed: int = SEED,
) -> tuple[float, float, float]:
    """Mean per-user difference a - b with its bootstrap CI: (mean, lo, hi).

    a and b are outputs of ``evaluate`` on the same ground truth. Pairing by
    user cancels user difficulty (easy users are easy for both models), so
    the CI is much narrower than comparing two separate CIs.
    """
    if not a["user_id"].sort().equals(b["user_id"].sort()):
        raise ValueError("a and b must score exactly the same users")
    joined = a.select("user_id", metric).join(
        b.select("user_id", pl.col(metric).alias("b")), on="user_id"
    )
    diff = (joined[metric] - joined["b"]).to_numpy()
    return bootstrap_ci(diff, n_boot, alpha, seed)


def _summary_row(name: str, per_user: pl.DataFrame) -> dict[str, object]:
    row: dict[str, object] = {"segment": name, "users": per_user.height}
    for metric in METRICS:
        mean, lo, hi = bootstrap_ci(per_user[metric].to_numpy())
        row |= {metric: mean, f"{metric}_lo": lo, f"{metric}_hi": hi}
    return row


def summarize(per_user: pl.DataFrame) -> pl.DataFrame:
    """User counts, mean recall and ndcg with 95% CIs: all users, then each segment.

    Each segment is resampled on its own users only.
    """
    rows = [_summary_row("all", per_user)]
    for segment in SEGMENT.categories:
        rows.append(
            _summary_row(segment, per_user.filter(pl.col("segment") == segment))
        )
    return pl.DataFrame(rows)


def main() -> None:
    print("1. Worked example: relevant {1, 2}, recommended [9, 1, 8, 2], K = 10")
    recommended, relevant = [9, 1, 8, 2], {1, 2}
    print(f"   recall {recall_at_k(recommended, relevant):.3f}  (expected 1.000)")
    print(f"   ndcg   {ndcg_at_k(recommended, relevant):.3f}  (expected 0.651)")

    events = drop_bots(pl.read_parquet(EVENTS_PARQUET))
    val, _ = folds(events)
    truth = ground_truth(val, "primary")

    # Fake "models" to check the tool, not results:
    # oracle = copies the answers; nothing = empty; half = oracle for even ids.
    oracle = truth.select("user_id", pl.col("relevant").alias("items"))
    nothing = oracle.head(0)
    half = oracle.filter(pl.col("user_id") % 2 == 0)

    scored = {}
    for step, name, recs, expected in (
        (2, "oracle", oracle, "1.0, CI 1.0-1.0"),
        (3, "nothing", nothing, "0.0, CI 0.0-0.0"),
        (4, "half", half, "~0.5; CI narrower for 'all' than for 'returning'"),
    ):
        scored[name] = evaluate(recs, truth)
        print(f"\n{step}. Val fold, primary target, {name}: expect {expected}")
        print(summarize(scored[name]))

    print("\n5. Paired bootstrap, per-user difference a - b (mean, 95% CI)")
    for a, b in (("oracle", "nothing"), ("half", "nothing"), ("oracle", "half")):
        for metric in METRICS:
            mean, lo, hi = paired_bootstrap(scored[a], scored[b], metric)
            print(f"   {a} - {b:<8} {metric:<6} {mean:.3f}  [{lo:.3f}, {hi:.3f}]")


if __name__ == "__main__":
    main()
