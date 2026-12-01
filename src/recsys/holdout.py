"""Holdout (test-fold) evaluation (step 9): the frozen readings and the scoring.

The rules below were committed in docs/PROJECT.md ("Step 9 rules") before
any step-9 code existed or any test-fold number was seen. They turn a CI
into a word, so no test number is read by eye.

Every CI is (mean, lo, hi), a 95% bootstrap interval.

    paired_reading  (credit - champion, threshold 0):
        lo > 0 -> better;  hi < 0 -> worse;  otherwise tie
    target_reading  (realized profit per user, threshold $1):
        lo > 1 -> above;   hi < 1 -> below;  otherwise cannot tell
    near_threshold: a bound within 0.001 of its threshold; that CI is
        recomputed with 10,000 resamples in the same run, never a second run,
        and the 10,000-resample reading is the verdict.

Example (business target, val, w0.1):
    paired realized profit +0.044 [0.000, 0.131] -> tie (lo is not > 0);
        lo is within 0.001 of 0 -> recompute with 10,000 resamples
    realized profit 1.021 [0.573, 1.552] -> cannot tell (lo is not > 1)

``main()`` fits two models on the fold's history: the champion and the
champion + credit re-rank (weight 0.1). A third object, the champion with
prices attached (no filter, weight 0), only measures the champion's profit;
its lists must equal the champion's, or the run stops.

Step 9.4: only the val fold (a rehearsal that must reproduce steps 7 and 8).

Run: uv run python -m recsys.holdout   (--fold val, the default)
"""

import argparse
from collections.abc import Callable, Sequence
from functools import partial

import polars as pl

from recsys.baselines import bar
from recsys.catalog import CATEGORIES_PARQUET, categories_at
from recsys.data import EVENTS_PARQUET
from recsys.metrics import METRICS, K, bootstrap_ci, evaluate, paired_bootstrap
from recsys.recommender import Recommender
from recsys.rerank import CreditRerank, lists, realized
from recsys.split import TARGETS, Fold, drop_bots, folds, ground_truth
from recsys.tracking import SEGMENTS

TARGET_PER_USER = 1.0  # $ per user: infrastructure, operations and marketing (README)
NEAR = 0.001  # a bound this close to its threshold gets more resamples
N_BOOT_CONFIRM = 10_000  # resamples for a bound near its threshold

CREDIT_WEIGHT = 0.1  # chosen on val in step 8 (highest realized profit)
HEADLINE_TARGET = "business"  # rule 4: a cart is not a sale
CHAMPION, CREDIT = "champion", f"credit_w{CREDIT_WEIGHT:g}"  # short table labels

CI = tuple[float, float, float]  # (mean, lo, hi)


def _side(ci: CI, threshold: float) -> str:
    """Where the whole CI lies: "above", "below", or "inside" (it contains threshold).

    Strict on both ends: a bound exactly at the threshold is "inside".
    """
    _mean, lo, hi = ci
    if lo > threshold:
        return "above"
    if hi < threshold:
        return "below"
    return "inside"


def paired_reading(ci: CI) -> str:
    """Rule 2: credit - champion is "better", "worse" or a "tie"."""
    return {"above": "better", "below": "worse", "inside": "tie"}[_side(ci, 0.0)]


def target_reading(ci: CI) -> str:
    """Rule 3: realized profit per user is "above", "below" or "cannot tell" vs $1."""
    side = _side(ci, TARGET_PER_USER)
    return "cannot tell" if side == "inside" else side


def near_threshold(ci: CI, threshold: float) -> bool:
    """Rule 5: a bound is within NEAR of the threshold (CI recomputed, same run)."""
    _mean, lo, hi = ci
    return abs(lo - threshold) <= NEAR or abs(hi - threshold) <= NEAR


def _in_segment(per_user: pl.DataFrame, segment: str) -> pl.DataFrame:
    if segment == "all":
        return per_user
    return per_user.filter(pl.col("segment") == segment)


def _plain(ci: CI) -> dict[str, object]:
    """A CI with no reading (a row the rules do not judge)."""
    mean, lo, hi = ci
    return {
        "mean": mean,
        "lo": lo,
        "hi": hi,
        "reading": None,
        "lo_10k": None,
        "hi_10k": None,
        "reading_10k": None,
        "verdict": None,
    }


def _judged(
    ci: CI,
    threshold: float,
    reader: Callable[[CI], str],
    recompute: Callable[[], CI],
) -> dict[str, object]:
    """A CI with its reading; near the threshold, also the 10,000-resample one.

    verdict = the 10,000-resample reading when it exists, else the reading.
    """
    row = _plain(ci) | {"reading": reader(ci)}
    if near_threshold(ci, threshold):
        confirmed = recompute()
        row |= {
            "lo_10k": confirmed[1],
            "hi_10k": confirmed[2],
            "reading_10k": reader(confirmed),
        }
    row["verdict"] = row["reading_10k"] or row["reading"]
    return row


def _same_lists(expected: pl.DataFrame, got: pl.DataFrame) -> bool:
    """Same items, same order, for the same users (dtype-independent)."""

    def as_dict(recs: pl.DataFrame) -> dict[int, list[int]]:
        return dict(
            zip(recs["user_id"].to_list(), recs["items"].to_list(), strict=True)
        )

    return as_dict(expected) == as_dict(got)


def score_target(
    fold: Fold,
    target: str,
    champion: Recommender,
    credit: CreditRerank,
    priced_champion: CreditRerank,
) -> dict[str, pl.DataFrame]:
    """Per-user recall, ndcg and realized profit for both models on one target.

    Returns {label: user_id, segment, recall, ndcg, realized_profit}, one row
    per truth user, sorted by user_id (the order every earlier step used, so
    the seeded bootstraps reproduce exactly).
    """
    truth = ground_truth(fold, target)
    users: Sequence[int] = truth["user_id"].to_list()

    champion_recs = champion.recommend(users, K)
    priced_slots = priced_champion.slots(users, K)
    if not _same_lists(champion_recs, lists(priced_slots, users)):
        raise RuntimeError(
            "priced champion lists differ from the champion's;"
            " its realized profit would not be the champion's"
        )
    credit_slots = credit.slots(users, K)

    def per_user(recs: pl.DataFrame, slots: pl.DataFrame) -> pl.DataFrame:
        scored = evaluate(recs, truth)
        profit = realized(slots, truth).select("user_id", "realized_profit")
        return scored.join(profit, on="user_id").sort("user_id")

    return {
        CHAMPION: per_user(champion_recs, priced_slots),
        CREDIT: per_user(lists(credit_slots, users), credit_slots),
    }


def scores_table(per_user: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Recall and ndcg (real outcomes) with 95% CIs, per model and segment."""
    rows = []
    for label, frame in per_user.items():
        for segment in SEGMENTS:
            values = _in_segment(frame, segment)
            row: dict[str, object] = {
                "model": label,
                "segment": segment,
                "users": values.height,
            }
            for metric in METRICS:
                mean, lo, hi = bootstrap_ci(values[metric].to_numpy())
                row |= {metric: mean, f"{metric}_lo": lo, f"{metric}_hi": hi}
            rows.append(row)
    return pl.DataFrame(rows)


def paired_table(per_user: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Credit - champion per user, per metric and segment, read by rule 2."""
    rows = []
    for metric in (*METRICS, "realized_profit"):
        for segment in SEGMENTS:
            credit = _in_segment(per_user[CREDIT], segment)
            champion = _in_segment(per_user[CHAMPION], segment)
            ci = paired_bootstrap(credit, champion, metric)
            recompute = partial(
                paired_bootstrap, credit, champion, metric, n_boot=N_BOOT_CONFIRM
            )
            rows.append(
                {"metric": metric, "segment": segment}
                | _judged(ci, 0.0, paired_reading, recompute)
            )
    return pl.DataFrame(rows)


def target_table(per_user: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Realized profit per user (SIMULATED prices) with 95% CIs.

    Rule 3 reads returning users only (the README definition); all and new
    are shown unjudged.
    """
    rows = []
    for label, frame in per_user.items():
        for segment in SEGMENTS:
            values = _in_segment(frame, segment)["realized_profit"].to_numpy()
            ci = bootstrap_ci(values)
            head = {"model": label, "segment": segment, "users": len(values)}
            if segment == "returning":
                recompute = partial(bootstrap_ci, values, n_boot=N_BOOT_CONFIRM)
                rows.append(
                    head | _judged(ci, TARGET_PER_USER, target_reading, recompute)
                )
            else:
                rows.append(head | _plain(ci))
    return pl.DataFrame(rows)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # Step 9.4: val only. The test fold is added in step 9.5, with its guard.
    parser.add_argument("--fold", choices=("val",), default="val")
    args = parser.parse_args(argv)

    pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=3, tbl_width_chars=200)

    events = drop_bots(pl.read_parquet(EVENTS_PARQUET))
    val, _ = folds(events)  # the test fold is not used in step 9.4
    fold = {"val": val}[args.fold]
    snapshots = pl.read_parquet(CATEGORIES_PARQUET)

    champion = bar().fit(fold.history)
    credit = CreditRerank(bar(), snapshots, weight=CREDIT_WEIGHT).fit(fold.history)
    priced_champion = CreditRerank(
        bar(), snapshots, weight=0.0, use_filter=False
    ).fit(fold.history)

    category_cutoff = fold.history["timestamp"].max()
    known = categories_at(snapshots, category_cutoff).height
    print(f"Fold {fold.name}: history before {fold.cutoff:%Y-%m-%d %H:%M} UTC,")
    print(f"   {fold.history.height:,} events; graded window up to {fold.end:%Y-%m-%d}")
    print(
        f"Categories: latest snapshot before {category_cutoff:%Y-%m-%d %H:%M:%S} UTC"
        f" (last history event), {known:,} items"
    )
    print(f"Models: {CHAMPION} = {champion.name}")
    print(f"        {CREDIT} = {credit.name}")
    print("Recall, NDCG and hits are real events; prices, lines and risk are SIMULATED.")

    targets = {}
    for target in TARGETS:
        per_user = score_target(fold, target, champion, credit, priced_champion)
        champion_users = per_user[CHAMPION]
        returning = (champion_users["segment"] == "returning").sum()
        print(
            f"\n=== {target} target: {champion_users.height:,} users"
            f" ({returning:,} returning, {champion_users.height - returning:,} new)"
        )
        print(f"Scores, real outcomes: recall@{K} and ndcg@{K}, 95% CIs")
        print(scores_table(per_user))
        print(f"Paired {CREDIT} - {CHAMPION} (rule 2; realized_profit is SIMULATED)")
        print(paired_table(per_user))
        print("Realized profit per user vs $1, SIMULATED (rule 3, returning only)")
        targets[target] = target_table(per_user)
        print(targets[target])

    headline = targets[HEADLINE_TARGET].filter(pl.col("segment") == "returning")
    print(f"\nHeadline (rule 4): {HEADLINE_TARGET} target, returning users, vs $1")
    for label, verdict in headline.select("model", "verdict").iter_rows():
        print(f"   {label:<12} {verdict}")


if __name__ == "__main__":
    main()
