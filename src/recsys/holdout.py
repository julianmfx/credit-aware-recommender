"""Holdout (test-fold) evaluation (step 9): the frozen readings.

The rules below were committed in docs/PROJECT.md ("Step 9 rules") before
any step-9 code existed or any test-fold number was seen. They turn a CI
into a word, so no test number is read by eye.

Every CI is (mean, lo, hi), a 95% bootstrap interval.

    paired_reading  (credit - champion, threshold 0):
        lo > 0 -> better;  hi < 0 -> worse;  otherwise tie
    target_reading  (realized profit per user, threshold $1):
        lo > 1 -> above;   hi < 1 -> below;  otherwise cannot tell
    near_threshold: a bound within 0.001 of its threshold; that CI is
        recomputed with 10,000 resamples in the same run, never a second run.

Example (business target, val, w0.1):
    paired realized profit +0.044 [0.000, 0.131] -> tie (lo is not > 0);
        lo is within 0.001 of 0 -> recompute with 10,000 resamples
    realized profit 1.021 [0.573, 1.552] -> cannot tell (lo is not > 1)
"""

TARGET_PER_USER = 1.0  # $ per user: infrastructure, operations and marketing (README)
NEAR = 0.001  # a bound this close to its threshold gets more resamples
N_BOOT_CONFIRM = 10_000  # resamples for a bound near its threshold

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
