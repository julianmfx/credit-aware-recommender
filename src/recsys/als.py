"""Implicit-feedback ALS with per-event weights (step 6).

Every user and item gets a short vector of factors; a user's score for an
item is the dot product. ALS learns the factors by alternating two ordinary
least-squares problems: fix the items and solve every user, then fix the
users and solve every item.

Every cell of the users x items matrix is a target: 1 if the user touched
the item, else 0. Each cell is weighted by a confidence:

    confidence = 1 + value,   value = sum of the event weights of the pair

(Hu, Koren & Volinsky 2008). Untouched cells keep confidence 1: a weak
"probably not interested". Already-seen items are allowed in the output
(step-2 decision); users with no history are left out.

Run: uv run python -m recsys.als   (tunes the add-to-cart weight on the val fold)
"""

from collections.abc import Sequence
from typing import Self

import numpy as np
import polars as pl
import scipy.sparse as sp
from implicit.cpu.als import AlternatingLeastSquares
from threadpoolctl import threadpool_limits

from recsys.data import EVENTS_PARQUET
from recsys.metrics import K, evaluate, paired_bootstrap, summarize
from recsys.recommender import WithFallback
from recsys.split import drop_bots, folds, ground_truth

# Step-2 starting point: a cart predicts a purchase ~34x better than a view.
VIEW_WEIGHT = 1.0
TRANSACTION_WEIGHT = 30.0
CART_WEIGHTS = (5, 15, 30)  # tuned on the val fold only
DEFAULT_CART_WEIGHT = 30  # kept if the tuned weights tie

FACTORS = 64
REGULARIZATION = 0.01
ITERATIONS = 15
SEED = 42


class ALS:
    """Recommend the items with the highest dot product with the user's factors.

    ``addtocart_weight``: weight of one add-to-cart (views 1, purchases 30).
    ``factors``: length of each vector; tests use a small value.
    """

    def __init__(
        self, addtocart_weight: float = DEFAULT_CART_WEIGHT, factors: int = FACTORS
    ) -> None:
        self.addtocart_weight = addtocart_weight
        self.factors = factors
        self.name = f"als_cart_{addtocart_weight}"

    def params(self) -> dict[str, object]:
        settings = {
            "addtocart_weight": self.addtocart_weight,
            "factors": self.factors,
            "regularization": REGULARIZATION,
            "iterations": ITERATIONS,
            "seed": SEED,
        }
        return {f"{self.name}.{key}": value for key, value in settings.items()}

    def fit(self, history: pl.DataFrame) -> Self:
        weight = (
            pl.when(pl.col("event") == "addtocart")
            .then(pl.lit(self.addtocart_weight, dtype=pl.Float64))
            .when(pl.col("event") == "transaction")
            .then(TRANSACTION_WEIGHT)
            .otherwise(VIEW_WEIGHT)
        )
        # One row per user-item pair: two views and a cart -> 1 + 1 + 30 = 32.
        pairs = history.group_by("user_id", "item_id").agg(weight.sum().alias("value"))
        user_ids = pairs["user_id"].unique().sort().to_numpy()
        self.item_ids = pairs["item_id"].unique().sort().to_numpy()

        # Sorted ids -> position = row (user) or column (item) of the matrix.
        rows = np.searchsorted(user_ids, pairs["user_id"].to_numpy())
        columns = np.searchsorted(self.item_ids, pairs["item_id"].to_numpy())
        self.user_row = dict(zip(user_ids.tolist(), range(len(user_ids)), strict=True))

        # implicit reads a stored value c as the confidence of a 1 and gives
        # empty cells confidence 1, so storing 1 + value gives the formula in
        # the module docstring (a single view: 2, not the same as empty).
        confidence = 1 + pairs["value"].to_numpy()
        self.user_items = sp.csr_matrix(
            (confidence.astype(np.float32), (rows, columns)),
            shape=(len(user_ids), len(self.item_ids)),
        )

        # implicit already splits users across all cores; if each of its
        # threads also asked OpenBLAS for a full pool (16 x 16 threads on 16
        # logical CPUs) they would fight over the CPU. One BLAS thread while
        # training. The model is created inside the block too: implicit checks
        # the BLAS thread count in its constructor and warns if it is not 1.
        with threadpool_limits(limits=1, user_api="blas"):
            # The CPU class by name: a GPU, if present, must not change results.
            self.model = AlternatingLeastSquares(
                factors=self.factors,
                regularization=REGULARIZATION,
                alpha=1.0,  # confidence is already in the matrix
                iterations=ITERATIONS,
                random_state=SEED,
            )
            self.model.fit(self.user_items, show_progress=False)
        return self

    def recommend(self, user_ids: Sequence[int], k: int) -> pl.DataFrame:
        known = [user for user in user_ids if user in self.user_row]
        items: list[list[int]] = []
        if known:
            rows = np.array([self.user_row[user] for user in known])
            columns, _scores = self.model.recommend(
                rows,
                self.user_items[rows],
                N=min(k, len(self.item_ids)),
                filter_already_liked_items=False,  # library default is True
            )
            items = self.item_ids[columns].tolist()
        return pl.DataFrame(
            {"user_id": known, "items": items},
            schema={"user_id": pl.Int64, "items": pl.List(pl.Int64)},
        )


def main() -> None:
    # Imported here, not at the top: baselines imports this module.
    from recsys.baselines import Popularity

    pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=3)

    events = drop_bots(pl.read_parquet(EVENTS_PARQUET))
    val, _ = folds(events)  # the test fold is never used while developing
    truth = ground_truth(val, "primary")
    users = truth["user_id"].to_list()

    print(f"Val fold, primary target: tuning the add-to-cart weight {CART_WEIGHTS}")
    scored: dict[str, pl.DataFrame] = {}
    for cart_weight in CART_WEIGHTS:
        model = WithFallback(
            ALS(addtocart_weight=cart_weight), Popularity(lookback_days=3)
        ).fit(val.history)
        scored[model.name] = evaluate(model.recommend(users, K), truth)
        print(f"   fitted {model.name}")

    print(f"\nrecall@{K} and ndcg@{K}, 95% CIs")
    print(
        pl.concat(
            summarize(per_user).select(pl.lit(name).alias("model"), pl.all())
            for name, per_user in scored.items()
        )
    )

    reference = f"als_cart_{DEFAULT_CART_WEIGHT}+popularity_last_3_days"
    print(f"\nPaired difference on returning users, model - {reference}")
    b = scored[reference].filter(pl.col("segment") == "returning")
    for name, per_user in scored.items():
        if name == reference:
            continue
        a = per_user.filter(pl.col("segment") == "returning")
        for metric in ("recall", "ndcg"):
            mean, lo, hi = paired_bootstrap(a, b, metric)
            print(f"   {name:<36} {metric:<6} {mean:+.3f}  [{lo:+.3f}, {hi:+.3f}]")
    print(
        f"Pick: a weight whose recall CI excludes zero above; otherwise keep"
        f" {DEFAULT_CART_WEIGHT}."
    )


if __name__ == "__main__":
    main()
