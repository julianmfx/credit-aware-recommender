"""Item-item cosine similarity (step 5).

Two items are similar when the same users touch them:

    cos(i, j) = users who touched both / sqrt(users of i * users of j)

A user's score for item j is the sum of cos(i, j) over the items i in their
history: every history item votes for its neighbours. An item's similarity
to itself (always 1) is removed, so the model returns neighbours; an
already-seen item can still appear when another seen item votes for it.

Users with no history are left out; wrap the model with ``WithFallback``.

Run: imported only (scored in ``recsys.baselines``).
"""

from collections.abc import Sequence
from typing import Self

import numpy as np
import polars as pl
import scipy.sparse as sp

# Users scored per sparse product. One user who touched a popular item
# reaches thousands of other users, so a chunk bounds the memory used.
CHUNK_USERS = 100

# Removing self-similarity subtracts 1.0 from floating-point sums, which can
# leave tiny leftovers (e.g. 1e-17) where the true score is 0. Scores are
# rounded before ranking, so leftovers become 0 and equal scores tie exactly.
SCORE_DECIMALS = 9


class ItemItem:
    """Recommend the items most similar (cosine) to the user's history items.

    Uses every event type, counted once per user-item pair: the matrix only
    records whether a user touched an item (step 6 adds per-event weights).
    Equal scores go smaller item_id first (a convention for identical runs).
    """

    name = "item_item"

    def params(self) -> dict[str, object]:
        return {}  # no settings: plain cosine, every event counted once

    def fit(self, history: pl.DataFrame) -> Self:
        pairs = history.select("user_id", "item_id").unique()
        user_ids = pairs["user_id"].unique().sort().to_numpy()
        self.item_ids = pairs["item_id"].unique().sort().to_numpy()

        # Sorted ids -> position = row (user) or column (item) of the matrix.
        rows = np.searchsorted(user_ids, pairs["user_id"].to_numpy())
        columns = np.searchsorted(self.item_ids, pairs["item_id"].to_numpy())
        self.user_row = dict(zip(user_ids.tolist(), range(len(user_ids)), strict=True))

        # touched[u, i] = 1 if user u touched item i (users x items).
        self.touched = sp.csr_array(
            (np.ones(pairs.height), (rows, columns)),
            shape=(len(user_ids), len(self.item_ids)),
        )
        users_per_item = self.touched.sum(axis=0)  # >= 1: every item has a user
        inverse_sqrt_users = sp.diags_array(1 / np.sqrt(users_per_item))

        # Each column divided by sqrt(users of that item), and the plain matrix
        # turned around (items x users). recommend() multiplies them.
        self.scaled = (self.touched @ inverse_sqrt_users).tocsr()
        self.touched_by_item = self.touched.T.tocsr()
        return self

    def _scores(self, rows: list[int]) -> sp.csr_array:
        """Summed cosine per item for a few users (rows of ``touched``).

        Same numbers as touched[rows] @ S with S[i, j] = cos(i, j), but S
        (items x items) is never built; the product goes through users:

            touched[rows] @ S = (scaled[rows] @ touched.T) @ scaled
        """
        # scaled[rows] @ touched.T: for each other user, the overlap with
        # this user's items (weighted). Times scaled: their items, weighted.
        summed = (self.scaled[rows] @ self.touched_by_item) @ self.scaled
        # cos(i, i) = 1, so each history item gave itself exactly 1: remove it.
        return (summed - self.touched[rows]).tocsr()

    def _top_k(self, row: sp.csr_array, k: int) -> list[int]:
        """Item ids with the k highest positive scores in one row of scores."""
        columns, scores = row.indices, np.round(row.data, SCORE_DECIMALS)
        positive = scores > 0
        columns, scores = columns[positive], scores[positive]
        # lexsort sorts by the LAST key first: score descending, then column
        # ascending. Columns follow sorted item ids, so ties go smaller id first.
        order = np.lexsort((columns, -scores))[:k]
        return self.item_ids[columns[order]].tolist()

    def recommend(self, user_ids: Sequence[int], k: int) -> pl.DataFrame:
        known = [user for user in user_ids if user in self.user_row]
        items: list[list[int]] = []
        for start in range(0, len(known), CHUNK_USERS):
            chunk = known[start : start + CHUNK_USERS]
            scores = self._scores([self.user_row[user] for user in chunk])
            items += [self._top_k(scores[[i]], k) for i in range(len(chunk))]
        return pl.DataFrame(
            {"user_id": known, "items": items},
            schema={"user_id": pl.Int64, "items": pl.List(pl.Int64)},
        )
