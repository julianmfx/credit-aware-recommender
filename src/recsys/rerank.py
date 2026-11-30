"""Credit re-ranking on top of a base recommender (step 8c).

Per user: take the base model's top ``pool`` items, drop those priced above
the user's credit line, then blend the base order with expected profit:

    profit    = price x (commission - P(default))
    value     = profit / largest |profit| in the user's list    (-1 to 1)
    relevance = 1 / log2(rank + 2)                              (rank 0 -> 1)
    score     = (1 - weight) x relevance + weight x value

weight 0 keeps the base order (only the filter acts); weight 1 sorts by profit.
Ties go to the base model's rank.

Prices, commissions, credit lines and P(default) are SIMULATED (``recsys.risk``).
Recall is still graded on real carts and purchases, but which items survive
depends on the stub, so every number here is "under the stub" and stays out of
the main results table.

Example (credit line 150; base order A, B, C):
    B costs 300 > 150 -> dropped.
    A: relevance 1.0, value 0.48;  C (rank 2): relevance 0.5, value 1.0.
    weight 0   -> A 1.00, C 0.50 -> A first.
    weight 0.5 -> A 0.74, C 0.75 -> C first.

Run: uv run python -m recsys.rerank   (val fold, primary target; never the test fold)
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Self

import mlflow
import polars as pl

from recsys.baselines import bar
from recsys.catalog import CATEGORIES_PARQUET, categories_at
from recsys.config import ROOT_DIR
from recsys.data import EVENTS_PARQUET
from recsys.metrics import K, evaluate
from recsys.recommender import Recommender
from recsys.risk import SEED, Pricing, RiskModel, StubRisk
from recsys.split import drop_bots, folds, ground_truth
from recsys.tracking import (
    EXPERIMENT,
    MLRUNS_DIR,
    TRACKING_URI,
    paired_metrics,
    score_metrics,
)

POOL = 50  # base candidates per user; tier 1 keeps ~40% of them, still > K
WEIGHTS = (0.0, 0.1, 0.25, 0.5, 1.0)
CHART = ROOT_DIR / "docs" / "step8_sensitivity.png"

SNAPSHOT_SCHEMA = {
    "item_id": pl.Int64,
    "timestamp": pl.Datetime("ms", "UTC"),
    "category_id": pl.Int64,
}


def _lists(slots: pl.DataFrame, user_ids: Sequence[int]) -> pl.DataFrame:
    """Slots -> ``user_id, items`` in the requested order; users with no slot left out."""
    lists = slots.group_by("user_id", maintain_order=True).agg(
        pl.col("item_id").alias("items")
    )
    requested = pl.DataFrame(
        {"user_id": list(user_ids)}, schema={"user_id": pl.Int64}
    )
    return requested.join(lists, on="user_id", how="inner", maintain_order="left")


class CreditRerank:
    """Filter the base model's candidates by credit line, then re-rank by profit.

    ``snapshots``: all categoryid snapshots (``catalog.CATEGORIES_PARQUET``);
    None means an empty catalog, so every item gets the default price.
    ``risk``: any ``RiskModel``; defaults to the SIMULATED ``StubRisk``.
    """

    def __init__(
        self,
        base: Recommender,
        snapshots: pl.DataFrame | None = None,
        risk: RiskModel | None = None,
        weight: float = 0.0,
        use_filter: bool = True,
        pool: int = POOL,
        seed: int = SEED,
    ) -> None:
        self.base = base
        self.snapshots = (
            pl.DataFrame(schema=SNAPSHOT_SCHEMA) if snapshots is None else snapshots
        )
        self.risk = StubRisk(seed) if risk is None else risk
        self.weight = weight
        self.use_filter = use_filter
        self.pool = pool
        self.seed = seed
        suffix = "" if use_filter else "_nofilter"
        self.name = f"{base.name}+credit_w{weight:g}{suffix}"

    def params(self) -> dict[str, object]:
        return self.base.params() | {
            "credit.weight": self.weight,
            "credit.use_filter": self.use_filter,
            "credit.pool": self.pool,
            "credit.seed": self.seed,
        }

    def fit(self, history: pl.DataFrame) -> Self:
        self.base.fit(history)
        # The last event seen stands in for the cutoff (as in Popularity): the
        # model never needs to be told it, and no later snapshot can leak in.
        cutoff = history["timestamp"].max()
        self.pricing = Pricing(categories_at(self.snapshots, cutoff), seed=self.seed)
        return self

    def slots(self, user_ids: Sequence[int], k: int) -> pl.DataFrame:
        """The final top k per user, with the numbers behind each slot.

        Columns: ``user_id, item_id, rank`` (in the base list), ``price,
        commission, line, p_default, profit, score, position`` (0 = top).
        """
        candidates = (
            self.base.recommend(list(user_ids), self.pool)
            .with_columns(pl.int_ranges(pl.col("items").list.len()).alias("rank"))
            .explode("items", "rank")
            .drop_nulls("items")  # an empty list explodes to one null row
            .rename({"items": "item_id"})
        )
        looked_up = self.pricing.lookup(candidates["item_id"].to_list())
        users = candidates["user_id"].to_numpy()
        items = candidates["item_id"].to_numpy()
        prices = looked_up["price"].to_numpy()
        candidates = candidates.with_columns(
            looked_up["price"],
            looked_up["commission"],
            pl.Series("line", self.risk.credit_line(users), dtype=pl.Float64),
            pl.Series(
                "p_default", self.risk.p_default(users, items, prices), dtype=pl.Float64
            ),
        )
        if self.use_filter:
            candidates = candidates.filter(pl.col("price") <= pl.col("line"))

        profit = pl.col("price") * (pl.col("commission") - pl.col("p_default"))
        scale = profit.abs().max().over("user_id")
        value = pl.when(scale > 0).then(profit / scale).otherwise(0.0)
        relevance = 1 / (pl.col("rank") + 2).log(2)
        score = (1 - self.weight) * relevance + self.weight * value
        return (
            candidates.with_columns(profit.alias("profit"), score.alias("score"))
            .sort(["user_id", "score", "rank"], descending=[False, True, False])
            .group_by("user_id", maintain_order=True)
            .head(k)
            .with_columns(pl.int_range(pl.len()).over("user_id").alias("position"))
        )

    def recommend(self, user_ids: Sequence[int], k: int) -> pl.DataFrame:
        return _lists(self.slots(user_ids, k), user_ids)


def _simulated(slots: pl.DataFrame, user_ids: Sequence[int]) -> dict[str, float]:
    """SIMULATED list quality, averaged over every graded user.

    profit_per_list: profit of the shown items, weighted by position like NDCG
    (a lower slot is less likely to be bought); an item above the user's line
    cannot be financed, so it earns 0. Users with no list count as 0.
    """
    discount = 1 / (pl.col("position") + 2).log(2)
    earned = pl.when(pl.col("price") <= pl.col("line")).then(pl.col("profit"))
    per_user = slots.group_by("user_id").agg(
        (earned.fill_null(0.0) * discount).sum().alias("profit"),
        pl.len().alias("length"),
    )
    everyone = (
        pl.DataFrame({"user_id": list(user_ids)}, schema={"user_id": pl.Int64})
        .join(per_user, on="user_id", how="left")
        .fill_null(0)
    )
    return {
        "sim_profit_per_list": float(everyone["profit"].mean()),
        "sim_list_length": float(everyone["length"].mean()),
        "sim_p_default": float(slots["p_default"].mean()),
        "sim_above_line_share": float((slots["price"] > slots["line"]).mean()),
    }


def _chart(rows: list[dict[str, object]], path: Path) -> None:
    """Recall (real) vs profit (SIMULATED), one point per setting."""
    import matplotlib

    matplotlib.use("Agg")  # file output only, no window
    import matplotlib.pyplot as plt

    text, muted, grid, blue = "#191919", "#666666", "#e5e5e5", "#257de0"
    sweep = [row for row in rows if row["use_filter"]]
    reference = [row for row in rows if not row["use_filter"]]

    figure, axes = plt.subplots(figsize=(7.5, 4.8), dpi=150)
    axes.plot(
        [row["recall"] for row in sweep],
        [row["profit"] for row in sweep],
        color=blue,
        linewidth=2,
        marker="o",
        markersize=8,
        markeredgecolor="white",
        markeredgewidth=2,
        label="credit filter + profit weight",
        zorder=3,
    )
    for row in sweep:
        axes.annotate(
            f"w={row['weight']:g}",
            (row["recall"], row["profit"]),
            textcoords="offset points",
            xytext=(8, 6),
            color=text,
            fontsize=9,
        )
    for row in reference:
        axes.scatter(
            row["recall"],
            row["profit"],
            s=70,
            facecolors="white",
            edgecolors=muted,
            linewidths=2,
            label="champion, no filter (w=0)",
            zorder=3,
        )
        axes.annotate(
            "champion",
            (row["recall"], row["profit"]),
            textcoords="offset points",
            xytext=(8, -12),
            color=muted,
            fontsize=9,
        )

    axes.set_xlabel("Recall@10, returning users (real outcomes)", color=text)
    axes.set_ylabel("Profit per list, position-weighted (SIMULATED)", color=text)
    axes.set_title(
        "Credit re-rank on the champion, val fold, primary target\n"
        "Profit comes from a SIMULATED credit stub, not client data",
        color=text,
        fontsize=11,
        loc="left",
    )
    axes.grid(color=grid, linewidth=1)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(grid)
    axes.tick_params(colors=muted)
    axes.legend(frameon=False, labelcolor=text, fontsize=9, loc="best")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def main() -> None:
    pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=3, fmt_str_lengths=70)
    print("Recall is graded on real events; prices, lines and risk are SIMULATED.\n")

    events = drop_bots(pl.read_parquet(EVENTS_PARQUET))
    val, _ = folds(events)  # the test fold is never used while developing
    snapshots = pl.read_parquet(CATEGORIES_PARQUET)
    truth = ground_truth(val, "primary")
    users = truth["user_id"].to_list()

    champion = bar().fit(val.history)
    champion_scored = evaluate(champion.recommend(users, K), truth)

    settings = [CreditRerank(bar(), snapshots, weight=0.0, use_filter=False)]
    settings += [CreditRerank(bar(), snapshots, weight=weight) for weight in WEIGHTS]

    results = []
    for model in settings:
        model.fit(val.history)
        slots = model.slots(users, K)
        scored = evaluate(_lists(slots, users), truth)
        results.append(
            {
                "model": model,
                "scores": score_metrics(scored),
                "paired": paired_metrics(scored, champion_scored),
                "simulated": _simulated(slots, users),
            }
        )

    print(f"Real outcome: recall@{K}, primary target; paired = model - {champion.name}")
    real = pl.DataFrame(
        [
            {
                "model": r["model"].name.removeprefix(f"{champion.name}+"),
                "recall_all": r["scores"]["recall_all"],
                "recall_returning": r["scores"]["recall_returning"],
                "returning_lo": r["scores"]["recall_returning_lo"],
                "returning_hi": r["scores"]["recall_returning_hi"],
                "paired_all": r["paired"]["paired_recall_all"][0],
                "paired_returning": r["paired"]["paired_recall_returning"][0],
                "paired_lo": r["paired"]["paired_recall_returning"][1],
                "paired_hi": r["paired"]["paired_recall_returning"][2],
            }
            for r in results
        ]
    )
    print(real)

    print("\nSIMULATED list quality (stub prices, lines and risk; not client data)")
    simulated = pl.DataFrame(
        [
            {
                "model": r["model"].name.removeprefix(f"{champion.name}+"),
                **{
                    key.removeprefix("sim_"): value
                    for key, value in r["simulated"].items()
                },
            }
            for r in results
        ]
    )
    print(simulated)

    _chart(
        [
            {
                "weight": r["model"].weight,
                "use_filter": r["model"].use_filter,
                "recall": r["scores"]["recall_returning"],
                "profit": r["simulated"]["sim_profit_per_list"],
            }
            for r in results
        ],
        CHART,
    )
    print(f"\nChart: {CHART.relative_to(ROOT_DIR)}")

    MLRUNS_DIR.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    for r in results:
        model = r["model"]
        with mlflow.start_run(run_name=f"{model.name} | primary"):
            mlflow.set_tags(
                {
                    "fold": "val",
                    "target": "primary",
                    "model": model.name,
                    "role": "rerank",
                    "simulated": "true",
                }
            )
            mlflow.log_params({"k": K, **model.params()})
            mlflow.log_metrics(r["scores"])
            for name, (mean, lo, hi) in r["paired"].items():
                mlflow.log_metrics({name: mean, f"{name}_lo": lo, f"{name}_hi": hi})
            mlflow.log_metrics(r["simulated"])
            mlflow.log_artifact(str(CHART))
    print(f"Logged {len(results)} runs (role=rerank) to experiment {EXPERIMENT}")


if __name__ == "__main__":
    main()
