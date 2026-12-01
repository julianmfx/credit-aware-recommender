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

Profit is measured two ways. ``shown`` assumes the user buys whatever is shown,
so it rewards high-margin items nobody wants. ``realized`` counts only the
recommended items the user really carted or bought (real outcome, simulated
price): expected profit = P(buy) x profit, so relevance is half of profit.
Realized profit is the decision metric; the business target (purchases) is
where profit really happens.

Example (credit line 150; base order A, B, C):
    B costs 300 > 150 -> dropped.
    A: relevance 1.0, value 0.48;  C (rank 2): relevance 0.5, value 1.0.
    weight 0   -> A 1.00, C 0.50 -> A first.
    weight 0.5 -> A 0.74, C 0.75 -> C first.

Run: uv run python -m recsys.rerank   (val fold, both targets; never the test fold)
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
from recsys.metrics import K, bootstrap_ci, evaluate, paired_bootstrap
from recsys.recommender import Recommender
from recsys.risk import SEED, Pricing, RiskModel, StubRisk
from recsys.split import TARGETS, drop_bots, folds, ground_truth
from recsys.tracking import (
    EXPERIMENT,
    MLRUNS_DIR,
    SEGMENTS,
    TRACKING_URI,
    paired_metrics,
    score_metrics,
)

POOL = 50  # base candidates per user; tier 1 keeps ~40% of them, still > K
WEIGHTS = (0.0, 0.1, 0.25, 0.5, 1.0)
CHART = ROOT_DIR / "docs" / "step8_sensitivity.png"
# Label placement (offset in points, horizontal alignment): w0, w0.1 and
# w0.25 sit close together, so labels go to different sides; centred labels
# stay over their own point instead of drifting toward a neighbour.
LABEL_OFFSETS = {
    0.0: (8, -14, "left"),
    0.1: (8, 8, "left"),
    0.25: (0, 10, "center"),
    0.5: (0, -18, "center"),
    1.0: (8, 6, "left"),
}

SNAPSHOT_SCHEMA = {
    "item_id": pl.Int64,
    "timestamp": pl.Datetime("ms", "UTC"),
    "category_id": pl.Int64,
}


def lists(slots: pl.DataFrame, user_ids: Sequence[int]) -> pl.DataFrame:
    """Slots -> ``user_id, items`` in the requested order; users with no slot left out."""
    grouped = slots.group_by("user_id", maintain_order=True).agg(
        pl.col("item_id").alias("items")
    )
    requested = pl.DataFrame(
        {"user_id": list(user_ids)}, schema={"user_id": pl.Int64}
    )
    return requested.join(grouped, on="user_id", how="inner", maintain_order="left")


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
        return lists(self.slots(user_ids, k), user_ids)




def _earned() -> pl.Expr:
    """Profit of a slot; an item above the user's line cannot be financed: 0."""
    return (
        pl.when(pl.col("price") <= pl.col("line")).then(pl.col("profit")).otherwise(0.0)
    )


def _shown(slots: pl.DataFrame, user_ids: Sequence[int]) -> dict[str, float]:
    """SIMULATED quality of the shown lists, averaged over every graded user.

    shown_profit assumes the user buys what is shown (position-weighted like
    NDCG). It ignores whether the user wants the item, so it overstates
    profit-heavy lists; ``realized`` is the decision metric.
    """
    discount = 1 / (pl.col("position") + 2).log(2)
    per_user = slots.group_by("user_id").agg(
        (_earned() * discount).sum().alias("profit"),
        pl.len().alias("length"),
    )
    everyone = (
        pl.DataFrame({"user_id": list(user_ids)}, schema={"user_id": pl.Int64})
        .join(per_user, on="user_id", how="left")
        .fill_null(0)
    )
    return {
        "sim_shown_profit": float(everyone["profit"].mean()),
        "sim_list_length": float(everyone["length"].mean()),
        "sim_p_default": float(slots["p_default"].mean()),
        "sim_above_line_share": float((slots["price"] > slots["line"]).mean()),
    }


def realized(slots: pl.DataFrame, truth: pl.DataFrame) -> pl.DataFrame:
    """Per user: profit of the recommended items the user REALLY carted or bought.

    Whether a sale happened is real (the fold's window); its price, commission
    and risk are SIMULATED. Not position-weighted: a hit happened wherever it
    sat. One row per truth user (``user_id, segment, realized_profit``), 0 for
    users with no hit, sorted by user_id like ``evaluate``.
    """
    relevant = truth.select("user_id", pl.col("relevant").alias("item_id")).explode(
        "item_id"
    )
    hits = slots.join(relevant, on=["user_id", "item_id"], how="semi")
    per_user = hits.group_by("user_id").agg(_earned().sum().alias("realized_profit"))
    return (
        truth.select("user_id", "segment")
        .join(per_user, on="user_id", how="left")
        .with_columns(pl.col("realized_profit").fill_null(0.0))
        .sort("user_id")
    )


def realized_metrics(
    per_user: pl.DataFrame, reference: pl.DataFrame
) -> dict[str, float]:
    """Mean realized profit with 95% CI, and paired vs the champion, per segment.

    Segments: all, returning, new (``tracking.SEGMENTS``). New users get the
    popularity fill, filtered by their own credit line and re-ranked; the $1
    target is judged on returning users only, so ``new`` is reported, not judged.
    """
    logged = {}
    for segment in SEGMENTS:
        mine, theirs = per_user, reference
        if segment != "all":
            mine = mine.filter(pl.col("segment") == segment)
            theirs = theirs.filter(pl.col("segment") == segment)
        name = f"sim_realized_profit_{segment}"
        mean, lo, hi = bootstrap_ci(mine["realized_profit"].to_numpy())
        logged |= {name: mean, f"{name}_lo": lo, f"{name}_hi": hi}
        mean, lo, hi = paired_bootstrap(mine, theirs, "realized_profit")
        paired = f"sim_paired_realized_profit_{segment}"
        logged |= {paired: mean, f"{paired}_lo": lo, f"{paired}_hi": hi}
    return logged


def _chart(panels: dict[str, list[dict[str, object]]], path: Path) -> None:
    """Recall (real) vs realized profit (SIMULATED), one panel per target."""
    import matplotlib

    matplotlib.use("Agg")  # file output only, no window
    import matplotlib.pyplot as plt

    text, muted, grid, blue = "#191919", "#666666", "#e5e5e5", "#257de0"
    red = "#ec4647"
    figure, axes_row = plt.subplots(1, len(panels), figsize=(12, 4.8), dpi=150)
    for axes, (target, rows) in zip(axes_row, panels.items(), strict=True):
        sweep = [row for row in rows if row["use_filter"]]
        reference = [row for row in rows if not row["use_filter"]]
        for row in sweep:  # CI whiskers first, under the line
            axes.plot(
                [row["recall"]] * 2,
                [row["profit_lo"], row["profit_hi"]],
                color=blue,
                alpha=0.35,
                linewidth=2,
                zorder=2,
            )
        axes.plot(
            [row["recall"] for row in sweep],
            [row["profit"] for row in sweep],
            color=blue,
            linewidth=2,
            marker="o",
            markersize=8,
            markeredgecolor="white",
            markeredgewidth=2,
            label="credit filter + profit weight (95% CI)",
            zorder=3,
        )
        for row in sweep:
            dx, dy, align = LABEL_OFFSETS.get(row["weight"], (8, 6, "left"))
            axes.annotate(
                f"w={row['weight']:g}",
                (row["recall"], row["profit"]),
                textcoords="offset points",
                xytext=(dx, dy),
                ha=align,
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
                label="champion, no filter",
                zorder=3,
            )
        axes.axhline(
            1.0,
            color=red,
            linewidth=1.5,
            linestyle="--",
            label="cost per user: $1 (infra, ops, marketing)",
            zorder=1,  # under the points and whiskers
        )
        axes.set_title(f"{target} target", color=text, fontsize=10, loc="left")
        axes.set_xlabel("Recall@10, returning users (real outcomes)", color=text)
        axes.set_ylabel("Realized profit per user, returning (SIMULATED)", color=text)
        axes.grid(color=grid, linewidth=1)
        axes.set_axisbelow(True)
        for side in ("top", "right"):
            axes.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            axes.spines[side].set_color(grid)
        axes.tick_params(colors=muted)
        axes.legend(frameon=False, labelcolor=text, fontsize=8, loc="best")
    figure.suptitle(
        "Credit re-rank on the champion, val fold: profit of real hits"
        " (prices, lines and risk are SIMULATED, not client data)",
        color=text,
        fontsize=11,
        x=0.01,
        ha="left",
    )
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def _short(name: str, champion: str) -> str:
    return name.removeprefix(f"{champion}+")


def main() -> None:
    pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=3, fmt_str_lengths=70)
    print("Recall and hits are real events; prices, lines and risk are SIMULATED.")

    events = drop_bots(pl.read_parquet(EVENTS_PARQUET))
    val, _ = folds(events)  # the test fold is never used while developing
    snapshots = pl.read_parquet(CATEGORIES_PARQUET)

    champion = bar().fit(val.history)
    # The no-filter setting equals the champion exactly (checked by the paired
    # 0.000 row); it is the profit reference because its slots carry prices.
    settings = [CreditRerank(bar(), snapshots, weight=0.0, use_filter=False)]
    settings += [CreditRerank(bar(), snapshots, weight=weight) for weight in WEIGHTS]
    for model in settings:
        model.fit(val.history)

    results: dict[str, list[dict[str, object]]] = {}
    for target in TARGETS:
        truth = ground_truth(val, target)
        users = truth["user_id"].to_list()
        champion_scored = evaluate(champion.recommend(users, K), truth)
        reference = None
        rows = []
        for model in settings:
            slots = model.slots(users, K)
            scored = evaluate(lists(slots, users), truth)
            per_user = realized(slots, truth)
            if reference is None:
                reference = per_user
            rows.append(
                {
                    "model": model,
                    "scores": score_metrics(scored),
                    "paired": paired_metrics(scored, champion_scored),
                    "simulated": _shown(slots, users)
                    | realized_metrics(per_user, reference),
                }
            )
        results[target] = rows

        print(
            f"\n{target} target, real outcome: recall@{K};"
            f" paired = model - {champion.name}"
        )
        print(
            pl.DataFrame(
                [
                    {
                        "model": _short(r["model"].name, champion.name),
                        "recall_all": r["scores"]["recall_all"],
                        "recall_returning": r["scores"]["recall_returning"],
                        "returning_lo": r["scores"]["recall_returning_lo"],
                        "returning_hi": r["scores"]["recall_returning_hi"],
                        "paired_returning": r["paired"]["paired_recall_returning"][0],
                        "paired_lo": r["paired"]["paired_recall_returning"][1],
                        "paired_hi": r["paired"]["paired_recall_returning"][2],
                    }
                    for r in rows
                ]
            )
        )
        print(f"{target} target, SIMULATED profit (returning users for realized)")
        print(
            pl.DataFrame(
                [
                    {
                        "model": _short(r["model"].name, champion.name),
                        "shown": r["simulated"]["sim_shown_profit"],
                        "realized": r["simulated"]["sim_realized_profit_returning"],
                        "lo": r["simulated"]["sim_realized_profit_returning_lo"],
                        "hi": r["simulated"]["sim_realized_profit_returning_hi"],
                        "paired": r["simulated"][
                            "sim_paired_realized_profit_returning"
                        ],
                        "paired_lo": r["simulated"][
                            "sim_paired_realized_profit_returning_lo"
                        ],
                        "paired_hi": r["simulated"][
                            "sim_paired_realized_profit_returning_hi"
                        ],
                        "realized_all": r["simulated"]["sim_realized_profit_all"],
                        "above_line": r["simulated"]["sim_above_line_share"],
                    }
                    for r in rows
                ]
            )
        )

    _chart(
        {
            target: [
                {
                    "weight": r["model"].weight,
                    "use_filter": r["model"].use_filter,
                    "recall": r["scores"]["recall_returning"],
                    "profit": r["simulated"]["sim_realized_profit_returning"],
                    "profit_lo": r["simulated"]["sim_realized_profit_returning_lo"],
                    "profit_hi": r["simulated"]["sim_realized_profit_returning_hi"],
                }
                for r in rows
            ]
            for target, rows in results.items()
        },
        CHART,
    )
    print(f"\nChart: {CHART.relative_to(ROOT_DIR)}")

    MLRUNS_DIR.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    for target, rows in results.items():
        for r in rows:
            model = r["model"]
            with mlflow.start_run(run_name=f"{model.name} | {target}"):
                mlflow.set_tags(
                    {
                        "fold": "val",
                        "target": target,
                        "model": model.name,
                        "role": "rerank",
                        "simulated": "true",
                    }
                )
                mlflow.log_params({"k": K, **model.params()})
                mlflow.log_metrics(r["scores"])
                for name, (mean, lo, hi) in r["paired"].items():
                    mlflow.log_metrics(
                        {name: mean, f"{name}_lo": lo, f"{name}_hi": hi}
                    )
                mlflow.log_metrics(r["simulated"])
                mlflow.log_artifact(str(CHART))
    runs = sum(len(rows) for rows in results.values())
    print(f"Logged {runs} runs (role=rerank) to experiment {EXPERIMENT}")


if __name__ == "__main__":
    main()
