"""MLflow tracking and the champion gate (step 7).

One MLflow run per model and target on the val fold. Each run logs the
model's params, recall and NDCG with 95% CIs per segment, and (challengers
only) the paired difference against the champion.

Gate: a challenger is promoted only if its paired recall difference against
the champion, returning users, primary target, has a 95% CI lower bound
above zero. Touching zero is not enough.

Runs are stored locally in a SQLite file (no server). To browse them:
    uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db

Run: uv run python -m recsys.tracking   (val fold only; never the test fold)
"""

import mlflow
import polars as pl

from recsys.baselines import bar, baselines, challengers
from recsys.config import ROOT_DIR
from recsys.data import EVENTS_PARQUET
from recsys.metrics import METRICS, K, bootstrap_ci, evaluate, paired_bootstrap
from recsys.recommender import Recommender
from recsys.split import TARGETS, drop_bots, folds, ground_truth

MLRUNS_DIR = ROOT_DIR / "mlruns"  # git-ignored
TRACKING_URI = f"sqlite:///{MLRUNS_DIR / 'mlflow.db'}"
EXPERIMENT = "recsys-val"

SEGMENTS = ("all", "returning", "new")
GATE_TARGET, GATE_SEGMENT, GATE_METRIC = "primary", "returning", "recall"


def promoted(paired: tuple[float, float, float]) -> bool:
    """The gate: (mean, lo, hi) of challenger - champion; promote only if lo > 0."""
    _mean, lo, _hi = paired
    return lo > 0


def _segment(per_user: pl.DataFrame, segment: str) -> pl.DataFrame:
    return per_user if segment == "all" else per_user.filter(pl.col("segment") == segment)


def _score_metrics(per_user: pl.DataFrame) -> dict[str, float]:
    """recall_returning, recall_returning_lo, recall_returning_hi, ... per segment."""
    logged = {}
    for segment in SEGMENTS:
        values = _segment(per_user, segment)
        logged[f"users_{segment}"] = values.height
        for metric in METRICS:
            mean, lo, hi = bootstrap_ci(values[metric].to_numpy())
            name = f"{metric}_{segment}"
            logged |= {name: mean, f"{name}_lo": lo, f"{name}_hi": hi}
    return logged


def _paired_metrics(
    per_user: pl.DataFrame, champion: pl.DataFrame
) -> dict[str, tuple[float, float, float]]:
    """paired_recall_returning -> (mean, lo, hi), challenger - champion, per segment."""
    return {
        f"paired_{metric}_{segment}": paired_bootstrap(
            _segment(per_user, segment), _segment(champion, segment), metric
        )
        for segment in SEGMENTS
        for metric in METRICS
    }


def main() -> None:
    MLRUNS_DIR.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    events = drop_bots(pl.read_parquet(EVENTS_PARQUET))
    val, _ = folds(events)  # the test fold is never used while developing

    champion = bar()
    models: list[Recommender] = [*baselines(), champion, *challengers()]
    print(f"Val fold: fit on {val.history.height:,} history events")
    for model in models:
        model.fit(val.history)  # once; both targets reuse the fit

    gate_rows = []
    for target in TARGETS:
        truth = ground_truth(val, target)
        users = truth["user_id"].to_list()
        scored = {m.name: evaluate(m.recommend(users, K), truth) for m in models}

        for model in models:
            is_champion = model.name == champion.name
            with mlflow.start_run(run_name=f"{model.name} | {target}"):
                mlflow.set_tags(
                    {
                        "fold": "val",
                        "target": target,
                        "model": model.name,
                        "role": "champion" if is_champion else "challenger",
                    }
                )
                mlflow.log_params({"k": K, **model.params()})
                mlflow.log_metrics(_score_metrics(scored[model.name]))
                if is_champion:
                    continue  # paired with itself is 0 by definition

                paired = _paired_metrics(scored[model.name], scored[champion.name])
                for name, (mean, lo, hi) in paired.items():
                    mlflow.log_metrics({name: mean, f"{name}_lo": lo, f"{name}_hi": hi})

                if target == GATE_TARGET:
                    gate = paired[f"paired_{GATE_METRIC}_{GATE_SEGMENT}"]
                    passed = promoted(gate)
                    mlflow.set_tag("gate", "promoted" if passed else "not_promoted")
                    gate_rows.append(
                        {
                            "model": model.name,
                            "difference": gate[0],
                            "ci_lo": gate[1],
                            "ci_hi": gate[2],
                            "promoted": passed,
                        }
                    )
        print(f"Logged {len(models)} runs for the {target} target")

    pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=3, fmt_str_lengths=60)
    gate_table = pl.DataFrame(gate_rows)
    print(
        f"\nGate: paired {GATE_METRIC}@{K}, {GATE_SEGMENT} users, {GATE_TARGET} target,"
        f" model - {champion.name}; promoted if ci_lo > 0"
    )
    print(gate_table)

    winners = gate_table.filter(pl.col("promoted"))
    if winners.is_empty():
        print(
            f"Champion stays: {champion.name}"
            f" (0 of {gate_table.height} challengers promoted)"
        )
    else:
        # More than one could pass; the gate only says "better than the champion",
        # so picking among them is a separate, explicit decision.
        print(f"Promoted ({winners.height}): {winners['model'].to_list()}")


if __name__ == "__main__":
    main()
