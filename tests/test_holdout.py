"""Step 9 holdout: the frozen readings, the run-once guard and the MLflow runs.

Readings: hand-made CIs at their boundaries. Guard and logging: a temporary
SQLite MLflow store in tmp_path (never the real mlruns/) and hand-made
per-user frames. No real data.
"""

import polars as pl
from mlflow.tracking import MlflowClient

from recsys.baselines import bar
from recsys.holdout import (
    CHAMPION,
    CREDIT,
    TEST_EXPERIMENT,
    already_scored,
    log_runs,
    near_threshold,
    paired_reading,
    tables,
    target_reading,
)
from recsys.rerank import CreditRerank
from recsys.split import SEGMENT


def test_paired_is_better_only_when_the_lower_bound_is_above_zero():
    assert paired_reading((0.05, 0.001, 0.10)) == "better"


def test_paired_lower_bound_exactly_at_zero_is_a_tie():
    # The val business w0.1 case: +0.044 [0.000, 0.131].
    assert paired_reading((0.044, 0.0, 0.131)) == "tie"


def test_paired_is_worse_when_the_upper_bound_is_below_zero():
    assert paired_reading((-0.071, -0.092, -0.001)) == "worse"


def test_target_lower_bound_exactly_at_one_is_cannot_tell():
    assert target_reading((1.4, 1.0, 1.8)) == "cannot tell"


def test_target_is_above_when_the_lower_bound_is_above_one():
    assert target_reading((1.4, 1.001, 1.8)) == "above"


def test_target_is_below_when_the_upper_bound_is_below_one():
    assert target_reading((0.6, 0.3, 0.999)) == "below"


def test_a_bound_within_0001_of_zero_is_near():
    assert near_threshold((0.044, 0.0005, 0.131), 0.0)


def test_a_bound_0002_from_zero_is_not_near():
    assert not near_threshold((0.044, 0.002, 0.131), 0.0)


def test_near_works_for_the_one_dollar_threshold_on_either_bound():
    assert near_threshold((0.7, 0.4, 0.9995), 1.0)  # upper bound near $1
    assert not near_threshold((1.021, 0.573, 1.552), 1.0)  # val business w0.1


# --- Run-once guard and MLflow runs -----------------------------------------


def store(tmp_path) -> str:
    return f"sqlite:///{tmp_path / 'mlflow.db'}"


def add_run(tracking_uri: str, fold: str) -> str:
    client = MlflowClient(tracking_uri)
    experiment = client.get_experiment_by_name(TEST_EXPERIMENT)
    experiment_id = (
        client.create_experiment(TEST_EXPERIMENT)
        if experiment is None
        else experiment.experiment_id
    )
    return client.create_run(experiment_id, tags={"fold": fold}).info.run_id


def test_an_empty_store_has_nothing_scored(tmp_path):
    assert already_scored(store(tmp_path)) == []


def test_the_guard_finds_a_test_run(tmp_path):
    uri = store(tmp_path)
    add_run(uri, "test")
    assert len(already_scored(uri)) == 1


def test_the_guard_ignores_a_val_run(tmp_path):
    uri = store(tmp_path)
    add_run(uri, "val")
    assert already_scored(uri) == []


def test_a_deleted_test_run_still_counts(tmp_path):
    # Deleting the runs must not reopen the test fold.
    uri = store(tmp_path)
    MlflowClient(uri).delete_run(add_run(uri, "test"))
    assert len(already_scored(uri)) == 1


def per_user(recall: list[float], profit: list[float]) -> pl.DataFrame:
    """Users 1, 2 returning; 3, 4 new. ndcg equals recall."""
    return pl.DataFrame(
        {
            "user_id": [1, 2, 3, 4],
            "segment": ["returning", "returning", "new", "new"],
            "recall": recall,
            "ndcg": recall,
            "realized_profit": profit,
        },
        schema={
            "user_id": pl.Int64,
            "segment": SEGMENT,
            "recall": pl.Float64,
            "ndcg": pl.Float64,
            "realized_profit": pl.Float64,
        },
    )


def test_log_runs_writes_one_run_per_model_and_target(tmp_path):
    # Returning users: the credit model loses every hit (recall 1 -> 0) and
    # earns more (2 -> 3). Constant per-user values make every CI a point.
    frames = {
        CHAMPION: per_user([1.0, 1.0, 0.0, 0.0], [2.0, 2.0, 0.0, 0.0]),
        CREDIT: per_user([0.0, 0.0, 0.0, 0.0], [3.0, 3.0, 0.0, 0.0]),
    }
    results = {"primary": tables(frames), "business": tables(frames)}
    models = {CHAMPION: bar(), CREDIT: CreditRerank(bar(), weight=0.1)}
    uri = store(tmp_path)

    log_runs(uri, results, models, commit="abc1234", dirty=False)

    runs = already_scored(uri)
    assert len(runs) == 4  # 2 models x 2 targets
    by_key = {(r.data.tags["role"], r.data.tags["target"]): r for r in runs}
    credit, champion = by_key["credit", "business"], by_key["champion", "business"]

    assert credit.data.tags["headline"] == "true"
    assert by_key["credit", "primary"].data.tags["headline"] == "false"
    assert credit.data.tags["mlflow.source.git.commit"] == "abc1234"
    assert credit.data.params["credit.weight"] == "0.1"
    assert credit.data.metrics["users_returning"] == 2
    assert credit.data.metrics["recall_returning"] == 0.0
    assert credit.data.metrics["sim_realized_profit_returning"] == 3.0
    assert credit.data.metrics["paired_recall_returning"] == -1.0
    assert credit.data.tags["verdict.paired_recall_returning"] == "worse"
    assert credit.data.tags["verdict.sim_paired_realized_profit_returning"] == "better"
    assert champion.data.tags["verdict.sim_realized_profit_returning"] == "above"
    # Paired is credit - champion: the champion's run has none.
    assert not any(key.startswith("paired_") for key in champion.data.metrics)
