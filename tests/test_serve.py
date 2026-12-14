"""Step 10 serving: parity with the offline models, fallback, limits, MLflow round trip.

Hand-made history (6 events), TestClient (no server, no network) and a
temporary SQLite store in tmp_path (never the real mlruns/). No real data.

History (all events inside the 3-day popularity window):
    user 1: views 10 (Sep 1), 11 (Sep 2)
    user 2: views 11 (Sep 2), carts 12 (Sep 3)
    user 3: views 12, 13 (Sep 3)
    popularity (distinct users): 11 and 12 (2 each), 10 and 13 (1 each)
        -> [11, 12, 10, 13]   (ties go to the smaller item_id)
    user 1, k=3: recently viewed [11, 10] + popularity fill 12 -> [11, 10, 12]
    unknown user 99, k=3: popularity alone -> [11, 12, 10]
"""

from datetime import UTC, datetime

import numpy as np
import polars as pl
import pytest
from fastapi.testclient import TestClient
from mlflow.tracking import MlflowClient

from recsys.baselines import bar
from recsys.data import EVENT_TYPE
from recsys.holdout import CREDIT_WEIGHT
from recsys.rerank import CreditRerank
from recsys.serve import (
    RUN_ID_VARIABLE,
    build_app,
    create_app,
    fit_bundle,
    latency_summary,
    load_bundle,
    log_bundle,
    resolve_commit,
)

USERS = [1, 2, 3, 99]  # 99 is unknown


def at(day: int) -> datetime:
    return datetime(2015, 9, day, 12, tzinfo=UTC)


def history() -> pl.DataFrame:
    rows = [
        (at(1), 1, 10, "view"),
        (at(2), 1, 11, "view"),
        (at(2), 2, 11, "view"),
        (at(3), 2, 12, "addtocart"),
        (at(3), 3, 12, "view"),
        (at(3), 3, 13, "view"),
    ]
    frame = pl.DataFrame(
        rows, schema=["timestamp", "user_id", "item_id", "event"], orient="row"
    )
    return frame.select(
        pl.col("timestamp").cast(pl.Datetime("ms", "UTC")),
        pl.col("user_id").cast(pl.Int64),
        pl.col("item_id").cast(pl.Int64),
        pl.col("event").cast(EVENT_TYPE),
        pl.lit(None, dtype=pl.Int64).alias("transaction_id"),
    )


class OpenRisk:
    """Fixed RiskModel: line 1,000 and no default risk, so every item survives.

    With the empty catalog every item has the same price and commission, so
    profit is equal everywhere and the credit list keeps the champion's order.
    """

    def credit_line(self, user_ids: np.ndarray) -> np.ndarray:
        return np.full(len(user_ids), 1000.0)

    def p_default(
        self, user_ids: np.ndarray, item_ids: np.ndarray, prices: np.ndarray
    ) -> np.ndarray:
        return np.zeros(len(user_ids))


def first_list(recommendations: pl.DataFrame) -> list[int]:
    """One user's list from a recommend() frame; a user left out gets []."""
    if recommendations.is_empty():
        return []
    return recommendations["items"].to_list()[0]


def as_dict(recommendations: pl.DataFrame) -> dict[int, list[int]]:
    return dict(
        zip(
            recommendations["user_id"].to_list(),
            recommendations["items"].to_list(),
            strict=True,
        )
    )


@pytest.fixture
def client() -> TestClient:
    return TestClient(build_app(fit_bundle(history(), risk=OpenRisk()), "test-run"))


def get(client: TestClient, user_id: int, k: int, credit: bool = False) -> dict:
    params = {"user_id": user_id, "k": k, "credit": str(credit).lower()}
    response = client.get("/recommend", params=params)
    assert response.status_code == 200
    return response.json()


def test_a_known_user_gets_exactly_the_offline_champion_list(client):
    body = get(client, user_id=1, k=3)
    offline = first_list(bar().fit(history()).recommend([1], 3))
    assert body["items"] == offline == [11, 10, 12]
    assert body["user_known"] is True
    assert body["credit"] is False
    assert body["model"] == "recently_viewed+popularity_last_3_days"
    assert "simulated" not in body


def test_credit_gets_exactly_the_offline_rerank_list_and_says_simulated(client):
    offline = CreditRerank(bar(), risk=OpenRisk(), weight=CREDIT_WEIGHT)
    offline.fit(history())
    for user in USERS:
        body = get(client, user_id=user, k=3, credit=True)
        assert body["items"] == first_list(offline.recommend([user], 3))
    assert get(client, user_id=1, k=3, credit=True)["items"] == [11, 10, 12]
    assert body["credit"] is True
    assert body["model"].endswith("+credit_w0.1")
    assert "SIMULATED" in body["simulated"]


def test_an_unknown_user_gets_the_popularity_fallback(client):
    body = get(client, user_id=99, k=3)
    assert body["items"] == [11, 12, 10]
    assert body["user_known"] is False


def test_k_outside_1_to_50_and_a_missing_user_are_rejected(client):
    assert client.get("/recommend", params={"user_id": 1, "k": 0}).status_code == 422
    assert client.get("/recommend", params={"user_id": 1, "k": 51}).status_code == 422
    assert client.get("/recommend", params={"k": 3}).status_code == 422


def test_health_reports_the_run_and_the_fitted_data(client):
    body = client.get("/health").json()
    assert body["run_id"] == "test-run"
    assert body["fitted_through"] == at(3).isoformat()  # the last history event
    assert body["events"] == 6
    assert body["known_users"] == 3


# --- MLflow: log, load, refuse ----------------------------------------------


def store(tmp_path) -> str:
    return f"sqlite:///{tmp_path / 'mlflow.db'}"


def test_a_logged_bundle_loads_back_with_identical_lists(tmp_path):
    original = fit_bundle(history())  # the SIMULATED stub, as served
    tracking_uri = store(tmp_path)

    run_id = log_bundle(tracking_uri, original, commit="abc1234")
    loaded = load_bundle(tracking_uri, run_id)

    for name in ("champion", "credit"):
        before = getattr(original, name).recommend(USERS, 3)
        after = getattr(loaded, name).recommend(USERS, 3)
        assert as_dict(after) == as_dict(before)
    assert loaded.fitted_through == original.fitted_through
    assert loaded.known_users == original.known_users
    assert (tmp_path / "artifacts").is_dir()  # files stay next to the test store
    run = MlflowClient(tracking_uri).get_run(run_id)
    assert run.data.tags["role"] == "serving"
    assert run.data.tags["mlflow.source.git.commit"] == "abc1234"
    assert run.data.metrics["events"] == 6
    assert run.data.params["credit.weight"] == "0.1"


def test_a_run_without_role_serving_is_refused(tmp_path):
    tracking_uri = store(tmp_path)
    client = MlflowClient(tracking_uri)
    experiment_id = client.create_experiment(
        "recsys-val", artifact_location=(tmp_path / "val").as_uri()
    )
    run_id = client.create_run(experiment_id, tags={"fold": "val"}).info.run_id
    with pytest.raises(ValueError, match="role=serving"):
        load_bundle(tracking_uri, run_id)


def test_the_server_refuses_to_start_without_a_pinned_run(monkeypatch):
    monkeypatch.delenv(RUN_ID_VARIABLE, raising=False)
    with pytest.raises(RuntimeError, match=RUN_ID_VARIABLE):
        create_app()


def test_an_image_commit_is_trusted_only_when_git_cannot_answer():
    # No .git (a Docker image): git says ("unknown", dirty); the build-time id is used.
    assert resolve_commit(("unknown", True), "abc123") == ("abc123", False)
    # No .git and no id given: still refused.
    assert resolve_commit(("unknown", True), "") == ("unknown", True)
    assert resolve_commit(("unknown", True), None) == ("unknown", True)
    # Git answers: its answer wins, even with an id set (a dirty tree stays dirty).
    assert resolve_commit(("def456", True), "abc123") == ("def456", True)
    assert resolve_commit(("def456", False), "abc123") == ("def456", False)


def test_latency_summary_on_1_to_100_ms():
    summary = latency_summary([float(value) for value in range(1, 101)])
    assert summary["requests"] == 100
    assert summary["p50"] == pytest.approx(50.5)
    assert summary["p95"] == pytest.approx(95.05)
    assert summary["p99"] == pytest.approx(99.01)
