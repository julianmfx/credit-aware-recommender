"""Serving the champion over HTTP (step 10): train once, log to MLflow, load, serve.

Study project, not a production recommender. Training and serving are
separate: ``train`` fits the models and logs them as a file in an MLflow run;
the server only loads the run whose id is pinned in RECSYS_MODEL_RUN_ID and
never fits anything. Nothing changes until the pin changes. (Production: a
registry alias ``models:/recsys@champion`` replaces the environment variable,
and MLflow's pyfunc format replaces the plain pickle.)

Data: every event up to the end of the export (bots dropped). Evaluation is
closed, so there is no window left to protect; step 9 evaluated the
procedure "refit on all history before the cutoff", and its numbers are the
quality to quote (primary recall@10, returning users: 0.154 [0.126, 0.183]).

Example (champion, k=3):
    GET /recommend?user_id=10&k=3         -> [A, B, P1]    user_known: true
        A, B: user 10's recently viewed items; P1: 3-day popularity fill
    GET /recommend?user_id=999999999&k=3  -> [P1, P2, P3]  user_known: false
    GET /recommend?user_id=10&k=3&credit=true -> credit re-rank (weight 0.1)
        on the SIMULATED stub; the list can be shorter than k

Run: uv run python -m recsys.serve train     (fit + log; prints the run id)
     export RECSYS_MODEL_RUN_ID=<run id>
     uv run uvicorn recsys.serve:create_app --factory   (serve)
     uv run python -m recsys.serve latency   (p50 / p95 / p99, in-process)
"""

import argparse
import os
import pickle
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import numpy as np
import polars as pl
from fastapi import FastAPI, Query
from mlflow.entities import Metric, Param
from mlflow.tracking import MlflowClient
from pydantic import BaseModel

from recsys.baselines import bar
from recsys.catalog import CATEGORIES_PARQUET
from recsys.data import EVENTS_PARQUET
from recsys.holdout import CREDIT_WEIGHT, git_state
from recsys.metrics import K
from recsys.recommender import Recommender
from recsys.rerank import POOL, CreditRerank
from recsys.risk import RiskModel
from recsys.split import END, drop_bots
from recsys.tracking import MLRUNS_DIR, TRACKING_URI

if TYPE_CHECKING:  # for the type hint only; never imported at run time
    from fastapi.testclient import TestClient

SERVING_EXPERIMENT = "recsys-serving"
RUN_ID_VARIABLE = "RECSYS_MODEL_RUN_ID"
MODEL_FILE = "model.pkl"
IMAGE_COMMIT_VARIABLE = "RECSYS_IMAGE_COMMIT"
MAX_K = POOL  # the credit re-rank looks at 50 candidates, so k cannot exceed it
SIMULATED_NOTE = (
    "prices, credit lines and P(default) come from a SIMULATED stub, not client data"
)

BUDGET_MS = 50.0  # p99 per request, in-process; fixed before measuring
WARMUP = 50  # requests sent first in each group and not timed
TIMED = 1_000  # timed requests per group
LATENCY_SEED = 42


@dataclass(frozen=True)
class ServingBundle:
    """Everything the server needs, saved as one file in an MLflow run."""

    champion: Recommender
    credit: CreditRerank
    known_users: frozenset[int]  # users with any event in the fitted history
    fitted_through: datetime  # the last event the models saw
    events: int


def fit_bundle(
    history: pl.DataFrame,
    snapshots: pl.DataFrame | None = None,
    risk: RiskModel | None = None,
) -> ServingBundle:
    """Fit the champion and the champion + credit re-rank (weight 0.1) once.

    ``risk``: None is the SIMULATED stub (served); tests pass a fixed one.
    """
    champion = bar()
    # The credit model re-ranks this same champion object: fitting it fits the
    # champion, and the saved file holds one copy of the user lists, not two.
    credit = CreditRerank(champion, snapshots, risk=risk, weight=CREDIT_WEIGHT)
    credit.fit(history)
    return ServingBundle(
        champion=champion,
        credit=credit,
        known_users=frozenset(history["user_id"].unique().to_list()),
        fitted_through=history["timestamp"].max(),
        events=history.height,
    )


def _artifact_location(tracking_uri: str) -> str:
    """Artifacts next to the SQLite file, so a test store keeps its files in tmp_path.

    sqlite:////a/b/mlflow.db -> file:///a/b/artifacts/recsys-serving
    """
    database = Path(tracking_uri.removeprefix("sqlite:///"))
    return (database.parent / "artifacts" / SERVING_EXPERIMENT).as_uri()


def log_bundle(tracking_uri: str, bundle: ServingBundle, commit: str) -> str:
    """Log one ``role=serving`` run in ``recsys-serving`` with the bundle file.

    Returns the run id (the value to pin in RECSYS_MODEL_RUN_ID).
    """
    client = MlflowClient(tracking_uri)
    experiment = client.get_experiment_by_name(SERVING_EXPERIMENT)
    experiment_id = (
        client.create_experiment(
            SERVING_EXPERIMENT, artifact_location=_artifact_location(tracking_uri)
        )
        if experiment is None
        else experiment.experiment_id
    )
    tags = {
        "role": "serving",
        "simulated": "true",  # the credit model runs on the stub
        "champion": bundle.champion.name,
        "credit": bundle.credit.name,
        "fitted_through": bundle.fitted_through.isoformat(),
        "mlflow.source.git.commit": commit,
    }
    run_name = f"serving | through {bundle.fitted_through:%Y-%m-%d %H:%M}"
    run_id = client.create_run(experiment_id, run_name=run_name, tags=tags).info.run_id

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / MODEL_FILE
        with path.open("wb") as file:
            pickle.dump(bundle, file, protocol=pickle.HIGHEST_PROTOCOL)
        megabytes = path.stat().st_size / 1e6
        client.log_artifact(run_id, str(path))

    now = int(time.time() * 1000)
    params = bundle.credit.params()  # includes the champion's (its base)
    metrics = {
        "events": bundle.events,
        "known_users": len(bundle.known_users),
        "model_megabytes": megabytes,
    }
    client.log_batch(
        run_id,
        metrics=[Metric(key, float(value), now, 0) for key, value in metrics.items()],
        params=[Param(key, str(value)) for key, value in params.items()],
    )
    client.set_terminated(run_id)  # FINISHED: only now can the run be served
    return run_id


def load_bundle(tracking_uri: str, run_id: str) -> ServingBundle:
    """Download and unpickle the bundle of a finished ``role=serving`` run.

    Refuses any other run, so a val or test run is never served by mistake.
    Pickle runs code while loading: only load files this project wrote.
    """
    client = MlflowClient(tracking_uri)
    run = client.get_run(run_id)
    if run.data.tags.get("role") != "serving":
        raise ValueError(
            f"run {run_id} is not tagged role=serving; only runs logged by"
            " `recsys.serve train` can be served"
        )
    if run.info.status != "FINISHED":
        raise ValueError(
            f"run {run_id} did not finish ({run.info.status}); train again"
        )
    with tempfile.TemporaryDirectory() as folder:
        path = client.download_artifacts(run_id, MODEL_FILE, folder)
        with open(path, "rb") as file:
            bundle = pickle.load(file)
    if not isinstance(bundle, ServingBundle):
        raise TypeError(f"run {run_id} holds {type(bundle).__name__}, not a bundle")
    return bundle


class Recommendation(BaseModel):
    user_id: int
    k: int
    items: list[int]  # best first; a credit list can be shorter than k
    model: str
    user_known: bool  # False: the user gets the popularity fallback alone
    credit: bool
    simulated: str | None = None  # present only when credit=true


def _items(recommendations: pl.DataFrame) -> list[int]:
    """The one requested user's list; a user the model left out gets []."""
    if recommendations.is_empty():
        return []
    return recommendations["items"].to_list()[0]


def build_app(bundle: ServingBundle, run_id: str) -> FastAPI:
    """The API around an already fitted bundle; nothing is fitted here."""
    app = FastAPI(
        title="recsys study API",
        description="Study project, not a production recommender.",
    )
    app.state.bundle = bundle
    app.state.run_id = run_id

    @app.get(
        "/recommend", response_model=Recommendation, response_model_exclude_none=True
    )
    def recommend(
        user_id: int,
        k: Annotated[int, Query(ge=1, le=MAX_K)] = K,
        credit: bool = False,
    ) -> Recommendation:
        model = bundle.credit if credit else bundle.champion
        return Recommendation(
            user_id=user_id,
            k=k,
            items=_items(model.recommend([user_id], k)),
            model=model.name,
            user_known=user_id in bundle.known_users,
            credit=credit,
            simulated=SIMULATED_NOTE if credit else None,
        )

    @app.get("/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "run_id": run_id,
            "champion": bundle.champion.name,
            "credit": bundle.credit.name,
            "fitted_through": bundle.fitted_through.isoformat(),
            "events": bundle.events,
            "known_users": len(bundle.known_users),
            "simulated": SIMULATED_NOTE,
        }

    return app


def create_app() -> FastAPI:
    """The real app (uvicorn --factory): loads the run pinned in RECSYS_MODEL_RUN_ID."""
    run_id = os.environ.get(RUN_ID_VARIABLE)
    if not run_id:
        raise RuntimeError(
            f"{RUN_ID_VARIABLE} is not set: run"
            " `uv run python -m recsys.serve train` and export the run id it prints"
        )
    return build_app(load_bundle(TRACKING_URI, run_id), run_id)


def latency_summary(milliseconds: Sequence[float]) -> dict[str, float]:
    """Request count and p50 / p95 / p99 (numpy's default linear interpolation)."""
    values = np.asarray(milliseconds, dtype=np.float64)
    p50, p95, p99 = np.percentile(values, [50, 95, 99])
    return {
        "requests": len(milliseconds),
        "p50": float(p50),
        "p95": float(p95),
        "p99": float(p99),
    }


def _timed_requests(
    client: TestClient, user_ids: Sequence[int], credit: bool
) -> list[float]:
    """Milliseconds per request; the first WARMUP requests are sent but not timed."""
    milliseconds = []
    for position, user_id in enumerate(user_ids):
        params = {"user_id": user_id, "k": K, "credit": str(credit).lower()}
        started = time.perf_counter_ns()
        response = client.get("/recommend", params=params)
        elapsed = (time.perf_counter_ns() - started) / 1e6
        if response.status_code != 200:
            raise RuntimeError(f"user {user_id}: HTTP {response.status_code}")
        if position >= WARMUP:
            milliseconds.append(elapsed)
    return milliseconds


def resolve_commit(
    state: tuple[str, bool], image_commit: str | None
) -> tuple[str, bool]:
    """(commit, dirty) to log. A Docker image has no .git, so git cannot answer
    ("unknown", dirty); then the commit id given at build time is trusted.
    When git does answer, its answer always wins."""
    commit, dirty = state
    if commit == "unknown" and image_commit:
        return image_commit, False
    return commit, dirty


def train() -> None:
    commit, dirty = resolve_commit(git_state(), os.environ.get(IMAGE_COMMIT_VARIABLE))
    if dirty:  # checked before any data is read
        raise SystemExit(
            "Uncommitted changes: commit first, so the logged commit is the code"
            " that fitted the served model."
        )
    print("Served model: fitted on every event up to the end of the export")
    print("(evaluation is closed; quote the step-9 numbers for its quality)")

    events = drop_bots(pl.read_parquet(EVENTS_PARQUET))
    history = events.filter(pl.col("timestamp") < END)  # the whole export
    snapshots = pl.read_parquet(CATEGORIES_PARQUET)

    started = time.perf_counter()
    bundle = fit_bundle(history, snapshots)
    fit_seconds = time.perf_counter() - started

    MLRUNS_DIR.mkdir(exist_ok=True)
    run_id = log_bundle(TRACKING_URI, bundle, commit)
    run = MlflowClient(TRACKING_URI).get_run(run_id)

    print(f"Events fitted:  {bundle.events:,}   (expected 2,739,048)")
    print(f"Known users:    {len(bundle.known_users):,}   (expected 1,407,540)")
    print(f"Fitted through: {bundle.fitted_through:%Y-%m-%d %H:%M:%S} UTC")
    print(f"Champion:       {bundle.champion.name}")
    print(f"Credit:         {bundle.credit.name}  (SIMULATED stub)")
    print(f"Fit:            {fit_seconds:.1f} s")
    print(f"Model file:     {run.data.metrics['model_megabytes']:.1f} MB")
    print(f"Logged run {run_id} in {SERVING_EXPERIMENT}, commit {commit[:7]}")
    print("\nPin it:")
    print(f"   export {RUN_ID_VARIABLE}={run_id}")


def latency() -> None:
    # Imported here, not at the top: only latency needs the test client, so
    # train and the uvicorn server never import it (nor print its warning).
    from fastapi.testclient import TestClient

    started = time.perf_counter()
    app = create_app()
    load_seconds = time.perf_counter() - started
    bundle: ServingBundle = app.state.bundle
    print(f"Loaded run {app.state.run_id} in {load_seconds:.1f} s (no fitting)")

    known = np.sort(
        np.fromiter(bundle.known_users, dtype=np.int64, count=len(bundle.known_users))
    )
    count = WARMUP + TIMED
    rng = np.random.default_rng(LATENCY_SEED)
    first_unknown = int(known[-1]) + 1  # above every known id: never seen
    groups = {
        "known": rng.choice(known, size=count, replace=False).tolist(),
        "unknown": list(range(first_unknown, first_unknown + count)),
    }

    client = TestClient(app)
    example = groups["known"][0]
    print(f"\nExample, known user {example}, k={K}:")
    for credit in ("false", "true"):
        params = {"user_id": example, "k": K, "credit": credit}
        print(f"   credit={credit}: {client.get('/recommend', params=params).json()}")

    rows = []
    for users, user_ids in groups.items():
        for credit in (False, True):
            summary = latency_summary(_timed_requests(client, user_ids, credit))
            rows.append(
                {"users": users, "credit": credit}
                | summary
                | {"within_budget": summary["p99"] < BUDGET_MS}
            )
    table = pl.DataFrame(rows)

    pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=2)
    print(
        f"\nLatency per request, ms: {WARMUP} warm-up + {TIMED:,} timed per group,"
        " in-process (TestClient: no network; a real deployment adds it)"
    )
    print(table)
    over = table.filter(~pl.col("within_budget"))
    if over.is_empty():
        print(
            f"Verdict: within budget (p99 < {BUDGET_MS:g} ms)"
            f" in all {table.height} groups"
        )
    else:
        print(
            f"Verdict: OVER budget (p99 < {BUDGET_MS:g} ms) in {over.height} of"
            f" {table.height} groups"
        )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("train", "latency"))
    args = parser.parse_args(argv)
    if args.command == "train":
        train()
    else:
        latency()


if __name__ == "__main__":
    # Run main() from the imported module, not from __main__: pickle records
    # each class's module, and a ServingBundle saved as __main__.ServingBundle
    # could not be loaded by uvicorn, which imports recsys.serve.
    from recsys.serve import main as imported_main

    imported_main()
