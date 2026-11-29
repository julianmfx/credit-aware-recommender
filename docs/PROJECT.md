# Credit-aware recommender: project notes

Living document for the one-day study project built to prepare for the client ML Engineer (RecSys) interview. It records the goal, the decisions already made, how to run things, and progress by step.

> This is a **study project**, not a production system. Never present it as a recommender shipped to production.

## Goal

Build a small version of the funnel from the interview's system-design answer, evaluated honestly:

```
popularity / recently-viewed baselines
  -> item-item cosine + ALS retrieval (implicit feedback)
  -> re-ranking: margin x risk with a credit-line filter (RiskModel stub)
  -> FastAPI /recommend with popularity fallback
```

Evaluation: temporal split, non-personalized baselines, Recall@K / NDCG@K, bootstrap confidence intervals over users, a leakage test, and a segment breakdown (new vs. returning users).

## Decisions made

| Topic | Decision | Why |
|---|---|---|
| Dataset | RetailRocket (Kaggle `retailrocket/ecommerce-dataset`) | Separate view / add-to-cart / purchase events let us measure how noisy each signal is; very sparse, like BNPL |
| Simulated data | Never in training features or the main results table | Results must come from real data only |
| Credit layer | Re-ranking stage behind a `RiskModel` interface with a seeded, clearly labelled stub (allies and price by category, credit tier, P(default)) | Mirrors "plug in the credit team's model"; it is the client differentiator |
| Targets | Primary: add-to-cart **or** purchase. Business: purchase only | 90%+ of buyers buy once; purchase-only is too sparse to be the main target |
| Time boundaries | Cut at 03:00 UTC | The export starts and ends at 03:00 UTC, i.e. midnight in UTC+3 |
| Position bias / IPS | Documented as not possible | RetailRocket has no impression logs |
| Kubernetes, LightGBM ranker | Out of scope for the day; interview talking points | Time |

**Never cut:** temporal split, baselines, bootstrap CIs, leakage test, README.
**Protected:** credit re-ranking stage.
**Cut order if behind:** FAISS benchmark -> FastAPI -> item-item cosine.

## Environment

- Repo uses a bare repo + worktrees layout: `recommender-system-container/.bare` and the `main/` worktree. All commands run from `main/`.
- Python 3.14, managed with `uv`. Package name `recsys`, source in `src/recsys/`.
- Data lives in `main/data/` (git-ignored). Other worktrees symlink to it: `ln -s ../main/data data`. `RECSYS_DATA_DIR` overrides the location (CI will point it at a fixture).
- `.env` (git-ignored) holds `KAGGLE_API_TOKEN`.

## Modules

| File | Purpose | Run |
|---|---|---|
| `src/recsys/config.py` | Paths: `ROOT_DIR`, `ENV_FILE`, `DATA_DIR`, `RAW_DIR`, `PROCESSED_DIR` | imported only |
| `src/recsys/download.py` | Downloads the dataset from Kaggle with the Bearer token from `.env`; extracts only expected files | `uv run recsys-download` (add `--all` for item properties) |
| `src/recsys/data.py` | Cleans `events.csv` into `data/processed/events.parquet` and prints the step-1 checkpoint | `uv run python -m recsys.data` |

Run modules with `uv run python -m recsys.<module>`, not `uv run recsys.<module>` (uv only runs commands or `.py` paths) and not by file path (breaks relative imports and can shadow the standard library).

## Data

| File (`data/raw/`) | Rows | Notes |
|---|---|---|
| `events.csv` | 2,756,101 | `timestamp` (epoch ms), `visitorid`, `event`, `itemid`, `transactionid` |
| `category_tree.csv` | 1,669 | category -> parent |
| `item_properties_part1.csv` + `part2.csv` | 20,275,902 | Time-stamped snapshots; only `categoryid` and `available` are readable, the rest is hashed. The only source of item -> category. Needs a point-in-time join. Used in step 8. |

`data/processed/events.parquet` columns: `timestamp` (UTC datetime), `user_id`, `item_id`, `event` (Enum: view, addtocart, transaction), `transaction_id`.

## Progress

| # | Step | Status |
|---|---|---|
| 1 | Repo and data | Done |
| 2 | Signal noise, bot cap, split windows, eval users, already-seen share (`explore.py`) | **Next** |
| 3 | `split.py`, `metrics.py`, bootstrap, leakage test, CI fixture | |
| 4 | Baselines on both targets | |
| 5 | Item-item cosine | |
| 6 | ALS with per-event weights | |
| 7 | MLflow tracking and `champion` gate (CI must exclude zero) | |
| 8 | Re-ranking: `RiskModel` stub, credit-line filter, sensitivity chart | |
| 9 | FastAPI and latency (p50/p95/p99) | |
| 10 | CI: ruff and pytest on the fixture | |
| 11 | README (45 min) | |
| — | FAISS benchmark (exact vs. HNSW vs. IVF) | Only if time is left |

## Step 1 results

| Check | Result |
|---|---|
| Exact duplicates removed | 460 |
| Events | view 2,664,218 · addtocart 68,966 (2.6% of views) · transaction 22,457 rows (32.6% of add-to-carts) |
| Time range | 2015-05-03 03:00 UTC -> 2015-09-18 03:00 UTC (138 days) |
| Users / items | 1,407,580 / 235,061 (matrix ~0.0008% filled) |
| Events per user | median 1 · q0.9 3 · q0.99 13 · max 7,757 |
| Top users | 7,757; 4,328; 3,024; 2,474; 2,410 events (likely bots) |
| Buyers | 11,719 (0.83% of users) |
| Transactions per buyer | median 1 · q0.9 1 |
| Buyers with any earlier event | 99.0% (mostly same-session views; not the same as history before a split date) |

What it means: views are 97% of the data but the weakest signal; collaborative filtering will struggle for most users, so popularity will be hard to beat; a handful of heavy users can distort popularity and ALS, so they need a cap; new and returning users must be reported separately.

## Step 2 spec

See [`step-02-explore.md`](step-02-explore.md).
