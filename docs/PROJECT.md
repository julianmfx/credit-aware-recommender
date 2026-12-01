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
| MLflow store (step 7) | Local SQLite file `mlruns/mlflow.db`; no tracking server, no Docker, no model registry, no Airflow | One person, one laptop, fixed dataset. Production would use a shared server (Postgres + S3), a registry alias `champion`, and a scheduler; switching is one line (`TRACKING_URI`). Interview talking points |
| Final test evaluation (decided before step 8; weight fixed after step 8) | Step 9, after every val choice is frozen. Only two models: the champion `recently_viewed+popularity_last_3_days`, and `recently_viewed+popularity_last_3_days+credit_w0.1` (credit filter + profit weight 0.1, chosen on val in step 8 by realized profit). Refit on `test.history`, score the test window once, no changes afterwards. The tied ALS fill is **not** scored on test | Scoring several models on test and keeping the best is tuning on test; with a ±0.01 paired CI, the winner would be noise |
| Credit re-rank (step 8) | `CreditRerank` on the champion: pool 50, credit-line filter on, profit weight **0.1**; stub: lognormal price per category (median 60, sigma 1), 20 allies with commission 0.05-0.25, tiers 40/30/20/10% with lines 50/150/400/1000 and base risk 0.12/0.07/0.04/0.02, P(default) = base x (1 + price/line), seed 42. The champion gate does not apply | Rule: highest realized profit (profit of real hits, simulated prices), ties broken by recall. w0.1 is highest on both targets and keeps the filter-only recall. 0.25 was first chosen on shown profit, a flawed metric that assumes users buy whatever is shown; replaced on val once realized profit was measured, which the write-up must say. The gate does not apply because the re-rank buys credit safety with recall; it is not trying to win on recall |
| Realized-profit target (after step 8) | Realized profit should be **greater than $1 per user** (README). Realized profit = among returning users over the last 14 days, the profit the recommendations they received generated per user | Infrastructure, operations and marketing cost about $1 per user (total cost / total users). Break-even on each sale is 0 (expected defaults are already subtracted); $1 is the cost each user must also cover. Model choice stays a paired comparison between models; the target says whether the result pays for itself |
| Champion gate (step 7) | `tracking.promoted`: promote only if the paired recall@10 CI (challenger - champion), returning users, primary target, has lower bound > 0 (touching zero fails) | A rule in code, so no model is argued in; the CI must show a real gain, not a tie |
| Bots (step 2) | Drop users with >= 100 events in one local day **and** no purchases (40 users) | Crawler behaviour; costs 0 purchases |
| Heavy buyers (step 2) | Keep users with >= 100 events in one day who buy (96 users) in training and evaluation; only a robustness check without them | Their purchases are real demand (24% of all transactions) |
| Split windows (step 2) | train < 2015-08-21 · val < 2015-09-04 · test < 2015-09-18, all at 03:00 UTC | 108 / 14 / 14 days; val and test balanced |
| Already-seen items (step 2) | Allowed in recommendations | Filtering them would lose 3.5-6.6% of reachable hits for no gain |
| Comparison rule (steps 4-6) | Paired bootstrap of each challenger against the current champion; the primary target on returning users decides; business target and all users reported alongside | Pairing cancels user difficulty; only returning users can differ between personalized models |
| Model shapes (steps 5-6) | Each personalized model is scored twice: alone with a 3-day popularity fill, and as the fill after recently viewed | Alone tests "can it replace recently viewed"; as the fill tests "does it beat popularity in the empty slots" |
| ALS settings (step 6) | Add-to-cart weight 30 (tuned on val from {5, 15, 30}); view 1, transaction 30, 64 factors, regularization 0.01, 15 iterations, seed 42 fixed | Weight 30 best; 5 worse with a paired CI below zero, 15 tied |
| Champion after step 7 | `recently_viewed+popularity_last_3_days` (primary recall@10: 0.259 returning, 0.046 all, 0.016 new) | Confirmed by the gate: 0 of 7 challengers promoted. Item-item and ALS tie it at best as the fill (-0.009 and -0.004, CIs contain zero) and lose clearly alone |
| How the server gets its model (step 10) | **Load, not refit**: `recsys.serve train` fits and logs one `role=serving` run (pickled bundle) in experiment `recsys-serving`; the server loads only the run id pinned in `RECSYS_MODEL_RUN_ID` and never fits | Keeps training and serving apart, every server copy runs the same file, and each run records its commit and data. Fits "no model registry": the pinned run id plays the role of the alias `champion` (production: `models:/recsys@champion`, a one-line change of the load path; MLflow's pyfunc format instead of a plain pickle). A refit would give the same lists here (fixed export, deterministic fit) |
| Data for the served model (step 10) | Every event up to the end of the export (2015-09-18 03:00 UTC), bots dropped: 2,739,048 events | Evaluation is closed, so no window is left to protect; same logic as the step-9 refit one step further (train -> train + val -> everything). Fresh data matters (3-day popularity drifts, recently viewed needs the latest views). The served fit is never scored itself; step 9 is the estimate of the procedure, and its numbers are the quality to quote |
| Latency budget (step 10, fixed before measuring) | p99 < 50 ms per request, in-process (`TestClient`, no network), 1,000 timed requests per group after 50 warm-up | A recommender is one call among several while a page loads; 50 ms is a common, simple choice, not a measured requirement |

**Never cut:** temporal split, baselines, bootstrap CIs, leakage test, README.
**Protected:** credit re-ranking stage.
**Cut order if behind:** FAISS benchmark -> FastAPI (item-item cosine, previously last on this list, is done).

## Environment

- Repo uses a bare repo + worktrees layout: `recommender-system-container/.bare` and the `main/` worktree. All commands run from `main/`.
- Python 3.14, managed with `uv`. Package name `recsys`, source in `src/recsys/`.
- Data lives in `main/data/` (git-ignored). Other worktrees symlink to it: `ln -s ../main/data data`. `RECSYS_DATA_DIR` overrides the location. CI needs no data: the tests never read `data/` (step 11).
- `.env` (git-ignored) holds `KAGGLE_API_TOKEN`. Only `download.py` loads it; `uv run` and pytest do not.
- `README.md` holds only the realized-profit definition and its $1 target until step 12; `pyproject.toml` declares it, so the package build fails without it. Step 12 must also say that prices, credit lines and risk come from the stub.
- CPU: 8 cores x 2 hardware threads = 16 logical CPUs. `ALS.fit` limits OpenBLAS to 1 thread with `threadpoolctl` (implicit already uses all cores; 16 x 16 threads would oversubscribe). The model is created inside the limit because implicit checks the thread count in its constructor.

## How we work

- Explain concepts slowly, with one small worked example traced end to end, before or after code. Answer "why" honestly, including "it's a convention".
- Keep explanations **short**: one idea at a time, one tiny worked example, then what to write and the checkpoints. This is the most important working rule.
- Give a spec first, in that same short shape. The user may write the code or ask for it.
- "Add" a file = only write it. Do not run, lint or execute anything that produces results; explain what it does, give the commands and the expected checkpoint numbers. The user runs it and pastes the output.
- Run modules with `uv run python -m recsys.<module>` from `main/`; tests with `uv run pytest -v`; lint with `uv run ruff check src tests`.
- Never abbreviate names (`transaction`, not `txn`; `heavy_count`, not `heavy_n`).
- Conventional Commits with a precise body that records the numbers. Commit only when asked; otherwise suggest the message.
- Never print test-fold numbers while developing; all comparisons use the val fold.

## Modules

| File | Purpose | Run |
|---|---|---|
| `src/recsys/config.py` | Paths: `ROOT_DIR`, `ENV_FILE`, `DATA_DIR`, `RAW_DIR`, `PROCESSED_DIR` | imported only |
| `src/recsys/download.py` | Downloads the dataset from Kaggle with the Bearer token from `.env`; extracts only expected files | `uv run recsys-download` (add `--all` for item properties) |
| `src/recsys/data.py` | Cleans `events.csv` into `data/processed/events.parquet` and prints the step-1 checkpoint | `uv run python -m recsys.data` |
| `src/recsys/explore.py` | One-off step-2 analysis (not part of the pipeline): signal noise, bot profile, split windows, eval users, already-seen share | `uv run python -m recsys.explore` |
| `src/recsys/split.py` | `VAL_START` / `TEST_START` / `END`, `TARGETS`, `SEGMENT`; `drop_bots`, `heavy_buyers` (flag on history only), `Fold` (`history` / `window`), `folds`, `ground_truth`, `cold_item_share` | `uv run python -m recsys.split` (fold checkpoint) |
| `src/recsys/metrics.py` | `recall_at_k`, `ndcg_at_k` (K = 10), `evaluate` (one row per ground-truth user), `summarize` (means with 95% CIs), `bootstrap_ci`, `paired_bootstrap` | `uv run python -m recsys.metrics` (sanity checkpoint) |
| `src/recsys/recommender.py` | `Recommender` protocol: `name`, `fit(history)`, `recommend(user_ids, k)` -> `user_id`, `items`, `params()` -> settings keyed `<name>.<argument>`; `WithFallback(primary, fallback)` fills short lists from a second model and merges both parts' params | imported only |
| `src/recsys/baselines.py` | `Popularity(lookback_days)` (distinct users per item), `RecentlyViewed` (lists sorted by user_id, found by binary search since step 10); model lists `baselines()`, `bar()` (the champion), `challengers()`; `main()` scores them all on the val fold, pairs each challenger against the bar, and runs the heavy-buyer check (terminal only, no MLflow) | `uv run python -m recsys.baselines` |
| `src/recsys/item_item.py` | `ItemItem`: summed cosine over the user's history items, self-similarity removed; sparse, scored per chunk of users without building the item x item matrix | imported only |
| `src/recsys/als.py` | `ALS(addtocart_weight)`: implicit ALS (`implicit`, CPU), confidence = 1 + summed event weights per pair, seen items allowed; `main()` tunes the add-to-cart weight on the val fold | `uv run python -m recsys.als` |
| `src/recsys/tracking.py` | MLflow tracking (also used by `rerank`). `promoted(paired)` (the champion gate); `main()` fits every model once and logs one MLflow run per model and target on the val fold (params, recall/NDCG with CIs per segment, paired differences against the champion, `gate` tag), then prints the gate table and verdict; `score_metrics` / `paired_metrics` are reused by `rerank` | `uv run python -m recsys.tracking`; browse with `uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db` (experiment `recsys-val`, Runs tab, not Traces) |
| `src/recsys/catalog.py` | `build()` keeps the `categoryid` snapshots from `item_properties` -> `data/processed/item_categories.parquet`; `categories_at(snapshots, cutoff)`: latest category strictly before the cutoff (point in time) | `uv run python -m recsys.catalog` (coverage checkpoint) |
| `src/recsys/risk.py` | SIMULATED stub: `Pricing(categories)` (price, ally, commission per category; median defaults for unknown items; `lookup` by binary search since step 10), `RiskModel` protocol (`credit_line`, `p_default`), `StubRisk` (tier from a hash of user_id) | `uv run python -m recsys.risk` (SIMULATED summary) |
| `src/recsys/rerank.py` | `CreditRerank(base, snapshots, risk, weight, use_filter, pool)`: filter by credit line, score = (1 - w) x position relevance + w x normalized profit; `slots()` shows the numbers behind each slot; `main()` sweeps the weight on the champion for both targets, prints real recall and SIMULATED shown vs realized profit (realized = profit of real hits, with CIs and paired vs the champion), saves `docs/step8_sensitivity.png` (one panel per target), logs `role=rerank` MLflow runs | `uv run python -m recsys.rerank` |
| `src/recsys/holdout.py` | Step 9, the test fold scored once. `paired_reading`, `target_reading`, `near_threshold` (the frozen rules as code); `main()` fits the champion and the champion + `credit_w0.1` on the fold's history, prints recall/NDCG with CIs per segment, credit - champion paired (recall, NDCG, realized profit) and realized profit vs $1, each with its verdict. `--fold val` (default) is a rehearsal that logs nothing; `--fold test` stops if `recsys-test` already holds a `fold=test` run (deleted runs included) or the git tree is dirty, then scores and logs 4 runs | `uv run python -m recsys.holdout` (val rehearsal); `--fold test` was run once (commit `3a37b91`) and now only prints "already scored" |
| `src/recsys/serve.py` | Step 10, serving. `fit_bundle` (champion + `credit_w0.1`, fitted once; the credit model re-ranks the same champion object), `log_bundle` / `load_bundle` (one `role=serving` run in `recsys-serving` with `model.pkl`; loading refuses runs not tagged `role=serving` or not finished), `build_app` (`GET /recommend?user_id&k=10&credit=false`, k 1-50, `user_known`, the SIMULATED note when `credit=true`; `GET /health`), `create_app` (loads the run pinned in `RECSYS_MODEL_RUN_ID`), `latency_summary`. `train` refuses a dirty git tree; `latency` prints p50/p95/p99 for known/unknown users x credit off/on and the verdict vs the budget | `uv run python -m recsys.serve train`, then `export RECSYS_MODEL_RUN_ID=<run id>`; `uv run python -m recsys.serve latency`; serve with `uv run uvicorn recsys.serve:create_app --factory` (docs at `/docs`) |
| `.github/workflows/ci.yml` | Step 11, CI: on every push and pull request, a fresh `ubuntu-latest` machine runs `uv sync --locked`, `uv run ruff check src tests`, `uv run pytest -v`; no data, `.env` or MLflow server | runs on GitHub once the repo is pushed; local equivalent: the same three commands |
| `tests/` | `conftest.py` (in-code fixture + canary), `test_metrics.py`, `test_split.py`, `test_leakage.py`, `test_item_item.py`, `test_als.py`, `test_tracking.py`, `test_catalog.py`, `test_risk.py`, `test_rerank.py`, `test_holdout.py`, `test_serve.py` | `uv run pytest -v` |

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
| 2 | Signal noise, bot cap, split windows, eval users, already-seen share (`explore.py`) | Done |
| 3 | `split.py`, `metrics.py`, bootstrap, leakage test, CI fixture | Done |
| 4 | Baselines on both targets | Done |
| 5 | Item-item cosine | Done |
| 6 | ALS with per-event weights | Done |
| 7 | MLflow tracking and `champion` gate (CI must exclude zero) | Done |
| 8 | Re-ranking: `RiskModel` stub, credit-line filter, sensitivity chart | Done |
| 9 | Final test evaluation: champion and champion + credit re-rank (weight 0.1), refit on train + val, scored once | Done |
| 10 | FastAPI and latency (p50/p95/p99); decide refit-at-startup vs. MLflow registry alias `champion` | Done |
| 11 | CI: ruff and pytest on the fixture | Workflow written; first CI run pending a push (no remote yet) |
| 12 | README (45 min) | Done |
| — | FAISS benchmark (exact vs. HNSW vs. IVF) | Only if time is left |

## Step 1 results

| Check | Result |
|---|---|
| Exact duplicates removed | 460 |
| Events | view 2,664,218 · addtocart 68,966 (2.6% of views) · transaction 22,457 rows (32.6% of add-to-carts) |
| Time range | 2015-05-03 03:00 UTC -> 2015-09-18 03:00 UTC (138 days) |
| Users / items | 1,407,580 / 235,061 (matrix ~0.0008% filled) |
| Events per user | median 1 · q0.9 3 · q0.99 13 · max 7,757 |
| Top users | 7,757; 4,328; 3,024; 2,474; 2,410 events (thought to be bots; step 2 showed most are heavy buyers) |
| Buyers | 11,719 (0.83% of users) |
| Transactions per buyer | median 1 · q0.9 1 |
| Buyers with any earlier event | 99.0% (mostly same-session views; not the same as history before a split date) |

What it means: views are 97% of the data but the weakest signal; collaborative filtering will struggle for most users, so popularity will be hard to beat; a handful of heavy users can distort popularity and ALS, so they need a cap; new and returning users must be reported separately.

## Step 2 results

Spec: [`step-02-explore.md`](step-02-explore.md). Produced by `uv run python -m recsys.explore`.

### a. Signal noise (2,145,179 user-item pairs)

| Metric | Count | Value |
|---|---|---|
| P(cart \| view) | 45,390 / 2,132,127 | 2.1% |
| P(transaction \| view), precision of a view | 18,738 / 2,132,127 | 0.9% |
| P(transaction \| cart), precision of a cart | 18,942 / 62,025 | 30.5% |
| Purchases preceded by a view, recall | 18,738 / 21,270 | 88.1% |
| Purchases preceded by a cart, recall | 18,942 / 21,270 | 89.1% |

An add-to-cart predicts a purchase about 34x better than a view. Views come before almost every purchase, but 99% of views lead to nothing. About 11-12% of purchased pairs have no earlier view or cart (logging gap or same-millisecond tie).

### b. Bots vs heavy buyers

Busiest local day per user: q0.99 = 9 · q0.999 = 28 · q0.9999 = 95 · max = 422 events.

| Threshold (events in one day) | Users | With no purchases | % of events | Transactions | % of transactions |
|---|---|---|---|---|---|
| 100 | 136 | 40 | 3.5% | 4,218 | 23.9% |
| 200 | 35 | 6 | 1.6% | 1,902 | 10.8% |
| 500 | 0 | 0 | 0% | 0 | 0% |

Capping on volume alone would throw away real purchases, so the profile split the flagged users by behaviour:

| Group | Users | Views only | Transactions | Mean items / event | Transactions / active day (mean · median · max) |
|---|---|---|---|---|---|
| Bot (>= 100 in a day, no purchases) | 40 | 23 | 0 | 0.72 | 0 |
| Heavy buyer (>= 100 in a day, buys) | 96 | 0 | 4,218 | 0.59 | 5.08 · 4.88 · 19.0 |
| Other buyer | 11,623 | 0 | 13,454 | 0.39 | 0.79 · 1.00 · 7.8 |

- Bots open most pages once (high items per event) and never buy. Dropping them removes 16,593 events (0.6%: ~16,151 views and 442 add-to-carts) and **no purchases**.
- Heavy buyers place about 5 orders per active day, roughly 6x a normal buyer. Likely resellers, B2B buyers or one cookie shared by many people (call center, kiosk). Two patterns: one-day bursts (e.g. 19 orders in 1 day) and sustained activity (e.g. 33 days at 8.4 per day).
- Neither ratio separates the groups cleanly (they overlap), so the rule uses purchases, not the ratios.

### c. Split windows (bots removed)

| Split | Rows | Users | Items | view | addtocart | transaction |
|---|---|---|---|---|---|---|
| train (108 days) | 2,249,744 | 1,152,755 | 213,832 | 2,175,426 | 55,836 | 18,482 |
| val (14 days) | 244,541 | 141,765 | 72,115 | 235,963 | 6,500 | 2,078 |
| test (14 days) | 244,763 | 142,011 | 71,555 | 236,678 | 6,188 | 1,897 |

Transactions add up to 22,457, the full step-1 total. Keeping heavy buyers adds 13% more training purchases than a plain cap at 200 would have.

### d. Evaluation users (at least one target event in the window)

| Window | Target | Returning | New | Total |
|---|---|---|---|---|
| val | primary (cart or transaction) | 485 | 3,409 | 3,894 |
| val | business (transaction) | 193 | 938 | 1,131 |
| test | primary (cart or transaction) | 516 | 3,131 | 3,647 |
| test | business (transaction) | 199 | 858 | 1,057 |

Returning = any event before the window start (test history includes val). 86% of evaluation users are new, so only non-personalized methods can serve them. Personalized models are judged on about 500 (primary) or 200 (business) returning users. At Recall@K ≈ 0.10 the 95% CI is about ±2.6 points with n = 516 and ±4.2 with n = 199.

### e. Already-seen share (test window, distinct user-item target pairs)

| Target | Pairs | Seen before TEST_START (batch) | Seen earlier in the window (real-time only) | Either |
|---|---|---|---|---|
| primary | 5,889 | 3.5% | 67.4% | 67.9% |
| business | 1,827 | 6.6% | 96.5% | 96.9% |

Purchases are decided within the session: 96.5% of purchased pairs were viewed or carted earlier in the same window, but only 6.6% before it. A nightly batch model can't see that; a real-time "recently viewed" feature would. Using test-window events breaks the batch protocol, so in-window recency stays out of the main results table (talking point, or a separate per-event protocol).

### Decisions for the next steps

| Decision | Value | Used in |
|---|---|---|
| Bot rule | >= 100 events in one local day and no purchases -> drop | 3 |
| Heavy buyers | Keep in training and evaluation. Flag = >= 100 events in a day and at least one purchase, computed only on history before the window (no leakage); used only for a robustness check (main metric with and without them) | 3 |
| Popularity | Counts distinct users per item, not events, so a few heavy users can't dominate it | 4 |
| Recall@K | Divide by min(K, number of relevant items), so heavy buyers with many target items aren't scored near zero by construction | 3 |
| Model comparisons | Paired bootstrap over users (model minus baseline on the same users); the `champion` gate requires that CI to exclude zero | 3, 7 |
| Targets | Primary (add-to-cart or purchase) is the main table and the champion gate; business (purchase) is secondary, reported with its wider CIs. Always split new vs. returning | 3-8 |
| ALS weights | view 1 · addtocart 30 · transaction 30 as a starting point (precision ratio ≈ 34); tune on val (e.g. addtocart in {5, 15, 30}), never on test | 6 |
| Already-seen items | Allowed; in-window recency excluded from the main batch evaluation | 3-5 |
| Still to measure | Share of test target items never seen in train + val (item cold start) | 3 |

## Step 3 results

### Folds (`uv run python -m recsys.split`)

`drop_bots` removes 40 users and 16,593 events. Every number below matches step 2.

| Fold | History (model input) | Window (graded) | History rows / users / items | Window rows |
|---|---|---|---|---|
| val | train: before 2015-08-21 03:00 UTC | 2015-08-21 -> 2015-09-04 | 2,249,744 / 1,152,755 / 213,832 | 244,541 |
| test | train + val: before 2015-09-04 03:00 UTC | 2015-09-04 -> 2015-09-18 | 2,494,285 / 1,280,294 / 223,671 | 244,763 |

| Fold | Target | Users | Returning | New | Pairs | Cold items |
|---|---|---|---|---|---|---|
| val | primary | 3,894 | 485 | 3,409 | 6,195 | 3.8% |
| val | business | 1,131 | 193 | 938 | 1,978 | 2.6% |
| test | primary | 3,647 | 516 | 3,131 | 5,889 | 5.2% |
| test | business | 1,057 | 199 | 858 | 1,827 | 5.4% |

- **Returning** = any event in the fold's history (new to the *model*, not to the site). **Pairs** = distinct (user, item) target pairs = total length of the `relevant` lists. **Cold items** = pairs whose item has no event in history; no model can hit them, so recall is capped near 95%.
- User cold start (86% of eval users are new) is the hard problem; item cold start (~5%) is minor. No content-based model needed for new items.

### How the folds are used

- **Val fold:** fit candidates on `val.history`, score on the val window, compare with the paired bootstrap; pick the model and its settings (e.g. ALS weights).
- **Test fold:** refit the chosen model on `test.history` (train + val, the freshest data), score on the test window **once**, report. No tuning after looking at test.
- Never print test-fold numbers while developing; sanity checks use the val fold.

### Metrics and bootstrap (`uv run python -m recsys.metrics`)

- Recall@K = hits in the top K / min(K, number of relevant items). NDCG@K = DCG / ideal DCG with discount 1 / log2(position + 2) (0-based); binary relevance; log2 is the standard convention (Järvelin & Kekäläinen 2002), assumed rather than measured because there are no impression logs.
- `evaluate` left-joins from the ground truth: users without recommendations score 0 and stay in the average; users not in the ground truth are ignored; duplicate users or items raise `ValueError`.
- Bootstrap: 1,000 resamples of users with replacement, seed 42, 95% percentile interval; each segment resampled on its own users. The paired bootstrap resamples per-user differences (model minus baseline), which cancels user difficulty; the `champion` gate (step 7) requires its CI to exclude zero. If a bound lands within ~0.001 of zero, rerun with `n_boot=10_000`.

Sanity checks on the val fold, primary target (tests of the tool, not results):

| Fixed recommender | Recall / NDCG | 95% CI |
|---|---|---|
| Returns each user's relevant items | 1.0 / 1.0 | [1.0, 1.0] |
| Returns nothing | 0.0 / 0.0 (all 3,894 users kept) | [0.0, 0.0] |
| Relevant items for even user ids, nothing for odd | 0.498 (all) · 0.495 (returning) | ±0.015 (n = 3,894) · ±0.045 (n = 485) |

The last row matches the textbook width 1.96 x sqrt(0.25 / n), which confirms the bootstrap.

### Tests (`uv run pytest -v`: 30 passed in ~1 s, no real data needed)

- `conftest.py`: about 210 in-code events with the parquet schema; six users built to exercise one rule each (returning, new, bot, heavy buyer, cutoff boundary at exactly `VAL_START`, new in test). Test-only data, never used for results.
- `test_metrics.py` (17): formulas, worked example (NDCG 0.651), `min(K, n)`, top-K truncation, error cases, users without recommendations at 0, segment means, bootstrap reproducibility and edge cases, paired checks.
- `test_split.py` (10): bot vs heavy buyer, history/window partition for both folds, cutoff event in the window, test history includes val, exact ground truth per fold and target, cold-item share 2/3.
- `test_leakage.py` (3): a **canary item** exists only in the test window, bought by five users. Every model in `MODELS` is fit on `fold.history` and must never recommend it; a negative control fit on history + window must recommend it (proves the test can detect leakage). Every new model is added to `MODELS` as a zero-argument factory (see step 4).

### Open items for step 4

- Baselines implement `Recommender`: popularity counted as **distinct users per item**, plus "recently viewed" from history (capped near 3.5% / 6.6% of test pairs, step 2e).
- Add them to `MODELS` in `tests/test_leakage.py`.
- Score on the **val fold**, both targets, all / returning / new, with CIs.
- Robustness check from step 2: main metric with and without the 96 heavy buyers (flag computed on history only).

## Step 4 results

Produced by `uv run python -m recsys.baselines`. **Val fold only**; the test fold was not touched. Recall@10 and NDCG@10, 95% CIs from 1,000 bootstrap resamples of users.

### Models

| Model | What it recommends |
|---|---|
| `popularity` | The same 10 items for everyone: most **distinct users** over all history |
| `popularity_last_3_days` | Same, counting only the last 3 days of history (ends at the latest history event, so the model never needs the cutoff) |
| `recently_viewed` | The user's own history items, newest last interaction first (any event type); users with no history get nothing |
| `recently_viewed+popularity_last_3_days` | `WithFallback`: recently viewed first, empty slots filled with 3-day popularity (the fallback is asked for 2k items so k distinct ones always remain) |

### a. Popularity window (primary target, all 3,894 users)

| Window | Recall | NDCG | Paired vs all-time (recall) | Business recall |
|---|---|---|---|---|
| all history | 0.009 | 0.003 | — | 0.009 |
| 3 days | 0.017 | 0.008 | +0.008 [+0.005, +0.011] | 0.019 |
| 7 days | 0.015 | 0.007 | +0.006 [+0.004, +0.009] | 0.014 |
| 14 days | 0.015 | 0.007 | +0.006 [+0.004, +0.008] | 0.015 |
| 21 days | 0.018 | 0.008 | +0.008 [+0.006, +0.011] | 0.017 |

- Every window beats all-time popularity on both targets (paired CIs above zero). Demand drifts: item 5411 is #1 all-time but #8 over the last 14 days.
- The windows are **tied** with each other: within 0.003, overlapping CIs, and a non-monotonic zig-zag (3 > 7 = 14 < 21) that looks like noise, not a real optimum.
- **3 days kept.** Watch-out: a 3-day ranking rests on little data, so the test-fold refit (last 3 days before 2015-09-04) could land on an unusual weekend or promotion.
- Popularity is still about 180x better than random (10 / 214k items ≈ 0.00005).

### b. Main table, primary target (add-to-cart or purchase)

| Model | All (3,894) | Returning (485) | New (3,409) |
|---|---|---|---|
| popularity (all history) | 0.009 [0.007, 0.012] | 0.018 [0.008, 0.030] | 0.008 [0.005, 0.011] |
| popularity_last_3_days | 0.017 [0.013, 0.021] | 0.030 [0.017, 0.046] | 0.016 [0.012, 0.020] |
| recently_viewed | 0.031 [0.025, 0.036] | 0.245 [0.208, 0.281] | 0.000 |
| **recently_viewed+popularity_last_3_days** | **0.046 [0.040, 0.052]** | **0.259 [0.221, 0.295]** | **0.016 [0.012, 0.020]** |

Recall@10 shown. NDCG@10 for the combination: all 0.033 [0.028, 0.038] · returning 0.215 [0.181, 0.248] · new 0.007.

Paired difference against `popularity_last_3_days` (recall):

| Model | All | Returning |
|---|---|---|
| popularity (all history) | -0.008 [-0.011, -0.005] | -0.012 [-0.022, -0.004] |
| recently_viewed | +0.013 [+0.007, +0.020] | +0.215 [+0.176, +0.252] |
| combination | +0.029 [+0.024, +0.034] | +0.229 [+0.192, +0.264] |

Business target (purchase, 1,131 users: 193 returning, 938 new), recall: 3-day popularity 0.019 · recently viewed 0.052 (returning 0.306) · combination **0.069 [0.054, 0.083]** (returning 0.313 [0.248, 0.384], new 0.018); combination vs 3-day popularity +0.049 [+0.037, +0.062].

Checks that held: recently viewed scores exactly 0 for new users, and its "all" value equals returning x 485 / 3,894; the combination's new-user row is identical to 3-day popularity; its returning score can only be >= recently viewed (the fill uses empty slots only), and it is (0.245 -> 0.259).

### c. Heavy-buyer robustness check

Flag computed on `val.history` only: **90** heavy buyers (of 96 over the whole period); all are returning by construction. Only **9** are graded per target. Scores re-summarized without them (no refit; popularity counts each user once).

| Model, returning users | Primary recall with -> without | Business recall with -> without |
|---|---|---|
| popularity_last_3_days | 0.030 -> 0.029 | 0.026 -> 0.024 |
| recently_viewed | 0.245 -> 0.249 | 0.306 -> 0.321 |
| combination | 0.259 -> 0.264 | 0.313 -> 0.329 |

Every "without" value stays inside the "with" 95% CI (the decision rule; a convention, not a formal test, since the groups share 98% of users): **robust**. Scores rise slightly without them, so heavy buyers were not inflating results: from the totals (485 x 0.259 ≈ 476 x 0.264) the 9 removed users score near zero, plausibly because resellers buy items they never viewed before. Limit: 9 users is a weak check.

### What it means

- Returning users mostly come back for items they already looked at: recently viewed is 8x 3-day popularity on them. NDCG close to recall means "most recent first" is the right order.
- 88% of evaluation users are new and get only popularity; their ceiling from non-personalized methods is about 0.016.
- The combination wins even on all users because the returning gain (+0.215 x 485/3,894 ≈ +0.027) outweighs giving new users nothing in plain recently viewed (-0.016 x 3,409/3,894 ≈ -0.014).

### Tests (`uv run pytest -v`: 38 passed)

- `test_leakage.py`: `MODELS` holds zero-argument factories: `popularity`, `popularity_last_3_days`, `recently_viewed`, the combination; all pass the canary check. `MostPopularStub` removed; the negative control uses `Popularity`.
- `test_split.py`: `heavy_buyers` flags only fixture user 4, and no one when the busy day is outside the history passed in.

### Decisions for step 5

| Decision | Value |
|---|---|
| Reference popularity | `Popularity(lookback_days=3)` |
| The bar | `recently_viewed+popularity_last_3_days`: primary recall@10 **0.259** returning · **0.046** all · 0.016 new |
| Comparison | Paired bootstrap against the bar (not against plain popularity), on all and returning users; primary target decides |
| Heavy buyers | Stay in; re-run the check for each new model |

### Open items for step 5

- Item-item cosine implementing `Recommender`, fit on `val.history` only; wrap it as `WithFallback(ItemItem(), Popularity(lookback_days=3))` so new users still get recommendations.
- Add it to `MODELS` in `tests/test_leakage.py` and to `main()`'s comparison.
- To be useful it must beat 0.259 on returning users; it cannot help new users (no history to start from).

## Step 5 results

Produced by `uv run python -m recsys.baselines`. **Val fold only**; the test fold was not touched. Recall@10 and NDCG@10, 95% CIs from 1,000 bootstrap resamples of users.

### Model

`ItemItem` (`src/recsys/item_item.py`):

- Matrix: users x items from `val.history`, 1 if the user touched the item with any event type (counted once per pair; per-event weights come with ALS in step 6).
- Similarity: `cos(i, j) = users who touched both / sqrt(users of i x users of j)`.
- Score of item j for a user: sum of `cos(i, j)` over the user's history items, minus each item's similarity to itself (always 1). So it returns **neighbours**; a seen item appears only when another seen item votes for it.
- Ranking: scores rounded to 9 decimals (removes floating-point leftovers after subtracting the self-similarity), zeros dropped, ties to the smaller item_id. Users not in history are left out.
- Never builds the 214k x 214k item matrix: scores go through users, `(scaled[rows] @ touched.T) @ scaled` with `scaled` = each item column divided by sqrt(its users), 100 users per chunk.

Worked example (`tests/test_item_item.py`): a user with only A gets [B, C, D]; a user with A and D gets [C, B, A, D], because D's vote for C (0.500) lifts C (0.854) above B (0.707).

| Model | What it recommends |
|---|---|
| `item_item+popularity_last_3_days` | Neighbours of the user's history items; empty slots and new users get 3-day popularity. The step-5 model as decided |
| `recently_viewed+item_item+popularity_last_3_days` | The bar with one change: the slots recently viewed leaves empty go to neighbours first, then 3-day popularity |

### a. Primary target (add-to-cart or purchase), recall@10

| Model | All (3,894) | Returning (485) | New (3,409) |
|---|---|---|---|
| popularity_last_3_days | 0.017 [0.013, 0.021] | 0.030 [0.017, 0.046] | 0.016 |
| **bar: recently_viewed+popularity_last_3_days** | **0.046 [0.040, 0.052]** | **0.259 [0.221, 0.295]** | **0.016** |
| item_item+popularity_last_3_days | 0.024 [0.020, 0.029] | 0.082 [0.061, 0.106] | 0.016 |
| recently_viewed+item_item+popularity_last_3_days | 0.045 [0.039, 0.051] | 0.250 [0.213, 0.287] | 0.016 |

Paired difference against the bar:

| Model | Segment | Recall | NDCG |
|---|---|---|---|
| item_item+popularity | all | -0.022 [-0.027, -0.018] | -0.021 [-0.026, -0.017] |
| item_item+popularity | returning | **-0.177 [-0.213, -0.144]** | -0.169 [-0.200, -0.140] |
| recently_viewed+item_item+popularity | all | -0.001 [-0.002, +0.000] | -0.000 [-0.001, +0.000] |
| recently_viewed+item_item+popularity | returning | **-0.009 [-0.019, +0.001]** | -0.004 [-0.008, -0.000] |

### b. Business target (purchase, 1,131 users: 193 returning, 938 new), recall@10

| Model | All | Returning | Paired vs bar, returning |
|---|---|---|---|
| bar | 0.069 [0.054, 0.083] | 0.313 [0.248, 0.384] | — |
| item_item+popularity | 0.032 [0.022, 0.042] | 0.097 [0.056, 0.140] | -0.216 [-0.276, -0.163] |
| recently_viewed+item_item+popularity | 0.068 [0.053, 0.082] | 0.308 [0.242, 0.379] | -0.005 [-0.018, +0.005] |

### c. Heavy-buyer check

Same 90 flagged users, 9 graded per target. Item-item recall on returning users: primary 0.082 -> 0.084, business 0.097 -> 0.102; the chain: primary 0.250 -> 0.255, business 0.308 -> 0.323. Every "without" value stays inside the "with" CI: **robust**. The 9 heavy buyers score 0.000 with item-item. Limit: no refit, so their co-occurrences still shape everyone's neighbours; this checks grading, not training.

Checks that held: step-4 rows unchanged; both new models score exactly 0.016 on new users (popularity only); the chain's returning score (0.250) is >= recently viewed (0.245); item-item's "all" = (485 x 0.082 + 3,409 x 0.016) / 3,894 = 0.024.

### What it means

- **Item-item alone loses clearly** (-0.177 on returning users, CI below zero). It finds real signal (0.082 vs 0.030 for 3-day popularity, about 2.7x), but it never returns the user's own items, and those are what returning users mostly come back for (recently viewed 0.245).
- **As the fill, it ties and does not win** (-0.009 [-0.019, +0.001]). The chain differs from the bar only in the empty slots after recently viewed, so neighbours fill them slightly worse than 3-day popularity. Likely reasons: neighbours come from all history equally, including items viewed weeks ago, while 3-day popularity tracks current demand (step 4 showed drift); and items sharing one or two users get noisy, high cosine values.
- The chain's NDCG upper bound (-0.000) is within 0.001 of zero; not rerun with 10,000 resamples because recall decides and its point estimate is negative either way.
- **The bar stays at 0.259.** No tuning of minimum support or recency weighting: closing a -0.009 gap enough for a CI that excludes zero is unlikely, and item-item is first on the cut list.
- Interview talking point: in sparse, session-driven data, "what they viewed" plus "what is trending now" beats a neighbourhood model for the top 10. Item-item fits a "similar items" widget on a product page, or as one candidate source for a ranker.

### Tests (`uv run pytest -v`: 47 passed)

- `test_item_item.py` (5): interface, one history item ranks its neighbours (self excluded), every history item votes (and k truncates), an item with no neighbours is never recommended (its user gets an empty list), unknown users are left out.
- `test_leakage.py`: `MODELS` adds `item_item+popularity_last_3_days` and `recently_viewed+item_item+popularity_last_3_days`; both pass the canary check.

### Open items for step 6

- ALS (`implicit`) implementing `Recommender`, fit on `val.history` only, with per-event weights: view 1 · addtocart 30 · transaction 30 as a start; tune addtocart in {5, 15, 30} on val only.
- Keep already-seen items allowed (step-2 decision): turn off the library's default filter of already-liked items.
- Score it both ways, as in step 5: `WithFallback(ALS, Popularity(lookback_days=3))`, and as the fill after recently viewed. Step 5 shows the fill is where a personalized model can realistically win.
- Add both to `MODELS` and to `main()`; paired against the bar; re-run the heavy-buyer check.

## Step 6 results

Produced by `uv run python -m recsys.als` (tuning) and `uv run python -m recsys.baselines` (comparison). **Val fold only**; the test fold was not touched. Recall@10 and NDCG@10, 95% CIs from 1,000 bootstrap resamples of users.

### Model

`ALS` (`src/recsys/als.py`), `implicit.cpu.als.AlternatingLeastSquares`:

- Event weights: view 1 · add-to-cart **tuned** · transaction 30, summed per (user, item) pair. Two views and a cart -> 1 + 1 + 30 = 32.
- Stored value = confidence = **1 + sum** (Hu, Koren & Volinsky 2008). implicit reads a stored value as the confidence of a 1 and gives empty cells confidence 1, so a single view (2) is stronger than nothing.
- Fixed: 64 factors, regularization 0.01, 15 iterations, `random_state=42`, `alpha=1` (confidence already in the matrix). The CPU class by name so a GPU cannot change results.
- `filter_already_liked_items=False`: seen items allowed (step-2 decision; the library removes them by default). Users not in history are left out.
- Scores every item, so a known user always gets k items: with a popularity wrapper, popularity only reaches new users.
- Reproducible: the same seed gave 0.143 in both the tuning run and the comparison run.

### a. Add-to-cart weight (primary target, `WithFallback(ALS(w), Popularity(lookback_days=3))`)

| Cart weight | Returning recall (485) | Returning NDCG | Paired vs 30, recall | Paired vs 30, NDCG |
|---|---|---|---|---|
| 5 | 0.128 [0.100, 0.156] | 0.097 | -0.015 [-0.029, -0.001] | -0.015 [-0.026, -0.006] |
| 15 | 0.133 [0.105, 0.162] | 0.102 | -0.009 [-0.021, +0.001] | -0.011 [-0.018, -0.004] |
| **30** | **0.143 [0.115, 0.172]** | **0.113** | — | — |

- Monotonic: the more a cart counts relative to a view, the better (fits step 2: a cart predicts a purchase ~34x better than a view). **30 kept.**
- Weight 5's upper bound (-0.001) is within 0.001 of zero; not rerun with 10,000 resamples because no weight beat 30 either way.
- The best value is at the edge of the grid, so the optimum may be higher (e.g. 60). Not tried: a few points for ALS alone cannot close the gap to the bar, and each extra value tried on val flatters the val result.

### b. Comparison against the bar, primary target, recall@10

| Model | All (3,894) | Returning (485) | New (3,409) |
|---|---|---|---|
| **bar: recently_viewed+popularity_last_3_days** | **0.046 [0.040, 0.052]** | **0.259 [0.221, 0.295]** | **0.016** |
| als_cart_30+popularity_last_3_days | 0.031 [0.026, 0.037] | 0.143 [0.115, 0.172] | 0.016 |
| recently_viewed+als_cart_30+popularity_last_3_days | 0.045 [0.039, 0.052] | 0.255 [0.216, 0.291] | 0.016 |

Paired difference against the bar:

| Model | Segment | Recall | NDCG |
|---|---|---|---|
| als+popularity | all | -0.014 [-0.018, -0.011] | -0.013 [-0.016, -0.009] |
| als+popularity | returning | **-0.116 [-0.146, -0.086]** | -0.102 [-0.128, -0.075] |
| recently_viewed+als+popularity | all | -0.001 [-0.002, +0.001] | -0.000 [-0.001, +0.000] |
| recently_viewed+als+popularity | returning | **-0.004 [-0.015, +0.006]** | -0.002 [-0.006, +0.003] |

Business target (1,131 users: 193 returning), recall on returning users: als+popularity 0.192, vs the bar -0.122 [-0.169, -0.074]; recently_viewed+als+popularity **0.316**, vs the bar **+0.003 [-0.008, +0.016]** (tie).

### c. Item-item vs ALS, same two shapes (primary, returning)

| Shape | Item-item | ALS |
|---|---|---|
| Alone with popularity fill | 0.082 | **0.143** |
| As the fill after recently viewed, paired vs the bar | -0.009 [-0.019, +0.001] | **-0.004 [-0.015, +0.006]** |

### d. Heavy-buyer check

Same 90 flagged users, 9 graded per target. ALS recall on returning users: primary 0.143 -> 0.145, business 0.192 -> 0.201; the chain: primary 0.255 -> 0.259, business 0.316 -> 0.331. All inside the CI: **robust**. Unlike item-item (0.000), ALS gets a few hits on the 9 heavy buyers (0.022 primary): minor.

### What it means

- **ALS is the better personalized model** (beats item-item in both shapes) **but cannot replace recently viewed**: 0.143 vs 0.245. It learns broad taste ("likes this kind of item"), not "the exact item viewed yesterday", and has no notion of recency.
- **The fill slots leave almost nothing to win.** What each fill adds on top of recently viewed (0.245) on returning users: popularity +0.014, ALS +0.010, item-item +0.005. The fill only matters for returning users with fewer than 10 history items; with 485 users the paired CI is about ±0.01 wide, so the test cannot separate fills this close. A sample-size limit, not proof the models are equal.
- **The bar stays at 0.259.** Under the step-7 champion gate neither ALS model is promoted: no paired CI excludes zero.
- Interview talking point: in sparse, session-driven data, collaborative filtering does not beat "re-show what they viewed + what is trending". ALS earns its place by finding items the user has not seen (an evaluation that excludes seen items would favour it), or as features for a ranker (the LightGBM ranker left out of scope).

### Tests (`uv run pytest -v`: 55 passed)

- `test_als.py` (4): interface; event weights summed per pair (1 + 1 + 1 + 30 = 33, a single view 2, cart weight 5 -> 8); a user with only A ranks B (shared by similar users) above C and D (other group); unknown users are left out.
- `test_leakage.py`: `MODELS` adds `als_cart_30+popularity_last_3_days` and `recently_viewed+als_cart_30+popularity_last_3_days`; both pass the canary check.

### Open items for step 7

- MLflow tracking: one run per model and target on the val fold; log parameters (e.g. cart weight, factors, lookback days), recall and NDCG with CIs per segment, and the paired difference against the champion.
- `champion` gate: a challenger is promoted only if its paired recall CI against the current champion on returning users, primary target, excludes zero (lower bound > 0). Current champion: `recently_viewed+popularity_last_3_days`; with the step-5 and step-6 numbers, nobody is promoted.
- ALS is reproducible with a fixed seed (0.143 in two separate runs), so logged runs can be compared.

## Step 7 results

MLflow tracking and the champion gate (`uv run python -m recsys.tracking`). Val fold only; the test fold is never touched.

### What is logged (experiment `recsys-val`, 16 runs = 8 models x 2 targets)

| Kind | Content |
|---|---|
| Run name | `<model name> \| <target>` |
| Tags | `fold=val`, `target`, `model`, `role` (`champion` / `challenger`), `gate` (`promoted` / `not_promoted`, challengers on the primary target only) |
| Params | `k` plus `model.params()`, e.g. `als_cart_30.addtocart_weight=30`, `als_cart_30.seed=42`, `popularity_last_3_days.lookback_days=3` |
| Metrics | `users_<segment>`; `recall_<segment>` and `ndcg_<segment>` with `_lo` / `_hi`; challengers also `paired_recall_<segment>` and `paired_ndcg_<segment>` with `_lo` / `_hi` (segments: all, returning, new) |

Every model is fit once; both targets reuse the fit.

### a. Gate: paired recall@10, returning users (485), primary target, model - champion

| Challenger | Difference [95% CI] | Reading | Promoted |
|---|---|---|---|
| popularity_last_3_days | -0.229 [-0.264, -0.192] | worse | no |
| popularity | -0.241 [-0.276, -0.203] | worse | no |
| recently_viewed | -0.014 [-0.024, -0.006] | worse | no |
| item_item+popularity_last_3_days | -0.177 [-0.213, -0.144] | worse | no |
| recently_viewed+item_item+popularity_last_3_days | -0.009 [-0.019, +0.001] | tie | no |
| als_cart_30+popularity_last_3_days | -0.116 [-0.146, -0.086] | worse | no |
| recently_viewed+als_cart_30+popularity_last_3_days | -0.004 [-0.015, +0.006] | tie | no |

Verdict: `Champion stays: recently_viewed+popularity_last_3_days (0 of 7 challengers promoted)`. Champion, primary recall@10: 0.259 [0.221, 0.295] returning, 0.046 all, 0.016 new.

### b. Checks

- Reproducible: a second `recsys.tracking` run printed the identical gate table (ALS fill -0.004 [-0.015, +0.006] both times).
- Refactor safe: `recsys.baselines` (model lists moved into `baselines()`, `bar()`, `challengers()`) prints exactly the step-6 numbers on both targets, heavy-buyer check included (90 flagged, 9 graded per target, robust).

### What it means

- **"Not promoted" has two meanings**, and the write-up should say which. CI crosses zero (the item-item and ALS fills): a tie we cannot separate with 485 users. CI entirely below zero (e.g. `recently_viewed` alone, -0.014 [-0.024, -0.006]): clearly worse. The gate treats both the same, which is right: only a proven gain promotes.
- `recently_viewed` alone vs the champion shows the 3-day popularity fill is a real gain for returning users with short histories, not noise.
- The gate judges the primary target only; the business-target tie (ALS fill +0.003 [-0.008, +0.016]) is logged but does not count.
- Interview talking point: the gate is a rule in code, so promotion is auditable (every run has params, CIs and the git commit). In production: a shared MLflow server, a registry alias `champion` moved only when the gate passes, and a scheduler (e.g. Airflow) running fit -> track -> gate -> deploy.

### Tests (`uv run pytest -v`: 59 passed; `uv run ruff check src tests`: all checks passed)

- `test_tracking.py` (4): gate promotes at lo = +0.001; keeps the champion when the CI crosses zero (-0.015, +0.006); strict at exactly 0; `WithFallback(ALS(), Popularity(lookback_days=3)).params()` is the expected 6-key dict.
- `test_leakage.py`: the interface test now also checks `params()` on all 8 models.

### Open items for step 8

- Credit re-ranking on top of the champion, behind a `RiskModel` interface with a seeded, clearly labelled stub (allies and price by category, credit tier, P(default)). Simulated values never enter training features or the main results table.
- Item -> category needs the point-in-time join on `item_properties` (`categoryid`).
- Credit-line filter: never recommend an item the user cannot afford in installments; score = margin x (1 - risk) style re-rank.
- Report the recall cost of the re-rank against the plain champion (paired, val fold) and a sensitivity chart over the risk weight; log the runs to MLflow with the risk settings as params.

## Step 8 results

Credit re-ranking on the champion. Val fold, primary target; the test fold was not touched. **Recall is graded on real events; prices, commissions, credit lines and P(default) are SIMULATED** (`recsys.risk`), so every number below is "under the stub" and stays out of the main results table.

### a. Item -> category (`uv run python -m recsys.catalog`)

788,214 `categoryid` snapshots for 417,053 items; 23,352 items (5.6%) change category over time. Known strictly before the val cutoff: **79.1% of val-history items** (169,089 of 213,832) and **90.6% of history events**, 1,181 categories in use. The uncovered items are mostly long-tail; they get the default (median) price and commission.

### b. SIMULATED stub (`uv run python -m recsys.risk`)

Category price median 62.4, p10 17.8, p90 205.9 (target ~60 / ~17 / ~216); commission 0.082-0.242 (20 of 20 allies used); 20.9% of history items on the default price. Tiers of the 3,894 users: 39.5 / 30.0 / 20.2 / 10.2%.

### c. Weight sweep (`uv run python -m recsys.rerank`), recall@10, returning users

Real outcome (recall) and SIMULATED profit. **Shown** profit = profit of the shown items, position-weighted like NDCG, as if the user bought whatever is shown. **Realized** profit = profit of the recommended items the user really carted (primary) or bought (business): real outcome, simulated price; per user, with 95% CI and paired against the champion. Above the user's line, an item earns 0.

Primary target (485 returning users):

| Setting | Recall [95% CI] | Paired vs champion | Shown | Realized [95% CI] | Paired realized vs champion |
|---|---|---|---|---|---|
| champion, no filter (sanity) | 0.259 [0.221, 0.295] | 0.000 [0.000, 0.000] | 22.7 | 1.27 [0.91, 1.65] | 0.000 |
| filter only (w0) | 0.188 [0.155, 0.221] | -0.071 [-0.093, -0.049] | 22.4 | 1.28 [0.93, 1.69] | +0.02 [-0.01, +0.07] |
| **w0.1 (chosen)** | **0.189 [0.155, 0.220]** | **-0.071 [-0.092, -0.047]** | 28.2 | **1.31 [0.94, 1.70]** | **+0.04 [-0.00, +0.10]** |
| w0.25 | 0.174 [0.142, 0.206] | -0.085 [-0.109, -0.061] | 43.5 | 1.26 [0.90, 1.66] | -0.01 [-0.09, +0.08] |
| w0.5 | 0.155 [0.124, 0.185] | -0.104 [-0.131, -0.078] | 58.4 | 1.24 [0.89, 1.62] | -0.02 [-0.14, +0.09] |
| w1 | 0.055 [0.036, 0.074] | -0.204 [-0.241, -0.172] | 66.0 | 0.62 [0.34, 0.94] | -0.64 [-0.88, -0.41] |

Business target (193 returning users):

| Setting | Recall [95% CI] | Paired vs champion | Shown | Realized [95% CI] | Paired realized vs champion |
|---|---|---|---|---|---|
| champion, no filter (sanity) | 0.313 [0.248, 0.384] | 0.000 [0.000, 0.000] | 22.2 | 0.98 [0.54, 1.51] | 0.000 |
| filter only (w0) | 0.200 [0.145, 0.261] | -0.113 [-0.162, -0.071] | 22.0 | 0.98 [0.54, 1.51] | **0.000 exactly** |
| **w0.1 (chosen)** | **0.203 [0.148, 0.263]** | **-0.111 [-0.159, -0.069]** | 27.8 | **1.02 [0.57, 1.55]** | **+0.04 [0.00, +0.13]** |
| w0.25 | 0.182 [0.129, 0.245] | -0.131 [-0.181, -0.087] | 42.5 | 1.01 [0.56, 1.54] | +0.03 [-0.02, +0.13] |
| w0.5 | 0.164 [0.115, 0.220] | -0.150 [-0.204, -0.102] | 57.0 | 1.00 [0.55, 1.52] | +0.02 [-0.11, +0.17] |
| w1 | 0.046 [0.019, 0.074] | -0.268 [-0.333, -0.210] | 64.3 | 0.28 [0.05, 0.63] | -0.70 [-1.12, -0.31] |

All users, recall: champion 0.046 primary / 0.069 business; w0.1 0.035 / 0.045. 35.7% of the champion's slots are above the user's line; 0% after the filter. Mean P(default) in the lists: 0.150 without the filter, 0.11 with it. List length 9.996 for every filtered setting (the pool of 50 is enough). Chart: `docs/step8_sensitivity.png`. MLflow: runs per setting and target, `role=rerank`, `simulated=true`, chart attached.

### What it means

- **Shown profit was a misleading proxy.** It triples from w0 to w1 while realized profit halves; following it would have picked w1, the worst setting. Expected profit = P(buy) x profit, so relevance is half of profit (Goodhart's law: optimizing a proxy can pick the opposite of the goal).
- **35.7% of the champion's slots are items the user cannot finance.** The filter removes them at -0.071 recall (primary) and -0.113 (business) on returning users, and on purchases it loses **exactly zero realized profit**: every purchase it drops was above the user's line, so under the stub it could not have been a BNPL sale. The size of the recall cost is set by the stub (tier 1, 40% of users, has a line of 50 below the median price of 62).
- **w0 to w0.5 are tied on realized profit** (CIs about ±0.37; hits are sparse); only w1 is clearly worse. w0.1 has the best point estimate on both targets and keeps the filter-only recall, so it dominates w0.25 (lower recall, no more profit).
- **Against the $1-per-user cost line** (dashed red on the chart): primary, every setting but w1 is above it (1.24-1.31); business, w0.1 / w0.25 / w0.5 sit just above (1.00-1.02), the champion and w0 just below (0.98), w1 far below (0.28). The business CIs (e.g. w0.1: 0.57-1.55) cannot confirm any setting is above $1.
- **Weight 0.1 chosen** for step 9 by the rule "highest realized profit, ties broken by recall". History, for the write-up: 0.25 was first chosen on shown profit, then replaced on val once realized profit was measured. Changing on val is legitimate; changing after seeing test would not be.
- Interview talking point: in BNPL the credit line shrinks the catalog a user can buy; the recommender should spend its slots on items the user can finance and the business can afford to finance, and measure profit on real outcomes, not on what is shown. The `RiskModel` interface is where the credit team's real model plugs in.

### Tests (`uv run pytest -v`: 74 passed; `uv run ruff check src tests`: all checks passed)

- `test_catalog.py` (3): latest snapshot before the cutoff wins; a snapshot exactly at the cutoff is excluded; one row per item.
- `test_risk.py` (5): tier independent of order; tier shares 40/30/20/10 within 1 point; P(default) formula and cap; unknown item gets the median price and commission; commission range and one price per category.
- `test_rerank.py` (5): weight 0 without filter returns the base lists; a line of 0 empties every list; the filter drops items above the line and keeps the base order; an empty catalog ties and keeps the base order; weight 1 sorts by price x commission.
- `test_leakage.py`: `MODELS` adds `recently_viewed+popularity_last_3_days+credit_w0.5`.

### Open items for step 9

- Final test evaluation, scored once: refit the champion and `recently_viewed+popularity_last_3_days+credit_w0.1` on `test.history` (train + val), score the test window, both targets, all segments, with CIs: recall and NDCG, the credit model paired against the champion, and realized profit (SIMULATED, labelled) against the $1-per-user target. Categories point in time at the test cutoff.
- No tuning or model changes after looking at test. Log the runs to MLflow with `fold=test`.

## Step 9 rules (frozen before the test run)

Written and committed before any step-9 code exists and before any test-fold number is seen, so no reading can be fitted to the result (pre-registration). Every reading below is a rule applied as written; none is argued after the fact.

| # | Rule | Value |
|---|---|---|
| 1 | Models scored on test | Only the champion `recently_viewed+popularity_last_3_days` and `recently_viewed+popularity_last_3_days+credit_w0.1` (pool 50, credit-line filter on, profit weight 0.1), both refit on `test.history` (train + val). No other model or setting is scored on the test fold |
| 2 | Paired reading (credit - champion), recall, NDCG and realized profit, per target and segment | **better** if the 95% CI lower bound > 0; **worse** if the upper bound < 0; otherwise **tie** (a bound exactly at 0 is a tie). Reported, not a gate: the champion gate does not apply to the re-rank (step 8) |
| 3 | $1 reading (realized profit per user, returning users, SIMULATED prices) | **above** if the 95% CI lower bound > 1; **below** if the upper bound < 1; otherwise **cannot tell** (a bound exactly at 1 is cannot tell) |
| 4 | Headline target for the $1 verdict | **Business** (purchases): a cart is not a sale (32.6% of add-to-carts become purchases). The primary target is reported alongside, never as the headline |
| 5 | Bound near a threshold | A CI bound within 0.001 of its threshold (0 for paired, 1 for the $1 reading) is recomputed with 10,000 resamples **in the same run**, and both are reported. **The 10,000-resample reading is the verdict** (clarified on val in step 9.4, before any test number: the rule said "both are reported" but not which decides). Never a second run on the test fold |
| 6 | After the test run | No tuning, no model or setting changes, no rerun to "fix" a number. Results are reported as they come out, including unfavourable ones |

## Step 9 results

The test fold, scored **once** (`uv run python -m recsys.holdout --fold test`, commit `3a37b91`), read only by the frozen rules above. **Recall, NDCG and hits are real events; prices, credit lines and risk are SIMULATED** (`recsys.risk`), so realized profit is "under the stub".

Setup: both models refit on `test.history` (before 2015-09-04 03:00 UTC, 2,494,285 events); categories from the latest snapshot before 2015-09-04 02:59:59 UTC (the last history event), 413,744 items. Graded users match step 3: primary 3,647 (516 returning, 3,131 new), business 1,057 (199 returning, 858 new). Before the test run, `--fold val` reproduced every step-7 and step-8 number (rehearsal, nothing logged).

### a. Recall@10 and NDCG@10, real outcomes, 95% CIs

| Target | Model | Recall returning | Recall all | Recall new | NDCG returning |
|---|---|---|---|---|---|
| primary | champion | 0.154 [0.126, 0.183] | 0.037 | 0.018 | 0.135 [0.110, 0.161] |
| primary | credit_w0.1 | 0.119 [0.092, 0.145] | 0.029 | 0.014 | 0.100 [0.077, 0.123] |
| business | champion | 0.213 [0.161, 0.270] | 0.055 | 0.018 | 0.189 [0.144, 0.238] |
| business | credit_w0.1 | 0.164 [0.117, 0.213] | 0.045 | 0.017 | 0.142 [0.101, 0.187] |

### b. Paired credit_w0.1 - champion (rule 2)

| Target | Metric | Returning | All | New |
|---|---|---|---|---|
| primary | recall | -0.036 [-0.054, -0.018] **worse** | -0.008 **worse** | -0.003 [-0.007, -0.000] **worse** (rule 5 fired; same at 10,000) |
| primary | NDCG | -0.035 [-0.051, -0.019] **worse** | -0.006 **worse** | -0.001 **tie** (rule 5 fired) |
| primary | realized profit (SIM) | **+0.089 [0.011, 0.212] better** | +0.030 [0.011, 0.052] **better** | +0.020 [0.005, 0.039] **better** |
| business | recall | -0.049 [-0.083, -0.015] **worse** | -0.010 **worse** | -0.002 **tie** |
| business | NDCG | -0.047 [-0.077, -0.018] **worse** | -0.009 **worse** | -0.001 **tie** |
| business | realized profit (SIM) | +0.033 [-0.000, 0.098] **tie** (rule 5 fired; [-0.000, 0.094] at 10,000) | +0.010 [0.001, 0.022] **better** | +0.004 [0.000, 0.010] **tie** (rule 5 fired) |

### c. Realized profit per user vs $1, returning users, SIMULATED (rule 3)

| Target | Champion | credit_w0.1 |
|---|---|---|
| primary | 1.046 [0.713, 1.407] cannot tell | 1.135 [0.780, 1.516] cannot tell |
| **business (headline, rule 4)** | **1.227 [0.637, 1.820] cannot tell** | **1.260 [0.680, 1.842] cannot tell** |

All users: champion 0.229 primary / 0.337 business, credit 0.259 / 0.347. New users: 0.095-0.135.

### What it means

- **The credit filter's recall cost is confirmed on test**: worse on recall and NDCG for returning users on both targets (-0.036 primary, -0.049 business), about half the val cost (-0.071 / -0.111).
- **Profit: proven gain on carts, a tie on purchases.** Primary: +$0.089 per returning user, CI above zero (val was a tie). Business, the headline target: +$0.033 with a lower bound at -0.000, a tie; across all users it is a small proven gain (+$0.010). The honest summary: on test the re-rank costs recall and earns more simulated profit on carts; on purchases the gain is probable but not proven.
- **$1 target: cannot tell for both models on both targets.** Both business means are above $1 (1.23, 1.26), but with 199 returning users the CIs are about ±$0.60 wide. The headline verdict is **cannot tell**.
- **Val -> test drop in recall (reported, nothing changed).** Champion recall for returning users fell from 0.259 (val) to **0.154** (test) on primary and from 0.313 to 0.213 on business; 0.154 is outside the val CI [0.221, 0.295], so it is not noise. New-user recall did not move (0.016 -> 0.018), so the drop is in what only returning users get: their recently viewed items (and the popularity fill of their shorter lists) found fewer of their targets. Not yet explained; a diagnostic may describe it in the write-up, but no model or setting changes because of it (rule 6). Realized profit moved the other way (business champion 0.977 -> 1.227) because it rests on few hits with simulated prices, so it is noisier.
- **Rule 5 fired 4 times and changed no verdict**: every 10,000-resample reading agreed with the 1,000-resample one.
- Interview talking point: the test fold was protected by process, not by promise: rules committed before any test code, a val rehearsal that had to reproduce known numbers, a clean-tree check, and a guard that refuses a second run (even after deleting runs).

### Guard and MLflow

- A second `--fold test` printed `Test fold already scored: 4 runs in recsys-test (commit 3a37b910665ba00edffe7fddb393ad6cda137ba3); not rescoring.` and no numbers.
- Experiment `recsys-test`: 4 runs (2 models x 2 targets), tags `fold=test`, `target`, `model`, `role` (`champion` / `credit`), `simulated=true`, `headline` (true on business), `mlflow.source.git.commit`, `git_dirty=false`, and every verdict as `verdict.<metric>`; params `k` plus `model.params()`; metrics with `_lo` / `_hi` (and `_lo_10k` / `_hi_10k` where rule 5 fired). Browse: `uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`.

### Tests (`uv run pytest -v`: 89 passed; `uv run ruff check src tests`: all checks passed)

- `test_holdout.py` (14): readings at their boundaries (a bound exactly at 0 or 1 is a tie / cannot tell; 0.001 inside is better / above); `near_threshold` on both bounds and both thresholds; the guard on a temporary SQLite store (empty store, a test run found, a val run ignored, a deleted test run still counts); `log_runs` writes 4 runs with the expected tags, params, metrics and verdicts.
- `test_rerank.py`: `realized_metrics` covers all, returning and new.
- One warning comes from MLflow's own SQLAlchemy usage (`noload` deprecated), not from project code.

### Open items for step 10

- FastAPI `/recommend` serving the champion, with the popularity fallback for unknown users; the credit re-rank as an option (`credit=true`), labelled as running on the SIMULATED stub.
- Latency p50 / p95 / p99; decide refit at startup vs loading from an MLflow registry alias `champion`.
- The step-9 numbers are the expected quality to quote for the API, not something to retune.

## Step 10 results

Serving (`src/recsys/serve.py`). Study project, not a production recommender. **Expected quality = step 9** (primary recall@10, returning users: 0.154 [0.126, 0.183]); nothing was retuned. Credit responses carry the SIMULATED note.

### a. What changes from offline evaluation to serving

Offline, the model answers once for a known list of graded users and is scored. Serving answers one user at a time, must always answer, and is never graded. So: unknown users get the popularity fallback (offline they were scored 0), the server must return the **same lists as the evaluated code** (parity tests), and time is measured per request.

### b. Train, log, pin, load (`uv run python -m recsys.serve train`)

| Check | Value |
|---|---|
| Events fitted (whole export, bots dropped) | 2,739,048 |
| Known users | 1,407,540 |
| Fitted through | 2015-09-18 02:59:47 UTC (the last event) |
| Fit | 0.9 s |
| Model file | 82.2 MB (run 1, commit `fc6163c`) -> 103.5 MB (run 2, commit `7d155e0`: +21 MB of sorted id arrays, 1.4M users and ~414k items) |
| Load (download + unpickle) | 2.2 s / 2.0 s, slower than the fit: here loading buys separation and an audit trail, not speed |

Served run: `cfb562117fa94eed8fa8ccd05b341653` (experiment `recsys-serving`, `role=serving`). The run-1 pin `a24033a7...` no longer loads: a pickled model only works with the code that wrote it (the step-10 lookup added an attribute), which is why each run records its commit.

### c. Latency (`uv run python -m recsys.serve latency`), ms per request, in-process

| Group | Run 1 p50 / p95 / p99 | Run 2 p50 / p95 / p99 | Budget (p99 < 50) |
|---|---|---|---|
| champion, known users | 22.95 / 37.83 / 49.95 | 18.24 / 35.05 / 51.42 | within -> **over** |
| credit, known users | 59.84 / 86.01 / 98.19 | 34.68 / 57.89 / 72.43 | over -> **over** |
| champion, unknown users | 23.44 / 35.14 / 49.06 | 10.40 / 13.90 / 15.20 | within -> within |
| credit, unknown users | 62.05 / 86.24 / 97.58 | 28.11 / 33.78 / 35.62 | over -> within |

**Verdict: over budget in 2 of 4 groups in both runs.** Reported as measured; step 10 closes here.

- **Run 1 -> run 2, the cause found:** unknown users (popularity only) cost the same 23 ms as known users, so the time was a step both paid: `RecentlyViewed.recommend` joined one user against all 1.4M lists on every request (credit paid it twice, via its pool of 50, plus a join of 50 items against ~414k prices). Fix: binary search (`np.searchsorted`) on sorted ids in `RecentlyViewed` and `Pricing.lookup`. A speed change, not a model change: 98 tests pass, the val rehearsal (`recsys.holdout`) reproduces every step-7/8 number exactly, and the example user 730929 gets the same two lists in both runs.
- **Prediction miss:** "a few ms" was predicted; run 2 shows a ~10 ms floor even for unknown users, so much of the time is outside the model. Champion known-user p99 rose 49.95 -> 51.42 while its p50 fell: a p99 from 1,000 requests rests on its ~10 slowest, so it is noisy.
- **Not measured (suspects, interview talking points):** `TestClient` without `with` starts a new thread and event loop per request (a real uvicorn server keeps one); FastAPI runs a plain `def` endpoint in a worker thread; Python's garbage collector walks the large in-memory objects (1.4M-user set, long lists) and pauses some requests (long tails). Next diagnostic, if picked up: time the model call alone vs HTTP with one event loop vs HTTP with a new loop per request, deciding first which row the budget is judged on.

### d. Checks

- `uv run pytest -v`: 98 passed (9 in `test_serve.py`: parity of the champion and credit lists with the offline models, unknown user -> popularity `[11, 12, 10]`, k = 0 / 51 and a missing user -> 422, `/health`, MLflow log -> load round trip with identical lists, a run without `role=serving` refused, no pin -> startup refused, percentiles 50.5 / 95.05 / 99.01). `uv run ruff check src tests`: all checks passed.
- Warnings from libraries, not project code: Starlette (`httpx` -> `httpx2` for its test client; `TestClient` is imported only inside `latency()`, so `train` and the server never print it) and MLflow (`noload`).

### What it means

- **The model moved from evaluation to serving unchanged**: parity tests and the val rehearsal prove the served code returns the evaluated lists, so the step-9 numbers can be quoted for the API.
- **Load vs refit is about process, not speed** here: fit 0.9 s, load 2.0 s. With real data (fits of minutes to hours) loading is also faster.
- **The first latency fix came from evidence, not a guess** (unknown users as cheap as known ones), and its correctness was proven, not assumed. The remaining floor is unexplained and reported as such.
- Interview talking point: per-request work should be lookups, not scans; online state (recently viewed) belongs in a feature store updated per event (step 2e: 96.5% of purchased pairs were viewed in the same window), not in a nightly pickle.

### Open items for step 11

- GitHub Actions workflow `.github/workflows/ci.yml`: checkout, uv with Python 3.14, `uv sync --locked`, `uv run ruff check src tests`, `uv run pytest -v`. Tests need no real data (in-code fixture, `tmp_path` stores).
- The repo has **no git remote** yet; the workflow runs only once pushed to GitHub.

## Step 11 results

CI workflow `.github/workflows/ci.yml` (commit `792b578`). **Status: written, not yet run**: the repo has no GitHub remote, so no CI run exists.

| Step | What it does |
|---|---|
| `actions/checkout@v4` | The committed code only: no `data/`, `mlruns/` or `.env` (all git-ignored) |
| `astral-sh/setup-uv@v6` | Installs uv and the Python in `.python-version` (3.14); caches downloads |
| `uv sync --locked` | Exact versions from `uv.lock`; fails if `pyproject.toml` and the lock disagree |
| `uv run ruff check src tests` | Lint |
| `uv run pytest -v` | The 98 tests |

- **Why it needs no data:** the tests use the in-code fixture (`tests/conftest.py`) and `tmp_path` MLflow stores, never `data/` or `mlruns/`. A test that secretly read real data would pass on the laptop and fail in CI; that is the point of the clean machine.
- **Local equivalent** (the same commands): `uv sync --locked`, `uv run ruff check src tests`, `uv run pytest -v` (98 passed at commit `7d155e0`). Closest imitation of a machine with no data: `RECSYS_DATA_DIR=/nonexistent uv run pytest -q`.
- **Expected first run:** green, 98 passed, ruff clean. To confirm on the first push; until then step 11 is not Done.
- Interview talking point: CI turns "passes on my laptop" into "passes from a clean install of the locked versions"; in production the same pipeline would also build the serving image and run the parity tests before a deploy.

### Open items for step 12

- README (45 min), the write-up an interviewer reads. Keep the realized-profit definition and the $1 target already there.
- Say up front: a **study project**, not a production recommender; prices, credit lines and risk come from a **SIMULATED** stub, never client data.
- Headline quality = **step 9** (test fold, scored once): primary recall@10 returning 0.154 champion vs 0.119 credit; the credit re-rank costs recall, earns more simulated profit on carts, ties on purchases; $1 target: cannot tell. Report the val -> test drop (0.259 -> 0.154) as unexplained.
- Process worth showing: temporal split, baselines, paired bootstrap CIs, leakage canary, champion gate, frozen step-9 rules and the run-once guard; the shown-profit mistake (w0.25 -> w0.1 on val) and why realized profit replaced it.
- Serving: load a pinned MLflow run, parity with the evaluated code, latency over budget in 2 of 4 groups (reported as measured).
- How to run; out of scope / talking points (registry alias, feature store for recently viewed, no impression logs so no IPS, LightGBM ranker, Kubernetes).

## Step 12 results

`README.md` rewritten (commit `ae2ec15`) around the step-9 results and the author's reflection. It keeps the realized-profit definition and the $1 target, and adds: the study-project and SIMULATED disclaimers up front, the test-fold tables (scores, paired readings, $1 verdict), the formulas for recall, NDCG and realized profit, "What I learned", the evaluation method, serving and latency (over budget in 2 of 4 groups, as measured), limitations (including the unexplained val -> test drop 0.259 -> 0.154), how to run (uvicorn on port 8765: port 8000 was taken by a Windows service on the author's machine), and out-of-scope talking points.

Points of the first reflection corrected against the recorded results before they entered the README:

| Reflection said | Recorded result |
|---|---|
| The champion is unbeatable on recall and NDCG | No challenger beat it under the gate; the ALS fill **tied** it (-0.004 [-0.015, +0.006]) |
| Most of the champion's items could not be paid, a high estimated loss | **35.7%** of its slots were above the user's line; they earn **0**, not a loss; on test its purchase profit ($1.227) and the re-rank's ($1.260) are a paired **tie** |
| Realized profit > $1 was the optimization metric | $1 is a **pays-for-itself threshold**; the weight was chosen by highest realized profit and models are compared in pairs |
| Profit includes taxes and infrastructure costs | Profit = price x (commission - P(default)); infrastructure is the $1 threshold |
| Financial profiles simulated in the database | A separate seeded stub module (`recsys.risk`), never a training feature |
| The business side did not change recall | Metric definitions did not change; the credit model's recall is **lower** (-0.036 test, returning) |
| Two user types: all, returning, new | "All" is returning + new pooled; better on all but a tie per segment is a sample-size effect: (199 x 0.033 + 858 x 0.004) / 1,057 = 0.010 |

The API was also checked by hand in the browser: user 730929 with `credit=true` returned exactly the list `latency` printed.

## Final status

Steps 1-10 and 12 done; step 11 (CI) written, its first run pending a push. Every "never cut" item is in place (temporal split, baselines, bootstrap CIs, leakage test, README), and so is the protected credit re-rank. Not done, by plan: the FAISS benchmark and the step-10.5 latency diagnostic.
