# Credit-aware recommender

[![CI](https://github.com/julianmfx/credit-aware-recommender/actions/workflows/ci.yml/badge.svg)](https://github.com/julianmfx/credit-aware-recommender/actions/workflows/ci.yml)

> **A one-day study project, not a production recommender.** Events are real (RetailRocket). **Prices, commissions, credit lines and default risk are SIMULATED** by a seeded stub. They are never client data, and never used as training features.

## In one paragraph

A simple rule, "show users what they recently viewed, then fill the empty slots with what is popular in the last 3 days", beat item-item cosine and ALS on recall. A credit-aware re-rank on top of it drops the items a user cannot finance and tilts the order toward profit. On the test fold, scored once, the re-rank **costs recall** (0.154 → 0.119 for returning users) and **earns more simulated profit on carts** (+$0.089 per returning user). On purchases it **ties** (+$0.033, CI touching zero). Whether either model pays for its ~$1-per-user cost **cannot be told** with 199 returning buyers.

## Quick start

**Option 1: Docker (nothing else to install).** Needs [Docker](https://docs.docker.com/get-docker/) and a free [Kaggle API token](https://www.kaggle.com/settings).

```bash
git clone https://github.com/julianmfx/credit-aware-recommender.git
cd credit-aware-recommender
echo "KAGGLE_API_TOKEN=<your token>" > .env
make docker        # or: IMAGE_COMMIT=$(git rev-parse HEAD) docker compose up --build
```

The first start downloads the data, fits the model and then serves; this takes a while. Later starts skip both steps and serve in seconds. Open <http://localhost:8765/docs> and try `GET /recommend?user_id=730929&credit=true` (the credit list is SIMULATED). `make smoke` runs the container on tiny synthetic data, with no token, and checks the API answers; CI runs the same script on every push.

**Option 2: no data, no Docker.** Needs [uv](https://docs.astral.sh/uv/) and `make`.

```bash
make setup         # install the locked dependencies
make check         # ruff + 99 tests, the same as CI; no data needed
make help          # every other target: data, baselines, rerank, holdout, serve
```

On Windows without `make`, use WSL, or copy the commands from [How to run](#how-to-run). The test fold is scored once by design, so `make test-fold` refuses to run again in a repo that already scored it.

## Results (test fold, scored once)

Both models were refit on everything before 2015-09-04 and graded on the next 14 days. The fold was scored once, under rules committed before any test code existed. Recall and NDCG come from real events. Realized profit uses SIMULATED prices. Brackets are 95% bootstrap CIs over users.

| Target | Model | Recall@10, returning | NDCG@10, returning | Realized profit per returning user |
|---|---|---|---|---|
| primary (cart or purchase) | champion | 0.154 [0.126, 0.183] | 0.135 | $1.046 [0.713, 1.407] |
| primary | credit re-rank | 0.119 [0.092, 0.145] | 0.100 | $1.135 [0.780, 1.516] |
| **business (purchase)** | champion | 0.213 [0.161, 0.270] | 0.189 | **$1.227 [0.637, 1.820]** |
| **business** | credit re-rank | 0.164 [0.117, 0.213] | 0.142 | **$1.260 [0.680, 1.842]** |

Paired difference, credit minus champion, read by fixed rules: **better** if the CI is above 0, **worse** if below, otherwise a **tie**.

| Target | Recall, returning | Realized profit, returning | Realized profit, all users |
|---|---|---|---|
| primary | -0.036 [-0.054, -0.018] **worse** | +0.089 [0.011, 0.212] **better** | +0.030 [0.011, 0.052] **better** |
| business | -0.049 [-0.083, -0.015] **worse** | +0.033 [-0.000, 0.098] **tie** | +0.010 [0.001, 0.022] **better** |

**$1 target** (business target, returning users): **cannot tell** for both models. Both means are above $1, but the CIs are about ±$0.60 wide.

**Not explained:** champion recall for returning users fell from **0.259 on val to 0.154 on test**, outside the val CI [0.221, 0.295]. New-user recall did not move (0.016 → 0.018). It is reported as measured. Nothing was changed because of it.

## Realized profit

**Realized profit:** among returning users over the last 14 days, the recommendations they received generated about $X of profit per user.

Example: a realized profit of 10 means the recommendations generated $10 per user.

**Target: realized profit should be greater than 1.** Infrastructure, operations and marketing cost about $1 per user (total cost divided by total users), so below 1 the recommendations do not pay for themselves.

The formula. A recommended item earns profit only if the user really carted or bought it (a real event) **and** its price fits the user's credit line (simulated):

$$
\text{profit}(u, i) =
\begin{cases}
p_i \,\bigl(c_i - \text{PD}(u, i)\bigr) & \text{if } p_i \le L_u \\
0 & \text{otherwise}
\end{cases}
\qquad
\text{PD}(u, i) = b_u \left(1 + \frac{p_i}{L_u}\right)
$$

$$
\text{realized profit} = \frac{1}{|U|} \sum_{u \in U} \;\sum_{i \,\in\, \text{top-}10(u) \,\cap\, R(u)} \text{profit}(u, i)
$$

- $p_i$: price, $c_i$: the merchant's commission, $L_u$: credit line, $b_u$: the base default risk of the user's tier (all SIMULATED).
- $R(u)$: the items the user really carted or bought in the window. $U$: the returning users graded in that window.
- Expected defaults are already subtracted, so break-even on a sale is 0. The $1 is the cost each user must *also* cover. It is a threshold, not part of the formula.

## What I learned

**The simple model won on relevance.** The champion is recently viewed items plus a 3-day popularity fill. No challenger beat it under the promotion gate, which requires the paired recall CI to sit above zero. Item-item and ALS lose clearly alone (-0.177 and -0.116 on returning users, val). As the fill after recently viewed they **tie** it (ALS -0.004 [-0.015, +0.006]): close, not proven better or worse. That surprised me at first. The data explains it: purchases are decided within the session (96.5% of purchased items were viewed earlier in the same window). Returning users mostly come back for what they already looked at. ALS learns broad taste, not "the item you viewed yesterday".

**My first hypothesis was wrong.** I suspected heavy buyers (about 90 users with 100+ events in a day who also buy) were carrying the champion. They were not. Removing them from grading moved returning-user recall from 0.259 to 0.264, inside the CI. They scored near zero, plausibly resellers buying items they never viewed.

**Adding the business side changed the question, not the relevance metrics.** Recall and NDCG are defined as before. But a Buy-Now-Pay-Later (BNPL) recommender also has to ask whether the user can finance the item, and whether the business can afford to finance it. So I added a seeded stub: a price and a merchant commission per category, a credit tier per user with a line and a base risk, and P(default) growing with the share of the line an item uses. The stub lives in its own module behind a `RiskModel` interface, where a credit team's real model would plug in. **35.7% of the champion's slots were items the user could not finance.** The credit-line filter removes them. That costs recall (-0.071 on val, -0.036 on test, returning users), because some of those items were really carted. Under the stub, they could never have been BNPL sales.

**I first optimized the wrong profit.** My first profit metric assumed users buy whatever is shown. It **tripled** from profit weight 0 to 1, while profit on real hits **halved**. Following it would have picked the worst setting. Expected profit is P(buy) × profit, so relevance is half of profit. I switched to *realized* profit (real hits, simulated prices) and re-chose the weight on val: 0.1 instead of 0.25. Changing on val is legitimate. Changing after seeing test would not be.

**The champion was not a money-loser.** Unaffordable items earn 0 in this definition, not a loss. On test, the champion's realized profit is close to the re-rank's ($1.227 vs $1.260 on purchases, a paired tie). The re-rank's gain is **proven on carts** (+$0.089) and **probable but not proven on purchases** (+$0.033, lower bound -0.000).

**There are two separate questions, and they have different answers.**
1. *Does the credit-aware model make more money than the champion?* That is a paired comparison on the same users. On carts, yes. On purchases, probably, not proven.
2. *Does the recommender pay for itself (> $1 per user)?* Cannot tell for either model.

The second question is the one that could stop the work, or move marketing spend to other users. The honest answer today is "we need more returning buyers or a longer window to know", not "yes".

**"Better for all users, a tie for returning and for new users" is a sample-size effect.** "All" is not a third kind of user. It is returning (199) plus new (858) users pooled. On purchases, both segment means are positive (+0.033 and +0.004). The pooled mean is their weighted average: (199 × 0.033 + 858 × 0.004) / 1,057 ≈ 0.010. With 1,057 users the CI is narrow enough to clear zero, and with 199 or 858 alone it is not. Each segment alone is too small to prove the gain. That does not mean the model fails on them.

**Open question: should credit have shaped the ranking from the start?** I re-ranked an existing ranking: the champion proposes 50 candidates, then the credit layer filters and re-orders them. That is the standard two-stage funnel. Relevance and credit stay separate, so the credit team can change its model without retraining the recommender. It has a cost. The filter throws candidates away after they were chosen (35.7% of slots), so a low-limit user's list is built from leftovers. Making the constraint part of the ranking itself has three options, none of them tried here:
- retrieve only items that fit the line (for example, popularity among affordable items per tier)
- train a ranker (for example LightGBM) with relevance, price and risk features
- rank directly by expected profit, P(buy) × profit

The last one needs a purchase-probability model.

## How it was evaluated

- **Data:** RetailRocket, 2,756,101 events (view, add-to-cart, purchase), 1.4M users, 235k items, 138 days. 40 crawler-like users dropped (100+ events in a day, never buy).
- **Temporal split:** train 108 days → val 14 days → test 14 days, cut at 03:00 UTC (local midnight). Models only see events before the cutoff. Val chose everything. Test was scored once.
- **Targets:** primary = add-to-cart or purchase (a cart predicts a purchase about 34× better than a view). Business = purchase only (sparser, so wider CIs). Users are split into **returning** (any earlier event) and **new**. 86% of graded users are new, and only popularity can serve them.
- **Metrics:** with $R(u)$ the user's relevant items in the window,

$$
\text{Recall@}K = \frac{|\text{top-}K(u) \cap R(u)|}{\min(K, |R(u)|)}
\qquad
\text{NDCG@}K = \frac{\sum_{i=0}^{K-1} \text{rel}_i / \log_2(i+2)}{\text{best possible value of the same sum}}
$$

  with $K = 10$ and $\text{rel}_i = 1$ if the item at position $i$ is relevant. Recall asks "how many of the user's items did we show?". NDCG also rewards showing them near the top.
- **Uncertainty:** a bootstrap over users (1,000 resamples, seed 42) gives a 95% CI for every number. Models are compared with a **paired** bootstrap of per-user differences, which cancels out how hard each user is.
- **Leakage test:** a canary item exists only in the test window. Every model must never recommend it, and a deliberately leaky model must, which proves the test can catch leakage.
- **Promotion gate (code, not judgement):** a challenger replaces the champion only if its paired recall CI is entirely above zero. 0 of 7 challengers passed.
- **Test-fold discipline:** the reading rules were committed before any test code. A val rehearsal had to reproduce known numbers. The git tree had to be clean. A guard refuses a second test run, even after the runs are deleted.

## Serving and latency

`recsys.serve` keeps training and serving apart:

1. `train` fits both models on every event up to the end of the export (evaluation is closed, so there is nothing left to protect). It logs them as one file in an MLflow run.
2. The server loads only the run id pinned in `RECSYS_MODEL_RUN_ID`. It never fits anything.

In production, a registry alias (`models:/recsys@champion`) would replace the pin.

- `GET /recommend?user_id=…&k=10&credit=false` returns the champion's list. Unknown users get the popularity fallback (`user_known: false`). `credit=true` applies the re-rank, and the response says it runs on the SIMULATED stub.
- **Parity:** tests check that the API returns exactly the lists of the evaluated code, so the test-fold numbers above are the quality to quote for the API.
- **Latency** (in-process, 1,000 requests per group, budget fixed in advance at p99 < 50 ms):

| Group | p50 | p99 | Budget |
|---|---|---|---|
| champion, known user | 18.2 ms | 51.4 ms | over |
| champion, unknown user | 10.4 ms | 15.2 ms | within |
| credit, known user | 34.7 ms | 72.4 ms | over |
| credit, unknown user | 28.1 ms | 35.6 ms | within |

**Over budget in 2 of 4 groups**, reported as measured. The first run was slower still. Unknown users cost as much as known ones, which pointed to a per-request scan of all 1.4M users. Replacing that scan with a binary search gave identical lists: the tests pass, and the val run reproduces every number. A ~10 ms floor remains and was not diagnosed. The suspects are the test client starting an event loop per request, FastAPI's worker-thread hop, and garbage-collector pauses.

## Limitations

- **Simulated credit data.** Every profit number is "under the stub". With a real price and risk model, the size of the recall cost and of the profit gain could change completely.
- **Small samples.** 199 to 516 returning users per target means CIs of ±$0.60 on profit and about ±0.03 on recall. Ties are often "cannot separate", not "equal".
- **Unexplained val → test drop** in champion recall (0.259 → 0.154).
- **No impression logs:** position bias (IPS) cannot be corrected, and NDCG's log discount is a convention, not measured.
- **Batch protocol:** in-window recency (what the user viewed minutes ago) is excluded from evaluation, though it is where most purchases come from.

## How to run

Python 3.14 with [uv](https://docs.astral.sh/uv/). Put `KAGGLE_API_TOKEN=…` in `.env` to download the data.

```bash
uv sync
uv run recsys-download --all              # RetailRocket from Kaggle -> data/raw/
uv run python -m recsys.data              # clean events -> data/processed/events.parquet
uv run python -m recsys.catalog           # item -> category snapshots

uv run python -m recsys.baselines         # step 4-6 comparison (val fold)
uv run python -m recsys.tracking          # MLflow runs + champion gate (val fold)
uv run python -m recsys.rerank            # credit re-rank sweep + chart (val fold, SIMULATED)
uv run python -m recsys.holdout           # val rehearsal of the test scoring (logs nothing)

uv run python -m recsys.serve train       # fit on the whole export, log, print the run id
export RECSYS_MODEL_RUN_ID=<run id>
uv run python -m recsys.serve latency     # p50 / p95 / p99
uv run uvicorn recsys.serve:create_app --factory --port 8765   # API docs at http://127.0.0.1:8765/docs

uv run pytest -v                          # 98 tests, no real data needed
uv run ruff check src tests
```

MLflow runs are stored locally in `mlruns/mlflow.db`. Browse them with `uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`. The test fold has already been scored once (commit `3a37b91`), and `holdout --fold test` now refuses to run again.

The full step-by-step log (every decision, number and check) is in [`docs/PROJECT.md`](docs/PROJECT.md). The step-8 chart is [`docs/step8_sensitivity.png`](docs/step8_sensitivity.png).

## Out of scope (production talking points)

- A shared MLflow server and model registry, with a scheduler running fit → track → gate → deploy.
- A feature store that updates "recently viewed" on every event, instead of a nightly snapshot.
- A learned ranker (for example LightGBM) over retrieval candidates, with credit features.
- Impression logging, so position bias can be corrected.
- Kubernetes, and a FAISS benchmark for nearest-neighbour retrieval.
