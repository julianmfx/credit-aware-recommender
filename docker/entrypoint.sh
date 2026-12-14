#!/bin/sh
# Container start: build whatever is missing, then serve. Each step is skipped
# when its output already sits in the volumes, so a restart takes seconds.
#   1. data: download, clean, categories   (needs KAGGLE_API_TOKEN the first time)
#   2. model: fit the served bundle and remember its run id
#   3. serve: uvicorn on 0.0.0.0:8765, with the run id pinned
set -eu

RUN_ID_FILE=/app/mlruns/serving_run_id

if [ ! -f data/processed/events.parquet ] || [ ! -f data/processed/item_categories.parquet ]; then
    echo "==> Step 1/3: data"
    recsys-download --all        # exits with a hint if KAGGLE_API_TOKEN is missing
    python -m recsys.data
    python -m recsys.catalog
else
    echo "==> Step 1/3: data already built"
fi

if [ ! -s "$RUN_ID_FILE" ]; then
    echo "==> Step 2/3: fit the served model (about a minute or two)"
    mkdir -p mlruns
    python -m recsys.serve train | tee /tmp/train.log
    sed -n 's/.*RECSYS_MODEL_RUN_ID=\([0-9a-f]*\).*/\1/p' /tmp/train.log > "$RUN_ID_FILE"
    [ -s "$RUN_ID_FILE" ] || { echo "Could not read the run id from train"; rm -f "$RUN_ID_FILE"; exit 1; }
else
    echo "==> Step 2/3: model already fitted"
fi

RECSYS_MODEL_RUN_ID=$(cat "$RUN_ID_FILE")
export RECSYS_MODEL_RUN_ID

echo "==> Step 3/3: serving run $RECSYS_MODEL_RUN_ID at http://localhost:8765/docs"
exec uvicorn recsys.serve:create_app --factory --host 0.0.0.0 --port 8765
