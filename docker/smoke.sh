#!/bin/sh
# Container smoke test, the same script locally (`make smoke`) and in CI:
#   1. build the image
#   2. put tiny synthetic data in a throwaway volume (no Kaggle, no real data)
#   3. start the container: the real entrypoint runs `serve train`, then uvicorn
#   4. call the API (docker/smoke_test.py); on failure print the container log
# Needs Docker and python3 on the host. Cleans up its container and volumes.
set -eu
cd "$(dirname "$0")/.."

IMAGE=recsys-smoke
CONTAINER=recsys-smoke-run
DATA_VOLUME=recsys-smoke-data
MLRUNS_VOLUME=recsys-smoke-mlruns
HOST_PORT=18765  # not 8765, so it does not clash with a running `make docker`

cleanup() {
    docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
    docker volume rm "$DATA_VOLUME" "$MLRUNS_VOLUME" >/dev/null 2>&1 || true
}
trap cleanup EXIT
cleanup  # leftovers from an earlier, interrupted run

docker build --build-arg IMAGE_COMMIT="${IMAGE_COMMIT:-$(git rev-parse HEAD)}" -t "$IMAGE" .

docker run --rm \
    -v "$DATA_VOLUME":/app/data \
    -v "$PWD/docker":/scripts:ro \
    --entrypoint python "$IMAGE" /scripts/make_smoke_data.py

docker run -d --name "$CONTAINER" -p "$HOST_PORT":8765 \
    -v "$DATA_VOLUME":/app/data \
    -v "$MLRUNS_VOLUME":/app/mlruns \
    "$IMAGE" >/dev/null

if ! python3 docker/smoke_test.py "http://localhost:$HOST_PORT"; then
    echo "--- container log ---"
    docker logs "$CONTAINER"
    exit 1
fi
