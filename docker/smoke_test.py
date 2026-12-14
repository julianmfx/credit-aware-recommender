"""Smoke test for the running API: is it serving, and are the answers sane?

Standard library only, so CI needs no install. Expects a container started on
the synthetic data of docker/make_smoke_data.py (30 users, 123 events).

Run: python docker/smoke_test.py http://localhost:18765
"""

import json
import sys
import time
import urllib.error
import urllib.request

CHAMPION = "recently_viewed+popularity_last_3_days"
WAIT_SECONDS = 300  # the container fits the model on first start
KNOWN_USER = 1  # viewed 103, 110, 117, 104 (see make_smoke_data.py)
UNKNOWN_USER = 999_999


def get(base: str, path: str) -> tuple[int, dict | None]:
    try:
        with urllib.request.urlopen(base + path, timeout=10) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:  # a 4xx answer is still an answer
        return error.code, None


def wait_until_healthy(base: str) -> dict:
    deadline = time.monotonic() + WAIT_SECONDS
    while time.monotonic() < deadline:
        try:
            status, body = get(base, "/health")
            if status == 200 and body is not None:
                return body
        except OSError:  # not listening yet
            pass
        time.sleep(2)
    raise SystemExit(f"FAIL: /health did not answer within {WAIT_SECONDS} s")


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"FAIL: {message}")
    print(f"ok: {message}")


def main() -> None:
    base = sys.argv[1].rstrip("/")

    health = wait_until_healthy(base)
    check(health["status"] == "ok", "/health says ok")
    check(health["events"] == 123, f"fitted on 123 events (got {health['events']})")
    check(health["known_users"] == 30, "30 known users")
    check(health["champion"] == CHAMPION, f"champion is {CHAMPION}")
    check(health["credit"].endswith("credit_w0.1"), "credit model is weight 0.1")

    _, known = get(base, f"/recommend?user_id={KNOWN_USER}&k=10")
    check(known["user_known"] is True, "user 1 is known")
    check(len(known["items"]) == 10, "user 1 gets 10 items")
    check(
        set(known["items"][:4]) == {103, 110, 117, 104},
        "user 1's own viewed items come first",
    )
    check("simulated" not in known, "no SIMULATED note without credit")

    _, unknown = get(base, f"/recommend?user_id={UNKNOWN_USER}&k=10")
    check(unknown["user_known"] is False, "an unknown user is flagged")
    check(len(unknown["items"]) == 10, "an unknown user gets 10 popular items")

    _, credit = get(base, f"/recommend?user_id={KNOWN_USER}&k=10&credit=true")
    check("SIMULATED" in credit["simulated"], "credit=true carries the SIMULATED note")
    check(0 < len(credit["items"]) <= 10, "credit list has 1 to 10 items")

    status, _ = get(base, "/recommend?user_id=1&k=51")
    check(status == 422, "k=51 is rejected with 422")

    print("Smoke test passed")


if __name__ == "__main__":
    main()
