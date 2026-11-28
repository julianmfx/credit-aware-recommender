"""Download the RetailRocket e-commerce dataset from Kaggle into ``RAW_DIR``.

Kaggle requires credentials. Variables in the worktree's ``.env`` are loaded
first (real environment variables win), then read in this order:
  1. ``KAGGLE_API_TOKEN`` env var (new-style API token, sent as a Bearer token)
  2. ``KAGGLE_USERNAME`` + ``KAGGLE_KEY`` env vars
  3. ``~/.kaggle/kaggle.json`` ({"username": ..., "key": ...})

Usage:
  uv run python -m recsys.download            # events.csv + category_tree.csv
  uv run python -m recsys.download --all      # also item_properties_part{1,2}.csv
  uv run python -m recsys.download --force    # re-download even if files exist
"""

import argparse
import json
import os
import sys
import zipfile
from pathlib import Path

import httpx
from dotenv import load_dotenv

from recsys.config import ENV_FILE, RAW_DIR

DATASET = "retailrocket/ecommerce-dataset"
URL = f"https://www.kaggle.com/api/v1/datasets/download/{DATASET}"

CORE_FILES = ("events.csv", "category_tree.csv")
EXTRA_FILES = ("item_properties_part1.csv", "item_properties_part2.csv")


def _auth() -> dict:
    """Return httpx kwargs (headers or auth) for Kaggle, or exit with a hint."""
    load_dotenv(ENV_FILE, override=False)
    token = os.environ.get("KAGGLE_API_TOKEN")
    if token:
        return {"headers": {"Authorization": f"Bearer {token}"}}

    user, key = os.environ.get("KAGGLE_USERNAME"), os.environ.get("KAGGLE_KEY")
    if user and key:
        return {"auth": (user, key)}

    cred_file = Path.home() / ".kaggle" / "kaggle.json"
    if cred_file.exists():
        creds = json.loads(cred_file.read_text())
        return {"auth": (creds["username"], creds["key"])}

    sys.exit(
        "No Kaggle credentials found. Create a token at "
        "https://www.kaggle.com/settings (API section), then either save "
        "kaggle.json to ~/.kaggle/ (chmod 600) or put KAGGLE_API_TOKEN in .env."
    )


def _download(dest: Path, auth: dict) -> None:
    """Stream the dataset zip to ``dest``, printing progress."""
    tmp = dest.with_suffix(".part")
    # httpx drops the Authorization header on the cross-host redirect to storage.
    with httpx.stream("GET", URL, follow_redirects=True, timeout=60, **auth) as r:
        if r.status_code in (401, 403, 404):
            sys.exit(
                f"Kaggle returned {r.status_code}. Check your credentials, and that "
                f"you can open https://www.kaggle.com/datasets/{DATASET} in a browser."
            )
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        with tmp.open("wb") as f:
            for chunk in r.iter_bytes(chunk_size=1 << 20):
                f.write(chunk)
                done += len(chunk)
                pct = f"{done / total:6.1%}" if total else ""
                print(f"\r  {done / 1e6:8.1f} MB {pct}", end="", flush=True)
    print()
    tmp.rename(dest)


def _extract(archive: Path, names: tuple[str, ...], out_dir: Path) -> None:
    """Extract only the expected files, by basename (guards against zip-slip)."""
    with zipfile.ZipFile(archive) as zf:
        members = {Path(m).name: m for m in zf.namelist() if not m.endswith("/")}
        missing = [n for n in names if n not in members]
        if missing:
            sys.exit(f"Archive is missing {missing}; it contains {sorted(members)}")
        for name in names:
            target = out_dir / name
            with zf.open(members[name]) as src, target.open("wb") as dst:
                while chunk := src.read(1 << 20):
                    dst.write(chunk)
            with target.open("rb") as f:
                rows = sum(1 for _ in f) - 1  # minus header
            print(f"  {name:<28} {_human(target.stat().st_size):>9}  {rows:>10,} rows")


def _human(n_bytes: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n_bytes < 1024 or unit == "GB":
            return f"{n_bytes:.0f} {unit}" if unit == "B" else f"{n_bytes:.1f} {unit}"
        n_bytes /= 1024


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--all", action="store_true", help="also extract item_properties"
    )
    parser.add_argument(
        "--force", action="store_true", help="re-download even if present"
    )
    parser.add_argument(
        "--keep-zip", action="store_true", help="keep the downloaded zip"
    )
    args = parser.parse_args()

    names = CORE_FILES + (EXTRA_FILES if args.all else ())
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if not args.force and all((RAW_DIR / n).exists() for n in names):
        print(f"Already present in {RAW_DIR}: {', '.join(names)} (use --force to redo)")
        return

    archive = RAW_DIR / "retailrocket.zip"
    if args.force or not archive.exists():
        auth = _auth()
        print(f"Downloading {DATASET} -> {archive}")
        _download(archive, auth)

    print(f"Extracting to {RAW_DIR}")
    _extract(archive, names, RAW_DIR)

    if not args.keep_zip:
        archive.unlink()


if __name__ == "__main__":
    main()
