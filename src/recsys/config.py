"""Project paths.

Data lives in ``<worktree>/data`` (git-ignored). Other worktrees symlink their
``data/`` to main's, or point ``RECSYS_DATA_DIR`` somewhere else (CI uses this).
"""

import os
from pathlib import Path

# parents: [0] recsys, [1] src, [2] worktree root
ROOT_DIR = Path(__file__).resolve().parents[2]
ENV_FILE = ROOT_DIR / ".env"  # git-ignored; holds secrets such as KAGGLE_API_TOKEN

_DEFAULT_DATA_DIR = ROOT_DIR / "data"

DATA_DIR = Path(os.environ.get("RECSYS_DATA_DIR", _DEFAULT_DATA_DIR))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
