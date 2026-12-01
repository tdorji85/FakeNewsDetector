"""Vercel entrypoint.

Vercel detects this file as the Flask app because it exposes ``app``.
The real application still lives in ``ml/api.py`` and is imported unchanged.
The ``ml`` directory is put on ``sys.path`` so that ``ml/api.py``'s own
``from explain import word_segments`` keeps working exactly as it does locally.
"""

import sys
from pathlib import Path

ML_DIR = Path(__file__).resolve().parent / "ml"
sys.path.insert(0, str(ML_DIR))

from api import app  # noqa: E402,F401  (the Flask app from ml/api.py)
