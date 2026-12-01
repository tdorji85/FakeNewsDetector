"""Vercel entrypoint.

Vercel detects this file as the Flask app because it exposes ``app``.
The real application still lives in ``ml/api.py`` and is imported unchanged.
This file only adds two safe fallbacks:

1. ``/api/predict`` and ``/api/health`` aliases, in case the Vercel rewrite
   is not applied.
2. SPA routes that serve the Vite build from ``public/``, in case Vercel's
   static-file handling does not pick up the generated frontend.
"""

import sys
from pathlib import Path

from flask import abort, send_from_directory

ROOT = Path(__file__).resolve().parent
ML_DIR = ROOT / "ml"
PUBLIC_DIR = ROOT / "public"
sys.path.insert(0, str(ML_DIR))

from api import app, health, predict  # noqa: E402

# The frontend calls /api/predict; the original Flask routes are /predict and
# /health. The vercel.json rewrite handles this, and these aliases make the
# API work even if the rewrite is skipped.
app.add_url_rule("/api/health", "api_health", health, methods=["GET"])
app.add_url_rule("/api/predict", "api_predict", predict, methods=["POST"])


@app.get("/")
@app.get("/detect")
@app.get("/detect/")
@app.get("/index.html")
def spa():
    return send_from_directory(PUBLIC_DIR, "index.html")


@app.get("/<path:filename>")
def static_or_spa(filename):
    if filename.startswith("api/"):
        abort(404)
    candidate = PUBLIC_DIR / filename
    if candidate.is_file():
        return send_from_directory(PUBLIC_DIR, filename)
    # A missing asset should stay a 404 instead of returning index.html.
    if filename.startswith("assets/") or "." in Path(filename).name:
        abort(404)
    # Unknown extension-less paths are client-side routes handled by React Router.
    return send_from_directory(PUBLIC_DIR, "index.html")
