"""Web UI: pick two fighters, get a calibrated win-probability split.

    python app.py
    -> http://127.0.0.1:5000
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request

sys.path.insert(0, str(Path(__file__).parent / "src"))
from predict import (  # noqa: E402
    list_all_fighters,
    load_model_bundle,
    load_raw_df,
    predict_matchup,
)

app = Flask(__name__)

# Loaded once at startup so each request is just inference, not disk I/O.
_raw = load_raw_df()
_model, _feature_cols = load_model_bundle()
_fighters = list_all_fighters(_raw)


@app.route("/")
def index():
    return render_template("index.html", fighters=_fighters)


@app.route("/api/predict")
def api_predict():
    fighter_a = request.args.get("fighter_a", "").strip()
    fighter_b = request.args.get("fighter_b", "").strip()

    if not fighter_a or not fighter_b:
        return jsonify({"error": "Pick two fighters."}), 400
    if fighter_a.lower() == fighter_b.lower():
        return jsonify({"error": "Pick two different fighters."}), 400

    try:
        p_a, p_b = predict_matchup(
            fighter_a, fighter_b, raw=_raw, model=_model, feature_cols=_feature_cols
        )
    except ValueError as e:
        return jsonify({"error": str(e)}), 404

    return jsonify({
        "fighter_a": fighter_a,
        "fighter_b": fighter_b,
        "prob_a": round(p_a * 100, 1),
        "prob_b": round(p_b * 100, 1),
    })


if __name__ == "__main__":
    debug = os.environ.get("FLASK_DEBUG", "1") == "1"
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=debug)
