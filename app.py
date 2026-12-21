"""ToyCycle Planner: a local website where parents plan a toy rotation.

Run it with:
    python3 app.py
then open http://127.0.0.1:8000 in a browser.
"""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

from planner import default_toys, limits, max_episodes_for, plan_rotation

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")


@app.get("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.get("/api/defaults")
def defaults():
    return jsonify({"toys": default_toys(), "limits": limits()})


@app.get("/api/episode-cap")
def episode_cap():
    try:
        toys = int(request.args["toys"])
        days = int(request.args["days"])
    except (KeyError, ValueError):
        return jsonify({"error": "toys and days are required integers"}), 400
    if toys < 2 or days < 1:
        return jsonify({"error": "toys must be >= 2 and days >= 1"}), 400
    return jsonify({"max_episodes": max_episodes_for(toys, days)})


@app.post("/api/plan")
def plan():
    payload = request.get_json(silent=True) or {}
    try:
        result = plan_rotation(
            payload.get("toys") or [],
            payload.get("days", 0),
            payload.get("episodes", 0),
            alpha=payload.get("alpha", 0.5),
        )
    except (KeyError, TypeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(result)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    print(f"ToyCycle Planner running at http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
