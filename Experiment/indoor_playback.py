"""Join the recorded 60 GHz estimates with floor geometry for offline viewing only."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def build(results, data):
    info = json.loads((results / "inputs.json").read_text())
    with (results / "frames.csv").open() as f:
        rows = list(csv.DictReader(f))
    ref = [[float(r["reference_x_m"]), float(r["reference_y_m"])] for r in rows[:45]]
    # Only the floor geometry is copied. The original viewer keeps its
    # measured paths and derived parameters separate from these results.
    html = (data / "visualizations/index.html").read_text()
    raw = html.split('<script id="data" type="application/json">', 1)[1]
    scene = json.JSONDecoder().raw_decode(raw)[0]
    np.testing.assert_allclose(scene["tx"], info["station"][:2])
    np.testing.assert_allclose([r["xy"] for r in scene["frames"]], ref)
    tracks = {}
    for line in (results / "estimates.jsonl").read_text().splitlines():
        r = json.loads(line)
        series = tracks.setdefault(r["seed"], {}).setdefault(r["mode"], [])
        if r["frame_id"] != len(series):
            raise ValueError("Nonsequential results")
        series.append(dict(p=r["pose"], va=[a["xy"] for a in r["va"]]))
    if not all(len(m) == 4 and all(len(s) == 45 for s in m.values()) for m in tracks.values()):
        raise ValueError("Expected complete runs for the four alternatives")
    payload = dict(tx=scene["tx"], floor=scene["floor"], ref=ref, tracks=tracks)
    template = Path(__file__).with_suffix(".html").read_text()
    encoded = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    (results / "index.html").write_text(
        template.replace("/*DATA*/null", encoded), encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    build(args.results, args.data)
