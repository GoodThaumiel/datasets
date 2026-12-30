"""Stratified paired diagnostics on one numeric row per independent call.
Input CSV columns: source_group,lang,source,off_nll,on_nll.
NLLs are call means on exactly the same preselected first-failure slots.
Never submit duplicate calls or token-level rows. Internal files only.
"""

import csv
import json
import math
import random
import sys
from pathlib import Path
from statistics import fmean

CFG = json.loads(Path(__file__).with_name("pilot.json").read_text())


def estimate(rows, draws=None):
    cells = {(l, s): [] for l in CFG["languages"] for s in CFG["sources"]}
    seen = set()
    for row in rows:
        g = row["source_group"].strip()
        key = (row["lang"], row["source"])
        a, b = float(row["off_nll"]), float(row["on_nll"])
        if (
            not g
            or g in seen
            or key not in cells
            or min(a, b) < 0
            or not all(map(math.isfinite, (a, b)))
        ):
            raise ValueError("invalid or duplicate source group, cell, or NLL")
        seen.add(g)
        cells[key].append((g, a - b))
    vals = [[x for _, x in sorted(v)] for v in cells.values()]
    result = {
        "n": len(seen),
        "cells": {
            "/".join(k): {"n": len(v), "gain": fmean(v) if v else None}
            for k, v in zip(cells, vals)
        },
    }
    result["gain"] = fmean(map(fmean, vals)) if all(vals) else None
    result["ci95"] = None
    result["sufficient"] = (
        min(map(len, vals)) >= CFG["gates"]["min_primary_calls_per_cell"]
    )
    if not result["sufficient"]:
        return result
    rng = random.Random(CFG["seed"])
    n = CFG["bootstrap_draws"] if draws is None else draws
    if n < 40:
        raise ValueError("use at least 40 bootstrap replicates")
    reps = sorted(
        fmean(fmean(rng.choices(v, k=len(v))) for v in vals) for _ in range(n)
    )
    result["ci95"] = [reps[math.ceil(n * p) - 1] for p in (0.025, 0.975)]
    return result


if __name__ == "__main__":
    with open(sys.argv[1], newline="", encoding="utf-8") as stream:
        print(json.dumps(estimate(csv.DictReader(stream)), indent=2, allow_nan=False))
