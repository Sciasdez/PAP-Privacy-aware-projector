"""Aggregate results/seed_spread/*.json -> mean +/- sd per cell (Table IV spread).

Run (host or container): python3 src/aggregate_probe_seed_spread.py
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPREAD = os.path.join(HERE, "results", "seed_spread")


def collect(pattern, get):
    """get(json) -> {label: value}; returns {label: [values across seeds]}."""
    vals = {}
    for f in sorted(glob.glob(os.path.join(SPREAD, pattern))):
        d = json.load(open(f))
        for k, v in get(d).items():
            vals.setdefault(k, []).append(v)
    return vals


def show(title, vals):
    print(f"\n== {title} ==")
    for k, v in vals.items():
        a = np.array([x for x in v if x is not None], dtype=float)
        if a.size == 0:
            continue
        print(f"  {k:34s} mean={a.mean()*100:6.2f}  sd={a.std(ddof=1)*100:5.2f}  "
              f"n={a.size}  [{', '.join(f'{x*100:.2f}' for x in a)}]")


def cv_cells(d):
    out = {}
    for rep, kinds in d["results"].items():
        for kind, cells in kinds.items():
            for attr in ("spk", "gender", "age", "accent", "smsr_adapt"):
                out[f"{rep}/{kind}/{attr}"] = cells[attr]
    return out


def rst_cells(d):
    out = {}
    for rep, kinds in d["results"].items():
        for kind, cells in kinds.items():
            out[f"{rep}/{kind}/emotion"] = cells["emotion"]
            out[f"{rep}/{kind}/smsr"] = cells["smsr"]
    return out


if __name__ == "__main__":
    n_cv = len(glob.glob(os.path.join(SPREAD, "mlp_probe_compare_cv_seed*.json")))
    n_rst = len(glob.glob(os.path.join(SPREAD, "mlp_probe_compare_rst_seed*.json")))
    print(f"seed files: CV={n_cv}  RST={n_rst}  (dir: {SPREAD})")
    if n_cv == 0 and n_rst == 0:
        sys.exit("no seed_spread results yet")
    show("CV speaker target (Table IV top)", collect("mlp_probe_compare_cv_seed*.json", cv_cells))
    show("RST emotion target (Table IV bottom)", collect("mlp_probe_compare_rst_seed*.json", rst_cells))
    print("\nNote: linear cells should have sd=0.00 (convex logreg, fixed split); "
          "any nonzero linear sd indicates an environment difference, not seed noise.")
