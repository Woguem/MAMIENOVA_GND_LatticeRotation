# Author: Dr Yen Fred Woguem -- MAMIE NOVA project
# License: MIT (see LICENSE)
"""
Peak-focused test metrics, computed from the saved prediction files (no GPU).

For every field with applied strain >= --min-strain (the first steps carry almost no GND):
  rmse        RMSE over the whole field (same definition as train.py), 1e13 m^-2
  top1_ratio  mean(pred) / mean(true) over the 1 % most intense TRUE pixels  (1 = peaks at the
              right level, < 1 = peaks under-predicted)
  top1_relerr mean |pred - true| / mean(true) over those pixels
  p99_ratio   99th percentile of pred / 99th percentile of true (intensity distribution, position-free)
  max_ratio   max(pred) / max(true)
Values are averaged over the fields of every structure, then over the structures.

Usage:
  python peak_metrics.py --runs NAME=DIR NAME=DIR ...   (DIR contains predictions/*.npz)
  e.g. python peak_metrics.py --runs hybrid_ref=$S/results_256/hybrid_seed1 a=$S/results_abc/a/hybrid_seed1
"""
import argparse
import glob
import os

import numpy as np


def metrics(t, p):
    k = max(1, int(0.01 * t.size))
    idx = np.argpartition(t.ravel(), -k)[-k:]
    tt, pp = t.ravel()[idx], p.ravel()[idx]
    return (np.sqrt(((t - p) ** 2).mean()) / 1e13, pp.mean() / tt.mean(),
            np.abs(pp - tt).mean() / tt.mean(),
            np.percentile(p, 99) / np.percentile(t, 99), p.max() / t.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="NAME=DIR pairs")
    ap.add_argument("--min-strain", type=float, default=0.01)
    a = ap.parse_args()
    names = ("rmse", "top1_ratio", "top1_relerr", "p99_ratio", "max_ratio")
    print(f"{'run':14s} {'n':>4s} " + " ".join(f"{n:>11s}" for n in names))
    for item in a.runs:
        name, d = item.split("=", 1)
        files = sorted(glob.glob(os.path.join(d, "predictions", "*.npz")))
        per_struct = []
        for f in files:
            z = np.load(f)
            t, p, st = z["true_rhognd"].astype(np.float64), z["pred_rhognd"].astype(np.float64), z["strain"]
            t = t[:, 0] if t.ndim == 4 else t
            p = p[:, 0] if p.ndim == 4 else p
            rows = [metrics(t[i], p[i]) for i in range(len(st)) if st[i] >= a.min_strain and t[i].max() > 0]
            if rows:
                per_struct.append(np.mean(rows, axis=0))
        if not per_struct:
            print(f"{name:14s} no prediction files in {d}"); continue
        m = np.mean(per_struct, axis=0)
        print(f"{name:14s} {len(per_struct):4d} " + " ".join(f"{v:11.3f}" for v in m))


if __name__ == "__main__":
    main()