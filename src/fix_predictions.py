# Author: Dr Yen Fred Woguem -- MAMIE NOVA project
# License: MIT (see LICENSE)
"""
Puts the prediction files written by train.py into EXACTLY the format expected by
the preprint plotting/validation scripts:
  true_rhognd, pred_rhognd : (n_steps, H, W)   (train.py wrote (n_steps, 1, H, W))
  quaternion               : (n_steps, 4, H, W) (unchanged, step-0 orientations)
  strain                   : (n_steps,)
and adds rho0 (initial dislocation density) so that figure labels can read it.

Safe to run several times. Usage:
  python fix_predictions.py --results /path/results_gnd_letter --data /path/dataset_gnd_npz
"""
import argparse
import glob
import os

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True)
    p.add_argument("--data", required=True)
    a = p.parse_args()
    files = sorted(glob.glob(os.path.join(a.results, "*", "predictions", "*.npz")))
    n_fixed = 0
    for f in files:
        d = dict(np.load(f))
        changed = False
        for k in ("true_rhognd", "pred_rhognd"):
            if d[k].ndim == 4:
                d[k] = d[k][:, 0]
                changed = True
        if "rho0" not in d:
            name = os.path.basename(f)
            d["rho0"] = np.load(os.path.join(a.data, name))["rho0"]
            changed = True
        if changed:
            np.savez(f, **d)
            n_fixed += 1
    print(f"{len(files)} prediction files found, {n_fixed} updated")


if __name__ == "__main__":
    main()