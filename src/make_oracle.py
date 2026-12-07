# Author: Dr Yen Fred Woguem -- MAMIE NOVA project
# License: MIT (see LICENSE)
"""
Ceiling of model C: rho_GND rebuilt from the TRUE lattice rotations (Nye tensor, centred
differences, as EVPFFT) for every test structure of a model-C run, written in the same format
as the predictions, so that peak_metrics.py and smear_check.py can score it unchanged:
  <out>/predictions/<structure>.npz : strain, true_rhognd (EVPFFT), pred_rhognd (oracle)
Whatever metric this 'perfect-rotation' run reaches is the best model C can do with the
present reconstruction (elastic strain gradients neglected).

Usage:
  python make_oracle.py --run $S/results_C/lam1/hybrid_seed1 --theta-data $S/dataset_theta256 \
                        --out $S/results_C/oracle
"""
import argparse
import glob
import os

import numpy as np

from preprocess_theta import nye_rho


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="model-C run dir (predictions/*.npz: test set)")
    ap.add_argument("--theta-data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    od = os.path.join(a.out, "predictions")
    os.makedirs(od, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.run, "predictions", "*.npz")))
    assert files, f"no predictions in {a.run}"
    for k, f in enumerate(files, 1):
        name = os.path.basename(f)[:-4]
        z = np.load(f)
        th = np.load(os.path.join(a.theta_data, f"{name}.npz"))["theta"].astype(np.float64)
        true = z["true_rhognd"]
        assert th.shape[0] == true.shape[0], name
        np.savez(os.path.join(od, f"{name}.npz"), strain=z["strain"], true_rhognd=true,
                 pred_rhognd=nye_rho(th).astype(np.float32))
        if k % 25 == 0 or k == len(files):
            print(f"{k}/{len(files)} oracle fields written", flush=True)


if __name__ == "__main__":
    main()
