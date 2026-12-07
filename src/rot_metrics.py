# Author: Dr Yen Fred Woguem -- MAMIE NOVA project
# License: MIT (see LICENSE)
"""Rotation metrics of a trained theta-model on the WHOLE test set (no file is written in the
run directory). For each test structure, at the last strain step:
  r_i : Pearson correlation between predicted and reference theta_i over all voxels
  G_i : ratio of the RMS in-plane gradients (periodic centred differences), predicted / reference,
        over the voxels whose 4 periodic neighbours have the same initial orientation (Eq. gradratio)
Prints mean +- standard deviation (ddof=1) over the test structures, the values of one structure
(--show) and, as a check of the pipeline, the test RMSE of rho_GND over all fields, to compare
with test_rmse_mean of summary.json. Per-structure values are written to --csv.
Usage (GPU node):
  python rot_metrics.py --run $S/results_C/lam1/hybrid_seed1 --data $S/dataset_gnd256_npz \
         --theta-data $S/dataset_theta256 --csv $S/figures_C/rot_metrics_hybrid_seed1.csv"""
import argparse
import csv
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from orientation import euler_to_matrix
from train import CNNModel, OperatorModel, collate_eval
from train_theta import LazyNpz, ThetaDataset, load_with_case, nye_rho_np


def grad2(f):
    gx = 0.5 * (np.roll(f, -1, 0) - np.roll(f, 1, 0))
    gy = 0.5 * (np.roll(f, -1, 1) - np.roll(f, 1, 1))
    return gx ** 2 + gy ** 2


def in_grain_mask(euler0):
    """Voxels whose 4 periodic neighbours have the same initial orientation matrix."""
    g = euler_to_matrix(*euler0.astype(np.float64))         # (H, W, 3, 3) or (3, 3, H, W)
    g = g.reshape(g.shape[:2] + (-1,)) if g.shape[-2:] == (3, 3) else np.moveaxis(g.reshape((9,) + g.shape[2:]), 0, -1)
    m = np.ones(g.shape[:2], bool)
    for ax in (0, 1):
        for s in (1, -1):
            m &= np.all(np.abs(g - np.roll(g, s, ax)) < 1e-5, axis=-1)
    return m


ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--theta-data", required=True)
ap.add_argument("--csv", required=True)
ap.add_argument("--show", default="structure_106_nt")
ap.add_argument("--batch", type=int, default=8)
a = ap.parse_args()

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ck = torch.load(os.path.join(a.run, "best_model.pth"), map_location="cpu", weights_only=False)
r = ck["args"]
summ = json.load(open(os.path.join(a.run, "summary.json")))
nm = summ["norm"]
n_scalar = 4 if r.get("load_input") else 2
cin = n_scalar + 9 + 1
if r["model"] == "cnn":
    model = CNNModel(cin=cin, cout=3)
else:
    model = OperatorModel(cin=cin, cout=3, modes=r["modes"], width=r["width"], n_layers=r["layers"],
                          use_local=(r["model"] == "hybrid"), use_grid=not r.get("no_grid", False),
                          film=r.get("film", False), dropout=r.get("dropout", 0.0), n_scalar=n_scalar)
model.load_state_dict(ck["state_dict"])
model = model.to(dev).eval()

names = json.load(open(os.path.join(a.data, "split.json")))["test"]
if r.get("limit"):
    names = names[:r["limit"]]
te = load_with_case(a.data, names, lazy=True)
th = {n: LazyNpz(os.path.join(a.theta_data, f"{n}.npz"), "theta") for n in te}
ds = ThetaDataset(te, th, s_theta=nm["theta_rms"], mu=nm["rho_mu"], sd=nm["rho_sd"],
                  load_input=r.get("load_input", False))
print(f"model={r['model']} seed={r['seed']} device={dev} test structures={len(ds.names)} "
      f"fields={len(ds)} theta RMS={np.degrees(nm['theta_rms']):.3f} deg", flush=True)

rows, rmse = [], []
for n in ds.names:
    ids = [i for i, (m, _) in enumerate(ds.index) if m == n]
    sub = torch.utils.data.Subset(ds, ids)
    pred = []
    with torch.no_grad():
        for x, _, _ in DataLoader(sub, batch_size=a.batch, shuffle=False, collate_fn=collate_eval):
            pred.append(model(x.to(dev)).cpu().numpy())
    pt = np.concatenate(pred).astype(np.float64) * nm["theta_rms"]            # (steps, 3, H, W), rad
    tt = np.asarray(th[n][:]).astype(np.float64)
    true_rho = np.asarray(te[n]["rhognd"][:]).astype(np.float64)
    rmse += list(np.sqrt(((nye_rho_np(pt) - true_rho) ** 2).mean(axis=(1, 2))))
    mask = in_grain_mask(te[n]["euler0"])
    row = {"structure": n, "strain": float(te[n]["strain"][-1]), "in_grain_fraction": float(mask.mean())}
    for i, c in enumerate("xyz"):
        p, t = pt[-1, i], tt[-1, i]
        row[f"r_{c}"] = float(np.corrcoef(p.ravel(), t.ravel())[0, 1])
        row[f"G_{c}"] = float(np.sqrt(grad2(p)[mask].mean() / grad2(t)[mask].mean()))
    rows.append(row)

with open(a.csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
print(f"per-structure values written to {a.csv}")
print(f"check: test RMSE over all fields = {np.mean(rmse):.4e} m^-2 "
      f"(summary.json test_rmse_mean = {summ['test_rmse_mean']:.4e})")
print(f"last strain step: {100 * rows[0]['strain']:.1f} %, in-grain voxels "
      f"{100 * np.mean([q['in_grain_fraction'] for q in rows]):.1f} % on average")
for k in ("r", "G"):
    print("  ".join(f"{k}_{c} = {np.mean([q[f'{k}_{c}'] for q in rows]):.3f} +- "
                    f"{np.std([q[f'{k}_{c}'] for q in rows], ddof=1):.3f}" for c in "xyz")
          + f"   (mean +- std over {len(rows)} test structures)")
for q in rows:
    if q["structure"] == a.show:
        print(f"{a.show}: " + "  ".join(f"r_{c} = {q[f'r_{c}']:.3f}" for c in "xyz") + "   "
              + "  ".join(f"G_{c} = {q[f'G_{c}']:.3f}" for c in "xyz"))
