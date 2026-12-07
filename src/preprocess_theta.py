# Author: Dr Yen Fred Woguem -- MAMIE NOVA project
# License: MIT (see LICENSE)
"""
Physical model C: lattice-rotation targets.

For every structure of an existing dataset_gnd256_npz split (uniaxial_x, and uniaxial_y rotated
by 90 deg exactly as in preprocess_256.py), reads the Euler angles of the 27 raw EVPFFT outputs
and writes the lattice rotation since the undeformed state at the 26 strain steps > 0:
  Q_t = g_t^T g_0  (sample frame),  theta_t = rotation vector of Q_t (axis * angle, rad)
  -> <dst>/<structure>.npz : theta (26, 3, H, W) float16
For uniaxial_y the orientation matrices are rotated (g' = g R^T, pixels rot90) BEFORE theta is
computed, so theta is automatically expressed in the rotated frame.

Oracle check, for every structure (written to <dst>/oracle.csv and summarised at the end):
rho_GND rebuilt from the STORED (float16) theta with the Nye tensor and centred differences
(the scheme of EVPFFT's rhognd, see check_nye.py), compared with the rhognd of the npz dataset:
RMSE (1e13 m^-2, per field then mean, as train.py) and relative L2 error at the last step.
This is the error floor of model C (a perfect theta prediction).

Resumable (existing readable files are kept), atomic writes.
Usage:
  python preprocess_theta.py --src $S/dataset --npz $S/dataset_gnd256_npz --dst $S/dataset_theta256 --workers 8
"""
import argparse
import csv
import json
import os
from multiprocessing import Pool

import numpy as np

from check_nye import B_AL, H_VOX, rotation_vector
from preprocess_256 import R_ROT, euler_to_matrix, read_load_case, read_records, rot_map


def nye_rho(theta):
    """theta (..., 3, H, W) rad -> rho_GND (..., H, W) m^-2, centred differences, d/dz = 0."""
    dx = (np.roll(theta, -1, axis=-2) - np.roll(theta, 1, axis=-2)) / (2.0 * H_VOX)
    dy = (np.roll(theta, -1, axis=-1) - np.roll(theta, 1, axis=-1)) / (2.0 * H_VOX)
    # kappa[i, j] = d theta_i / d x_j ; alpha = kappa^T - tr(kappa) I
    k11, k21, k31 = dx[..., 0, :, :], dx[..., 1, :, :], dx[..., 2, :, :]
    k12, k22, k32 = dy[..., 0, :, :], dy[..., 1, :, :], dy[..., 2, :, :]
    tr = k11 + k22
    a11, a22, a33 = k11 - tr, k22 - tr, -tr
    a12, a21 = k21, k12          # alpha_ij = kappa_ji
    a13, a23 = k31, k32          # alpha_31 = kappa_13 = 0, alpha_32 = kappa_23 = 0
    s = a11 ** 2 + a22 ** 2 + a33 ** 2 + a12 ** 2 + a21 ** 2 + a13 ** 2 + a23 ** 2
    return np.sqrt(s) / B_AL


def load_g(path, rotate):
    e = read_records(path, {"phi1", "Phi", "phi2"})
    eul = np.stack([e["phi1"], e["Phi"], e["phi2"]]).astype(np.float64)
    if float(np.nanmax(np.abs(eul))) > 2 * np.pi + 1e-3:
        eul = np.deg2rad(eul)
    g = euler_to_matrix(*eul)
    if rotate:
        g = rot_map(np.einsum("ijhw,kj->ikhw", g, R_ROT))
    return g


def process(args):
    src, npz_dir, dst, name = args
    out = os.path.join(dst, f"{name}.npz")
    ref = np.load(os.path.join(npz_dir, f"{name}.npz"))
    gnd = ref["rhognd"].astype(np.float64)
    theta = None
    if os.path.exists(out):
        try:
            theta = np.load(out)["theta"]
            assert theta.shape == (gnd.shape[0], 3) + gnd.shape[1:]
        except Exception as exc:                                  # noqa: BLE001
            print(f"  {name}: existing file unreadable ({exc}), rewritten", flush=True)
            theta = None
    if theta is None:
        od = os.path.join(src, name, "Outputs")
        load = read_load_case(os.path.join(od, "load_case.txt"))["load_case_name"]
        assert load == str(ref["load"]), f"{name}: load {load} vs {ref['load']}"
        files = sorted(f for f in os.listdir(od) if f.startswith("Outputs_0_") and f.endswith(".bin"))
        assert len(files) == gnd.shape[0] + 1, f"{name}: {len(files)} files vs {gnd.shape[0]} steps"
        rot = load == "uniaxial_y"
        g0 = load_g(os.path.join(od, files[0]), rot)
        th = []
        for f in files[1:]:
            gt = load_g(os.path.join(od, f), rot)
            th.append(rotation_vector(np.einsum("jihw,jkhw->ikhw", gt, g0)))
        theta = np.stack(th).astype(np.float16)
        tmp = out + ".tmp.npz"
        np.savez(tmp, theta=theta)
        os.replace(tmp, out)
    rec = nye_rho(theta.astype(np.float64))
    rmse = float(np.mean(np.sqrt(((rec - gnd) ** 2).mean(axis=(1, 2))))) / 1e13
    rel = float(np.linalg.norm(rec[-1] - gnd[-1]) / max(np.linalg.norm(gnd[-1]), 1e-300))
    return name, str(ref["load"]), rmse, rel, float(np.abs(theta).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="raw dataset (structure_*/Outputs)")
    ap.add_argument("--npz", required=True, help="dataset_gnd256_npz (split.json + rhognd)")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="debug: only N structures")
    a = ap.parse_args()
    os.makedirs(a.dst, exist_ok=True)
    split = json.load(open(os.path.join(a.npz, "split.json")))
    names = [n for k in ("train", "val", "test") for n in split[k]]
    if a.limit:
        names = names[:a.limit]
    jobs = [(a.src, a.npz, a.dst, n) for n in names]
    res = []
    with Pool(a.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(process, jobs), 1):
            res.append(r)
            if k % 25 == 0 or k == len(jobs):
                print(f"{k}/{len(jobs)} done (last {r[0]}: oracle RMSE {r[2]:.3f}e13, "
                      f"rel {r[3]:.3f}, max|theta| {np.rad2deg(r[4]):.1f} deg)", flush=True)
    with open(os.path.join(a.dst, "oracle.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["structure", "load", "oracle_rmse_1e13", "rel_l2_last_step", "max_abs_theta_rad"])
        w.writerows(sorted(res))
    test = set(split["test"])
    for lab, sel in (("all", res), ("test", [r for r in res if r[0] in test])):
        for load in ("uniaxial_x", "uniaxial_y"):
            s = [r for r in sel if r[1] == load]
            if s:
                print(f"oracle {lab:4s} {load:10s} n={len(s):4d}  RMSE {np.mean([r[2] for r in s]):.3f}e13"
                      f"  rel_L2(last step) {np.mean([r[3] for r in s]):.3f}")


if __name__ == "__main__":
    main()
