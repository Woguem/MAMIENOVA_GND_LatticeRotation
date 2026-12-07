# Author: Dr Yen Fred Woguem -- MAMIE NOVA project
# License: MIT (see LICENSE)
"""
Oracle check for the physical model (route C): can rho_GND be rebuilt from the lattice
rotations alone, through the Nye tensor?  No training, CPU only, reads the RAW EVPFFT outputs.

For a structure and a strain step t:
  Q(x)      = g_t^T g_0                 lattice rotation since the undeformed state (sample frame,
                                        g passive: v_crystal = g v_sample)
  theta(x)  = rotation vector of Q      (axis * angle, exact log map)
  kappa_ij  = d theta_i / d x_j          j = x (axis 0), y (axis 1); d/dz = 0 (2D fields)
  alpha     = kappa^T - tr(kappa) I      Nye tensor (elastic strain gradients neglected)
  rho_rec   = |alpha|_F / b              b = 0.2863 nm (Al), voxel h = 1 um
compared with the rhognd record written by EVPFFT at the same step, for several derivative
schemes (central / forward differences, Willot rotated scheme, spectral).

Printed per (structure, step, scheme):
  r      Pearson correlation rho_rec vs rhognd (1 = same field up to a factor)
  slope  least-squares factor k in rhognd ~ k * rho_rec (1 = same formula, same b and h)
  relerr |rhognd - k rho_rec|_2 / |rhognd|_2 after that best factor
  ratio_mean  mean(rho_rec) / mean(rhognd)
Also printed: max of rhognd at step 0 (expected 0 if GND are measured from the undeformed state).

Usage (Grid'5000, frontend is fine, a few minutes):
  python check_nye.py --src $S/dataset --n 4
  python check_nye.py --src $S/dataset --structures structure_2_nt structure_7_tt --steps 2 13 26
"""
import argparse
import os
import random

import numpy as np

from preprocess_256 import euler_to_matrix, read_load_case, read_records

B_AL = 0.2863e-9      # m, a / sqrt(2) with a = 0.4049 nm
H_VOX = 1e-6          # m


def load_g(path):
    e = read_records(path, {"phi1", "Phi", "phi2"})
    eul = np.stack([e["phi1"], e["Phi"], e["phi2"]]).astype(np.float64)
    if float(np.nanmax(np.abs(eul))) > 2 * np.pi + 1e-3:     # angles written in degrees
        eul = np.deg2rad(eul)
    return euler_to_matrix(*eul)                               # (3, 3, H, W)


def rotation_vector(Q):
    """Exact log map of rotation matrices (3, 3, H, W) -> axis * angle (3, H, W)."""
    w = np.stack([Q[2, 1] - Q[1, 2], Q[0, 2] - Q[2, 0], Q[1, 0] - Q[0, 1]])   # 2 sin(a) * axis
    c = np.clip((Q[0, 0] + Q[1, 1] + Q[2, 2] - 1.0) / 2.0, -1.0, 1.0)
    a = np.arccos(c)
    s = np.sin(a)
    f = np.where(s > 1e-8, a / (2.0 * np.where(s > 1e-8, s, 1.0)), 0.5)
    return w * f


def deriv(f, axis, scheme, h=H_VOX):
    """d f / d x_axis of periodic fields (..., H, W); axis 0 = x (rows), 1 = y (columns)."""
    ax = f.ndim - 2 + axis
    if scheme == "central":
        return (np.roll(f, -1, axis=ax) - np.roll(f, 1, axis=ax)) / (2.0 * h)
    if scheme == "forward":
        return (np.roll(f, -1, axis=ax) - f) / h
    if scheme.startswith("willot_"):
        ob = f.ndim - 2 + (1 - axis)                              # the other in-plane axis
        fp = np.roll(f, -1, axis=ax)
        c = (fp + np.roll(fp, -1, axis=ob) - f - np.roll(f, -1, axis=ob)) / (2.0 * h)
        if scheme == "willot_corner":
            return c
        if scheme == "willot_corner_m":
            return np.roll(np.roll(c, 1, axis=ax), 1, axis=ob)
        if scheme == "willot_avg":
            return 0.25 * (c + np.roll(c, 1, axis=ax) + np.roll(c, 1, axis=ob)
                           + np.roll(np.roll(c, 1, axis=ax), 1, axis=ob))
    H, W = f.shape[-2:]
    fx = np.fft.fftfreq(H)[:, None] * np.ones((1, W))
    fy = np.fft.fftfreq(W)[None, :] * np.ones((H, 1))
    fa, fb = (fx, fy) if axis == 0 else (fy, fx)
    if scheme == "spectral":
        k = 2j * np.pi * fa
        if H % 2 == 0 and axis == 0:
            k[H // 2, :] = 0
        if W % 2 == 0 and axis == 1:
            k[:, W // 2] = 0
    elif scheme == "willot":
        k = 2j * np.sin(np.pi * fa) * np.cos(np.pi * fb)
    else:
        raise ValueError(scheme)
    return np.real(np.fft.ifft2(np.fft.fft2(f) * k)) / h


def rho_from_rotation(g0, gt, scheme):
    Q = np.einsum("jihw,jkhw->ikhw", gt, g0)                   # g_t^T g_0
    th = rotation_vector(Q)
    kap = np.zeros((3, 3) + th.shape[1:])
    for j in (0, 1):
        kap[:, j] = deriv(th, j, scheme)
    tr = kap[0, 0] + kap[1, 1] + kap[2, 2]
    alpha = np.swapaxes(kap, 0, 1) - tr * np.eye(3)[:, :, None, None]
    return np.sqrt((alpha ** 2).sum(axis=(0, 1))) / B_AL


def compare(rec, ref):
    rec, ref = rec.ravel(), ref.ravel().astype(np.float64)
    r = np.corrcoef(rec, ref)[0, 1]
    k = (rec @ ref) / max(rec @ rec, 1e-300)
    rel = np.linalg.norm(ref - k * rec) / max(np.linalg.norm(ref), 1e-300)
    return r, k, rel, rec.mean() / max(ref.mean(), 1e-300)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="raw dataset dir (structure_*/Outputs)")
    ap.add_argument("--structures", nargs="*", default=[])
    ap.add_argument("--n", type=int, default=4, help="random uniaxial_x structures if none given")
    ap.add_argument("--steps", nargs="+", type=int, default=[2, 13, 26],
                    help="indices in the sorted Outputs_0_*.bin list (0 = undeformed)")
    ap.add_argument("--schemes", nargs="+", default=["central", "forward", "willot", "willot_corner", "willot_corner_m",
                             "willot_avg", "spectral"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    names = a.structures
    if not names:
        cand = sorted(d for d in os.listdir(a.src) if d.startswith("structure_"))
        random.Random(a.seed).shuffle(cand)
        for d in cand:
            lc = os.path.join(a.src, d, "Outputs", "load_case.txt")
            if os.path.exists(lc) and read_load_case(lc).get("load_case_name") == "uniaxial_x":
                names.append(d)
            if len(names) >= a.n:
                break

    print(f"b = {B_AL:.4e} m, h = {H_VOX:.0e} m")
    print(f"{'structure':18s} {'step':>4s} {'strain':>7s} {'scheme':>9s} {'r':>7s} {'slope':>8s} "
          f"{'relerr':>7s} {'ratio_mean':>10s}")
    summ = {s: [] for s in a.schemes}
    for n in names:
        od = os.path.join(a.src, n, "Outputs")
        files = sorted(f for f in os.listdir(od) if f.startswith("Outputs_0_") and f.endswith(".bin"))
        strains = [float(s) for s in read_load_case(os.path.join(od, "load_case.txt"))["save_strains"].split(",")]
        g0 = load_g(os.path.join(od, files[0]))
        r0 = read_records(os.path.join(od, files[0]), {"rhognd"})["rhognd"]
        print(f"{n:18s} step 0: max rhognd = {float(np.abs(r0).max()):.3e}")
        for t in a.steps:
            if t >= len(files):
                continue
            path = os.path.join(od, files[t])
            gt = load_g(path)
            ref = read_records(path, {"rhognd"})["rhognd"]
            for sc in a.schemes:
                res = compare(rho_from_rotation(g0, gt, sc), ref)
                summ[sc].append(res)
                print(f"{n:18s} {t:4d} {strains[t]:7.4f} {sc:>9s} {res[0]:7.4f} {res[1]:8.4f} "
                      f"{res[2]:7.4f} {res[3]:10.4f}")
    print("\nmean over all (structure, step):")
    for sc in a.schemes:
        if summ[sc]:
            m = np.mean(summ[sc], axis=0)
            print(f"{sc:>9s}  r={m[0]:.4f}  slope={m[1]:.4f}  relerr={m[2]:.4f}  ratio_mean={m[3]:.4f}")


if __name__ == "__main__":
    main()
