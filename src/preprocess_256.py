# Author: Dr Yen Fred Woguem -- MAMIE NOVA project
# License: MIT (see LICENSE)
"""
Pre-processing of the 256x256 CPFFT dataset for rho_GND prediction (MAMIE NOVA), option 1:
ONE task = uniaxial tension along sample x.

  * uniaxial_x structures are kept as they are;
  * uniaxial_y structures are ROTATED by 90 deg about z so that the tensile axis becomes x:
      - point (x, y) -> (x', y') = (y, -x), i.e. R = [[0, 1, 0], [-1, 0, 0], [0, 0, 1]], R e_y = e_x
      - maps (axis 0 = x, axis 1 = y):  new = np.rot90(old, k=-1)  (= R up to a periodic shift)
      - orientations (passive g, sample -> crystal):  g' = g R^T, stored back as Bunge angles
    The rotation is checked on the stress: after rotation, the mean sigma'_11 = (R s R^T)_11
    of the rotated uniaxial_y structures must match sigma_11 of the uniaxial_x structures.
  * biaxial_xy and shear_xy are not used (they cannot be mapped onto tension along x).

For every kept structure it writes <name>.npz with
  rhognd (26, H, W) float32  raw rho_GND (m^-2) at the 26 strain steps > 0
  euler0 (3, H, W)  float32  Bunge Euler angles (rad) of the undeformed state (rotated if needed)
  strain (26,)      float32  applied macroscopic strain (from load_case.txt save_strains)
  rho0   ()         float64  initial dislocation density
  load   str               original load case (uniaxial_x / uniaxial_y)
and split.json: 80/10/10 split BY MICROSTRUCTURE, stratified by (load case, _nt/_tt suffix).

Usage:
  python preprocess_256.py --src /path/dataset --dst /path/dataset_gnd256_npz --workers 16
"""
import argparse
import json
import os
import random
from multiprocessing import Pool

import numpy as np

FIELDS = ["eps11", "eps22", "eps33", "eps32", "eps31", "eps12",
          "sig11", "sig22", "sig33", "sig32", "sig31", "sig12",
          "rhognd", "rhossd", "phi1", "Phi", "phi2"]
R_ROT = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])   # R e_y = e_x


def read_records(path, wanted):
    """Fortran unformatted file: 17 records of N float32, grid size read from the marker."""
    out = {}
    with open(path, "rb") as f:
        for name in FIELDS:
            head = np.fromfile(f, dtype=np.int32, count=1)
            if head.size == 0:
                raise ValueError(f"{path}: truncated before {name}")
            n = int(head[0]) // 4
            side = int(round(np.sqrt(n)))
            assert side * side == n, f"{path}: non-square record ({n} values)"
            data = np.fromfile(f, dtype=np.float32, count=n)
            tail = np.fromfile(f, dtype=np.int32, count=1)
            assert tail.size == 1 and tail[0] == head[0], f"{path}: bad record end for {name}"
            if name in wanted:
                out[name] = data.reshape((side, side), order="F")      # axis 0 = x, axis 1 = y
            if all(w in out for w in wanted):
                break
    return out


def euler_to_matrix(phi1, Phi, phi2):
    """Bunge angles -> passive matrices (3, 3, ...), same convention as orientation.py."""
    c1, s1, c, s, c2, s2 = np.cos(phi1), np.sin(phi1), np.cos(Phi), np.sin(Phi), np.cos(phi2), np.sin(phi2)
    g = np.empty((3, 3) + np.shape(phi1))
    g[0, 0] = c1 * c2 - s1 * s2 * c; g[0, 1] = s1 * c2 + c1 * s2 * c; g[0, 2] = s2 * s
    g[1, 0] = -c1 * s2 - s1 * c2 * c; g[1, 1] = -s1 * s2 + c1 * c2 * c; g[1, 2] = c2 * s
    g[2, 0] = s1 * s; g[2, 1] = -c1 * s; g[2, 2] = c
    return g


def matrix_to_euler(g):
    """Passive matrices (3, 3, ...) -> Bunge angles (rad), inverse of euler_to_matrix."""
    Phi = np.arccos(np.clip(g[2, 2], -1.0, 1.0))
    sing = np.abs(np.sin(Phi)) < 1e-8
    phi1 = np.where(sing, np.arctan2(g[0, 1], g[0, 0]), np.arctan2(g[2, 0], -g[2, 1]))
    phi2 = np.where(sing, 0.0, np.arctan2(g[0, 2], g[1, 2]))
    return np.mod(phi1, 2 * np.pi), Phi, np.mod(phi2, 2 * np.pi)


def rot_map(a):
    """Rotate maps (..., H, W) so that the old y axis becomes the new x axis."""
    return np.ascontiguousarray(np.rot90(a, k=-1, axes=(-2, -1)))


def read_load_case(path):
    d = {}
    for line in open(path):
        if "=" in line:
            k, v = line.strip().split("=", 1)
            d[k] = v
    return d


def process(args):
    src, dst, sdir, keep = args
    out_dir = os.path.join(src, sdir, "Outputs")
    lc = read_load_case(os.path.join(out_dir, "load_case.txt"))
    load = lc["load_case_name"]
    if load not in keep:
        return None
    strains = [float(s) for s in lc["save_strains"].split(",")]
    files = sorted(f for f in os.listdir(out_dir) if f.startswith("Outputs_0_") and f.endswith(".bin"))
    assert len(files) == len(strains), f"{sdir}: {len(files)} files vs {len(strains)} strains"
    assert files[0] == "Outputs_0_0000.bin", f"{sdir}: first file {files[0]}"
    dst_file = os.path.join(dst, f"{sdir}.npz")

    # resume: an existing, readable file is kept (only the last raw step is re-read for the
    # stress check); an unreadable / truncated one is rewritten
    if os.path.exists(dst_file):
        try:
            d = np.load(dst_file)
            gnd = d["rhognd"]
            assert gnd.shape[0] == len(strains) - 1 and d["euler0"].shape[0] == 3 and str(d["load"]) == load
            r = read_records(os.path.join(out_dir, files[-1]), {"sig11", "sig22", "sig12"})
            sig = np.zeros((3, 3))
            sig[0, 0], sig[1, 1] = r["sig11"].mean(), r["sig22"].mean()
            sig[0, 1] = sig[1, 0] = r["sig12"].mean()
            if load == "uniaxial_y":
                sig = R_ROT @ sig @ R_ROT.T
            return sdir, load, gnd.shape, False, float(gnd.min()), float(gnd.max()), sig[0, 0], sig[1, 1]
        except Exception as exc:                                  # noqa: BLE001
            print(f"  {sdir}: existing file unreadable ({exc}), rewritten", flush=True)

    e = read_records(os.path.join(out_dir, files[0]), {"phi1", "Phi", "phi2"})
    eul = np.stack([e["phi1"], e["Phi"], e["phi2"]]).astype(np.float64)
    degrees = float(np.nanmax(np.abs(eul))) > 2 * np.pi + 1e-3
    if degrees:
        eul = np.deg2rad(eul)
    gnd, sig = [], None
    for k, f in enumerate(files[1:]):
        want = {"rhognd", "sig11", "sig22", "sig12"} if k == len(files) - 2 else {"rhognd"}
        r = read_records(os.path.join(out_dir, f), want)
        gnd.append(r["rhognd"])
        if "sig11" in r:
            sig = np.zeros((3, 3))
            sig[0, 0], sig[1, 1] = r["sig11"].mean(), r["sig22"].mean()
            sig[0, 1] = sig[1, 0] = r["sig12"].mean()
    gnd = np.stack(gnd).astype(np.float32)

    if load == "uniaxial_y":
        g = euler_to_matrix(*eul)
        g_rot = np.einsum("ijhw,kj->ikhw", g, R_ROT)          # g' = g R^T
        g_rot = rot_map(g_rot)                                   # move the pixels
        eul = np.stack(matrix_to_euler(g_rot))
        assert np.allclose(euler_to_matrix(*eul), g_rot, atol=1e-6), f"{sdir}: Euler round trip"
        gnd = rot_map(gnd)
        sig = R_ROT @ sig @ R_ROT.T
    rho0 = float(open(os.path.join(out_dir, "rho0.txt")).read().replace("d", "e").replace("D", "e").strip())
    tmp = dst_file + ".tmp.npz"                                  # atomic write: never a half file
    np.savez(tmp, rhognd=gnd, euler0=eul.astype(np.float32),
             strain=np.array(strains[1:], np.float32), rho0=np.float64(rho0), load=load)
    os.replace(tmp, dst_file)
    return sdir, load, gnd.shape, degrees, float(gnd.min()), float(gnd.max()), sig[0, 0], sig[1, 1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--loads", nargs="+", default=["uniaxial_x", "uniaxial_y"])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    os.makedirs(a.dst, exist_ok=True)
    dirs = sorted(d for d in os.listdir(a.src) if d.startswith("structure_")
                  and os.path.exists(os.path.join(a.src, d, "Outputs", ".evpfft_done")))
    todo = [(a.src, a.dst, d, set(a.loads)) for d in dirs]
    res = []
    with Pool(a.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(process, todo, chunksize=4), 1):
            if r:
                res.append(r)
            if k % 100 == 0:
                print(f"  {k}/{len(todo)} simulations read, {len(res)} kept", flush=True)
    res.sort()

    print(f"{len(res)} structures kept out of {len(dirs)} finished simulations")
    for ld in a.loads:
        rr = [r for r in res if r[1] == ld]
        if rr:
            print(f"  {ld:11s}: {len(rr)} structures | mean sigma_11 after rotation = "
                  f"{np.mean([r[6] for r in rr]):.1f} | mean sigma_22 = {np.mean([r[7] for r in rr]):.1f} (MPa)")
    print("  -> sigma_11 must dominate sigma_22 for BOTH load cases (tension along x after rotation)")
    print(f"shapes: {sorted({r[2] for r in res})} | Euler in degrees converted: {sum(r[3] for r in res)}")
    print(f"rho_GND min/max: {min(r[4] for r in res):.3e} / {max(r[5] for r in res):.3e}")

    # split by microstructure, stratified by (load case, suffix _nt / _tt)
    rng = random.Random(a.seed)
    split = {"train": [], "val": [], "test": []}
    groups = {}
    for r in res:
        groups.setdefault((r[1], r[0].rsplit("_", 1)[-1]), []).append(r[0])
    for key in sorted(groups):
        names = sorted(groups[key]); rng.shuffle(names)
        n = len(names); n_tr, n_va = int(0.8 * n), int(0.1 * n)
        split["train"] += names[:n_tr]; split["val"] += names[n_tr:n_tr + n_va]; split["test"] += names[n_tr + n_va:]
        print(f"  group {key}: {n} -> {n_tr}/{n_va}/{n - n_tr - n_va}")
    json.dump({k: sorted(v) for k, v in split.items()}, open(os.path.join(a.dst, "split.json"), "w"), indent=1)
    print(f"split: train {len(split['train'])} / val {len(split['val'])} / test {len(split['test'])}")


if __name__ == "__main__":
    main()