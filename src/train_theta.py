# Author: Dr Yen Fred Woguem -- MAMIE NOVA project
# License: MIT (see LICENSE)
"""
Physical model C (MAMIE NOVA, rho_GND letter): the network predicts the LATTICE ROTATION
theta (3 channels, rad, since the undeformed state, sample frame) and rho_GND is rebuilt
from it with the Nye tensor, exactly as EVPFFT computes rhognd (centred differences,
b = 0.2863 nm, h = 1 um, d/dz = 0; see check_nye.py):
    kappa_ij = d theta_i / d x_j,  alpha = kappa^T - tr(kappa) I,  rho = |alpha|_F / b

Inputs (12 channels): strain, rho0 (as train.py) + 9 channels of the harmonic (traceless) part
of the cubic 4th-order tensor  T_ijkl = sum_c a_ci a_cj a_ck a_cl  (a_c = cube axes in the
sample frame = rows of g): continuous, invariant under the 24 cubic rotations and COMPLETE
(it determines the orientation up to cubic symmetry, including the sense of the lattice
rotation, which the 'inv' descriptors lose) + the grain-boundary misorientation map.
The 9 independent components are those with at most one index z.

Targets: theta / s_theta (s_theta = RMS of theta over the training set) and the z-score of
rho_GND (mu, sd over the training set, as --target raw --scale zscore in train.py).
Loss:  MSE(theta) + lambda * MSE(z(rho rebuilt from predicted theta), z(rho_GND EVPFFT)).
Validation (best model, early stopping): the rho term only, so runs with different lambda
are selected on the same quantity.

Mirror augmentation (as train.py): pixels flipped, orientation g -> M g M; then the tensor
components change sign as (-1)^(number of mirrored indices) and theta (a pseudo-vector)
becomes  -M theta.

Options added for the two follow-up experiments:
  --rho-peak-alpha A  weight 1 + A * max(z_rho_true, 0) on the rho term of the TRAINING loss
                      (z = z-score of rho_GND: background ~ -0.4 -> weight 1, p99 ~ 4 -> 1 + 4A);
                      the validation loss stays the plain rho MSE.
  --extra-data DIR    second npz dataset (own split.json, e.g. biaxial_xy + shear_xy): its train
                      structures are ADDED to the training set; validation and the main test stay
                      those of --data (uniaxial), its test structures are scored separately
                      (test_rmse_extra_mean; predictions in predictions_extra/ with --save-extra).
  --load-input        2 more input channels, one-hot load case (biaxial, shear; uniaxial = 0, 0),
                      read by FiLM together with strain and rho0 (n_scalar = 4).
  Shear samples are only augmented by the 180 deg rotation (both mirrors): a single mirror
  reverses the sign of the shear, a load case absent from the data.
  --lazy              rho_GND and theta are NOT held in RAM: each strain step is read from the
                      .npz files when needed (memory-mapped member of the uncompressed npz);
                      only the input features stay in memory. Same numbers, much less RAM
                      (needed for the 4-load-case run: ~30 GB otherwise).

Usage:
  python train_theta.py --data $S/dataset_gnd256_npz --theta-data $S/dataset_theta256 \
      --out $S/results_C/lam1 --model hybrid --seed 1 --lam 1 ...
"""
import argparse
import json
import os
import struct
import zipfile

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from orientation import euler_to_matrix, matrix_to_quat
from train import (EPS_RANGE, RHO0_RANGE, CNNModel, OperatorModel, collate_eval, collate_train,
                   inference_time, load_structures, misorientation_map, norm_minmax, set_seed,
                   train)

B_AL = 0.2863e-9      # m
H_VOX = 1e-6          # m
# 9 independent components of a traceless symmetric 4th-order tensor (at most one index z=2)
C4_IDX = [(0, 0, 0, 0), (0, 0, 0, 1), (0, 0, 1, 1), (0, 1, 1, 1), (1, 1, 1, 1),
          (0, 0, 0, 2), (0, 0, 1, 2), (0, 1, 1, 2), (1, 1, 1, 2)]
C4_SCALE = 2.5        # components in about [-0.7, 1]
LOAD_CODE = {"uniaxial_x": (0.0, 0.0), "uniaxial_y": (0.0, 0.0),
             "biaxial_xy": (1.0, 0.0), "shear_xy": (0.0, 1.0)}
FLIPS_ALL = [(False, False), (True, False), (False, True), (True, True)]
FLIPS_SHEAR = [(False, False), (True, True), (False, False), (True, True)]


def cubic4_features(g):
    """(3, 3, H, W) passive matrices -> (9, H, W) harmonic cubic tensor components."""
    out = []
    for i, j, k, l in C4_IDX:
        t = (g[:, i] * g[:, j] * g[:, k] * g[:, l]).sum(axis=0)          # sum over cube axes c
        iso = (float(i == j and k == l) + float(i == k and j == l) + float(i == l and j == k)) / 5.0
        out.append(C4_SCALE * (t - iso))
    return np.stack(out).astype(np.float32)


C4_SIGN = {ax: np.array([(-1.0) ** sum(int(m == ax) for m in idx) for idx in C4_IDX], np.float32)
           for ax in (0, 1)}                       # sign change under the mirror of sample axis ax
TH_SIGN = {0: np.array([1.0, -1.0, -1.0], np.float32),   # -M theta, M = diag(-1, 1, 1)
           1: np.array([-1.0, 1.0, -1.0], np.float32)}   # -M theta, M = diag(1, -1, 1)


def nye_rho_np(theta):
    """theta (..., 3, H, W) rad -> rho (..., H, W) m^-2 (centred differences, as EVPFFT)."""
    dx = (np.roll(theta, -1, axis=-2) - np.roll(theta, 1, axis=-2)) / (2.0 * H_VOX)
    dy = (np.roll(theta, -1, axis=-1) - np.roll(theta, 1, axis=-1)) / (2.0 * H_VOX)
    tr = dx[..., 0, :, :] + dy[..., 1, :, :]
    s = ((dx[..., 0, :, :] - tr) ** 2 + (dy[..., 1, :, :] - tr) ** 2 + tr ** 2
         + dx[..., 1, :, :] ** 2 + dy[..., 0, :, :] ** 2 + dx[..., 2, :, :] ** 2 + dy[..., 2, :, :] ** 2)
    return np.sqrt(s) / B_AL


def nye_rho_torch(theta):
    """Same as nye_rho_np for (B, 3, H, W) tensors, differentiable."""
    dx = (torch.roll(theta, -1, dims=-2) - torch.roll(theta, 1, dims=-2)) / (2.0 * H_VOX)
    dy = (torch.roll(theta, -1, dims=-1) - torch.roll(theta, 1, dims=-1)) / (2.0 * H_VOX)
    tr = dx[:, 0] + dy[:, 1]
    s = ((dx[:, 0] - tr) ** 2 + (dy[:, 1] - tr) ** 2 + tr ** 2
         + dx[:, 1] ** 2 + dy[:, 0] ** 2 + dx[:, 2] ** 2 + dy[:, 2] ** 2)
    return torch.sqrt(s + 1.0) / B_AL          # +1 (1/m^2): finite gradient at alpha = 0


class ThetaLoss(nn.Module):
    """pred (B, 3, H, W) = theta / s_theta;  y (B, 4, H, W) = [theta / s_theta, z(rho)]."""

    def __init__(self, s_theta, mu, sd, lam, rho_only=False, peak_alpha=0.0):
        super().__init__()
        self.s_theta, self.mu, self.sd, self.lam, self.rho_only = s_theta, mu, sd, lam, rho_only
        self.peak_alpha = peak_alpha

    def forward(self, pred, y):
        z = (nye_rho_torch(pred * self.s_theta) - self.mu) / self.sd
        if self.rho_only:
            return ((z - y[:, 3]) ** 2).mean()
        if self.peak_alpha > 0:
            w = 1.0 + self.peak_alpha * torch.clamp(y[:, 3], min=0.0)
            l_rho = (w * (z - y[:, 3]) ** 2).sum() / w.sum()
        else:
            l_rho = ((z - y[:, 3]) ** 2).mean()
        return ((pred - y[:, :3]) ** 2).mean() + self.lam * l_rho


class ThetaDataset(Dataset):
    def __init__(self, structures, theta, s_theta, mu, sd, augment=False, load_input=False):
        self.s, self.th = structures, theta
        self.s_theta, self.mu, self.sd, self.augment = s_theta, mu, sd, augment
        self.load_input = load_input
        self.names = sorted(structures)
        self.index = [(n, t) for n in self.names for t in range(structures[n]["rhognd"].shape[0])]
        self.feat = {}
        for n in self.names:                       # orientation matrices are NOT kept (RAM)
            g = euler_to_matrix(*structures[n]["euler0"].astype(np.float64))
            self.feat[n] = np.concatenate([cubic4_features(g), misorientation_map(g)]).astype(np.float16)

    def __len__(self):
        return len(self.index)

    def _make(self, n, t, flips):
        rho = self.s[n]["rhognd"][t].astype(np.float32)
        th = self.th[n][t].astype(np.float32) / self.s_theta
        o = self.feat[n].astype(np.float32)
        for ax, f in enumerate(flips):
            if f:
                rho, th, o = np.flip(rho, -2 + ax), np.flip(th, -2 + ax), np.flip(o, -2 + ax)
                th = th * TH_SIGN[ax][:, None, None]
                o = o.copy(); o[:9] *= C4_SIGN[ax][:, None, None]
        H, W = rho.shape
        eps = float(self.s[n]["strain"][t]); rho0 = float(self.s[n]["rho0"])
        lo, hi = np.log10(RHO0_RANGE[0] + 1), np.log10(RHO0_RANGE[1] + 1)
        sc = [norm_minmax(eps, *EPS_RANGE), norm_minmax(np.log10(rho0 + 1), lo, hi)]
        if self.load_input:
            sc += list(LOAD_CODE[self.s[n]["load"]])
        x = np.concatenate([np.full((len(sc), H, W), 0.0, np.float32) + np.array(sc, np.float32)[:, None, None], o])
        y = np.concatenate([th, ((rho - self.mu) / self.sd)[None]]).astype(np.float32)
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(y))

    def __getitem__(self, i):
        n, t = self.index[i]
        if not self.augment:
            return (*self._make(n, t, (False, False)), i)
        flips = FLIPS_SHEAR if self.s[n]["load"] == "shear_xy" else FLIPS_ALL
        return [(*self._make(n, t, f), i) for f in flips]


def test(model, ds, device, out_dir, save, keep, sub="predictions"):
    model.eval()
    pred_dir = os.path.join(out_dir, sub)
    if save or keep:
        os.makedirs(pred_dir, exist_ok=True)
    loader = DataLoader(ds, batch_size=8, shuffle=False, collate_fn=collate_eval)
    th_pred = np.empty((len(ds), 3) + ds.s[ds.names[0]]["rhognd"].shape[1:], np.float32)
    with torch.no_grad():
        for x, _, idx in loader:
            th_pred[idx] = model(x.to(device)).cpu().numpy() * ds.s_theta
    rmse, rmse_oracle = [], []
    for n in ds.names:
        ids = [i for i, (m, _) in enumerate(ds.index) if m == n]
        true32 = np.asarray(ds.s[n]["rhognd"][:])
        true = true32.astype(np.float64)
        th_true = np.asarray(ds.th[n][:])
        pt = th_pred[ids].astype(np.float64)
        pred = nye_rho_np(pt).astype(np.float32)
        orac = nye_rho_np(th_true.astype(np.float64))
        rmse += list(np.sqrt(((true - pred) ** 2).mean(axis=(1, 2))))
        rmse_oracle += list(np.sqrt(((true - orac) ** 2).mean(axis=(1, 2))))
        if save or n in keep:
            extra = {"pred_theta": pt.astype(np.float16), "true_theta": th_true} if n in keep else {}
            g = euler_to_matrix(*ds.s[n]["euler0"].astype(np.float64))
            np.savez(os.path.join(pred_dir, f"{n}.npz"), strain=ds.s[n]["strain"],
                     quaternion=matrix_to_quat(g).astype(np.float32),
                     true_rhognd=true32, pred_rhognd=pred, rho0=ds.s[n]["rho0"], **extra)
    return (float(np.mean(rmse)), float(np.std(rmse)), float(np.mean(rmse_oracle)))


class LazyNpz:
    """One array of an UNCOMPRESSED .npz, read on demand through a memory map (only the
    indexed strain steps are read). Supports a[t], a[:], a.shape like an ndarray."""

    def __init__(self, path, key):
        self.path, self.key = path, key
        with zipfile.ZipFile(path) as zf:
            info = zf.getinfo(key + ".npy")
        self.stored = info.compress_type == zipfile.ZIP_STORED
        if not self.stored:                                   # compressed: no memory map
            with np.load(path) as d:
                a = d[key]
                self.shape, self.dtype = a.shape, a.dtype
            return
        with open(path, "rb") as f:
            f.seek(info.header_offset)
            local = f.read(30)
            n_name, n_extra = struct.unpack("<HH", local[26:30])
            f.seek(info.header_offset + 30 + n_name + n_extra)
            version = np.lib.format.read_magic(f)
            if version == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
            else:
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
            self.offset = f.tell()
        self.shape, self.dtype, self.order = tuple(shape), dtype, ("F" if fortran else "C")

    def __getitem__(self, idx):
        if not self.stored:                                   # compressed member: plain read
            with np.load(self.path) as d:
                return np.array(d[self.key][idx])
        mm = np.memmap(self.path, dtype=self.dtype, mode="r", offset=self.offset,
                       shape=self.shape, order=self.order)
        out = np.array(mm[idx])
        del mm
        return out


def load_with_case(data_dir, names, lazy=False):
    if not lazy:
        out = load_structures(data_dir, names)
    else:
        out = {}
        for n in names:
            path = os.path.join(data_dir, f"{n}.npz")
            d = np.load(path)
            out[n] = {k: d[k] for k in ("euler0", "strain", "rho0")}
            out[n]["rhognd"] = LazyNpz(path, "rhognd")
    for n in names:
        out[n]["load"] = str(np.load(os.path.join(data_dir, f"{n}.npz"))["load"])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="dataset_gnd256_npz (split, rhognd, euler0, ...)")
    p.add_argument("--theta-data", required=True, help="output of preprocess_theta.py")
    p.add_argument("--out", required=True)
    p.add_argument("--model", required=True, choices=["hybrid", "fno", "cnn"])
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--lam", type=float, default=1.0, help="weight of the rho term of the loss")
    p.add_argument("--rho-peak-alpha", type=float, default=0.0,
                   help="peak weight 1 + A*max(z_true, 0) on the rho term of the training loss")
    p.add_argument("--extra-data", default=None, help="extra npz dataset added to TRAINING only")
    p.add_argument("--load-input", action="store_true", help="one-hot load case through FiLM")
    p.add_argument("--save-extra", action="store_true", help="save predictions of the extra test set")
    p.add_argument("--lazy", action="store_true", help="read rho_GND / theta from disk on demand (RAM)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=3, help="x4 with augmentation")
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--modes", type=int, default=8)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--no-grid", action="store_true")
    p.add_argument("--film", action="store_true")
    p.add_argument("--sched", choices=["cosine", "none"], default="none")
    p.add_argument("--patience", type=int, default=10, help="in validation checks")
    p.add_argument("--val-every", type=int, default=1)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--max-hours", type=float, default=1e6)
    p.add_argument("--test-on-timeout", action="store_true")
    p.add_argument("--no-save-pred", action="store_true")
    p.add_argument("--save-structures", nargs="*", default=[])
    p.add_argument("--limit", type=int, default=0, help="debug: N structures per split")
    p.add_argument("--max-steps", type=int, default=0, help="debug: first N strain steps")
    a = p.parse_args()
    a.val_iters, a.peak_alpha, a.grad_weight = 0, 0.0, 0.0    # read by train.train()

    out_dir = os.path.join(a.out, f"{a.model}_seed{a.seed}")
    os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(os.path.join(out_dir, "summary.json")):
        print(f"{out_dir}: run already finished (summary.json exists), nothing to do")
        return
    set_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    split = json.load(open(os.path.join(a.data, "split.json")))
    if a.limit:
        split = {k: v[:a.limit] for k, v in split.items()}
    tr, va, te = (load_with_case(a.data, split[k], a.lazy) for k in ("train", "val", "test"))
    te_x = {}
    if a.extra_data:
        sx = json.load(open(os.path.join(a.extra_data, "split.json")))
        if a.limit:
            sx = {k: v[:a.limit] for k, v in sx.items()}
        extra_tr = load_with_case(a.extra_data, sx["train"], a.lazy)
        assert not set(extra_tr) & (set(tr) | set(va) | set(te)), "extra structures overlap --data"
        tr.update(extra_tr)
        te_x = load_with_case(a.extra_data, sx["test"], a.lazy)
    if a.lazy:
        th = {n: LazyNpz(os.path.join(a.theta_data, f"{n}.npz"), "theta") for d in (tr, va, te, te_x) for n in d}
    else:
        th = {n: np.load(os.path.join(a.theta_data, f"{n}.npz"))["theta"]
              for d in (tr, va, te, te_x) for n in d}
    if a.max_steps:
        for d in (tr, va, te, te_x):
            for n, s in d.items():
                s["rhognd"], s["strain"] = s["rhognd"][:a.max_steps], s["strain"][:a.max_steps]
                th[n] = th[n][:a.max_steps]
    for n in th:
        assert th[n].shape[0] == (tr.get(n) or va.get(n) or te.get(n) or te_x.get(n))["rhognd"].shape[0], n

    # normalisation from the TRAINING set only
    s1 = s2 = q2 = cnt = cth = 0.0
    for n, s in tr.items():
        v = np.asarray(s["rhognd"][:]).astype(np.float64)
        s1 += v.sum(); s2 += (v * v).sum(); cnt += v.size
        t = np.asarray(th[n][:]).astype(np.float64)
        q2 += (t * t).sum(); cth += t.size
    mu = s1 / cnt; sd = float(np.sqrt(max(s2 / cnt - mu * mu, 0.0)))
    s_theta = float(np.sqrt(q2 / cth))
    print(f"normalisation: rho mu={mu:.6g} sd={sd:.6g} | theta RMS={s_theta:.6g} rad "
          f"({np.rad2deg(s_theta):.3f} deg) | lambda={a.lam} | rho_peak_alpha={a.rho_peak_alpha}", flush=True)
    loads = {}
    for s in tr.values():
        loads[s["load"]] = loads.get(s["load"], 0) + 1
    print(f"training structures per load case: {dict(sorted(loads.items()))} | load_input={a.load_input}", flush=True)

    kw = dict(s_theta=s_theta, mu=mu, sd=sd, load_input=a.load_input)
    train_set = ThetaDataset(tr, th, augment=not a.no_augment, **kw)
    val_set = ThetaDataset(va, th, **kw)
    test_set = ThetaDataset(te, th, **kw)
    g = torch.Generator(); g.manual_seed(a.seed)
    train_loader = DataLoader(train_set, batch_size=a.batch, shuffle=True, generator=g,
                              collate_fn=collate_eval if a.no_augment else collate_train,
                              num_workers=a.workers, pin_memory=True,
                              worker_init_fn=lambda w: np.random.seed(a.seed * 100 + w))
    val_loader = DataLoader(val_set, batch_size=a.batch, shuffle=False, collate_fn=collate_eval,
                            num_workers=a.workers, pin_memory=True)

    n_scalar = 4 if a.load_input else 2
    cin = n_scalar + 9 + 1
    if a.model == "cnn":
        model = CNNModel(cin=cin, cout=3).to(device)
    else:
        model = OperatorModel(cin=cin, cout=3, modes=a.modes, width=a.width, n_layers=a.layers,
                              use_local=(a.model == "hybrid"), use_grid=not a.no_grid, film=a.film,
                              dropout=a.dropout, n_scalar=n_scalar).to(device)
    n_params = sum(q.numel() * (2 if q.is_complex() else 1) for q in model.parameters())
    print(f"model={a.model} (theta head, cout=3) seed={a.seed} params={n_params:,} device={device}")
    print(f"train/val/test structures: {len(tr)}/{len(va)}/{len(te)} inputs=cubic4+misori cin={cin}", flush=True)

    crit = ThetaLoss(s_theta, mu, sd, a.lam, peak_alpha=a.rho_peak_alpha)
    val_crit = ThetaLoss(s_theta, mu, sd, a.lam, rho_only=True)
    result = train(model, train_loader, val_loader, device, a, out_dir, g, crit=crit, val_crit=val_crit)
    if result is None:
        return
    model, best_val, best_epoch, train_time = result
    t_inf = inference_time(model, test_set[0][0][None], device)
    rmse_m, rmse_s, rmse_or = test(model, test_set, device, out_dir, save=not a.no_save_pred,
                                   keep=set(a.save_structures))
    extra = {}
    if te_x:
        xm, xs, xo = test(model, ThetaDataset(te_x, th, **kw), device, out_dir, save=a.save_extra,
                          keep=set(), sub="predictions_extra")
        extra = {"test_rmse_extra_mean": xm, "test_rmse_extra_std": xs, "oracle_rmse_extra_mean": xo}
        print(f"extra test set ({len(te_x)} structures): RMSE {xm:.4e}", flush=True)
    summary = {"model": a.model, "target": "theta", "inputs": "cubic4+misori", "lambda": a.lam,
               "seed": a.seed, "n_params_real": n_params, "best_val_loss_rho_z": best_val,
               "best_epoch": best_epoch, "train_time_s": train_time,
               "inference_time_s_per_field": t_inf, "test_rmse_mean": rmse_m,
               "test_rmse_std": rmse_s, "oracle_rmse_mean": rmse_or, **extra,
               "extra_data": a.extra_data, "load_input": a.load_input,
               "rho_peak_alpha": a.rho_peak_alpha,
               "norm": {"rho_mu": mu, "rho_sd": sd, "theta_rms": s_theta},
               "device": str(device),
               "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
               "args": vars(a)}
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
