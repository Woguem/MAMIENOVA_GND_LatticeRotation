# Author: Dr Yen Fred Woguem -- MAMIE NOVA project
# License: MIT (see LICENSE)
"""
Unified training script for the rho_GND letter (MAMIE NOVA).

One script, one protocol, three models selected with --model:
  hybrid : FNO-CNN block = spectral + 1x1 bypass + local branch (4 x 3x3 circular conv)
           (unchanged architecture of the preprint, 6 blocks, no residual)
  fno    : the SAME block without the local branch (pure ablation of the local branch)
  cnn    : the preprint CNN baseline (7x7 circular conv, Ibragimova-type), output fixed

Changes with respect to the preprint scripts (all three models):
  * inputs: crystal orientations of the UNDEFORMED state (step 0), not of the
    current step (the deformed orientation field already encodes lattice curvature,
    i.e. the GND content);
  * output head: linear (no final Tanh); the CNN no longer ends with
    BatchNorm + Tanh + Tanh, which capped its prediction at ~1e13 m^-2;
  * target: y = log10(max(rho_GND, floor)) normalised to [-1, 1] with the range of
    the TRAINING set only (floor = 1e10 m^-2 by default);
  * mirror augmentation is physically consistent: pixels are flipped AND the
    orientations are mirrored (g -> M g M), see orientation.py / test_orientation.py;
  * identical protocol for every model: AdamW, cosine annealing, gradient clipping,
    epochs, batch size, early stopping, split, seeds.

Usage:
  python train.py --data /path/dataset_npz --out /path/results --model hybrid --seed 1
"""
import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from orientation import augmented_sample, euler_to_matrix, matrix_to_quat

EPS_RANGE = (0.0, 0.05)        # applied macroscopic strain
RHO0_RANGE = (1e10, 1e14)      # initial dislocation density (log-normalised)


# ======================================================================
# Reproducibility
# ======================================================================
def set_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # warn_only: the FFT kernels have no deterministic variant on some GPUs
    torch.use_deterministic_algorithms(True, warn_only=True)


# ======================================================================
# Data
# ======================================================================
def load_structures(data_dir, names):
    out = {}
    for n in names:
        d = np.load(os.path.join(data_dir, f"{n}.npz"))
        out[n] = {k: d[k] for k in ("rhognd", "euler0", "strain", "rho0")}
    return out


def _cubic_rotations():
    """The 24 proper rotations of the cubic group (signed permutation matrices, det = +1)."""
    import itertools
    ops = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            m = np.zeros((3, 3))
            for r, c in enumerate(perm):
                m[r, c] = signs[r]
            if np.linalg.det(m) > 0:
                ops.append(m)
    return np.stack(ops)


CUBIC_SYM = _cubic_rotations()          # (24, 3, 3)
MAX_MISORI = np.deg2rad(62.8)           # largest cubic misorientation angle


def orientation_features(g):
    """
    Symmetry-invariant orientation descriptors (9 channels) from passive matrices g (3, 3, H, W)
    (sample -> crystal). Column i of g is sample axis i expressed in the crystal frame; the cubic
    group acts on it by permutations and sign changes, so the SORTED ABSOLUTE components are
    invariant (inverse-pole-figure / standard-triangle reduction) and continuous.
    Output in [-1, 1]: [x-axis (3 sorted comps), y-axis (3), z-axis (3)].
    """
    f = np.sort(np.abs(g), axis=0)                       # sort crystal components, per sample axis
    H, W = g.shape[-2:]
    return (2.0 * f.transpose(1, 0, 2, 3).reshape(9, H, W) - 1.0).astype(np.float32)


def misorientation_map(g):
    """
    Grain-boundary misorientation (1 channel): for every pixel, the largest misorientation angle
    with its 4 periodic neighbours, reduced with the 24 cubic symmetry operators
    (min over S of the rotation angle of S . g_q . g_p^T). 0 inside grains. Output in [-1, 1].
    """
    best = np.zeros(g.shape[-2:])
    for shift, axis in ((1, -2), (-1, -2), (1, -1), (-1, -1)):
        gq = np.roll(g, shift, axis=axis)
        delta = np.einsum("ijhw,kjhw->ikhw", gq, g)       # g_q g_p^T
        tr = np.einsum("sij,jihw->shw", CUBIC_SYM, delta).max(axis=0)
        best = np.maximum(best, np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0)))
    return (2.0 * best / MAX_MISORI - 1.0).astype(np.float32)[None]


def _fcc_slip_systems():
    """12 FCC {111}<110> systems: unit normals n and directions b, shape (12, 3) each."""
    ns, bs = [], []
    for nrm in ([1, 1, 1], [-1, 1, 1], [1, -1, 1], [1, 1, -1]):
        nrm = np.array(nrm, float)
        for b in ([1, -1, 0], [1, 0, -1], [0, 1, -1], [1, 1, 0], [1, 0, 1], [0, 1, 1]):
            b = np.array(b, float)
            if abs(nrm @ b) < 1e-9:
                ns.append(nrm / np.linalg.norm(nrm)); bs.append(b / np.linalg.norm(b))
    return np.array(ns), np.array(bs)


SLIP_N, SLIP_B = _fcc_slip_systems()
assert len(SLIP_N) == 12


def schmid_features(g):
    """
    4 physical channels from passive matrices g (3, 3, H, W), tension along sample x = axis 0:
      m   : max Schmid factor over the 12 FCC systems, m = max |(n.d)(b.d)|, d = g[:, 0]
      dm  : largest |m(p) - m(q)| over the 8 neighbours (slip incompatibility across boundaries)
      c2, s2 : grain-boundary orientation w.r.t. the tensile axis, w*cos(2phi), w*sin(2phi), where
               phi is the boundary-normal angle (structure tensor of the misorientation with the
               8 neighbours) and w the normalised misorientation (0 inside grains)
    All scaled to [-1, 1] (c2, s2 in [-1, 1] already). Under a mirror of ONE axis s2 changes sign.
    """
    d = g[:, 0]                                                   # (3, H, W)
    m = np.max(np.abs(np.einsum("si,ihw->shw", SLIP_N, d) * np.einsum("si,ihw->shw", SLIP_B, d)), axis=0)
    dm = np.zeros_like(m)
    Txx = np.zeros_like(m); Tyy = np.zeros_like(m); Txy = np.zeros_like(m); wmax = np.zeros_like(m)
    for sx, sy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)):
        gq = np.roll(g, (sx, sy), axis=(-2, -1))
        mq = np.roll(m, (sx, sy), axis=(-2, -1))
        dm = np.maximum(dm, np.abs(m - mq))
        delta = np.einsum("ijhw,kjhw->ikhw", gq, g)
        tr = np.einsum("sij,jihw->shw", CUBIC_SYM, delta).max(axis=0)
        ang = np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0)) / MAX_MISORI      # [0, 1]
        e = np.array([sx, sy], float); e /= np.linalg.norm(e)
        Txx += ang * e[0] ** 2; Tyy += ang * e[1] ** 2; Txy += ang * e[0] * e[1]
        wmax = np.maximum(wmax, ang)
    trT = Txx + Tyy
    with np.errstate(invalid="ignore", divide="ignore"):
        c2 = np.where(trT > 1e-9, (Txx - Tyy) / trT, 0.0) * wmax
        s2 = np.where(trT > 1e-9, 2.0 * Txy / trT, 0.0) * wmax
    return np.stack([4.0 * m - 1.0, 4.0 * dm - 1.0, c2, s2]).astype(np.float32)


def target_forward(rho, target, floor):
    """rho (m^-2) -> training variable before min-max normalisation."""
    if target == "sqrt":
        return np.sqrt(np.maximum(rho, 0.0))
    if target == "raw":
        return np.asarray(rho, np.float64)
    return np.log10(np.maximum(rho, floor))


def target_inverse(v, target):
    """training variable (after de-normalisation) -> rho (m^-2)."""
    if target == "sqrt":
        return np.maximum(v, 0.0) ** 2
    if target == "raw":
        return np.maximum(v, 0.0)
    return 10.0 ** v


def norm_minmax(x, lo, hi):
    return 2.0 * (x - lo) / (hi - lo) - 1.0


def denorm_minmax(y, lo, hi):
    return (y + 1.0) / 2.0 * (hi - lo) + lo


class GNDDataset(Dataset):
    """
    One sample = (structure, strain step).
    X (6, H, W): [eps_macro, rho0, q1, q2, q3, q4]   (orientations at step 0)
    Y (1, H, W): normalised log10(max(rho_GND, floor))
    With augment=True each item returns 4 physically consistent versions:
    original, mirror x, mirror y, 180 deg rotation.
    """

    def __init__(self, structures, y_range, floor, augment=False, target="log", inputs="quat"):
        self.target, self.inputs = target, inputs
        self.s = structures
        self.names = sorted(structures)
        self.index = [(n, t) for n in self.names
                      for t in range(structures[n]["rhognd"].shape[0])]
        self.y_lo, self.y_hi = y_range
        self.floor = floor
        self.augment = augment
        # orientation matrices of step 0, computed once per structure
        self.g = {n: euler_to_matrix(*structures[n]["euler0"].astype(np.float64))
                  for n in self.names}
        # invariant inputs: 9 orientation descriptors + misorientation, computed once per
        # structure (both are invariant under the mirror augmentation up to the pixel flip)
        self.feat = {}
        if inputs == "cubic4":                       # same inputs as model C (train_theta.py)
            from train_theta import cubic4_features
            for n in self.names:
                self.feat[n] = np.concatenate([cubic4_features(self.g[n]),
                                               misorientation_map(self.g[n])]).astype(np.float16)
        if inputs in ("inv", "inv_schmid"):
            for n in self.names:
                parts = [orientation_features(self.g[n]), misorientation_map(self.g[n])]
                if inputs == "inv_schmid":
                    parts.append(schmid_features(self.g[n]))
                self.feat[n] = np.concatenate(parts).astype(np.float16)

    def __len__(self):
        return len(self.index)

    def _make(self, n, t, gnd, g, flips=(False, False)):
        H, W = gnd.shape
        eps = float(self.s[n]["strain"][t])
        rho0 = float(self.s[n]["rho0"])
        eps_c = np.full((1, H, W), norm_minmax(eps, *EPS_RANGE), np.float32)
        lo, hi = np.log10(RHO0_RANGE[0] + 1), np.log10(RHO0_RANGE[1] + 1)
        rho_c = np.full((1, H, W), norm_minmax(np.log10(rho0 + 1), lo, hi), np.float32)
        if self.inputs == "cubic4":
            from train_theta import C4_SIGN
            o = self.feat[n].astype(np.float32)
            for ax, f in enumerate(flips):
                if f:
                    o = np.flip(o, -2 + ax).copy()
                    o[:9] *= C4_SIGN[ax][:, None, None]
        elif self.inputs in ("inv", "inv_schmid"):
            o = self.feat[n].astype(np.float32)
            if flips[0]:
                o = np.flip(o, axis=-2)
            if flips[1]:
                o = np.flip(o, axis=-1)
            if self.inputs == "inv_schmid" and flips[0] != flips[1]:
                o = o.copy(); o[-1] = -o[-1]           # sin(2 phi) changes sign under one mirror
        else:
            o = matrix_to_quat(g).astype(np.float32)
        x = np.ascontiguousarray(np.concatenate([eps_c, rho_c, o], axis=0))
        y = target_forward(gnd, self.target, self.floor)
        y = norm_minmax(y, self.y_lo, self.y_hi).astype(np.float32)[None]
        return torch.from_numpy(x), torch.from_numpy(np.ascontiguousarray(y))

    def __getitem__(self, i):
        n, t = self.index[i]
        gnd, g = self.s[n]["rhognd"][t], self.g[n]
        if not self.augment:
            return (*self._make(n, t, gnd, g), i)
        out = []
        for f0, f1 in [(False, False), (True, False), (False, True), (True, True)]:
            gg_map, gg = augmented_sample(gnd, g, f0, f1)
            out.append((*self._make(n, t, gg_map, gg, (f0, f1)), i))
        return out


def collate_train(batch):
    flat = [s for item in batch for s in item]
    return (torch.stack([s[0] for s in flat]), torch.stack([s[1] for s in flat]),
            [s[2] for s in flat])


def collate_eval(batch):
    return (torch.stack([s[0] for s in batch]), torch.stack([s[1] for s in batch]),
            [s[2] for s in batch])


# ======================================================================
# Models
# ======================================================================
class SpectralConv2d(nn.Module):
    def __init__(self, cin, cout, modes1, modes2):
        super().__init__()
        self.cin, self.cout, self.m1, self.m2 = cin, cout, modes1, modes2
        scale = 1.0 / (cin * cout)
        self.weights1 = nn.Parameter(scale * torch.randn(cin, cout, modes1, modes2, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(scale * torch.randn(cin, cout, modes1, modes2, dtype=torch.cfloat))

    def forward(self, x):
        B, C, H, W = x.shape
        x_ft = torch.fft.rfft2(x)
        out_ft = torch.zeros(B, self.cout, H, W // 2 + 1, dtype=torch.cfloat, device=x.device)
        out_ft[:, :, :self.m1, :self.m2] = torch.einsum(
            "bixy,ioxy->boxy", x_ft[:, :, :self.m1, :self.m2], self.weights1)
        out_ft[:, :, -self.m1:, :self.m2] = torch.einsum(
            "bixy,ioxy->boxy", x_ft[:, :, -self.m1:, :self.m2], self.weights2)
        return torch.fft.irfft2(out_ft, s=(H, W))


class OperatorBlock(nn.Module):
    """Preprint hybrid block. use_local=False gives the pure-FNO ablation."""

    def __init__(self, ch, modes, use_local, film=False, dropout=0.0, n_s=2):
        super().__init__()
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        # FiLM: per-sample scale/shift from the global scalars (strain, rho0), applied
        # AFTER the InstanceNorm. Without it, constant input channels only add a spatially
        # uniform offset that InstanceNorm removes: the pure FNO is then blind to strain/rho0.
        self.film = None
        if film:
            self.film = nn.Sequential(nn.Linear(n_s, ch), nn.GELU(), nn.Linear(ch, 2 * ch))
            nn.init.zeros_(self.film[-1].weight)
            nn.init.zeros_(self.film[-1].bias)
        self.spectral = SpectralConv2d(ch, ch, modes, modes)
        self.bypass = nn.Conv2d(ch, ch, kernel_size=1)
        self.local = None
        if use_local:
            conv = lambda: nn.Conv2d(ch, ch, 3, padding=1, padding_mode="circular")
            self.local = nn.Sequential(conv(), nn.GELU(), conv(), nn.GELU(),
                                       conv(), nn.GELU(), conv())
        self.norm = nn.InstanceNorm2d(ch, affine=True)
        self.act = nn.GELU()

    def forward(self, x, s=None):
        z = self.spectral(x) + self.bypass(x)
        if self.local is not None:
            z = z + self.local(x)
        z = self.norm(z)
        if self.film is not None:
            gamma, beta = self.film(s).chunk(2, dim=1)
            z = z * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        return self.drop(self.act(z))      # no residual, as in the preprint hybrid


class OperatorModel(nn.Module):
    def __init__(self, cin=6, cout=1, modes=16, width=64, n_layers=6, use_local=True, use_grid=True,
                 film=False, dropout=0.0, n_scalar=2):
        super().__init__()
        self.use_grid = use_grid
        self.n_scalar = n_scalar
        self.lifting = nn.Conv2d(cin + (2 if use_grid else 0), width, kernel_size=1)
        self.blocks = nn.ModuleList([OperatorBlock(width, modes, use_local, film, dropout, n_scalar) for _ in range(n_layers)])
        # linear head (the preprint Tanh is removed)
        self.projection = nn.Sequential(nn.Conv2d(width, 2 * width, 1), nn.GELU(),
                                        nn.Conv2d(2 * width, cout, 1))

    @staticmethod
    def grid(shape, device):
        B, _, H, W = shape
        gh = torch.linspace(0, 1, H, device=device).view(1, 1, H, 1).expand(B, 1, H, W)
        gw = torch.linspace(0, 1, W, device=device).view(1, 1, 1, W).expand(B, 1, H, W)
        return torch.cat([gh, gw], dim=1)

    def forward(self, x):
        s = x[:, :self.n_scalar].mean(dim=(2, 3))   # constant channels: strain, rho0 (+ load case)
        if self.use_grid:
            x = torch.cat([x, self.grid(x.shape, x.device)], dim=1)
        x = self.lifting(x)
        for b in self.blocks:
            x = b(x, s)
        return self.projection(x)


class CNNBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 7, padding=3, padding_mode="circular")
        self.norm = nn.BatchNorm2d(cout)
        self.act = nn.Tanh()

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class CNNModel(nn.Module):
    """
    Preprint CNN baseline (7x7 circular convolutions, 16->512 channels, full
    resolution, no bottleneck). Only the output is fixed: the last layer is a
    plain convolution (no BatchNorm, no Tanh, no second Tanh).
    """

    def __init__(self, cin=6, cout=1):
        super().__init__()
        self.first = nn.Conv2d(cin, 16, 7, padding=3, padding_mode="circular")
        chans = [16, 32, 64, 128, 256, 512]
        self.blocks = nn.Sequential(*[CNNBlock(a, b) for a, b in zip(chans[:-1], chans[1:])])
        self.out = nn.Conv2d(512, cout, 7, padding=3, padding_mode="circular")

    def forward(self, x):
        return self.out(self.blocks(self.first(x)))


class HybridCNNModel(nn.Module):
    """FNO (spectral, FiLM-conditioned) + the full CNN baseline in parallel; outputs summed.
    The CNN branch is exactly CNNModel (7x7 circular convs, 16->512 channels)."""

    def __init__(self, modes, width, layers, use_grid, film, dropout, cin=6):
        super().__init__()
        self.fno = OperatorModel(cin=cin, modes=modes, width=width, n_layers=layers, use_local=False,
                                 use_grid=use_grid, film=film, dropout=dropout)
        self.cnn = CNNModel(cin=cin)

    def forward(self, x):
        return self.fno(x) + self.cnn(x)


def build_model(name, modes, width, layers, use_grid=True, film=False, dropout=0.0, cin=6):
    if name == "hybridcnn":
        return HybridCNNModel(modes, width, layers, use_grid, film, dropout, cin=cin)
    if name == "hybrid":
        return OperatorModel(cin=cin, modes=modes, width=width, n_layers=layers, use_local=True,
                             use_grid=use_grid, film=film, dropout=dropout)
    if name == "fno":
        return OperatorModel(cin=cin, modes=modes, width=width, n_layers=layers, use_local=False,
                             use_grid=use_grid, film=film, dropout=dropout)
    if name == "cnn":
        return CNNModel(cin=cin)
    raise ValueError(name)


# ======================================================================
# Training / evaluation
# ======================================================================
def evaluate_loss(model, loader, device, crit):
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for x, y, _ in loader:
            x, y = x.to(device), y.to(device)
            tot += crit(model(x), y).item() * x.size(0)
            n += x.size(0)
    return tot / n


def _rng_state(gen):
    return {"torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy": np.random.get_state(), "random": random.getstate(),
            "loader": gen.get_state()}


def _set_rng_state(st, gen):
    torch.set_rng_state(st["torch"].cpu())
    if st["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in st["cuda"]])
    np.random.set_state(st["numpy"])
    random.setstate(st["random"])
    gen.set_state(st["loader"].cpu())


def train(model, train_loader, val_loader, device, a, out_dir, gen, crit=None, val_crit=None):
    """
    Resumable training. The full state (model, optimiser, scheduler, early-stopping
    counters, RNG states) is saved after every epoch in last_state.pth. If the file
    exists, training resumes from the next epoch. Before starting an epoch that would
    not finish within --max-hours for THIS job, the state is saved and the function
    returns None: the next chained OAR job continues from there.
    Returns (model, best_val, best_epoch, total_train_time_s) when training is complete.
    """
    crit = crit if crit is not None else nn.MSELoss()
    val_crit = val_crit if val_crit is not None else crit
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    if a.sched == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=1e-6)
    else:   # constant learning rate
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda ep: 1.0)
    ckpt = os.path.join(out_dir, "best_model.pth")
    state_path = os.path.join(out_dir, "last_state.pth")
    log_path = os.path.join(out_dir, "training_history.csv")

    start_ep, best, bad, best_epoch, time_before = 1, float("inf"), 0, 0, 0.0
    done = False
    if os.path.exists(state_path):
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        _set_rng_state(st["rng"], gen)
        start_ep, best, bad = st["epoch"] + 1, st["best"], st["bad"]
        best_epoch, time_before, done = st["best_epoch"], st["train_time"], st["done"]
        print(f"resuming after epoch {st['epoch']} (best val {best:.6f} at epoch {best_epoch}, "
              f"training time so far {time_before / 3600:.2f} h)", flush=True)
        # drop history rows written after the last saved state (job killed mid-epoch)
        with open(log_path, newline="") as f:
            rows = list(csv.reader(f))
        rows = [rows[0]] + [r for r in rows[1:] if r and int(r[0]) <= st["epoch"]]
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerows(rows)
    else:
        with open(log_path, "w", newline="") as flog:
            csv.writer(flog).writerow(["epoch", "train_loss", "val_loss", "lr", "epoch_time_s"])

    job_t0 = time.time()
    last_epoch_time = 0.0
    with open(log_path, "a", newline="") as flog:
        w = csv.writer(flog)
        for ep in range(start_ep, a.epochs + 1):
            if done:
                break
            elapsed = time.time() - job_t0
            if (elapsed + 1.2 * last_epoch_time) / 3600 > a.max_hours:
                if a.test_on_timeout and os.path.exists(ckpt):
                    print(f"time budget ({a.max_hours} h) reached before epoch {ep}: "
                          f"training stopped, testing the best model", flush=True)
                    done = True
                    st = torch.load(state_path, map_location="cpu", weights_only=False)
                    st["done"] = True
                    torch.save(st, state_path)
                    break
                print(f"time budget of this job ({a.max_hours} h) reached before epoch {ep}: "
                      f"state saved, the next job will resume", flush=True)
                return None
            t0 = time.time()
            model.train()
            tot, n = 0.0, 0
            n_it = len(train_loader)
            for it, (x, y, _) in enumerate(train_loader, 1):
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                pred = model(x)
                if a.peak_alpha > 0:                     # (b) peaks weigh more
                    wpx = 1.0 + a.peak_alpha * (y + 1.0) / 2.0     # (not "w": csv writer)
                    loss = (wpx * (pred - y) ** 2).mean() / wpx.mean()
                else:
                    loss = crit(pred, y)
                if a.grad_weight > 0:                    # (c) gradient (H1) term
                    for ax in (2, 3):
                        dp = pred - torch.roll(pred, 1, dims=ax)
                        dy = y - torch.roll(y, 1, dims=ax)
                        loss = loss + a.grad_weight * ((dp - dy) ** 2).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt.step()
                tot += loss.item() * x.size(0)
                n += x.size(0)
                # intra-epoch validation (--val-iters N): best model and early stopping
                # are then decided every N iterations instead of once per epoch
                if a.val_iters and it % a.val_iters == 0 and it < n_it:
                    vi = evaluate_loss(model, val_loader, device, val_crit)
                    model.train()
                    pos = round(ep - 1 + it / n_it, 3)
                    with open(os.path.join(out_dir, "val_iters.csv"), "a", newline="") as fv:
                        csv.writer(fv).writerow([pos, tot / n, vi])
                    print(f"  epoch {pos:7.3f} | train {tot / n:.6f} | val {vi:.6f}", flush=True)
                    if vi < best:
                        best, bad, best_epoch = vi, 0, pos
                        torch.save({"epoch": pos, "state_dict": model.state_dict(),
                                    "val_loss": vi, "args": vars(a)}, ckpt)
                    else:
                        bad += 1
                    if bad >= a.patience:
                        break
            lr = opt.param_groups[0]["lr"]
            sched.step()
            val = None
            if bad < a.patience and (ep % a.val_every == 0 or ep == a.epochs or a.val_iters):
                val = evaluate_loss(model, val_loader, device, val_crit)
                if val < best:
                    best, bad, best_epoch = val, 0, ep
                    torch.save({"epoch": ep, "state_dict": model.state_dict(),
                                "val_loss": val, "args": vars(a)}, ckpt)
                else:
                    bad += 1
            last_epoch_time = time.time() - t0
            w.writerow([ep, tot / n, "" if val is None else val, lr, last_epoch_time])
            flog.flush()
            print(f"epoch {ep:3d} | train {tot / n:.6f} | val {val if val is not None else '-'}"
                  f" | {last_epoch_time:.1f}s", flush=True)
            if bad >= a.patience:
                print(f"early stopping at epoch {ep}")
                done = True
            # save the full state (atomic write)
            tmp = state_path + ".tmp"
            torch.save({"epoch": ep, "model": model.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "rng": _rng_state(gen),
                        "best": best, "bad": bad, "best_epoch": best_epoch, "done": done,
                        "train_time": time_before + (time.time() - job_t0)}, tmp)
            os.replace(tmp, state_path)

    train_time = time_before + (time.time() - job_t0)
    model.load_state_dict(torch.load(ckpt, map_location=device)["state_dict"])
    return model, best, best_epoch, train_time


def inference_time(model, x, device, n_rep=50):
    """Mean wall time (s) to predict one field, batch size 1."""
    model.eval()
    x = x[:1].to(device)
    with torch.no_grad():
        for _ in range(5):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(n_rep):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
    return (time.time() - t0) / n_rep


def test(model, test_set, device, out_dir, y_range, save=True, keep=()):
    """Saves one .npz per test structure (physical units, m^-2) with the same keys
    as the preprint scripts: strain, quaternion, true_rhognd, pred_rhognd."""
    model.eval()
    pred_dir = os.path.join(out_dir, "predictions")
    if save or keep:
        os.makedirs(pred_dir, exist_ok=True)
    loader = DataLoader(test_set, batch_size=8, shuffle=False, collate_fn=collate_eval)
    preds = np.empty((len(test_set),) + test_set.s[test_set.names[0]]["rhognd"].shape[1:],
                     np.float32)
    with torch.no_grad():
        for x, _, idx in loader:
            p = model(x.to(device)).cpu().numpy()[:, 0]
            preds[idx] = target_inverse(denorm_minmax(p, *y_range), test_set.target)
    rmse = []
    for n in test_set.names:
        ids = [i for i, (m, _) in enumerate(test_set.index) if m == n]
        true = test_set.s[n]["rhognd"]                       # raw values (no floor)
        pred = preds[ids]
        q0 = matrix_to_quat(test_set.g[n]).astype(np.float32)
        if save or n in keep:
            np.savez(os.path.join(pred_dir, f"{n}.npz"),
                 strain=test_set.s[n]["strain"],
                 quaternion=q0,   # step-0 orientations (4, H, W), saved once (static field)
                 true_rhognd=true, pred_rhognd=pred, rho0=test_set.s[n]["rho0"])
        rmse += list(np.sqrt(((true - pred) ** 2).mean(axis=(1, 2))))
    return float(np.mean(rmse)), float(np.std(rmse))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="directory produced by preprocess.py")
    p.add_argument("--out", required=True)
    p.add_argument("--model", required=True, choices=["hybrid", "fno", "cnn", "hybridcnn"])
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=6, help="x4 with augmentation")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--wd", type=float, default=1e-4, help="AdamW weight decay")
    p.add_argument("--dropout", type=float, default=0.0,
                   help="FNO/hybrid: channel dropout (Dropout2d) after each block")
    p.add_argument("--save-structures", nargs="*", default=[],
                   help="with --no-save-pred: still save the predictions of these structures")
    p.add_argument("--no-save-pred", action="store_true",
                   help="test: compute the RMSE but do not write the prediction files (saves disk)")
    p.add_argument("--test-on-timeout", action="store_true",
                   help="when --max-hours is reached: stop training and test the best model")
    p.add_argument("--val-iters", type=int, default=0,
                   help="also validate every N training iterations (0 = only at epoch end)")
    p.add_argument("--modes", type=int, default=16)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--floor", type=float, default=1e10, help="rho_GND floor before log10")
    p.add_argument("--target", choices=["log", "sqrt", "raw"], default="log",
                   help="training variable: log10(rho), sqrt(rho) or rho itself (raw)")
    p.add_argument("--scale", choices=["minmax", "zscore"], default="minmax",
                   help="minmax: to [-1, 1] with the training range; zscore: (v - mu) / sd, "
                        "mu and sd over all training pixels")
    p.add_argument("--peak-alpha", type=float, default=0.0,
                   help="(b) training loss weights 1 + alpha * t, t = normalised target in [0, 1]")
    p.add_argument("--grad-weight", type=float, default=0.0,
                   help="(c) add grad_weight * MSE of the spatial differences (periodic)")
    p.add_argument("--inputs", choices=["quat", "inv", "inv_schmid", "cubic4"], default="quat",
                   help="quat: 4 quaternion channels; inv: 9 symmetry-invariant orientation "
                        "descriptors + grain-boundary misorientation (10 channels)")
    p.add_argument("--val-every", type=int, default=3)
    p.add_argument("--no-grid", action="store_true",
                   help="FNO/hybrid: do not append the absolute (x, y) grid channels")
    p.add_argument("--film", action="store_true",
                   help="FNO/hybrid: condition every block on (strain, rho0) after the norm")
    p.add_argument("--sched", choices=["cosine", "none"], default="cosine",
                   help="learning-rate schedule (none = constant lr)")
    p.add_argument("--patience", type=int, default=15, help="in validation checks")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--max-hours", type=float, default=1e6,
                   help="optional per-job training budget (default: none). Without it, the "
                        "job simply runs until OAR stops it at the walltime; the state is "
                        "saved after every epoch and the next chained job resumes from it")
    p.add_argument("--limit", type=int, default=0, help="debug: use only N structures per split")
    p.add_argument("--max-steps", type=int, default=0, help="debug: use only the first N strain steps")
    a = p.parse_args()

    out_dir = os.path.join(a.out, f"{a.model}_seed{a.seed}")
    os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(os.path.join(out_dir, "summary.json")):
        print(f"{out_dir}: run already finished (summary.json exists), nothing to do")
        return
    set_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(os.path.join(a.data, "split.json")) as f:
        split = json.load(f)
    if a.limit:
        split = {k: v[:a.limit] for k, v in split.items()}
    tr, va, te = (load_structures(a.data, split[k]) for k in ("train", "val", "test"))
    if a.max_steps:   # debug only: keep the first strain steps
        for d in (tr, va, te):
            for s in d.values():
                s["rhognd"], s["strain"] = s["rhognd"][:a.max_steps], s["strain"][:a.max_steps]

    # Target range from the TRAINING set only
    if a.scale == "zscore":
        if a.peak_alpha > 0:
            raise SystemExit("--peak-alpha assumes a target in [-1, 1]: not usable with --scale zscore")
        s1 = s2 = cnt = 0.0
        for s in tr.values():
            v = target_forward(s["rhognd"].astype(np.float64), a.target, a.floor)
            s1 += v.sum(); s2 += (v * v).sum(); cnt += v.size
        mu = s1 / cnt; sd = float(np.sqrt(max(s2 / cnt - mu * mu, 0.0)))
        y_range = (float(mu - sd), float(mu + sd))   # min-max with these bounds == z-score
        print(f"zscore: mu={mu:.6g} sd={sd:.6g}")
    else:
        y_hi = float(max(target_forward(s["rhognd"].max(), a.target, a.floor) for s in tr.values()))
        y_range = (float(target_forward(0.0, a.target, a.floor)), y_hi)

    kw = dict(target=a.target, inputs=a.inputs)
    train_set = GNDDataset(tr, y_range, a.floor, augment=not a.no_augment, **kw)
    val_set = GNDDataset(va, y_range, a.floor, **kw)
    test_set = GNDDataset(te, y_range, a.floor, **kw)
    cin = 2 + {"quat": 4, "inv": 10, "inv_schmid": 14, "cubic4": 10}[a.inputs]
    g = torch.Generator()
    g.manual_seed(a.seed)
    train_loader = DataLoader(train_set, batch_size=a.batch, shuffle=True, generator=g,
                              collate_fn=collate_eval if a.no_augment else collate_train,
                              num_workers=a.workers, pin_memory=True,
                              worker_init_fn=lambda w: np.random.seed(a.seed * 100 + w))
    val_loader = DataLoader(val_set, batch_size=a.batch, shuffle=False, collate_fn=collate_eval,
                            num_workers=a.workers, pin_memory=True)

    model = build_model(a.model, a.modes, a.width, a.layers, use_grid=not a.no_grid,
                        film=a.film, dropout=a.dropout, cin=cin).to(device)
    n_params = sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters())
    print(f"model={a.model} seed={a.seed} params={n_params:,} device={device}")
    print(f"train/val/test structures: {len(tr)}/{len(va)}/{len(te)}  y_range({a.target})={y_range} inputs={a.inputs} cin={cin}")

    result = train(model, train_loader, val_loader, device, a, out_dir, g)
    if result is None:
        return
    model, best_val, best_epoch, train_time = result
    t_inf = inference_time(model, test_set[0][0][None], device)
    rmse_m, rmse_s = test(model, test_set, device, out_dir, y_range, save=not a.no_save_pred,
                          keep=set(a.save_structures))

    summary = {"model": a.model, "seed": a.seed, "n_params_real": n_params,
               "best_val_loss": best_val, "best_epoch": best_epoch,
               "train_time_s": train_time, "inference_time_s_per_field": t_inf,
               "test_rmse_mean": rmse_m, "test_rmse_std": rmse_s,
               "y_range_log10": y_range, "target": a.target, "scale": a.scale, "inputs": a.inputs,
               "device": str(device),
               "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
               "args": vars(a)}
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
