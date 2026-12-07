# Author: Dr Yen Fred Woguem -- MAMIE NOVA project
# License: MIT (see LICENSE)
"""
Figure: verification of the reconstruction operator used by model C.
rho_GND rebuilt from the TRUE lattice rotation (Nye tensor, centred differences, as in the
EVPFFT post-processing) is compared with the rhognd written by EVPFFT.

  (a) lattice rotation angle |theta| (deg)    (b) rho_GND EVPFFT
  (c) rho_GND rebuilt from theta               [one test structure, one strain step]
  (d) |(c) - (b)|  (absolute error)
  (e) rebuilt vs EVPFFT, all pixels of all test structures at the last strain step,
      with the mean Pearson r and least-squares slope over the test structures

Image axes: axis 0 = sample x (tensile axis, vertical in the maps), axis 1 = sample y.
Exports PNG (300 dpi) and PDF.

Usage:
  python fig_operator.py --npz $S/dataset_gnd256_npz --theta $S/dataset_theta256 \
      --structure structure_107_nt --out $S/figures_C
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

from check_nye import B_AL, deriv  # noqa: E402

SCHEMES = [("central", "Centred differences")]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#d9d9d9"
FS_TITLE, FS_LABEL, FS_TICK = 22, 21, 19          # sizes for the printed article


def rho_from_theta(theta, scheme):
    """theta (3, H, W) rad -> rho_GND (H, W) m^-2 for a given derivative scheme."""
    kap = np.zeros((3, 3) + theta.shape[1:])
    for j in (0, 1):
        kap[:, j] = deriv(theta, j, scheme)
    tr = kap[0, 0] + kap[1, 1] + kap[2, 2]
    alpha = np.swapaxes(kap, 0, 1) - tr * np.eye(3)[:, :, None, None]
    return np.sqrt((alpha ** 2).sum(axis=(0, 1))) / B_AL


def fit(rec, ref):
    rec, ref = rec.ravel(), ref.ravel()
    return np.corrcoef(rec, ref)[0, 1], (rec @ ref) / (rec @ rec)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=FS_TICK)


def field(ax, img, title, cmap, vmin, vmax, label):
    im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title(title, fontsize=FS_TITLE, color=INK, loc="left")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_ylabel("x (tensile axis)", fontsize=FS_LABEL, color=INK)
    ax.set_xlabel("y", fontsize=FS_LABEL, color=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=FS_TICK, colors=MUTED, labelcolor=INK)
    cb.outline.set_visible(False)
    cb.set_label(label, fontsize=FS_LABEL, color=INK)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--theta", required=True)
    ap.add_argument("--structure", default="structure_107_nt")
    ap.add_argument("--step", type=int, default=-1, help="strain step index (default: last)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="debug: N test structures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    # ---- one structure, one step
    z = np.load(os.path.join(a.npz, f"{a.structure}.npz"))
    th_all = np.load(os.path.join(a.theta, f"{a.structure}.npz"))["theta"].astype(np.float64)
    t = a.step if a.step >= 0 else th_all.shape[0] - 1
    eps = float(z["strain"][t])
    th = th_all[t]
    ref = z["rhognd"][t].astype(np.float64)
    rec = rho_from_theta(th, "central")
    ang = np.degrees(np.linalg.norm(th, axis=0))
    u = 1e14
    vmax = np.percentile(ref, 99.5) / u

    # ---- whole test set, last step
    split = json.load(open(os.path.join(a.npz, "split.json")))["test"]
    if a.limit:
        split = split[:a.limit]
    pix = {s: ([], []) for s, _ in SCHEMES}
    stats = {s: [] for s, _ in SCHEMES}
    for n in split:
        r_ = np.load(os.path.join(a.npz, f"{n}.npz"))["rhognd"][-1].astype(np.float64)
        th_ = np.load(os.path.join(a.theta, f"{n}.npz"))["theta"][-1].astype(np.float64)
        for s, _ in SCHEMES:
            rr = rho_from_theta(th_, s)
            stats[s].append(fit(rr, r_))
            pix[s][0].append(r_.ravel().astype(np.float32)); pix[s][1].append(rr.ravel().astype(np.float32))

    fig = plt.figure(figsize=(16.0, 10.5))
    gs = fig.add_gridspec(2, 3, hspace=0.40, wspace=0.80)
    field(fig.add_subplot(gs[0, 0]), ang, r"(a) Lattice rotation $|\theta|$", "plasma",
          0, np.percentile(ang, 99.5), "deg")
    field(fig.add_subplot(gs[0, 1]), ref / u, r"(b) $\rho_{\mathrm{GND}}$, CPFFT", "plasma",
          0, vmax, r"$10^{14}$ m$^{-2}$")
    field(fig.add_subplot(gs[0, 2]), rec / u, r"(c) $\rho_{\mathrm{GND}}$ from $\theta$ (Nye)",
          "plasma", 0, vmax, r"$10^{14}$ m$^{-2}$")
    d = np.abs(rec - ref) / u
    field(fig.add_subplot(gs[1, 0]), d, r"(d) $|$(c) $-$ (b)$|$", "gray", 0,
          np.percentile(d, 99.5), r"$10^{14}$ m$^{-2}$")

    s = "central"
    ax = fig.add_subplot(gs[1, 1])
    x = np.concatenate(pix[s][0]) / u; y = np.concatenate(pix[s][1]) / u
    hi = max(np.percentile(x, 99.9), np.percentile(y, 99.9))
    hb = ax.hexbin(x, y, gridsize=60, extent=(0, hi, 0, hi), cmap="Greys", norm=LogNorm(),
              mincnt=1, linewidths=0)
    ax.plot([0, hi], [0, hi], color="#c2410c", lw=1.5, ls="--")
    r_m = np.mean([v[0] for v in stats[s]]); k_m = np.mean([v[1] for v in stats[s]])
    ns = len(split)
    ax.text(1.55, 1.0, f"r = {r_m:.3f}\nslope = {k_m:.3f}\n{ns} test structure{'s' if ns > 1 else ''}",
            transform=ax.transAxes, ha="left", va="top", fontsize=FS_TICK, color=INK,
            linespacing=1.4, clip_on=False)
    cb = plt.colorbar(hb, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Pixels per bin", fontsize=FS_LABEL, color=INK)
    cb.ax.tick_params(labelsize=FS_TICK, colors=MUTED, labelcolor=INK)
    cb.outline.set_visible(False)
    ax.set_xlim(0, hi); ax.set_ylim(0, hi); ax.set_aspect("equal")
    ax.set_title("(e) Test set, last strain step", fontsize=FS_TITLE, color=INK, loc="left")
    ax.set_xlabel(r"CPFFT $\rho_{\mathrm{GND}}$ ($10^{14}$ m$^{-2}$)", fontsize=FS_LABEL, color=INK)
    ax.set_ylabel(r"$\rho_{\mathrm{GND}}$ from $\theta$ ($10^{14}$ m$^{-2}$)", fontsize=FS_LABEL, color=INK)
    ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
    style(ax)

    fig.suptitle(f"(a-d): applied strain {100 * eps:.1f} %",
                 fontsize=FS_LABEL, color=MUTED, x=0.01, ha="left")
    base = os.path.join(a.out, "fig_operator_verification")
    fig.savefig(base + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(base + ".pdf", bbox_inches="tight")
    print("saved", base + ".png / .pdf")
    for s, name in SCHEMES:
        v = np.array(stats[s])
        print(f"{name:26s} r = {v[:, 0].mean():.4f} +- {v[:, 0].std():.4f}   slope = {v[:, 1].mean():.4f} +- {v[:, 1].std():.4f}")


if __name__ == "__main__":
    main()
