# Author: Dr Yen Fred Woguem -- MAMIE NOVA project
# License: MIT (see LICENSE)
"""
Figure: lattice rotation predicted by model C vs CPFFT.

Rows: CPFFT (true theta) / model C (predicted theta).
Columns, at one strain step of one test structure:
  theta_x, theta_y, theta_z (deg, signed, jet map, symmetric limits around 0)
Each predicted panel is annotated with the Pearson r against CPFFT.
The model-C run must have been tested with --save-structures for this structure
(pred_theta / true_theta in its prediction file).

Usage:
  python fig_rotation.py --run $S/results_C/lam1/hybrid_seed1 --structure structure_107_nt --out $S/figures_C
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, MUTED = "#1f1f1f", "#6b6b6b"
FS_TITLE, FS_LABEL, FS_TICK = 22, 21, 19


def panel(ax, img, title, lim, label, r=None, ylabel=None):
    im = ax.imshow(img, cmap="jet", vmin=-lim, vmax=lim, interpolation="nearest")
    ax.set_title(title, fontsize=FS_TITLE, color=INK, loc="left")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("y", fontsize=FS_LABEL, color=INK)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=FS_LABEL, color=INK)
    if r is not None:
        ax.text(0.03, 0.04, f"r = {r:.2f}", transform=ax.transAxes, fontsize=FS_TICK, color=INK,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=FS_TICK, colors=MUTED, labelcolor=INK)
    cb.outline.set_visible(False)
    cb.set_label(label, fontsize=FS_LABEL, color=INK)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--structure", default="structure_107_nt")
    ap.add_argument("--step", type=int, default=-1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    z = np.load(os.path.join(a.run, "predictions", f"{a.structure}.npz"))
    if "pred_theta" not in z.files:
        raise SystemExit(f"{a.structure}: no pred_theta in the prediction file (run tested without "
                         f"--save-structures for this structure)")
    t = a.step if a.step >= 0 else z["pred_theta"].shape[0] - 1
    th_t = np.degrees(z["true_theta"][t].astype(np.float64))      # (3, H, W) deg
    th_p = np.degrees(z["pred_theta"][t].astype(np.float64))
    eps = float(z["strain"][t])

    rows = [[th[0], th[1], th[2]] for th in (th_t, th_p)]
    names = [r"$\theta_x$", r"$\theta_y$", r"$\theta_z$"]
    units = ["deg", "deg", "deg"]

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.6), gridspec_kw=dict(hspace=0.25, wspace=0.70))
    letters = "abcdef"
    for j in range(3):
        lim = np.percentile(np.abs(rows[0][j]), 99.5)
        r = np.corrcoef(rows[0][j].ravel(), rows[1][j].ravel())[0, 1]
        panel(axes[0, j], rows[0][j], f"({letters[j]}) {names[j]}, CPFFT", lim, units[j],
              ylabel="x (tensile axis)" if j == 0 else None)
        panel(axes[1, j], rows[1][j], f"({letters[j + 3]}) {names[j]}, $\\theta$-model", lim, units[j], r=r,
              ylabel="x (tensile axis)" if j == 0 else None)
        print(f"{names[j]:15s} r = {r:.3f}")
    fig.suptitle(f"Applied strain {100 * eps:.1f} %   |   top: CPFFT, bottom: $\\theta$-model (hybrid)",
                 fontsize=FS_LABEL, color=MUTED, x=0.01, ha="left")
    base = os.path.join(a.out, "fig_rotation")
    fig.savefig(base + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(base + ".pdf", bbox_inches="tight")
    print("saved", base + ".png / .pdf")


if __name__ == "__main__":
    main()
