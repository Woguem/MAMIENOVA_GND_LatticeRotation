# Author: Dr Yen Fred Woguem -- MAMIE NOVA project
# License: MIT (see LICENSE)
"""
Figure: GND peaks, direct model vs model C (lattice rotation + Nye tensor).

  (a) rho_GND CPFFT              (b) direct hybrid model          (c) model C hybrid
      [one test structure at the last strain step, same colour scale]
  (d) peak level vs smoothing scale: mean predicted / true rho_GND over the 1 % most intense
      pixels of the (Gaussian-smoothed) truth, for the direct model, model C, the perfect-rotation
      ceiling and a perfect but blurred truth (reference)
  (e) peak level (top 1 %, no smoothing) per architecture, direct vs model C

The numbers of (d) and (e) are those printed by smear_check.py / peak_metrics.py on the 100 test
structures (strain >= 1 %), copied below with their source runs: the full-test-set predictions of
the direct models were deleted after scoring.

Usage:
  python fig_peaks.py --truth-run $S/results_C/lam1/hybrid_seed1 \
      --direct-run $S/archive_direct256/results_256_hybrid_seed1 \
      --structure structure_107_nt --out $S/figures_C
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#d9d9d9"
FS_TITLE, FS_LABEL, FS_TICK = 22, 21, 19
C_DIRECT, C_MODELC, C_ORACLE, C_BLUR = "#9ab7d8", "#1f4e8c", "#c2410c", "#8a8a8a"

# ---- smear_check.py, 100 test structures, strain >= 1 % (top1 ratio vs Gaussian sigma, px)
SIGMAS = [0, 1, 2, 4, 8]
TOP1_SIGMA = {
    "Direct (hybrid, seed 1)": [0.384, 0.470, 0.510, 0.583, 0.684],   # results_256/hybrid_seed1
    "$\\theta$-model (hybrid, seed 1)": [0.649, 0.715, 0.731, 0.765, 0.815],  # results_C/lam1/hybrid_seed1
    "Perfect rotations (ceiling)": [0.988, 1.003, 1.003, 1.002, 1.001],  # make_oracle.py
    "Blurred truth (reference)": [1.000, 0.655, 0.485, 0.339, 0.244],
}
# ---- peak_metrics.py, top1 ratio (no smoothing); model C: mean +- std over 3 seeds
TOP1_ARCH = {          # (direct, direct_std or None, model C mean, model C std)
    "Hybrid FNO-CNN": (0.384, None, np.mean([0.649, 0.647, 0.663]), np.std([0.649, 0.647, 0.663])),
    "CNN": (0.310, None, np.mean([0.485, 0.472, 0.475]), np.std([0.485, 0.472, 0.475])),
    "FNO": (0.329, None, np.mean([0.417, 0.410, 0.406]), np.std([0.417, 0.410, 0.406])),
}
# direct: hybrid seed 1, CNN seed 3, FNO seed 1 (single seed each)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=FS_TICK)
    ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)


def field(ax, img, title, vmax, show_cb):
    im = ax.imshow(img, cmap="plasma", vmin=0, vmax=vmax, interpolation="nearest")
    ax.set_title(title, fontsize=FS_TITLE, color=INK, loc="left")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_ylabel("x (tensile axis)", fontsize=FS_LABEL, color=INK)
    ax.set_xlabel("y", fontsize=FS_LABEL, color=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=FS_TICK, colors=MUTED, labelcolor=INK)
    cb.outline.set_visible(False)
    cb.set_label(r"$\rho_{\mathrm{GND}}$ ($10^{14}$ m$^{-2}$)", fontsize=FS_LABEL, color=INK)


def load(run, structure):
    z = np.load(os.path.join(run, "predictions", f"{structure}.npz"))
    t, p = z["true_rhognd"], z["pred_rhognd"]
    t = t[:, 0] if t.ndim == 4 else t
    p = p[:, 0] if p.ndim == 4 else p
    return z["strain"], t, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth-run", required=True, help="model-C run dir (truth + model-C prediction)")
    ap.add_argument("--direct-run", required=True, help="direct-model run dir (archived prediction)")
    ap.add_argument("--structure", default="structure_107_nt")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    eps, true_c, pred_c = load(a.truth_run, a.structure)
    eps_d, true_d, pred_d = load(a.direct_run, a.structure)
    assert np.allclose(true_c[-1], true_d[-1], rtol=1e-4, atol=1e7), "truth differs between the two runs"
    u = 1e14
    t, pc, pd = true_c[-1] / u, pred_c[-1] / u, pred_d[-1] / u
    vmax = np.percentile(t, 99.5)

    fig = plt.figure(figsize=(16.0, 10.5))
    gs = fig.add_gridspec(2, 3, hspace=0.40, wspace=0.80)
    field(fig.add_subplot(gs[0, 0]), t, r"(a) $\rho_{\mathrm{GND}}$, CPFFT", vmax, True)
    field(fig.add_subplot(gs[0, 1]), pd, "(b) Direct model (hybrid)", vmax, True)
    field(fig.add_subplot(gs[0, 2]), pc, "(c) $\\theta$-model (hybrid)", vmax, True)

    gsb = gs[1, :].subgridspec(1, 2, width_ratios=[1.45, 1.0], wspace=0.32)
    ax = fig.add_subplot(gsb[0])
    styles = {"Direct (hybrid, seed 1)": (C_DIRECT, "-", "o"),
              "$\\theta$-model (hybrid, seed 1)": (C_MODELC, "-", "o"),
              "Perfect rotations (ceiling)": (C_ORACLE, "--", "s"),
              "Blurred truth (reference)": (C_BLUR, ":", "^")}
    for name, vals in TOP1_SIGMA.items():
        c, ls, mk = styles[name]
        ax.plot(SIGMAS, vals, color=c, ls=ls, lw=2, marker=mk, ms=8, label=name)
    ax.set_xlabel(r"Gaussian smoothing $\sigma$ (px)", fontsize=FS_LABEL, color=INK)
    ax.set_ylabel("Predicted / true, top 1 % pixels", fontsize=FS_LABEL, color=INK)
    ax.set_xticks(SIGMAS); ax.set_ylim(0, 1.1)
    ax.set_title("(d) Peak level vs spatial scale (test set)", fontsize=FS_TITLE, color=INK, loc="left")
    ax.legend(fontsize=FS_TICK, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2)
    style(ax)

    ax = fig.add_subplot(gsb[1])
    names = list(TOP1_ARCH); xs = 1.5 * np.arange(len(names)); w = 0.62
    d = [TOP1_ARCH[n][0] for n in names]
    cm = [TOP1_ARCH[n][2] for n in names]; cs = [TOP1_ARCH[n][3] for n in names]
    ax.bar(xs - w / 2, d, w * 0.78, color=C_DIRECT, label="Direct")
    ax.bar(xs + w / 2, cm, w * 0.78, yerr=cs, color=C_MODELC, label=r"$\theta$-model",
           error_kw=dict(ecolor=INK, lw=1, capsize=3))
    for x, v in zip(xs - w / 2, d):
        ax.text(x, v + 0.02, f"{v:.2f}", ha="center", fontsize=FS_TICK, color=INK)
    for x, v in zip(xs + w / 2, cm):
        ax.text(x, v + 0.03, f"{v:.2f}", ha="center", fontsize=FS_TICK, color=INK)
    ax.set_xticks(xs); ax.set_xticklabels(["Hybrid", "CNN", "FNO"], fontsize=FS_TICK)
    ax.set_ylim(0, 1.0); ax.set_xlim(xs[0] - 0.8, xs[-1] + 0.8)
    ax.set_ylabel("Predicted / true, top 1 % pixels", fontsize=FS_LABEL, color=INK)
    ax.set_title("(e) Peak level per architecture", fontsize=FS_TITLE, color=INK, loc="left")
    ax.legend(fontsize=FS_TICK, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    style(ax)

    fig.suptitle(f"(a-c): applied strain {100 * float(eps[-1]):.1f} %",
                 fontsize=FS_LABEL, color=MUTED, x=0.01, ha="left")
    base = os.path.join(a.out, "fig_peaks")
    fig.savefig(base + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(base + ".pdf", bbox_inches="tight")
    print("saved", base + ".png / .pdf")
    for n in names:
        print(f"{n:16s} direct {TOP1_ARCH[n][0]:.3f} | model C {TOP1_ARCH[n][2]:.3f} +- {TOP1_ARCH[n][3]:.3f}")


if __name__ == "__main__":
    main()
