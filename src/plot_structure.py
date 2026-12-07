# Author: Dr Yen Fred Woguem -- MAMIE NOVA project
# License: MIT (see LICENSE)
"""
Per-structure figure (Figs. 2-4 of the letter): input microstructure, grain-boundary
mean trend, ECDF of the grain-boundary absolute error, and CPFFT / prediction /
error maps at 4 strain increments.

Same plotting code as the preprint script. Only changes:
  * paths point to the new runs (results_gnd_letter/<model>_seed<n>/predictions);
  * model, seed and structures are given on the command line;
  * rho0 in the input-panel label is read from the file (it was hard-coded to 1e10);
  * non-interactive matplotlib backend (Grid'5000 has no display).

Before running: python fix_predictions.py --results ... --data ...

Usage:
  python plot_structure.py --model hybrid --seed 1 --structures structure_2_nt
  python plot_structure.py --model fno    --seed 1 --structures structure_2_nt
  python plot_structure.py --model cnn    --seed 1 --structures structure_2_nt
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter
from scipy.ndimage import binary_closing, binary_dilation

# ==========================================================
# Paths (Grid'5000 Nancy)
# ==========================================================
RESULTS_ROOT = "results"

MODEL_LABELS = {"cnn": "CNN", "fno": "FNO", "hybrid": "Hybrid FNO-CNN"}

# ==========================================================
# Output channel(s) present in the .npz files
# ==========================================================
OUTPUT_NAMES = ["rhognd"]

LATEX_LABELS = {
      "rhognd": r"$\rho_{\mathrm{GND}}\,(\mathrm{m}^{-2})$",
}

# Grain-boundary contour detector -- SAME method/defaults as the test-set
# validation figure.
CONTOUR_THRESHOLD = 0.1
CONTOUR_THICKNESS = 0

MODEL_LABEL = "FNO"     # set from --model in main()
TRUE_LABEL  = "CPFFT"

# --- Global font sizes (axis labels, tick values) ---
FONT_SIZE = 20
plt.rcParams.update({
    'font.size': FONT_SIZE,
    'axes.labelsize': FONT_SIZE,
    'xtick.labelsize': FONT_SIZE,
    'ytick.labelsize': FONT_SIZE,
})

TICK_LABELSIZE = 20     # colorbar tick label font size


def display_label(name):
    return LATEX_LABELS.get(name, name)


def quaternions_to_contour_mask(quaternions, threshold=CONTOUR_THRESHOLD, thickness=CONTOUR_THICKNESS):
    """
    Detect grain-boundary contours from the quaternion orientation field.
    Expected input shape: (4, H, W) or (n_steps, 4, H, W) (channels-first).
    The quaternions are the step-0 (undeformed) orientations, identical for all
    strain steps, so only the first one is used.
    """
    q = np.asarray(quaternions)
    if q.ndim == 4:
        q = q[0]  # (4, H, W)
    if q.ndim != 3 or q.shape[0] != 4:
        raise ValueError(f"Unexpected quaternion shape: {q.shape} (expected (4, H, W))")

    q = np.transpose(q, (1, 2, 0))  # (H, W, 4)
    q_norm = q / np.linalg.norm(q, axis=-1, keepdims=True)

    grad_x = np.zeros(q_norm.shape[:2])
    grad_y = np.zeros(q_norm.shape[:2])
    grad_x[:, :-1] = np.linalg.norm(q_norm[:, 1:, :] - q_norm[:, :-1, :], axis=-1)
    grad_y[:-1, :] = np.linalg.norm(q_norm[1:, :, :] - q_norm[:-1, :, :], axis=-1)
    grad_magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2)
    grad_normalized = grad_magnitude / grad_magnitude.max() if grad_magnitude.max() > 0 else grad_magnitude

    mask = grad_normalized > threshold
    mask = binary_closing(mask, iterations=1)
    if thickness > 0:
        mask = binary_dilation(mask, iterations=thickness)
    return mask


def sci_notation_formatter(x, pos):
    """Format each tick as e.g. '1x10^13'."""
    if x == 0:
        return "0"
    exponent = int(np.floor(np.log10(abs(x))))
    coeff = x / (10 ** exponent)
    return rf"${coeff:.2g}\times10^{{{exponent}}}$"


def rho0_latex(rho0):
    """1e12 -> '10^{12}', 3.2e11 -> '3.2\\times10^{11}' (LaTeX, without $)."""
    exponent = int(np.floor(np.log10(rho0)))
    coeff = rho0 / 10 ** exponent
    if np.isclose(coeff, 1.0):
        return rf"10^{{{exponent}}}"
    return rf"{coeff:.2g}\times10^{{{exponent}}}"


def quaternion_component_map(quat, component=0):
    """Single quaternion component (q1 by default) as a 2D map of the microstructure."""
    return quat[component]


def absolute_error(pred, true):
    """Point-wise absolute error |pred - true|, same physical unit as the field."""
    return np.abs(pred - true)


def plot_structure_results(figures_root, structure_name, true_maps, pred_maps,
                           strain_values, output_names, quaternions=None, rho0=None,
                           selected_indices=None, max_plots=4):
    figures_dir = os.path.join(figures_root, f'figures_{structure_name}')
    os.makedirs(figures_dir, exist_ok=True)

    n_steps = len(strain_values)
    if selected_indices is not None:
        plot_indices = selected_indices
    else:
        plot_indices = np.linspace(0, n_steps - 1, min(max_plots, n_steps), dtype=int)

    for name in output_names:

        all_true    = np.stack([true_maps[name][idx] for idx in plot_indices])
        all_pred    = np.stack([pred_maps[name][idx] for idx in plot_indices])
        all_abs_err = np.stack([absolute_error(pred_maps[name][idx], true_maps[name][idx])
                                for idx in plot_indices])

        vmin_field = all_true.min()
        vmax_field = np.percentile(all_true[-1], 99.5)   # as Fig. 3 (last step)
        vmin_err   = all_abs_err.min()
        vmax_err   = all_abs_err.max()

        n_cols = len(plot_indices)

        fig = plt.figure(figsize=(4.6 * (n_cols + 1), 12.5))
        gs = gridspec.GridSpec(3, n_cols + 1,
                               width_ratios=[1.25] + [1] * n_cols,
                               wspace=0.22, hspace=0.12)

        # ---------------- Panel (a) / figure 1: input microstructure ----------------
        if quaternions is not None:
            ax_input = fig.add_subplot(gs[0, 0])
            orient_map = quaternion_component_map(quaternions[plot_indices[0]], component=0)  # q1
            ax_input.imshow(orient_map, cmap='gray')
            ax_input.set_xticks([]); ax_input.set_yticks([])
            ax_input.set_box_aspect(1)
            label = r"Input microstructure"
            if rho0 is not None:
                label += "\n" + rf"$\rho_{{0}}={rho0_latex(rho0)}\,\mathrm{{m}}^{{-2}}$"
            ax_input.text(
                0.5, 0.94, label,
                transform=ax_input.transAxes,
                ha='center',
                va='top',
                fontsize=18,
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='none')
            )

            # ------------- Panel (a) / figure 2: grain-boundary mean trend, true vs pred -------------
            ax_curve = fig.add_subplot(gs[1, 0])
            mean_true = np.array([true_maps[name][i].mean() for i in range(n_steps)])
            mean_pred = np.array([pred_maps[name][i].mean() for i in range(n_steps)])
            all_true_map = np.stack([true_maps[name][i] for i in range(n_steps)])
            all_pred_map = np.stack([pred_maps[name][i] for i in range(n_steps)])
            overall_rmse = np.sqrt(np.mean((all_true_map - all_pred_map) ** 2))
            ax_curve.plot(strain_values, mean_true, label=TRUE_LABEL, lw=2)
            ax_curve.plot(strain_values, mean_pred, label=MODEL_LABEL, lw=2)
            ax_curve.yaxis.set_major_formatter(FuncFormatter(sci_notation_formatter))
            ax_curve.text(0.5, 0.03, "$\\varepsilon_{macro}$",
                          transform=ax_curve.transAxes, ha='center', va='bottom', fontsize=FONT_SIZE)
            ax_curve.set_ylabel(f"Mean {display_label(name)}", fontsize=FONT_SIZE)

            mantissa, exponent = f"{overall_rmse:.1e}".split("e")
            exponent = int(exponent)
            ax_curve.text(
                0.35, 0.72,
                rf"RMSE: ${mantissa}\times10^{{{exponent}}}$",
                transform=ax_curve.transAxes,
                ha='center',
                va='top',
                fontsize=15)
            ax_curve.legend(fontsize=15)
            ax_curve.set_box_aspect(1)

            # ------------- Panel (a) / figure 3: absolute-error ECDF -------------
            ax_hist = fig.add_subplot(gs[2, 0])
            cmap = plt.cm.tab10

            # Fixed scale, common to the 3 models
            hist_range = (0, 6e14)

            all_abs_err_contour = np.stack([all_abs_err[i].ravel() for i in range(len(plot_indices))])

            for i, idx in enumerate(plot_indices):
                data_sorted = np.sort(all_abs_err_contour[i])
                y = np.arange(1, len(data_sorted) + 1) / len(data_sorted)
                ax_hist.plot(data_sorted, y, color=cmap(i % 10), lw=1.5,
                             label=f"{strain_values[idx]:.3f}")

            ax_hist.set_xlim(hist_range)
            ax_hist.xaxis.set_major_formatter(FuncFormatter(sci_notation_formatter))
            ax_hist.tick_params(axis='x', labelsize=19)
            ax_hist.set_xlabel(f"Absolute error, {display_label(name)}", fontsize=FONT_SIZE)
            ax_hist.set_ylabel("Cumulative fraction", fontsize=FONT_SIZE)
            ax_hist.legend(fontsize=15, title=rf"$\varepsilon_{{macro}}$", title_fontsize=FONT_SIZE)
            ax_hist.set_box_aspect(1)

            # Fraction of grain-boundary errors beyond the fixed ECDF axis (sanity check)
            frac_out = float((all_abs_err_contour > hist_range[1]).mean())
            print(f"   fraction of errors (whole map) > {hist_range[1]:.1e}: {100 * frac_out:.2f} %")

        # ---------------- Panel (b): field map grid ----------------
        row_labels = [f"{TRUE_LABEL}\n{display_label(name)}",
                      f"{MODEL_LABEL}\n{display_label(name)}",
                      "Abs. error"]
        im_field = None
        im_err   = None
        ax_true_first = None

        for col, idx in enumerate(plot_indices):
            ax_true = fig.add_subplot(gs[0, col + 1])
            im_field = ax_true.imshow(true_maps[name][idx], cmap='plasma',
                                      vmin=vmin_field, vmax=vmax_field)
            ax_true.set_xticks([]); ax_true.set_yticks([])
            ax_true.set_box_aspect(1)
            if col == 0:
                ax_true_first = ax_true

            ax_pred = fig.add_subplot(gs[1, col + 1])
            ax_pred.imshow(pred_maps[name][idx], cmap='plasma',
                           vmin=vmin_field, vmax=vmax_field)
            ax_pred.set_xticks([]); ax_pred.set_yticks([])
            ax_pred.set_box_aspect(1)

            ax_err = fig.add_subplot(gs[2, col + 1])
            im_err = ax_err.imshow(all_abs_err[col], cmap='gray',
                                   vmin=vmin_err, vmax=vmax_err)
            ax_err.set_xticks([]); ax_err.set_yticks([])
            ax_err.set_box_aspect(1)
            ax_err.set_xlabel(rf"$\varepsilon_{{macro}}$ = {strain_values[idx]:.3f}", fontsize=FONT_SIZE)

            if col == 0:
                for row_ax, label in zip([ax_true, ax_pred, ax_err], row_labels):
                    row_ax.text(-0.05, 0.5, label, transform=row_ax.transAxes,
                                rotation=90, va='center', ha='right', fontsize=FONT_SIZE)

        # ---------------- Panel labels (a) / (b) ----------------
        if quaternions is not None:
            pos_a = ax_input.get_position()
            fig.text(pos_a.x0 - 0.02, pos_a.y1 + 0.02, "(a)",
                     fontsize=25, fontweight='bold', ha='left', va='bottom')

        if ax_true_first is not None:
            pos_b = ax_true_first.get_position()
            fig.text(pos_b.x0 - 0.02, pos_b.y1 + 0.02, "(b)",
                     fontsize=25, fontweight='bold', ha='left', va='bottom')

        # ---------------- Colorbars ----------------
        cax_field = fig.add_axes([0.92, 0.40, 0.015, 0.45])
        cb_field = fig.colorbar(im_field, cax=cax_field)
        cb_field.set_label(display_label(name), fontsize=TICK_LABELSIZE)
        cb_field.ax.yaxis.set_major_formatter(FuncFormatter(sci_notation_formatter))
        cb_field.ax.tick_params(labelsize=TICK_LABELSIZE)

        cax_err = fig.add_axes([0.92, 0.08, 0.015, 0.22])
        cb_err = fig.colorbar(im_err, cax=cax_err)
        cb_err.set_label("Abs. error", fontsize=TICK_LABELSIZE)
        cb_err.ax.yaxis.set_major_formatter(FuncFormatter(sci_notation_formatter))
        cb_err.ax.tick_params(labelsize=TICK_LABELSIZE)

        out_path = os.path.join(figures_dir, f"{structure_name}_{name}_comparison.png")
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.savefig(os.path.splitext(out_path)[0] + '.pdf', bbox_inches='tight')  # also PDF
        plt.close()
        print(f"✅ Saved {out_path}")


def main():
    global MODEL_LABEL
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=["cnn", "fno", "hybrid"])
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--structures", nargs="+", default=["structure_2_nt"])
    p.add_argument("--results", default=RESULTS_ROOT)
    a = p.parse_args()

    MODEL_LABEL = MODEL_LABELS[a.model]
    pred_dir = os.path.join(a.results, f"{a.model}_seed{a.seed}", "predictions")
    figures_root = os.path.join(a.results, "figures", f"{a.model}_seed{a.seed}")
    os.makedirs(figures_root, exist_ok=True)

    for structure_name in a.structures:
        file_path = os.path.join(pred_dir, f"{structure_name}.npz")
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"{file_path} not found (is this structure in the test set?)")
        data = np.load(file_path, allow_pickle=True)
        for k in ("true_rhognd", "pred_rhognd"):
            if data[k].ndim != 3:
                raise ValueError(f"{file_path}: {k} has shape {data[k].shape}; "
                                 f"run fix_predictions.py first")

        strain = data['strain']
        quaternions = data['quaternion'] if 'quaternion' in data.files else None
        if quaternions is not None and quaternions.ndim == 3:     # saved once: (4, H, W)
            quaternions = np.broadcast_to(quaternions[None], (len(data['strain']),) + quaternions.shape)
        rho0 = float(data['rho0']) if 'rho0' in data.files else None
        true_maps = {name: data[f'true_{name}'] for name in OUTPUT_NAMES}
        pred_maps = {name: data[f'pred_{name}'] for name in OUTPUT_NAMES}

        print(f"Plotting {MODEL_LABEL} (seed {a.seed}) for {structure_name}, rho0={rho0}")
        plot_structure_results(figures_root, structure_name, true_maps, pred_maps,
                               strain, OUTPUT_NAMES, quaternions=quaternions, rho0=rho0)


if __name__ == "__main__":
    main()