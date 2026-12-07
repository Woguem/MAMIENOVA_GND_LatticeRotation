# Author: Dr Yen Fred Woguem -- MAMIE NOVA project
# License: MIT (see LICENSE)
"""
Test-set validation figure (Fig. 5 of the letter) and R^2 tables.

Same code as the preprint script. Only changes:
  * paths point to the new runs (results_gnd_letter/<model>_seed<n>/predictions),
    the seed is given on the command line (--seed 1, 2 or 3);
  * output in results_gnd_letter/test_set_validation/seed<n>;
  * BUG FIX in compute_pooled_r2_for_model: the grain-boundary mask was commented
    out, so R2_pool was computed on the WHOLE field (identical for all contour
    widths). It is now computed on the grain-boundary pixels of each width;
  * non-interactive matplotlib backend (Grid'5000 has no display).

Before running: python fix_predictions.py --results ... --data ...

Usage:
  python validation_figure.py --seed 1
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.colors import LogNorm
import os
from scipy.ndimage import binary_closing, binary_dilation
from scipy.stats import spearmanr

# --- Global font sizes (applies to titles, axis labels, tick labels, legends) ---
FONT_SIZE = 23
plt.rcParams.update({
    'font.size': FONT_SIZE,
    'axes.titlesize': FONT_SIZE,
    'axes.labelsize': FONT_SIZE,
    'xtick.labelsize': FONT_SIZE,
    'ytick.labelsize': FONT_SIZE,
    'legend.fontsize': FONT_SIZE,
})

# --- Configuration ---
OUTPUT_NAME = "rhognd"
OUTPUT_LABEL = r"$\rho_{\mathrm{GND}}$"   # LaTeX form used in axis/legend text;
                                          # OUTPUT_NAME stays plain (used to key into
                                          # the .npz arrays, e.g. "true_rhognd")
CONTOUR_THRESHOLD = 0.1   # Threshold on the normalized quaternion gradient magnitude
                          # (grain-boundary detector). Sanity-check by visualizing the
                          # mask directly on a couple of structures before trusting it.
CONTOUR_THICKNESS = 0     # Extra binary dilation iterations applied to the detected
                          # boundary (0 = no dilation, ~1 pixel wide as detected).
                          # Used for panels (a)/(b)/(c) only.

THICKNESSES = [0, 1, 2, 3]         # Contour thicknesses compared in panels (d)/(e)/(f).
                                    # 0 = the ORIGINAL, undilated contour used in the
                                    # first version of this figure (FNO=0.772,
                                    # Hybrid=0.908) -- it must stay in this list, or the
                                    # robustness check silently excludes the exact case
                                    # the headline numbers came from.
THICKNESS_MARKERS = {0: 'h', 1: 's', 2: 'o', 3: '^', }

STORAGE = "."
RESULTS_ROOT = "results"

_p = argparse.ArgumentParser()
_p.add_argument("--seed", type=int, default=1)
_p.add_argument("--results", default=RESULTS_ROOT)
_p.add_argument("--models", nargs="+", default=["cnn", "fno", "hybrid"],
                choices=["cnn", "fno", "hybrid"], help="models to include")
_p.add_argument("--theta-data", default=os.path.join(STORAGE, "dataset_theta256"),
                help="theta files (<structure>.npz), for the oracle floor of panel (b)")
_args = _p.parse_args()
SEED = _args.seed
RESULTS_ROOT = _args.results

CNN_DIR    = os.path.join(RESULTS_ROOT, f"cnn_seed{SEED}", "predictions")
FNO_DIR    = os.path.join(RESULTS_ROOT, f"fno_seed{SEED}", "predictions")
FNOCNN_DIR = os.path.join(RESULTS_ROOT, f"hybrid_seed{SEED}", "predictions")

MODEL_RESULT_DIRS = {
    "CNN":            CNN_DIR,
    "FNO":            FNO_DIR,
    "Hybrid FNO-CNN": FNOCNN_DIR,
}

_KEEP = {"cnn": "CNN", "fno": "FNO", "hybrid": "Hybrid FNO-CNN"}
MODEL_RESULT_DIRS = {_KEEP[k]: MODEL_RESULT_DIRS[_KEEP[k]] for k in _args.models}

MODEL_COLORS = {
    "CNN":            "tab:blue",
    "FNO":            "tab:orange",
    "Hybrid FNO-CNN": "tab:green",
}

OUT_DIR = os.path.join(RESULTS_ROOT, "test_set_validation", f"seed{SEED}")


def load_structure_arrays(npz_path):
    """Load true/pred fields, strain, and quaternions from a .npz file."""
    data = np.load(npz_path, allow_pickle=True)
    true = data[f"true_{OUTPUT_NAME}"]              # (n_steps, H, W)
    pred = data[f"pred_{OUTPUT_NAME}"]              # (n_steps, H, W)
    strain = data["strain"]                          # (n_steps,)
    quaternions = data["quaternion"] if "quaternion" in data.files else None  # (n_steps, 4, H, W)
    if true.ndim != 3 or pred.ndim != 3:
        raise ValueError(f"{npz_path}: true/pred shapes {true.shape}/{pred.shape}; "
                         f"run fix_predictions.py first")
    return true, pred, strain, quaternions


def quaternions_to_contour_mask(quaternions, threshold=CONTOUR_THRESHOLD, thickness=CONTOUR_THICKNESS):
    """
    Detect grain-boundary contours from the quaternion orientation field.
    Expected input shape, as actually saved by test_model(): (n_steps, 4, H, W).
    The quaternion field is STATIC (does not change with strain), so only the
    first strain step is used.
    """
    if quaternions is None:
        raise ValueError("Quaternions not found in data!")

    q = np.asarray(quaternions)

    if q.ndim == 4:
        q = q[0]  # (4, H, W) -- first (and only meaningful) strain step

    if q.ndim != 3 or q.shape[0] != 4:
        raise ValueError(f"Unexpected quaternion shape after reducing the strain axis: {q.shape} "
                          f"(expected (4, H, W))")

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


def compute_metrics_for_model(results_dir):
    """
    Per-structure metrics, pooled over the whole trajectory:
      - rmse         : whole-field RMSE (all pixels) -- used for panel (a) only
      - contour_rmse : RMSE restricted to the grain-boundary contour mask --
                       used for panels (b) and (c)
    """
    npz_files = [f for f in os.listdir(results_dir) if f.endswith(".npz")]
    if not npz_files:
        raise FileNotFoundError(f"No .npz files found in {results_dir}")

    global_rows = []
    for npz_file in npz_files:
        structure_name = npz_file.replace(".npz", "")
        true, pred, strain, quaternions = load_structure_arrays(os.path.join(results_dir, npz_file))
        n_steps = true.shape[0]

        overall_rmse = np.sqrt(np.mean((pred - true) ** 2))

        mask = quaternions_to_contour_mask(quaternions)  # static mask, computed once
        contour_true_all, contour_pred_all = [], []
        for i in range(n_steps):
            t, p = true[i], pred[i]
            if mask.any():
                contour_true_all.append(t[mask])
                contour_pred_all.append(p[mask])

        if contour_true_all:
            contour_true_all = np.concatenate(contour_true_all)
            contour_pred_all = np.concatenate(contour_pred_all)
            overall_contour_rmse = np.sqrt(np.mean((contour_pred_all - contour_true_all) ** 2))
        else:
            overall_contour_rmse = np.nan

        global_rows.append({
            "structure": structure_name,
            "rmse": overall_rmse,
            "contour_rmse": overall_contour_rmse,
        })
    return pd.DataFrame(global_rows)


def compute_contour_strain_means(results_dir, thickness=CONTOUR_THICKNESS):
    """Per (structure, strain step): spatial mean of true/pred restricted to the
    grain-boundary contour mask, at the given contour thickness (dilation)."""
    npz_files = [f for f in os.listdir(results_dir) if f.endswith(".npz")]
    rows = []
    for npz_file in npz_files:
        true, pred, strain, quaternions = load_structure_arrays(os.path.join(results_dir, npz_file))
        n_steps = true.shape[0]
        mask = quaternions_to_contour_mask(quaternions, thickness=thickness)  # static mask, computed once
        for i in range(n_steps):
            t, p = true[i], pred[i]
            if mask.any():
                rows.append({
                    "strain": strain[i],
                    "mean_t_contour": t[mask].mean(),
                    "mean_p_contour": p[mask].mean(),
                })
    return pd.DataFrame(rows)


def aggregate_strain_means_contour(df):
    return (df.groupby("strain")
              .agg(mean_t_contour=("mean_t_contour", "mean"), mean_p_contour=("mean_p_contour", "mean"))
              .reset_index()
              .sort_values("strain"))


def r_squared_vs_identity(y_true, y_pred):
    """1 - SS_res/SS_tot relative to the y = x line (Nash-Sutcliffe-style), not a regression fit."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return 1.0 - ss_res / ss_tot



def compute_pooled_r2_for_model(results_dir, thickness):
    """
    R²_pool : triple somme sur (pas de déformation, structure, pixel de joint).
    Deux passes en mémoire (pas de relecture disque) pour éviter l'annulation
    catastrophique dans le calcul de la variance -- les valeurs de rho_GND sont
    de l'ordre de 1e14, donc Sum(t^2) - (Sum(t))^2/n perdrait trop de précision
    si on le faisait en une seule passe sans centrage préalable.
    """
    npz_files = [f for f in os.listdir(results_dir) if f.endswith(".npz")]

    # Passe 1 : moyenne globale, pondérée par pixel (pas par structure ni par pas)
    sum_t, n_tot = 0.0, 0
    cache = []
    for npz_file in npz_files:
        true, pred, strain, q = load_structure_arrays(os.path.join(results_dir, npz_file))
        mask = quaternions_to_contour_mask(q, thickness=thickness)
        if not mask.any():
            continue
        t_all = true[:, mask]   # (n_steps, N_mask) -- grain-boundary pixels only
        p_all = pred[:, mask]
        cache.append((t_all, p_all))
        sum_t += t_all.sum()
        n_tot += t_all.size
    t_glob_mean = sum_t / n_tot
    print("*"*100)
    print(f"Total pixels: {n_tot}")
    print("*"*100)

    # Passe 2 : sommes centrées sur la moyenne globale déjà connue (stable)
    ss_res, ss_tot = 0.0, 0.0
    for t_all, p_all in cache:
        ss_res += np.sum((t_all - p_all) ** 2)
        ss_tot += np.sum((t_all - t_glob_mean) ** 2)

    r2_pool = 1.0 - ss_res / ss_tot
    return r2_pool, n_tot


NBIN = 2000   # fine histogram bins per axis for the parity panels


def rel_l2_per_structure(results_dir, theta_dir=None):
    """Per test structure, whole map, all strain steps:
    rel = ||pred - true|| / ||true||; with theta_dir, also the oracle (exact theta -> Nye)."""
    from train_theta import nye_rho_np
    rows = []
    for f in sorted(f for f in os.listdir(results_dir) if f.endswith(".npz")):
        true, pred, strain, q = load_structure_arrays(os.path.join(results_dir, f))
        t = true.astype(np.float64)
        nt = np.linalg.norm(t)
        row = {"structure": f[:-4], "rel_l2": np.linalg.norm(pred.astype(np.float64) - t) / nt}
        if theta_dir is not None:
            th = np.load(os.path.join(theta_dir, f))["theta"].astype(np.float64)
            assert th.shape[0] == t.shape[0], (f, th.shape, t.shape)
            row["rel_l2_oracle"] = np.linalg.norm(nye_rho_np(th) - t) / nt
        rows.append(row)
    return pd.DataFrame(rows)


def full_map_histogram(results_dir, vmax):
    """All pixels x all strain steps x all test structures, streamed:
    2-D histogram on [0, vmax]^2 (NBIN x NBIN) + exact R2_pool (two passes)."""
    files = sorted(f for f in os.listdir(results_dir) if f.endswith(".npz"))
    H = np.zeros((NBIN, NBIN))
    n, st = 0, 0.0
    for f in files:
        true, pred, _, _ = load_structure_arrays(os.path.join(results_dir, f))
        H += np.histogram2d(np.clip(true.ravel(), 0, vmax), np.clip(pred.ravel(), 0, vmax),
                            bins=NBIN, range=[[0, vmax], [0, vmax]])[0]
        n += true.size
        st += true.astype(np.float64).sum()
    mean_t = st / n
    ss_res, ss_tot = 0.0, 0.0
    for f in files:
        true, pred, _, _ = load_structure_arrays(os.path.join(results_dir, f))
        t = true.astype(np.float64)
        ss_res += np.sum((t - pred.astype(np.float64)) ** 2)
        ss_tot += np.sum((t - mean_t) ** 2)
    return H, 1.0 - ss_res / ss_tot, n, len(files)


def max_value(results_dir):
    m = 0.0
    for f in os.listdir(results_dir):
        if f.endswith(".npz"):
            true, pred, _, _ = load_structure_arrays(os.path.join(results_dir, f))
            m = max(m, float(true.max()), float(pred.max()))
    return m


def pct_from_hist(marg, edges, q):
    c = np.cumsum(marg) / marg.sum()
    return edges[1:][np.searchsorted(c, q)]


def spearman_r(y_true, y_pred):
    """
    Spearman rank correlation between two GND fields.

    Measures agreement in the spatial ordering/pattern of GND values,
    independently of their absolute magnitude.
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    rho, _ = spearmanr(y_true, y_pred)
    return rho

def compute_per_image_spearman(results_dir):
    """
    Compute one Spearman correlation for every
    (structure, strain step) image.
    """
    npz_files = [f for f in os.listdir(results_dir) if f.endswith(".npz")]

    rows = []

    for npz_file in npz_files:

        structure_name = npz_file.replace(".npz", "")

        true, pred, strain, quaternions = load_structure_arrays(
            os.path.join(results_dir, npz_file)
        )


        n_steps = true.shape[0]

        for i in range(n_steps):

            t = true[i]
            p = pred[i]

            rho_s = spearman_r(t, p)

            rows.append({
                "structure": structure_name,
                "strain": strain[i],
                "spearman": rho_s
            })

    return pd.DataFrame(rows)


def pearson_r(y_true, y_pred):
    """Correlation coefficient: is the TREND followed, independent of whether the
    MAGNITUDE is correct (which r_squared_vs_identity captures instead)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return np.corrcoef(y_true, y_pred)[0, 1]


def sci_notation_formatter(x, pos):
    """Format each tick as e.g. '1x10^14' directly, instead of matplotlib's default
    behavior of showing '0.0, 0.2, 0.4...' with a separate '1e14' offset text --
    which was overlapping the axis label on the parity plots."""
    if x == 0:
        return "0"
    exponent = int(np.floor(np.log10(abs(x))))
    coeff = x / (10 ** exponent)
    return rf"${coeff:.2g}\times10^{{{exponent}}}$"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # ---- Per-structure RMSE / contour RMSE ----
    global_dfs = {}
    for model_name, results_dir in MODEL_RESULT_DIRS.items():
        print(f"Processing {model_name}: {results_dir}")
        global_df = compute_metrics_for_model(results_dir)
        global_dfs[model_name] = global_df
        csv_name = f"per_structure_metrics_{model_name.replace(' ', '_').replace('-', '_')}.csv"
        global_df.to_csv(os.path.join(OUT_DIR, csv_name), index=False)
        print(f"  -> {len(global_df)} test structures found, saved to {csv_name}")

    models = list(MODEL_RESULT_DIRS.keys())
    colors = [MODEL_COLORS[m] for m in models]

    # ---- Summary stats ----
    summary_rows = []
    for m in models:
        g = global_dfs[m]
        summary_rows.append({
            "model": m,
            "n_structures": len(g),
            "rmse_mean": g["rmse"].mean(),
            "rmse_std": g["rmse"].std(),
            "contour_rmse_median": g["contour_rmse"].median(),
            "contour_rmse_mean": g["contour_rmse"].mean(),
            "contour_rmse_std": g["contour_rmse"].std(),
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(OUT_DIR, "model_rmse_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"\n✅ Summary statistics saved to {summary_path}")
    print(summary_df.to_string(index=False))

    # ---- Strain-resolved contour means, for THREE contour thicknesses (robustness check) ----
    strain_parity_by_thickness = {}
    for m, results_dir in MODEL_RESULT_DIRS.items():
        strain_parity_by_thickness[m] = {}
        for t in THICKNESSES:
            raw_df = compute_contour_strain_means(results_dir, thickness=t)
            strain_parity_by_thickness[m][t] = aggregate_strain_means_contour(raw_df)
            print(f"  -> Contour data (thickness={t}) computed for {m} "
                  f"({len(raw_df)} rows -> {len(strain_parity_by_thickness[m][t])} strain steps)")

    all_vals = np.concatenate([
        np.concatenate([df["mean_t_contour"].values, df["mean_p_contour"].values])
        for m in models for df in strain_parity_by_thickness[m].values()
    ])
    vmin, vmax = all_vals.min(), all_vals.max()
    vpad = 0.05 * (vmax - vmin)
    vmin, vmax = vmin - vpad, vmax + vpad

    strain_min = min(df["strain"].min() for m in models for df in strain_parity_by_thickness[m].values())
    strain_max = max(df["strain"].max() for m in models for df in strain_parity_by_thickness[m].values())

    #data = [global_dfs[m]["contour_rmse"].values for m in models]

    # ---- Per-image Spearman correlation ----
    spearman_dfs = {}

    for m, results_dir in MODEL_RESULT_DIRS.items():

        spearman_df = compute_per_image_spearman(results_dir)

        spearman_dfs[m] = spearman_df

        csv_name = (
            f"per_image_spearman_"
            f"{m.replace(' ', '_').replace('-', '_')}.csv"
        )

        spearman_df.to_csv(
            os.path.join(OUT_DIR, csv_name),
            index=False
        )

        print(
            f"  -> Spearman computed for {m}: "
            f"{len(spearman_df)} images"
        )

    data = [
        spearman_dfs[m]["spearman"].dropna().values
        for m in models
    ]


    # ============================================================
    # Spearman moyen et écart-type pour chaque niveau de déformation
    # ============================================================

    # spearman_by_strain = {}

    # for m in models:

    #     df = spearman_dfs[m]

    #     grouped = (
    #         df.groupby("strain")["spearman"]
    #         .agg(["mean", "std"])
    #         .reset_index()
    #     )

    #     spearman_by_strain[m] = grouped

    #     print("\n" + "=" * 60)
    #     print(f"{m} - Spearman vs strain")
    #     print("=" * 60)
    #     print(grouped)


    # ================= Combined figure: 2 rows x 3 columns =================
    fig, axes = plt.subplots(2, 3, figsize=(17, 11))

    # ---------------- (a) Overall (whole-field) RMSE mean +/- std ----------------
    ax = axes[0, 0]
    means = [global_dfs[m]["rmse"].mean() for m in models]
    stds  = [global_dfs[m]["rmse"].std()  for m in models]
    ax.bar(models, means, yerr=stds, capsize=6, color=colors, error_kw=dict(ecolor='black'))
    ax.yaxis.set_major_formatter(FuncFormatter(sci_notation_formatter))
    ax.set_ylabel(f"RMSE, {OUTPUT_LABEL} (m$^{{-2}}$)")
    ax.set_title(f"(a) Test-set RMSE\n(mean $\\pm$ std)")
    ax.tick_params(axis='x', rotation=30); plt.setp(ax.get_xticklabels(), ha='right', rotation_mode='anchor')
    ax.set_box_aspect(1)

    # ---------------- (b) Relative L2 error on the whole map, with the oracle floor ----------------
    ax = axes[0, 1]
    rel = {}
    for i, (m, results_dir) in enumerate(MODEL_RESULT_DIRS.items()):
        rel[m] = rel_l2_per_structure(results_dir)
    means = [rel[m]["rel_l2"].mean() for m in models]
    stds = [rel[m]["rel_l2"].std() for m in models]
    ax.bar(models, means, yerr=stds, capsize=6, color=colors, error_kw=dict(ecolor='black'))
    ax.set_ylim(0, 1.25 * max(mu + sd for mu, sd in zip(means, stds)))
    ax.set_ylabel(f"Relative $L_2$ error, {OUTPUT_LABEL}")
    ax.set_title("(b) Relative $L_2$ error\n(mean $\\pm$ std)")
    ax.tick_params(axis='x', rotation=30); plt.setp(ax.get_xticklabels(), ha='right', rotation_mode='anchor')
    ax.set_box_aspect(1)
    rel_rows = [{"model": m, "rel_l2_mean": rel[m]["rel_l2"].mean(), "rel_l2_std": rel[m]["rel_l2"].std(),
                 "n_structures": len(rel[m])} for m in models]
    pd.DataFrame(rel_rows).to_csv(os.path.join(OUT_DIR, "rel_l2_summary.csv"), index=False)
    for m in models:
        rel[m].to_csv(os.path.join(OUT_DIR, f"per_structure_rel_l2_{m.replace(' ', '_').replace('-', '_')}.csv"),
                      index=False)
    print("  -> (b) relative L2 (whole map):",
          ", ".join(f"{r['model']} {r['rel_l2_mean']:.4f} +/- {r['rel_l2_std']:.4f}" for r in rel_rows))

    # ---------------- (c) Boxplot of per-structure GRAIN-BOUNDARY RMSE ----------------
    # ax = axes[0, 2]
    # bp = ax.boxplot(data, tick_labels=models, patch_artist=True, medianprops=dict(color='red', lw=2))
    # for patch, m in zip(bp['boxes'], models):
    #     patch.set_facecolor(MODEL_COLORS[m])
    #     patch.set_alpha(0.6)
    # ax.yaxis.set_major_formatter(FuncFormatter(sci_notation_formatter))
    # ax.set_ylabel(f"Grain-boundary RMSE, {OUTPUT_LABEL} (m$^{{-2}}$)")
    # ax.set_title(f"(c) GB-RMSE distribution")
    # ax.tick_params(axis='x', rotation=30); plt.setp(ax.get_xticklabels(), ha='right', rotation_mode='anchor')
    # ax.set_box_aspect(1)

    # ---------------- (c) Per-image Spearman correlation: mean +/- std ----------------

    ax = axes[0, 2]

    means = [spearman_dfs[m]["spearman"].mean() for m in models]
    stds  = [spearman_dfs[m]["spearman"].std() for m in models]

    # Print mean and std for each model
    print("\n" + "=" * 60)
    print("Spearman correlation - mean +/- std")
    print("=" * 60)

    for m, mean, std in zip(models, means, stds):
        print(f"{m:20s}: {mean:.4f} ± {std:.4f}")

    print("=" * 60)

    ax.bar(
        models,
        means,
        yerr=stds,
        capsize=6,
        color=colors,
        error_kw=dict(ecolor='black')
    )

    ax.set_ylabel("Spearman correlation")
    ax.set_title("(c) Spatial-pattern correlation\n(mean $\\pm$ std)")
    ax.set_ylim(0, 1.0)
    ax.tick_params(axis='x', rotation=30); plt.setp(ax.get_xticklabels(), ha='right', rotation_mode='anchor')
    ax.set_box_aspect(1)


    
    # ============================================================
    # (c) Spearman correlation vs strain
    # ============================================================

    # ax = axes[0, 2]

    # for m in models:

    #     grouped = spearman_by_strain[m]

    #     ax.plot(
    #         grouped["strain"],
    #         grouped["mean"],
    #         marker="o",
    #         label=m
    #     )

    #     ax.fill_between(
    #         grouped["strain"],
    #         grouped["mean"] - grouped["std"],
    #         grouped["mean"] + grouped["std"],
    #         alpha=0.15
    #     )

    # ax.set_xlabel("Macroscopic strain")
    # ax.set_ylabel("Spearman correlation")
    # ax.set_title("(c) Pixel-wise rank correlation")
    # ax.set_ylim(-1, 1)
    # ax.legend()

    # ax.set_box_aspect(1)



    # ---------------- (d)/(e)/(f) Pixel-wise parity on the WHOLE 256 x 256 maps ----------------
    # Every pixel of every test structure at every strain step (no grain-boundary mask).
    # R2_pool = 1 - SS_res/SS_tot over that triple sum (exact, float64, two passes).
    U = 1e14
    panel_letters = ["d", "e", "f"]
    vmax = max(max_value(d) for d in MODEL_RESULT_DIRS.values())
    edges = np.linspace(0, vmax, NBIN + 1)
    cen = 0.5 * (edges[1:] + edges[:-1])
    hist = {}
    for m, results_dir in MODEL_RESULT_DIRS.items():
        hist[m] = full_map_histogram(results_dir, vmax)
        print(f"  -> (d-f) {m}: {hist[m][2]} samples (pixel x strain step), "
              f"{hist[m][3]} structures, R2_pool = {hist[m][1]:.4f}")
    hi = max(max(pct_from_hist(hist[m][0].sum(1), edges, 0.999),
                 pct_from_hist(hist[m][0].sum(0), edges, 0.999)) for m in models) / U
    X, Y = np.meshgrid(cen / U, cen / U, indexing="ij")
    hbs = []
    for col, (m, letter) in enumerate(zip(models, panel_letters)):
        ax = axes[1, col]
        Hm, r2p, n_, ns_ = hist[m]
        keep = (Hm > 0) & (X <= hi) & (Y <= hi)
        hb = ax.hexbin(X[keep], Y[keep], C=Hm[keep], reduce_C_function=np.sum, gridsize=60,
                       extent=(0, hi, 0, hi), cmap="Greys", norm=LogNorm(), mincnt=1, linewidths=0)
        hbs.append(hb)
        ax.plot([0, hi], [0, hi], color="#c2410c", lw=1.5, ls="--", label="y = x")
        ax.set_xlim(0, hi); ax.set_ylim(0, hi)
        ax.set_aspect("equal"); ax.set_box_aspect(1)
        ax.set_xlabel(f"CPFFT {OUTPUT_LABEL} ($10^{{14}}$ m$^{{-2}}$)")
        if col == 0:
            ax.set_ylabel(f"Predicted {OUTPUT_LABEL} ($10^{{14}}$ m$^{{-2}}$)")
        ax.set_title(f"({letter}) {m}\n$R^2_{{\\mathrm{{pool}}}}$ = {r2p:.3f}")
        ax.legend(loc="upper left", fontsize=17)
        ax.grid(color="#e5e5e5", lw=0.5); ax.set_axisbelow(True)
    cmax = max(h.get_array().max() for h in hbs)
    for h in hbs:
        h.set_norm(LogNorm(vmin=1, vmax=cmax))
    pd.DataFrame([{"model": m, "n_structures": hist[m][3], "n_samples_pixel_x_step": hist[m][2],
                   "mask": "none (whole 256 x 256 map)", "R2_pool": hist[m][1]} for m in models]
                 ).to_csv(os.path.join(OUT_DIR, "pixel_parity_r2_pool.csv"), index=False)

    plt.tight_layout()

    # Manually-placed colorbar (keeps all six subplot sizes identical).
    pos = axes[1, 2].get_position()
    cax = fig.add_axes([pos.x1 + 0.02, pos.y0, 0.015, pos.height])
    cbar = fig.colorbar(hbs[-1], cax=cax)
    cbar.set_label("Samples per bin", fontsize=FONT_SIZE)
    cbar.ax.tick_params(labelsize=FONT_SIZE)

    fig_path = os.path.join(OUT_DIR, "combined_validation_figure.png")
    plt.savefig(fig_path, dpi=200, bbox_inches='tight')
    plt.savefig(os.path.splitext(fig_path)[0] + '.pdf', bbox_inches='tight')  # also PDF
    plt.close()
    print(f"\n✅ Combined figure saved to {fig_path}")

    # ================= Supplementary: explicit R^2 per individual thickness =================
    # The title in panels (d)/(e)/(f) only reports the [min, max] range across
    # thicknesses; this table/figure gives the exact value at each of the 4
    # thicknesses (0, 1, 2, 3) individually, per model.
    r2_rows = []
    for m in models:
        for t in THICKNESSES:
            df_t = strain_parity_by_thickness[m][t]
            r2_t = r_squared_vs_identity(df_t["mean_t_contour"], df_t["mean_p_contour"])
            r2_rows.append({
                "model": m,
                "thickness_param": t,
                "approx_width_px": 1 if t == 0 else 2 * t + 1,
                "R2": r2_t,
            })
    r2_df = pd.DataFrame(r2_rows)
    r2_csv_path = os.path.join(OUT_DIR, "r2_vs_thickness.csv")
    r2_df.to_csv(r2_csv_path, index=False)
    print(f"\n✅ R^2 per individual thickness saved to {r2_csv_path}")
    print(r2_df.pivot(index="approx_width_px", columns="model", values="R2").to_string())



    # ================= R²_pool : même grille (modèle x épaisseur), calcul poolé =================
    pool_rows = []
    for m, results_dir in MODEL_RESULT_DIRS.items():
        for t in THICKNESSES:
            r2p, n_tot = compute_pooled_r2_for_model(results_dir, thickness=t)
            pool_rows.append({
                "model": m,
                "thickness_param": t,
                "approx_width_px": 1 if t == 0 else 2 * t + 1,
                "R2_pool": r2p,
                "n_pixels_pooled": n_tot,
            })
            print(f"  -> R2_pool (thickness={t}) = {r2p:.4f} pour {m} ({n_tot} pixels poolés)")

    r2_pool_df = pd.DataFrame(pool_rows)

    # Table combinée : R²_traj (déjà calculé) à côté de R²_pool, pour comparaison directe
    combined_r2 = r2_df.merge(r2_pool_df, on=["model", "thickness_param", "approx_width_px"])
    combined_r2 = combined_r2.rename(columns={"R2": "R2_traj"})
    combined_csv_path = os.path.join(OUT_DIR, "r2_traj_vs_pool.csv")
    combined_r2.to_csv(combined_csv_path, index=False)
    print(f"\n✅ R²_traj vs R²_pool sauvegardé dans {combined_csv_path}")
    print(combined_r2.pivot(index="approx_width_px", columns="model",
                             values=["R2_traj", "R2_pool"]).to_string())



    fig2, ax2 = plt.subplots(figsize=(7, 6))
    for m in models:
        sub = r2_df[r2_df["model"] == m].sort_values("approx_width_px")
        ax2.plot(sub["approx_width_px"], sub["R2"], marker='o', ms=9,
                  label=m, color=MODEL_COLORS[m], lw=2)
    ax2.axhline(0, color='k', lw=0.8, linestyle=':')
    ax2.set_xlabel("Grain-boundary contour width (approx. pixels)")
    ax2.set_ylabel("$R^2$ (vs. identity)")
    ax2.set_title("$R^2$ vs. contour width, per model")
    ax2.legend()
    r2_fig_path = os.path.join(OUT_DIR, "r2_vs_thickness.png")
    plt.savefig(r2_fig_path, dpi=200, bbox_inches='tight')
    plt.savefig(os.path.splitext(r2_fig_path)[0] + '.pdf', bbox_inches='tight')  # also PDF
    plt.close(fig2)
    print(f"✅ R^2 vs. thickness figure saved to {r2_fig_path}")


if __name__ == "__main__":
    main()