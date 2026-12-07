# Author: Dr Yen Fred Woguem -- MAMIE NOVA project
# License: MIT (see LICENSE)
"""
Diagnostic: are the peaks under-predicted because the model SMEARS them (uncertain position,
the MSE optimum is then a blurred, lower peak) or because it predicts a too LOW amount of GND?
CPU only, uses the saved test predictions (fields with strain >= --min-strain).

Columns, for each smoothing sigma (px, periodic Gaussian) applied to BOTH truth and prediction:
  top1  mean(pred) / mean(true) over the 1 % most intense pixels of the smoothed truth
  p99   99th percentile of pred / 99th percentile of true (smoothed)
Plus, sigma-independent:
  mass  sum(pred) / sum(true)  (total amount of GND)
And the reference line "blurred truth": top1 of a 'prediction' = truth smoothed by sigma,
compared with the RAW truth -- what a perfect but blurred prediction would score.

Reading: if top1 rises towards ~0.9 when sigma grows while mass is ~1, the GND amount is right
and the peaks are smeared (position / sharpness problem); if top1 stays low at large sigma, the
amount itself is under-predicted.

Usage:
  python smear_check.py --runs ref=$S/results_256/hybrid_seed1 a=$S/results_abc/a/hybrid_seed1
"""
import argparse
import glob
import os

import numpy as np

SIGMAS = (0, 1, 2, 4, 8)


def gauss_fft(f, sigma):
    if sigma == 0:
        return f
    H, W = f.shape[-2:]
    ky = np.fft.fftfreq(H)[:, None]
    kx = np.fft.rfftfreq(W)[None, :]
    g = np.exp(-2.0 * np.pi ** 2 * sigma ** 2 * (kx ** 2 + ky ** 2))
    return np.fft.irfft2(np.fft.rfft2(f) * g, s=(H, W))


def top1(t, p):
    k = max(1, int(0.01 * t.size))
    idx = np.argpartition(t.ravel(), -k)[-k:]
    return p.ravel()[idx].mean() / t.ravel()[idx].mean()


def load(d, min_strain):
    out = []
    for f in sorted(glob.glob(os.path.join(d, "predictions", "*.npz"))):
        z = np.load(f)
        t, p, st = z["true_rhognd"].astype(np.float64), z["pred_rhognd"].astype(np.float64), z["strain"]
        t = t[:, 0] if t.ndim == 4 else t
        p = p[:, 0] if p.ndim == 4 else p
        keep = [i for i in range(len(st)) if st[i] >= min_strain and t[i].max() > 0]
        if keep:
            out.append((t[keep], p[keep]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="NAME=DIR pairs")
    ap.add_argument("--min-strain", type=float, default=0.01)
    a = ap.parse_args()
    hdr = (f"{'run':14s} {'mass':>6s} | " + " ".join(f"{'top1 s'+str(s):>9s}" for s in SIGMAS)
           + " | " + " ".join(f"{'p99 s'+str(s):>8s}" for s in SIGMAS))
    print(hdr)
    blur_done = False
    for item in a.runs:
        name, d = item.split("=", 1)
        data = load(d, a.min_strain)
        if not data:
            print(f"{name:14s} no prediction files in {d}"); continue
        mass, t1, p99, bl = [], {s: [] for s in SIGMAS}, {s: [] for s in SIGMAS}, {s: [] for s in SIGMAS}
        for t, p in data:                      # one structure: (n_steps, H, W)
            mass.append(np.mean(p.sum(axis=(1, 2)) / t.sum(axis=(1, 2))))
            for s in SIGMAS:
                ts, ps = gauss_fft(t, s), gauss_fft(p, s)
                t1[s].append(np.mean([top1(ts[i], ps[i]) for i in range(len(t))]))
                p99[s].append(np.mean([np.percentile(ps[i], 99) / np.percentile(ts[i], 99)
                                       for i in range(len(t))]))
                if not blur_done:
                    bl[s].append(np.mean([top1(t[i], ts[i]) for i in range(len(t))]))
        print(f"{name:14s} {np.mean(mass):6.3f} | "
              + " ".join(f"{np.mean(t1[s]):9.3f}" for s in SIGMAS) + " | "
              + " ".join(f"{np.mean(p99[s]):8.3f}" for s in SIGMAS))
        if not blur_done:
            print(f"{'blurred truth':14s} {'':6s} | "
                  + " ".join(f"{np.mean(bl[s]):9.3f}" for s in SIGMAS)
                  + "   (top1 of truth smoothed by sigma vs raw truth)")
            blur_done = True


if __name__ == "__main__":
    main()
