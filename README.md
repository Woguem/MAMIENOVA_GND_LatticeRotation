# MAMIE NOVA: predicting GND fields with neural operators via lattice rotations

Part of the MAMIE NOVA project. Code for the article *"Predicting geometrically necessary dislocation fields in polycrystals by learning lattice rotations"* (Y. F. Woguem et al., submitted to *Modelling and Simulation in Materials Science and Engineering*).

The density of geometrically necessary dislocations (GND), ρ_GND, is concentrated in narrow bands, which neural surrogates trained on ρ_GND tend to smooth out. Here a neural network predicts the **lattice rotation field θ** instead, and ρ_GND is computed from it with a **fixed, differentiable Nye operator**. This model is called the **θ-model** in the article (`model C` in the code). It is compared with a **direct model** that predicts ρ_GND with the same network, inputs and data.

```
inputs (orientation descriptor H, misorientation map, strain, ρ0)
        │
        ▼
  network (CNN, FNO or hybrid FNO–CNN)  ──►  θ = (θx, θy, θz)
                                               │
                                               ▼
                         Nye operator:  α = κᵀ − tr(κ) I,  κ = ∇θ
                                               │
                                               ▼
                                     ρ_GND = ‖α‖_F / b
```

## Contents

All scripts are in `src/` and are run from the repository root.

| File (`src/`) | Role |
|---|---|
| `preprocess_256.py` | Builds the ρ_GND dataset from the raw CPFFT outputs (one `.npz` per microstructure, train/validation/test split) |
| `preprocess_theta.py` | Extracts the lattice-rotation targets θ from the raw CPFFT orientations and checks the Nye operator on the exact rotations |
| `check_nye.py` | Nye operator and rotation utilities used by the scripts above |
| `orientation.py` | Euler angles, rotation matrices and quaternions |
| `train.py` | Network architectures (CNN, FNO, hybrid FNO–CNN), input features and training of the **direct model** |
| `train_theta.py` | Training and testing of the **θ-model** (rotation targets, differentiable Nye operator, loss of Eq. 5) |
| `fix_predictions.py` | Puts the prediction files of `train.py` into the format read by the figure scripts |
| `make_oracle.py` | ρ_GND rebuilt from the exact rotations (upper bound of the θ-model) |
| `peak_metrics.py` | Peak level (top-1 % ratio) and RMSE on the test set |
| `smear_check.py` | Peak level after Gaussian smoothing and total GND content |
| `rot_metrics.py` | Pearson correlation and gradient ratio G of the predicted rotations on the test set |
| `time_inference.py` | Inference time per microstructure |
| `fig_operator.py` | Fig. 2 (verification of the Nye operator) |
| `fig_peaks.py` | Fig. 3 (GND peaks, direct model versus θ-model) |
| `plot_structure.py` | Figs. 4–6 (prediction of one microstructure for each architecture) |
| `validation_figure.py` | Fig. 7 (test-set statistics) |
| `fig_rotation.py` | Fig. 8 (predicted lattice rotations) |

## Installation

Tested with Python 3.10, PyTorch 2.5.1 (CUDA 12.1), NumPy 2.1, SciPy 1.15, Matplotlib 3.10 and pandas 2.3. A CUDA GPU is recommended for training.

```bash
git clone https://github.com/Woguem/MAMIENOVA_PROJECT.git
cd MAMIENOVA_PROJECT
pip install -r requirements.txt
```

## Data

The CPFFT simulations (1000 columnar aluminium polycrystals, 256 × 256 voxels, uniaxial tension up to 5 %, 26 saved increments) are **available from the authors on request**.

After pre-processing, the scripts expect:

- `dataset_gnd256_npz/`: one `<structure>.npz` per microstructure with
  `rhognd` (26, 256, 256) in m⁻², `euler0` (3, 256, 256) Bunge angles in rad, `strain` (26,), `rho0` (scalar) and `load`, plus `split.json` (lists `train`, `val`, `test`);
- `dataset_theta256/`: one `<structure>.npz` per microstructure with `theta` (26, 3, 256, 256), the lattice rotation vector in rad, in the sample frame.

## Usage

In the commands below, `DATA` is the folder that contains the data and `RES` the folder for the results.

**1. Pre-processing**

```bash
python src/preprocess_256.py   --src $DATA/dataset --dst $DATA/dataset_gnd256_npz --workers 16
python src/preprocess_theta.py --src $DATA/dataset --npz $DATA/dataset_gnd256_npz --dst $DATA/dataset_theta256 --workers 8
```

**2. Training the θ-model** (three architectures, seeds 1 to 3)

```bash
for m in hybrid fno; do for s in 1 2 3; do
  python src/train_theta.py --data $DATA/dataset_gnd256_npz --theta-data $DATA/dataset_theta256 \
         --out $RES/theta_model --model $m --seed $s --no-grid --film --save-structures structure_106_nt
done; done
for s in 1 2 3; do
  python src/train_theta.py --data $DATA/dataset_gnd256_npz --theta-data $DATA/dataset_theta256 \
         --out $RES/theta_model --model cnn --seed $s --lr 1e-4 --no-grid --film
done
```

Default settings: AdamW, learning rate 3 × 10⁻⁵, weight decay 10⁻², batch of 3 fields, dropout 0.1, 8 Fourier modes, width 64, 6 layers, λ = 1, early stopping after 10 epochs without improvement (at most 100 epochs). Each run writes the best model (`best_model.pth`), the test predictions (`predictions/`) and a `summary.json` with the test RMSE.

**3. Training the direct model** (hybrid, seed 1)

The direct model uses the same 12 input channels, network and training settings as the hybrid θ-model; its target is √ρ_GND scaled to [−1, 1]. The defaults of `train.py` differ, so all settings are given explicitly.

```bash
python src/train.py --data $DATA/dataset_gnd256_npz --out $RES/direct --model hybrid --seed 1 \
       --inputs cubic4 --target sqrt --scale minmax --no-grid --film \
       --lr 3e-5 --wd 1e-2 --dropout 0.1 --modes 8 --width 64 --layers 6 \
       --batch 3 --patience 10 --sched none --val-every 1 --epochs 100 \
       --save-structures structure_106_nt
python src/fix_predictions.py --results $RES/direct --data $DATA/dataset_gnd256_npz
```

**4. Evaluation**

```bash
python src/peak_metrics.py --runs theta=$RES/theta_model/hybrid_seed1 direct=$RES/direct/hybrid_seed1
python src/smear_check.py  --runs theta=$RES/theta_model/hybrid_seed1 direct=$RES/direct/hybrid_seed1
python src/rot_metrics.py  --run $RES/theta_model/hybrid_seed1 --data $DATA/dataset_gnd256_npz \
                       --theta-data $DATA/dataset_theta256 --csv rot_metrics.csv
python src/time_inference.py --run $RES/theta_model/hybrid_seed1
```

**5. Figures**

`plot_structure.py` and `validation_figure.py` read the results folder from `--results` (default: `./results`).

```bash
python src/fig_operator.py --npz $DATA/dataset_gnd256_npz --theta $DATA/dataset_theta256 --structure structure_106_nt --out figures
python src/fig_peaks.py --truth-run $RES/theta_model/hybrid_seed1 --direct-run $RES/direct/hybrid_seed1 --structure structure_106_nt --out figures
for m in hybrid fno cnn; do python src/plot_structure.py --model $m --seed 1 --results $RES/theta_model --structures structure_106_nt; done
python src/validation_figure.py --results $RES/theta_model --models hybrid fno cnn --seed 1
python src/fig_rotation.py --run $RES/theta_model/hybrid_seed1 --structure structure_106_nt --out figures
```

## Previous version

The code of the earlier version of this project (hybrid FNO–CNN predicting ρ_GND directly on 128 × 128 grids) is kept under the tag [`v1-hybrid-128`](https://github.com/Woguem/MAMIENOVA_PROJECT/tree/v1-hybrid-128).

## Citation

If you use this code, please cite the article (reference to be added on publication).

## License

This code is released under the MIT License (see `LICENSE`).
