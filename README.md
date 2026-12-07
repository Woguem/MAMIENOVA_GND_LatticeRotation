<div align="center">
 
# 🔬 MAMIE NOVA · GND prediction from lattice rotations
 
### Predicting geometrically necessary dislocation fields in polycrystals by learning lattice rotations
 
[![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.1-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![License: MIT](https://img.shields.io/badge/License-MIT-F7B93E)](LICENSE)
[![Article](https://img.shields.io/badge/Article-submitted%20to%20MSMSE-7C3AED)](#-citation)
 
**Dr Yen Fred Woguem** · MAMIE NOVA project
 
</div>
 
---
 
## ✨ In one sentence
 
Instead of regressing the GND density ρ<sub>GND</sub> directly, a neural network predicts the **lattice rotation field θ**, and ρ<sub>GND</sub> is computed from it with a **fixed, differentiable Nye operator**. This model is the **θ-model** of the article (`model C` in the code). It is compared with a **direct model** that predicts ρ<sub>GND</sub> with the same network, inputs and data.
 
```mermaid
flowchart LR
    A["🧩 Inputs<br/>orientation descriptor H<br/>misorientation map · ε · ρ0"]:::inp --> B["🧠 Network<br/>CNN · FNO · hybrid FNO–CNN"]:::net
    B --> C["🔄 Lattice rotation<br/>θ = (θx, θy, θz)"]:::rot
    C --> D["📐 Nye operator<br/>κ = ∇θ, α = κᵀ − tr(κ) I"]:::nye
    D --> E["🔥 GND density<br/>ρGND = ‖α‖F / b"]:::gnd
    classDef inp fill:#E0F2FE,stroke:#0284C7,stroke-width:2px,color:#0C4A6E
    classDef net fill:#EDE9FE,stroke:#7C3AED,stroke-width:2px,color:#4C1D95
    classDef rot fill:#DCFCE7,stroke:#16A34A,stroke-width:2px,color:#14532D
    classDef nye fill:#FEF3C7,stroke:#D97706,stroke-width:2px,color:#78350F
    classDef gnd fill:#FFE4E6,stroke:#E11D48,stroke-width:2px,color:#881337
```
 
## 🎯 Why rotations?
 
| | Direct model | θ-model |
|---|---|---|
| **Network output** | ρ<sub>GND</sub> | lattice rotation θ |
| **How ρ<sub>GND</sub> is obtained** | learnt directly | Nye operator applied to θ |
| **GND peaks** | smoothed into broad, low bands | sharp bands, at the right place |
| **Comparable with EBSD** | ✖ | ✔ (EBSD measures lattice rotations) |
 
---
 
## 📁 Contents
 
All scripts are in `src/` and are run from the repository root.
 
<table>
<tr><th>Step</th><th>File (<code>src/</code>)</th><th>Role</th></tr>
<tr><td rowspan="4">🗂️ <b>Data</b></td><td><code>preprocess_256.py</code></td><td>Builds the ρ<sub>GND</sub> dataset from the raw CPFFT outputs (one <code>.npz</code> per microstructure, train/validation/test split)</td></tr>
<tr><td><code>preprocess_theta.py</code></td><td>Extracts the lattice-rotation targets θ and checks the Nye operator on the exact rotations</td></tr>
<tr><td><code>check_nye.py</code></td><td>Nye operator and rotation utilities</td></tr>
<tr><td><code>orientation.py</code></td><td>Euler angles, rotation matrices and quaternions</td></tr>
<tr><td rowspan="2">🧠 <b>Training</b></td><td><code>train.py</code></td><td>Network architectures, input features, training loop and <b>direct model</b></td></tr>
<tr><td><code>train_theta.py</code></td><td><b>θ-model</b>: rotation targets, differentiable Nye operator, loss of Eq. 5</td></tr>
<tr><td rowspan="6">📊 <b>Evaluation</b></td><td><code>fix_predictions.py</code></td><td>Puts the prediction files of <code>train.py</code> into the format read by the figure scripts</td></tr>
<tr><td><code>make_oracle.py</code></td><td>ρ<sub>GND</sub> rebuilt from the exact rotations (upper bound of the θ-model)</td></tr>
<tr><td><code>peak_metrics.py</code></td><td>Peak level (top-1 % ratio) and RMSE</td></tr>
<tr><td><code>smear_check.py</code></td><td>Peak level after Gaussian smoothing and total GND content</td></tr>
<tr><td><code>rot_metrics.py</code></td><td>Pearson correlation and gradient ratio G of the predicted rotations</td></tr>
<tr><td><code>time_inference.py</code></td><td>Inference time per microstructure</td></tr>
<tr><td rowspan="5">🎨 <b>Figures</b></td><td><code>fig_operator.py</code></td><td>Fig. 2: verification of the Nye operator</td></tr>
<tr><td><code>fig_peaks.py</code></td><td>Fig. 3: GND peaks, direct model versus θ-model</td></tr>
<tr><td><code>plot_structure.py</code></td><td>Figs. 4–6: prediction of one microstructure for each architecture</td></tr>
<tr><td><code>validation_figure.py</code></td><td>Fig. 7: test-set statistics</td></tr>
<tr><td><code>fig_rotation.py</code></td><td>Fig. 8: predicted lattice rotations</td></tr>
</table>
 
---
 
## ⚙️ Installation
 
> Tested with **Python 3.10**, **PyTorch 2.5.1** (CUDA 12.1), NumPy 2.1, SciPy 1.15, Matplotlib 3.10 and pandas 2.3. A CUDA GPU is recommended for training.
 
```bash
git clone https://github.com/Woguem/MAMIENOVA_GND_LatticeRotation.git
cd MAMIENOVA_GND_LatticeRotation
pip install -r requirements.txt
```
 
## 🗄️ Data
 
The CPFFT simulations (**1000** columnar aluminium polycrystals, **256 × 256** voxels, uniaxial tension up to **5 %**, **26** saved increments) are **available from the authors on request**.
 
After pre-processing, the scripts expect:
 
- 📦 `dataset_gnd256_npz/`: one `<structure>.npz` per microstructure with `rhognd` (26, 256, 256) in m⁻², `euler0` (3, 256, 256) Bunge angles in rad, `strain` (26,), `rho0` (scalar) and `load`, plus `split.json` (lists `train`, `val`, `test`);
- 🔄 `dataset_theta256/`: one `<structure>.npz` per microstructure with `theta` (26, 3, 256, 256), the lattice rotation vector in rad, in the sample frame.
 
---
 
## 🚀 Usage
 
In the commands below, `DATA` is the folder that contains the data and `RES` the folder for the results.
 
### 1️⃣ Pre-processing
 
```bash
python src/preprocess_256.py   --src $DATA/dataset --dst $DATA/dataset_gnd256_npz --workers 16
python src/preprocess_theta.py --src $DATA/dataset --npz $DATA/dataset_gnd256_npz --dst $DATA/dataset_theta256 --workers 8
```
 
### 2️⃣ Training the θ-model (three architectures, seeds 1 to 3)
 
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
 
<details>
<summary><b>Default settings</b></summary>
 
AdamW, learning rate 3 × 10⁻⁵, weight decay 10⁻², batch of 3 fields, dropout 0.1, 8 Fourier modes, width 64, 6 layers, λ = 1, early stopping after 10 epochs without improvement (at most 100 epochs). Each run writes the best model (`best_model.pth`), the test predictions (`predictions/`) and a `summary.json` with the test RMSE.
 
</details>
 
### 3️⃣ Training the direct model (hybrid, seed 1)
 
The direct model uses the same 12 input channels, network and training settings as the hybrid θ-model; its target is √ρ<sub>GND</sub> scaled to [−1, 1]. The defaults of `train.py` differ, so all settings are given explicitly.
 
```bash
python src/train.py --data $DATA/dataset_gnd256_npz --out $RES/direct --model hybrid --seed 1 \
       --inputs cubic4 --target sqrt --scale minmax --no-grid --film \
       --lr 3e-5 --wd 1e-2 --dropout 0.1 --modes 8 --width 64 --layers 6 \
       --batch 3 --patience 10 --sched none --val-every 1 --epochs 100 \
       --save-structures structure_106_nt
python src/fix_predictions.py --results $RES/direct --data $DATA/dataset_gnd256_npz
```
 
### 4️⃣ Evaluation
 
```bash
python src/peak_metrics.py --runs theta=$RES/theta_model/hybrid_seed1 direct=$RES/direct/hybrid_seed1
python src/smear_check.py  --runs theta=$RES/theta_model/hybrid_seed1 direct=$RES/direct/hybrid_seed1
python src/rot_metrics.py  --run $RES/theta_model/hybrid_seed1 --data $DATA/dataset_gnd256_npz \
                           --theta-data $DATA/dataset_theta256 --csv rot_metrics.csv
python src/time_inference.py --run $RES/theta_model/hybrid_seed1
```
 
### 5️⃣ Figures
 
`plot_structure.py` and `validation_figure.py` read the results folder from `--results` (default: `./results`).
 
```bash
python src/fig_operator.py --npz $DATA/dataset_gnd256_npz --theta $DATA/dataset_theta256 --structure structure_106_nt --out figures
python src/fig_peaks.py --truth-run $RES/theta_model/hybrid_seed1 --direct-run $RES/direct/hybrid_seed1 --structure structure_106_nt --out figures
for m in hybrid fno cnn; do python src/plot_structure.py --model $m --seed 1 --results $RES/theta_model --structures structure_106_nt; done
python src/validation_figure.py --results $RES/theta_model --models hybrid fno cnn --seed 1
python src/fig_rotation.py --run $RES/theta_model/hybrid_seed1 --structure structure_106_nt --out figures
```
 
---
 
## 🕰️ Previous version
 
The code of the earlier version of this project (hybrid FNO–CNN predicting ρ<sub>GND</sub> directly on 128 × 128 grids) is kept under the tag [`v1-hybrid-128`](https://github.com/Woguem/MAMIENOVA_GND_LatticeRotation/tree/v1-hybrid-128).
 
## 📖 Citation
 
If you use this code, please cite the article (reference to be added on publication).
 
## 📜 License
 
This code is released under the [MIT License](LICENSE).
 
<div align="center">
 
---
 
<sub>MAMIE NOVA · crystal plasticity meets deep learning</sub>
 
</div>
 
