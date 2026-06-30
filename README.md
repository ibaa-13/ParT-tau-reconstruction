# TauTransformer: ParticleTransformer-based Tau Tagging

Public code associated with the Bachelor's thesis:

**Implementation and Benchmark of a ParticleTransformer based algorithm for Tau-Lepton Reconstruction at Future Higgs Factories**  
**Author:** Ibai Otero Gómez  
**Degree:** BSc in Physics, Universidade de Santiago de Compostela  
**Supervisors:** Xabier Cid Vidal and Bryan Bliewert

This repository contains the Python code used to preprocess simulated collider events, build jet-level HDF5 datasets, train a ParticleTransformer-based binary classifier, and evaluate its performance for hadronic tau-lepton identification.

The project studies the use of modern transformer architectures for tau tagging in the context of future electron-positron Higgs factories. The model is trained to distinguish reconstructed jets compatible with hadronic tau decays from background jets.

## Overview

Tau leptons are experimentally challenging because they decay before reaching the detector and always produce at least one neutrino. This project focuses on hadronic tau decays, where the visible decay products can be treated as a narrow jet-like object.

The workflow implemented here is:

1. Read reconstructed LCIO events.
2. Select and truth-match reconstructed jets.
3. Convert jet constituents into fixed-size ParticleTransformer inputs.
4. Store the processed samples in HDF5 format.
5. Compute feature-normalization constants.
6. Train a PyTorch ParticleTransformer classifier.
7. Evaluate the model using validation loss and ROC/AUC metrics.

The implementation uses a maximum of **16 particles per jet**, with **17 per-particle features** and **4 four-momentum inputs** used by the ParticleTransformer to compute pairwise features.

## Repository contents

| File | Description |
|---|---|
| `ParticleTransformer.py` | ParticleTransformer model implementation used for jet classification. |
| `processing.py` | Converts LCIO event files into HDF5 jet datasets with particle features, four-momenta and labels. |
| `jets.py` | Jet selection, truth matching and jet constituent feature construction. |
| `truthTools.py` | Utilities for MC-truth particle selection and tau-decay classification. |
| `dataTransformers.py` | PyTorch dataset wrapper for HDF5 files and feature standardization utilities. |
| `generalTools.py` | General helper functions, including mask construction for padded particles. |
| `compute_means.py` | Computes feature means and standard deviations for training normalization. |
| `createVDS.py` | Builds HDF5 virtual datasets from multiple processed HDF5 files. |
| `training.py` | Training script for the ParticleTransformer classifier. |
| `roc_plot.py` | ROC-curve evaluation and plotting script. |
| `means.csv` | Normalization constants used during training/evaluation. |
| `training_history.png` | Training and validation loss plot. |
| `roc_curve.png` | ROC curve obtained on the test set. |
| `setup.py` | Minimal package installation file. |

Large simulated datasets and trained model checkpoints are not included in this public repository.

## Installation

Clone the repository and install it in editable mode:

```bash
git clone <repository-url>
cd tfg-fisica
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Install the Python dependencies:

```bash
pip install torch numpy h5py matplotlib scikit-learn tqdm
```

The preprocessing scripts also require the LCIO/Marlin software environment, including `pyLCIO`, because the original simulated events are read from LCIO files.

## Data format

The training code expects an HDF5 file containing the following datasets:

| Dataset | Shape | Meaning |
|---|---:|---|
| `pf_features` | `(n_jets, 17, 16)` | Per-particle jet constituent features. |
| `pw_features` | `(n_jets, 4, 16)` | Four-momenta used for pairwise feature computation. |
| `labels` | `(n_jets,)` | Binary labels: `1` for hadronic tau jets and `0` for background jets. |

The 17 per-particle features are:

| Index | Feature |
|---:|---|
| 0 | `delta_eta` |
| 1 | `delta_phi` |
| 2 | `log_pt` |
| 3 | `log_energy` |
| 4 | `log_pt_over_jet_pt` |
| 5 | `log_energy_over_jet_energy` |
| 6 | `delta_R` |
| 7 | charge |
| 8 | electron flag |
| 9 | muon flag |
| 10 | photon flag |
| 11 | charged-hadron flag |
| 12 | neutral-hadron flag |
| 13 | `tanh(d0)` |
| 14 | `tanh(z0)` |
| 15 | `sigma_d0` |
| 16 | `sigma_z0` |

The four-momentum inputs are `px`, `py`, `pz` and `E`.

## Usage

### 1. Process LCIO files into HDF5 files

```bash
python processing.py <input.slcio> <output.h5> <pdg>
```

The third argument controls the label assigned to the selected jets:

- `15`: signal sample, labelled as hadronic tau jets.
- Any other PDG code: background sample.

Example:

```bash
python processing.py signal.slcio jets_signal_15.h5 15
python processing.py background.slcio jets_background_1.h5 1
```

### 2. Create virtual HDF5 datasets

If the processed data are split across several files, a virtual dataset can be created with:

```bash
python createVDS.py <directory_with_h5_files> <output_name>
```

This script searches for files named `jets*.h5` and creates separate virtual datasets for signal and background samples.

### 3. Compute normalization constants

```bash
python compute_means.py <input_dataset.h5>
```

The resulting means and standard deviations are used by `StandardTransform` during training and evaluation.

### 4. Train the model

Before running the training script, edit the configuration variables at the top of `training.py`:

```python
DATA_PATH = "path/to/training_dataset.h5"
MODEL_PATH = "path/to/output/checkpoints"
MEANS_PATH = "means.csv"
```

Then run:

```bash
python training.py
```

The script trains a binary ParticleTransformer classifier and stores checkpoints after each epoch. At the end of training, the final model state is saved as:

```text
ParT_final.pth
```

### 5. Evaluate the model

Edit the paths at the bottom of `roc_plot.py`:

```python
MODEL_PATH = "path/to/ParT_final.pth"
DATA_PATH = "path/to/test_dataset.h5"
```

Then run:

```bash
python roc_plot.py
```

This generates `roc_curve.png` and prints the ROC AUC score.

## Results

The model was trained for 6 epochs using an 80/10/10 train-validation-test split. The current benchmark reaches a ROC AUC of approximately **0.998931** on the test split used for the public figure.

### Training history

![Training and validation loss](training_history.png)

### ROC curve

![ROC curve on the test set](roc_curve.png)

These results should be interpreted as a first benchmark on the processed jet-level samples. A full event-level reconstruction may include less clean jet candidates and can therefore lead to different performance.

## Notes before reproducing

Some scripts contain local path placeholders or paths from the original computing environment. Before running the project elsewhere, check and update:

- `DATA_PATH` and `MODEL_PATH` in `training.py`.
- `MODEL_PATH`, `DATA_PATH` and the `means.csv` path in `roc_plot.py`.
- The output path in `compute_means.py` if running outside the original DESY environment.

## Citation

If you use this code, please cite:

```text
Ibai Otero Gómez,
Implementation and Benchmark of a ParticleTransformer based algorithm
for Tau-Lepton Reconstruction at Future Higgs Factories,
Bachelor's Thesis, Universidade de Santiago de Compostela, 2026.
```

When citing the repository directly, use a fixed release or tag, for example:

```text
v1.0-tfg
```

## References

- H. Qu, C. Li and S. Qian, *Particle Transformer for Jet Tagging*, Proceedings of Machine Learning Research 162, 18281–18292, 2022.
- A. Vaswani et al., *Attention Is All You Need*, Advances in Neural Information Processing Systems, 2017.
- T. Lange, S. Nandan, J. Pata, L. Tani and C. Veelken, *Tau lepton identification and reconstruction: a new frontier for jet-tagging ML algorithms*, Computer Physics Communications 298, 109095, 2024.

## License

No license has been specified yet. Add a license file before publication if you want to define how others may use, modify or redistribute this code.
