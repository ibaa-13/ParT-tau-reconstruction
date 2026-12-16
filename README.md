![TauTransformer — Hadronic tau tagging at future Higgs factories](figures/tau-transformer.svg)

<p align="center">
  <a href="Ibai_Otero_TFG_signed.pdf"><strong>Read the thesis (PDF)</strong></a> ·
  <a href="#results">Results</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#running-the-code">Running the code</a> ·
  <a href="#citation">Citation</a>
</p>

# Can a transformer count hadronic τ decays?

A τ lepton decays before it reaches the detector. In a hadronic decay, the visible particles form a narrow jet, while a neutrino escapes. A quark jet can look remarkably similar. **TauTransformer** uses the particles inside each jet and their pairwise kinematics to decide which jets to keep as τ candidates.

The study uses simulated **e⁺e⁻ collisions at 500 GeV** at the International Linear Collider. It asks two questions. Can the model separate carefully selected τ and quark jets? And when it sees a full event, does it recover the right number of hadronic τ decays?

## Results

### Counting τ candidates in full events

The cone-based baseline starts from charged pions and searches for nearby particles. The Particle Transformer (ParT) scores each reconstructed jet. In the Marlin study, jets with a score **above 0.5** became τ candidates.

| Cone-based baseline · TaJetClustering | Particle Transformer · Marlin |
|:---:|:---:|
| ![Baseline histogram with a broad peak around zero and minus one](figures/baseline.png) | ![ParT histogram with a pronounced peak at zero](figures/difference.png) |

**Zero means the count agrees.** The horizontal axis is the number of reconstructed candidates minus the true number of hadronic τ decays. Negative values indicate too few candidates, positive values too many. The zero bin rises from roughly **3,300 to 7,200 events**. The vertical scales differ.

Matching the count can still hide a missed τ and a false positive in the same event. These histograms measure agreement in multiplicity. Momentum reconstruction remains open. *Thesis, Figs. 13 and 16.*

### Separating individual jets

**ROC AUC of 0.998931** on the held-out test jets. This benchmark uses jets matched to simulated hadronic τ decays or to quarks from the Z. The full reconstruction above also encounters jets outside those categories.

| Training and validation loss | Test ROC with a low false-positive rate inset |
|:---:|:---:|
| ![Loss decreases over six epochs with a small validation increase at epoch index 3](figures/training_history.png) | ![ROC on truth-matched test jets, AUC 0.998931](figures/roc_curve.png) |

The model has approximately **2 million trainable parameters**. Training took about eight hours on the DESY Maxwell cluster over six epochs. The jet split was 80% training, 10% validation and 10% testing. *Thesis, Fig. 12.*

### What gets a high score?

![Score distributions for tau-matched and other jets in Z to tau pairs and Z to quark pairs](figures/jet-scores.svg)

The panels identify the **event sample**. The colours identify **individual jets**. Even a quark event can contain a real τ from a heavy-hadron decay. Conversely, some jets without a τ match receive high scores, so tightening the cut trades signal efficiency for fewer false positives.

*Redrawn from the bin heights in thesis Fig. 17, with a common logarithmic scale. These are jet counts, so the two samples need not have equal totals.*

## How it works

![Two particle clouds showing a signal jet and a background jet relative to their jet axes](figures/jet-clouds.png)

*Two example jets from thesis Fig. 11. Each marker represents one particle. Its position is relative to the jet axis, its shape indicates particle type, its colour shows charge and its size encodes energy. The axis ranges differ.*

1. **Build the jets.** The Marlin chain removes isolated charged leptons and clusters the remaining particle-flow objects with FastJet (generalised e⁺e⁻ kₜ, R = 0.4, p = −1). Jets must satisfy pₜ > 5 GeV and 10° < θ < 170°.
2. **Assign training labels.** [processing.py](tautransformer/processing.py) matches jets to hadronic τ decays in ZH events with Z → τ⁺τ⁻ or to quark jets from Z → qq̄ using [truthTools.py](tautransformer/truthTools.py). The simulation produced around 4 million signal and 20 million background events before selection.
3. **Represent each jet.** [jets.py](tautransformer/jets.py) stores up to 16 constituents per jet. [generalTools.py](tautransformer/generalTools.py) masks the unused slots.
4. **Score the jet.** [ParticleTransformer.py](tautransformer/ParticleTransformer.py) uses the four-momenta to calculate angular separation, relative transverse momentum, momentum sharing and pair invariant mass squared. These quantities inform attention between particles. A softmax converts the two output logits into class scores.

<details>
<summary><strong>HDF5 layout and all 17 input features</strong></summary>

For N jets, the final dimension holds the 16 constituent slots.

| Dataset | Shape | Contents |
|---|---|---|
| `pf_features` | `(N, 17, 16)` | Particle features in the order below |
| `pw_features` | `(N, 4, 16)` | Four-momentum components (px, py, pz, E) |
| `labels` | `(N,)` | 1 for hadronic τ jets, 0 for background |

| Channels | Features in order | Standardised |
|---|---|---|
| 0–1 | Δη, Δφ | Yes |
| 2–6 | log pₜ, log E, log(pₜ / jet pₜ), log(E / jet E), ΔR | Yes |
| 7 | Electric charge | No |
| 8–12 | Electron, muon, photon, charged hadron, neutral hadron flags | No |
| 13–14 | tanh(d₀), tanh(z₀) | No |
| 15–16 | σ(d₀), σ(z₀) | Yes |

[StandardTransform](tautransformer/dataTransformers.py) selects channels with finite means in [means.csv](tautransformer/means.csv). See Appendix A of the thesis for the feature definitions.

</details>

## Running the code

This repository contains the Python preprocessing, training and ROC evaluation scripts, plus the original normalisation constants. **Simulation files, combined HDF5 datasets and trained weights are external.** The C++ processor used for the event study is part of [MarlinMLFlavorTagging](https://gitlab.desy.de/ilcsoft/MarlinMLFlavorTagging) (thesis reference 30).

Run the commands from the repository root in a Python 3.10+ environment. LCIO preprocessing also requires the experiment software environment with `pyLCIO` and reconstructed collections including `JetOut`.

```bash
git clone https://github.com/ibaa-13/ParT-tau-reconstruction.git
cd ParT-tau-reconstruction
python -m pip install torch numpy h5py matplotlib scikit-learn tqdm
```

### Train and evaluate from HDF5

1. In [training.py](tautransformer/training.py), set `DATA_PATH` to a **combined, labelled HDF5 file**, `MODEL_PATH` to an existing checkpoint directory and `MEANS_PATH` to `tautransformer/means.csv`. Use an empty directory for a fresh run. The script resumes the latest checkpoint by default.
2. Run `python -m tautransformer.training`. The defaults are Adam, a learning rate of 3 × 10⁻⁵, batches of 500 and cross-entropy loss. The script saves epoch checkpoints, `ParT_final.pth` and a loss plot.
3. In [roc_plot.py](tautransformer/roc_plot.py), set `MODEL_PATH` to the **file** `ParT_final.pth` and `DATA_PATH` to the same combined dataset in the same row order. Change the `np.loadtxt` path to `tautransformer/means.csv` when running from the root.
4. Run `python -m tautransformer.roc_plot` to print the AUC and save `roc_curve.png`. Both scripts recreate the split with seed 42. Passing a test-only file would split it again.

<details>
<summary><strong>Prepare your own dataset from LCIO</strong></summary>

Example for a signal file and a down-quark background file, with an existing output directory named `data`.

```bash
python -m tautransformer.processing signal.slcio data/jets_signal_15.h5 15
python -m tautransformer.processing down.slcio data/jets_down_1.h5 1
python -m tautransformer.createVDS data sample
```

The last argument of the processing command selects hadronic τ decays (15) or a specific absolute quark PDG code. [createVDS.py](tautransformer/createVDS.py) groups `jets*.h5` by filename. Files ending in `_15.h5` go into `sample_signal.h5` and the rest into `sample_bk.h5`. Keep the source files available because the virtual datasets reference them.

**Combining the classes is a separate step.** Concatenate the two classes along axis 0 for all three datasets, keeping their row order aligned. The repository does not include that merge step.

For new normalisation constants, run `python -m tautransformer.compute_means data/combined.h5` on your prepared input. It writes `./means.csv` in the working directory. Point both training and evaluation at the same constants.

</details>

## Citation

**Ibai Otero Gómez** · BSc in Physics · Universidade de Santiago de Compostela · July 2026

Supervised by Xabier Cid Vidal and Bryan Bliewert.

[Implementation and Benchmark of a ParticleTransformer based algorithm for Tau-Lepton Reconstruction at Future Higgs Factories](Ibai_Otero_TFG_signed.pdf)

<details>
<summary>BibTeX and related work</summary>

```bibtex
@misc{otero2026tautransformer,
  author = {Otero Gómez, Ibai},
  title  = {Implementation and Benchmark of a {ParticleTransformer} based
            algorithm for Tau-Lepton Reconstruction at Future Higgs Factories},
  year   = {2026},
  note   = {Bachelor's thesis, Universidade de Santiago de Compostela},
  url    = {https://github.com/ibaa-13/ParT-tau-reconstruction}
}
```

- H. Qu, C. Li and S. Qian, *Particle Transformer for Jet Tagging*, ICML (2022).
- T. Lange et al., *Tau lepton identification and reconstruction: a new frontier for jet-tagging ML algorithms*, Computer Physics Communications 298 (2024).
- A. Vaswani et al., *Attention Is All You Need*, NeurIPS (2017).

</details>
