# Neural-network-assisted parameter-space exploration of evaporating exoplanet atmospheres from He I 10830 Å transit absorption profiles

Companion notebooks for *Neural-network-assisted parameter-space exploration of evaporating exoplanet atmospheres from He I 10830 Å transit absorption profiles* by K. S. Shcherbakov, M. I. Blumenau, M. Rumenskikh, S. S. Sharipov and I. F. Shaikhislamov.

The notebooks compare a five-feature XGBoost baseline, a residual SE-CNN and a Chronos-T5 encoder on 614 synthetic spectra. Notebook 3 uses the supplied weights to predict atmospheric parameters from a single spectrum, including the published profiles in `data/observations/`.

## Run locally

The prepared directory contains the nine full weight files (about 590 MiB). After cloning from GitHub, fetch them with Git LFS.

```bash
git lfs install --local
git lfs pull
```

From the project root, create a Python 3.13 environment and start JupyterLab.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab
```

| Notebook | What to run | Manuscript |
| --- | --- | --- |
| [01. Profiles and baseline](01_profiles_and_baseline.ipynb) | Inspect the 491 training and 123 validation profiles, fit four XGBoost models and save their predictions. Figure 2 shows the UMAP projection from the manuscript. | Sections 2 and 3, Table 1, Figures 1 and 2 |
| [02. Training and validation](02_training_and_validation.ipynb) | Run after notebook 1. Evaluate the eight supplied parameter models alongside XGBoost and save validation metrics with 95% bootstrap intervals. | Section 4, Sections 5.1 to 5.3, Table 2 |
| [03. Predict parameters](03_observed_retrieval.ipynb) | Run independently with the supplied weights. Save five ranked flux-abundance pairs, one stellar-wind mass-loss estimate and the molecular/atomic hydrogen class to CSV. | Sections 4.3 and 5.4 |

### Predict from your own spectrum

In notebook 3, set `spectrum_path = Path("my_spectrum.txt")`. Supply a headerless, whitespace-delimited file with Doppler velocity in km/s and absorption in percent. An optional third column contains the absorption uncertainty in percentage points. The notebook writes `outputs/my_spectrum_predictions.csv`. Leave `spectrum_path = None` to try the first synthetic validation profile.

### Train new weights

Set `TRAIN_NEW = True` in notebook 2 to train the eight parameter models and the ranker. A new Chronos training run needs access to `amazon/chronos-t5-small` on its first use unless the base model is already cached. Each run saves its best checkpoints under `outputs/training/<run>/weights/` and its validation tables in the adjacent `results/` folder. To use these weights for prediction, set `weights_dir` in notebook 3 to the path printed by notebook 2.

Use the supplied checkpoints to evaluate the models reported in the manuscript.

## AI usage

We used OpenAI Codex to clean up the code for publication. We developed the models, conducted the experiments, and obtained the reported results ourselves.
