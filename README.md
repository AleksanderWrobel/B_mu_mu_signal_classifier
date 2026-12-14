# B_mu_mu_signal_classifier

This project studies the decay of a B meson into two muons, $B \to \mu^+ \mu^-$. The goal is to separate these decays (signal) from background using machine learning, and to find out which type of model does it best.

The decay is extremely rare: only about 3 in a billion $B_s^0$ mesons decay this way. Most muon pairs recorded in a detector come from other processes, so a good classifier has to reject almost all of the background while keeping as much signal as possible.

## Project plan

1. Generate simulated signal and background events.
2. Train several classification models on them.
3. Compare the models on a separate test set where signal is rare.
4. Experiment with more advanced neural networks.
5. Repeat the comparison on CERN Open Data.

## Data

### Signal and background proportions

**Training: 50/50.** In real data signal is rare, but the models need to see enough of it to learn what it looks like. If 99% of the training events were background, a model could reach 99% accuracy by always answering "background", without learning anything.

**Testing: rare signal.** The final comparison uses new events, not seen in training, with a more realistic mix, for example 1:100 and 1:1000 signal to background. These ratios are our choice for the project, not values measured at the LHC.

### Variables

Each event has 17 variables: 9 describe the B meson and 8 describe the two muons.

| Variable | Description | Unit |
|---|---|---|
| `mass_B` | Mass of the B meson | GeV/c² |
| `lifetime_B` | Lifetime of the B meson | s |
| `collision_parameter_B` | Impact parameter | mm |
| `pt_B` | Transverse momentum | GeV/c |
| `p_B` | Total momentum | GeV/c |
| `vertex_x_B`, `vertex_y_B`, `vertex_z_B` | Coordinates of the decay vertex | mm |
| `energy_B` | Energy of the B meson | GeV |
| `px_muon1`, `py_muon1`, `pz_muon1` | Momentum components of muon 1 | GeV/c |
| `energy_muon1` | Energy of muon 1 | GeV |
| `px_muon2`, `py_muon2`, `pz_muon2` | Momentum components of muon 2 | GeV/c |
| `energy_muon2` | Energy of muon 2 | GeV |

The label is a separate column, `category`: 1 for signal and 0 for background.

`mass_B` is **not** used for training. We keep it to check the result: after the selection, signal should form a peak at the B meson mass, while background should not. A model trained on the mass could create a false peak in the background. The mass can also be calculated from the energies and momenta of the two muons, so we should not give a model all of those variables together.

## Models

We start with four models, from the simplest to the most complex:

- **Logistic regression:** a simple linear baseline.
- **k-nearest neighbours (kNN):** classifies an event by the most similar training events.
- **Gradient boosted decision trees (GBDT):** usually very strong on tabular data like ours.
- **Multilayer perceptron (MLP):** a simple feedforward, fully connected neural network.

Later we can experiment with more advanced neural networks:

- **Improved MLP:** dropout, early stopping and tuned layer sizes.
- **Ensemble of MLPs:** averages several networks to get more stable results.
- **Autoencoder:** learns only from background and marks unusual events as possible signal, which fits the idea of searching for rare events.
- **Adversarial network:** a second network discourages the classifier from learning the mass.
- **Tabular transformer:** uses attention between variables, probably overkill for this dataset.

## Evaluation

All models are compared on the same test set. Accuracy is not used as a main metric, because it is misleading when signal is rare.

Main metrics:

- **PR-AUC:** area under the precision-recall curve. Shows the trade-off between the purity of the selected sample and the fraction of signal kept.
- **Brier score:** mean squared error of the predicted probabilities (lower is better).
- **Brier Skill Score (BSS):** improvement in the Brier score over always predicting the signal fraction (1 is perfect, 0 is no improvement).

The Brier score and BSS need probabilities. Scores from models trained on 50/50 data must first be corrected for the signal fraction in the test set, and the autoencoder does not produce probabilities directly.

Additional metrics:

- **Maximum significance:** the highest value of $S / \sqrt{S + B}$ over all possible cuts, where $S$ and $B$ are the numbers of selected signal and background events.
- **Background rejection at fixed signal efficiency:** for example, how much background is removed while keeping 90% of signal.
- **ROC-AUC:** a common metric that does not depend on the signal fraction, but can look too optimistic when signal is rare.

## Testing on real CERN data

The last step uses CMS data from the [CERN Open Data portal](https://opendata.cern.ch):

| Role | Dataset | Size |
|---|---|---|
| Signal | Simulated $B_s^0 \to \mu^+ \mu^-$, record [33551](https://opendata.cern.ch/record/33551) | 1.2M events, 1.1 GB |
| Background and real data | Charmonium 2016, records [30519](https://opendata.cern.ch/record/30519) and [30552](https://opendata.cern.ch/record/30552) | 133M events, 94 GB |
| Optional second signal | Simulated $B^0 \to \mu^+ \mu^-$, record [33295](https://opendata.cern.ch/record/33295) | 1.2M events, 1.0 GB |

We do not need the full 94 GB; a few files should be enough.

There are two main difficulties:

- **Real data has no labels.** Nobody knows exactly which decay produced a given event. We can build a labelled set by using simulated events as signal, and real events with a mass away from the B meson peak (the sidebands) as background.
- **Our models probably will not transfer directly.** The generated data is simplified, and the CMS files contain different variables. We expect to retrain the models on CMS data and check whether their ranking stays the same.

## Repository

| File | Description |
|---|---|
| `particle_generator.py` | Data generator (not written yet) |
| `Example_MassB_selection_GBDTxgbost_NNkeras.ipynb` | Example notebook with a GBDT and a neural network, used as a starting point |
| `environment.yml` | Conda environment |

## Setup

Create the environment once, from the main project folder:

```bash
conda env create -f environment.yml
```

Activate it before running the project:

```bash
conda activate signal_classifier
```
