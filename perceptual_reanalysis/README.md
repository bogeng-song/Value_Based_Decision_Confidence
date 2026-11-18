# Perceptual re-analysis (Figure 7)

`fit_rase_xue2026.ipynb` fits RASE, Top2Diff and PE to the three-choice perceptual task of
Xue, Shekhar and Rahnev (2026), Experiment 1: 15 participants, 1,440 trials each; choose the
most numerous of three dot colours, then rate confidence 1&ndash;4.

The decision stage is not refitted: each participant's decision-model parameters are fixed at
the original authors' fit, and only the confidence criteria (plus *w* for RASE) are fitted, with
their procedure (1,000 Monte Carlo draws per condition and colour configuration, BADS with
uncertainty handling, two runs per participant, BIC with n = 1,440).

## Data

The data are not included. From the original authors' data and code release, put these files in
`perceptual_reanalysis/xue2026_data/`:

| file | content |
| --- | --- |
| `dataForModeling_Expt3.mat` | trial data ("Expt3" is the experiment's number in their code; it is Experiment 1 of the paper) |
| `fit_best.mat` | their 5-parameter decision-model fit |
| `conf_fits/<model>_best.mat` | their confidence-model fits; used for two validation checks and as one start point for participant 15 |

## Output

Working files go to `perceptual_reanalysis/output/` (not tracked). The last cell writes
`results/perceptual/model_comparison.csv`, which `figures/Figure7_perceptual_comparison.ipynb`
reads. The version of that table in the repository is the one behind the paper.

In the notebook's code RASE is called `PC` and *w* is called `lambda` (the same formula,
c = x(1) &minus; &lambda; x(2)); the result table uses the paper's names.
