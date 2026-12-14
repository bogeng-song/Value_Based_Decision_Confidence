# The computations underlying confidence in multi-alternative value-based decisions

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Data, model code and figure code for

> Song, B., & Rahnev, D. *The computations underlying confidence in multi-alternative value-based decisions.* Manuscript in preparation.

---

## Overview

Participants rated how much they wanted to eat each of 64 foods (three rounds), then made 600
choices among three foods and rated their confidence on a 4-point scale. In Experiment 1
(N = 31 analysed) confidence was that they had chosen the food they most wanted to eat; in
Experiment 2 (N = 41) that they would make the same choice again.

Confidence is modelled in three stages:

1. **Rating stage.** Each food's value has a mean (its mean rating) and a variability that depends
   on the mean, &sigma;(&mu;) = &alpha;&mu;(100 &minus; &mu;), fitted per participant.
2. **Decision stage.** On each trial the participant draws one value sample per food, with SD
   &sigma;(&mu;) + *s*, and chooses the largest; the extra decision noise *s* is fitted to the choices.
3. **Confidence stage.** With &alpha; and *s* fixed, seven models turn the three samples into a
   confidence variable that three criteria map onto the 1&ndash;4 scale:

| model | confidence variable | free parameters |
| --- | --- | --- |
| **RASE** (relative&ndash;absolute strength of evidence) | *w*&middot;Top2Diff + (1 &minus; *w*)&middot;PE = x<sub>(1)</sub> &minus; *w*&middot;x<sub>(2)</sub> | 4 |
| PE (positive evidence) | x<sub>(1)</sub> | 3 |
| Top2Diff | x<sub>(1)</sub> &minus; x<sub>(2)</sub> | 3 |
| Softmax | exp(x<sub>(1)</sub>/100) / &Sigma;<sub>i</sub> exp(x<sub>i</sub>/100) | 3 |
| BCH (Bayesian confidence hypothesis) | P<sub>(1)</sub> | 3 |
| ProbTop2Diff | P<sub>(1)</sub> &minus; P<sub>(2)</sub> | 3 |
| Entropy | &Sigma;<sub>i</sub> P<sub>i</sub> ln P<sub>i</sub> | 3 |

x<sub>(1)</sub> &ge; x<sub>(2)</sub> are the largest and second-largest samples; P<sub>i</sub> is the
posterior probability that food *i* has the highest value. RASE fits best in both experiments
(BIC). In a perceptual three-choice task (Xue, Shekhar & Rahnev, 2026) the fitted *w* is close to 1,
i.e. Top2Diff.

---

## Repository structure

```
data/                      trial-level data of both experiments (see data/README.md)
experiment/                the two jsPsych tasks and the list of the 64 foods
valconf/                   the model
    config.py              every setting, and the paths
    data.py                loading the data
    rating.py              rating stage
    decision.py            decision stage
    confidence.py          confidence stage: the seven models, likelihood, fitting
    predict.py             model-predicted confidence on every trial
    recovery.py            model and parameter recovery
    screening.py           participant exclusion
    results.py             reading and writing the result tables
scripts/                   command-line steps that fit the models (in order, below)
results/                   the fitted results behind the paper (see results/README.md)
figures/                   manuscript figures, panel analyses, Table 1, and shared style
perceptual_reanalysis/     RASE fitted to Xue, Shekhar & Rahnev (2026)
```

---

## Installation

```bash
git clone https://github.com/bogeng-song/Value_Based_Decision_Confidence.git
cd Value_Based_Decision_Confidence
pip install -r requirements.txt
```

Tested with Python 3.10 on Windows 11. No GPU is needed.

---

## Redrawing the figures

Open [the manuscript figure notebook](figures/Manuscript_Figures_2_to_7.ipynb) from the
repository root or `figures/`. Run the common setup, then the settings and drawing cells for
any figure. The notebook exports Figures 2–7 and S1–S3 as vector PDFs and 600-dpi PNGs in
`figures/output/manuscript/`. It uses the fitted results in `results/` and calculates the
descriptive statistics and regressions from the repository's data and saved predictions.

| Supplementary figure | Contents |
| --- | --- |
| S1 | RASE parameter recovery for *w* and the three confidence criteria |
| S2 | Seven-model recovery matrices for both experiments |
| S3 | RASE weight and confidence slope for both experiments |

Start Jupyter in `figures/` to run the individual panel and analysis notebooks below. Their
output files are saved to `figures/output/`.

| paper | notebook | files |
| --- | --- | --- |
| Figure 1 | `Figure1_procedure.ipynb` | `fig1_procedure` (needs the food images, see below) |
| Figure 2 | `Figure2_rating_stage.ipynb` | `fig2a_sigma_curve_{exp}`, `fig2b_sd_middle_vs_extreme` |
| Figure 3 | `Figure3_4_choice_and_confidence.ipynb` | `fig3a_choice_by_value_{exp}`, `fig3b_rt_by_choice_{exp}` |
| Figure 4 | `Figure3_4_choice_and_confidence.ipynb` | `fig4a_confidence_by_rank_{exp}`, `fig4b_phi_{exp}` |
| Figure 5 | `Figure5_confidence_and_value.ipynb` | `fig5a_confidence_model_fits_{exp}`, `fig5b_confidence_slope_{exp}`, `fig_conf_value_gap_ols_z_{exp}_highest_notitle` |
| Figure 6 | `Figure6_model_comparison.ipynb` | `fig6_dbic_{exp}` |
| Figure 7 | `Figure7_perceptual_comparison.ipynb` | `fig7a_perceptual_procedure`, `fig7b_perceptual_dbic`, `fig7c_w_across_tasks` |
| Table 1 | `Table1_confidence_models.ipynb` | `table_confidence_models.docx` |
| Figures S1 and S2 | `FigureS_recovery.ipynb` | `figS_model_recovery`, `figS_parameter_recovery` |
| Figure S3 | `FigureS_w_vs_slope.ipynb` | `figS_w_vs_slope` |

The analysis notebooks also print the statistics reported with its figure (tests, effect sizes, Bayes
factors) and saves them as CSV tables in `figures/output/`. Every figure cell begins with a
settings block (sizes, labels, axis limits, text sizes).

---

## Refitting the models

The scripts write the tables in `results/`, so running them reproduces those files (and the
figures then use the new fits). Run them from the repository folder, in this order:

| step | command | writes | time |
| --- | --- | --- | --- |
| 1. rating stage, exclusions | `python scripts/fit_rating_stage.py` | `participants.csv` | seconds |
| 2. decision stage | `python scripts/fit_decision_stage.py` | `decision_fits.csv` | ~1&ndash;3 min per participant |
| 3. confidence stage | `python scripts/fit_confidence_stage.py` | `confidence_fits.csv` | ~5 min per participant |
| 4. model predictions | `python scripts/predict_confidence.py` | `predictions.csv.gz` | a few min per participant |
| 5. recovery | `python scripts/run_recovery.py` | `recovery_fits.csv`, `recovery_params.csv` | ~5 min per synthetic dataset (7 &times; 72 datasets) |

Each script takes `--experiment exp1` or `exp2` (default: both), and steps 2, 3 and 5 take
`--subjects` to fit a subset. Steps 2 and 5 save after every participant or dataset and
continue where they stopped when rerun. All settings &mdash; response-time window, exclusion
thresholds, Monte Carlo sample sizes, optimiser settings, seeds &mdash; are in `valconf/config.py`.

The confidence stage saves after every participant and tracks completed fits by participant
and model in each experiment's `confidence_fits.csv`. After running step 3 with
`--experiment exp1 --subjects sub02 --models RASE`, rerun it with the same experiment and
participant and omit `--models` to reuse the saved RASE fit and fit the six remaining models.
Rerunning a completed selection performs zero new fits. With `--refit`, the script recomputes
only the pairs selected by `--experiment`, `--subjects`, and `--models`. Each saved row is
replaced after its new fit succeeds, and all other rows are preserved.

**Fitting details.** The decision-stage likelihood is estimated by Monte Carlo (50,000 samples per
trial, fresh on each evaluation) and minimised with [PyBADS](https://github.com/acerbilab/pybads).
In the confidence stage each model's confidence variable is simulated once per participant from
10,000 samples per trial (the same samples for all seven models); the likelihood of a set of
criteria is then the share of samples with the observed choice and confidence, floored at 0.005.
Criteria are searched with PyBADS and with a deterministic coordinate search, keeping the better
fit; RASE's *w* is profiled over &minus;2 to 3. Fits are compared by BIC. The decision stage uses
fresh Monte Carlo samples and PyBADS, so a refit reproduces its estimates closely but not to the
last digit; the confidence-stage samples are seeded.

---

## Data and stimuli

`data/` holds the de-identified trial data of every participant who completed the study
(Experiment 1: 47, Experiment 2: 56); the exclusion rules leave 31 and 41. See
[`data/README.md`](data/README.md) for the columns.

The food images come from Food-pics Extended (Blechert et al., 2019) and are not redistributed.
`experiment/stimuli.csv` lists the 64 foods by their Food-pics image number, and
`experiment/prepare_stimuli.py` copies them into the task folders after you download the
database (see [`experiment/README.md`](experiment/README.md)). They are needed only to run the
tasks and to draw Figure 1.

## Perceptual re-analysis

`perceptual_reanalysis/fit_rase_xue2026.ipynb` fits RASE, Top2Diff and PE to Experiment 1 of
Xue, Shekhar and Rahnev (2026). Their data are not included; see
[`perceptual_reanalysis/README.md`](perceptual_reanalysis/README.md). The resulting table, used
by Figure 7, is in `results/perceptual/`.

---

## Citation

If you use this code or data, please cite the paper above.

## License

Code: [MIT](LICENSE).

## Contact

Bogeng Song, School of Psychological and Brain Sciences, Georgia Institute of Technology
(bsong91@gatech.edu).
