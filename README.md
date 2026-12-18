# The computations underlying confidence in multi-alternative value-based decisions

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[System requirements](#system-requirements) · [Installation](#installation) · [Demo](#demo) · [Instructions for use](#instructions-for-use) · [Figures](#redrawing-the-figures)

Data, model code and figure code for

> Song, B., & Rahnev, D. *The computations underlying confidence in multi-alternative value-based decisions.* Manuscript submitted.

---

## Overview

Participants rated how much they wanted to eat each of 64 foods (three rounds), then made 600
choices among three foods and rated their confidence on a 4-point scale. In Experiment 1
(N = 31 analysed) participants rated their confidence that they had chosen the best
option for them. Experiment 2 (N = 41) asked about making the same choice again.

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

## System requirements

**Analysis.** The checks below used 64-bit Python 3.10.19 on Windows 11 (build
26300) with an Intel Core Ultra 9 275HX CPU. No GPU or special hardware is
required. Python 3.10 is the tested series. Other operating systems and Python
versions have not been verified here. Git is optional if you download the ZIP.

| Scope | Versions used in the checks |
| --- | --- |
| Isolated demo | NumPy 2.2.6, SciPy 1.15.3, pandas 2.3.3 |
| Analysis and figure code | NumPy 2.2.6, SciPy 1.15.2, pandas 2.2.3, Matplotlib 3.8.4, statsmodels 0.14.2, Pingouin 0.5.4, python-docx 1.2.0 |
| Model fitting | PyBADS 1.0.6, gpyreg 1.0.2 |
| Notebook tools in the analysis environment | IPython 8.39.0, ipykernel 6.31.0, JupyterLab 4.5.6, Notebook 7.5.5 |
| Supporting packages | Pillow 12.0.0 for images, threadpoolctl 3.6.0 for optional thread limits |

[requirements.txt](requirements.txt) lists installation dependencies and minimum
versions. Pip resolves dependencies automatically and can select newer versions.
The notebook code was checked in Python with a noninteractive plotting backend.
The notebook tool versions describe the installed environment.

**Optional experiments.** Reproducing the analysis uses the included CSV files.
Running the original browser tasks separately requires Food-pics images, a modern
browser, PHP to save sessions and internet access for the linked libraries.
Both task pages reference jsPsych 7.3.4, Papa Parse 5.4.1 and jsPsych plugins
preload 1.1.3, fullscreen 1.2.1, instructions 1.1.4, virtual-chinrest 2.0.3,
html-keyboard-response 1.1.3, html-button-response 1.1.3 and html-slider-response
1.1.3. Browser and PHP versions used during collection are unverified.
See [experiment/README.md](experiment/README.md) for the stimulus and task setup.

## Installation

Download and extract the repository ZIP, or clone it with Git. Use a short path,
such as `C:\research`, and run the commands below from the repository root.

~~~powershell
git clone https://github.com/bogeng-song/Value_Based_Decision_Confidence.git
cd Value_Based_Decision_Confidence
~~~

Create an isolated environment in Windows PowerShell. Commands below use its
Python executable directly, so activation is optional. If you have no `py`
launcher, use the path to your Python 3.10 executable in the first command.

~~~powershell
py -3.10 -m venv .venv
~~~

Choose one installation route.

- **Small demo only** (also sufficient for the rating stage)

  ~~~powershell
  .\.venv\Scripts\python.exe -m pip install numpy==2.2.6 scipy==1.15.3 pandas==2.3.3
  ~~~

- **Full analysis**, including the demo, model fitting and notebooks

  ~~~powershell
  .\.venv\Scripts\python.exe -m pip install -r requirements.txt
  ~~~

Check package compatibility with `.\.venv\Scripts\python.exe -m pip check`.
For the remaining instructions, use `.\.venv\Scripts\python.exe` wherever a
command begins with `python` if your environment is not activated.

**Installation time.** Allow approximately 1–3 minutes for the demo on a
desktop with Python installed, prebuilt wheels and a fast connection. Creating
the environment took about 15 seconds and installing the demo dependencies from
local wheels took 54 seconds on the test machine. For the full environment,
allow an estimated 5–15 minutes. This is a planning estimate. Package downloads
and local disk speed can substantially change the time.

## Demo

Use the real, de-identified Experiment 1 participant `sub02` in the included
[ratings](data/experiment1/ratings.csv) and [choices](data/experiment1/choices.csv)
tables. No external downloads or raw sessions are needed after installation.

~~~powershell
.\.venv\Scripts\python.exe scripts/demo.py
~~~

The demo fits the rating-noise parameter, applies the choice RT filter and
recomputes the RASE negative log likelihood and BIC using the released decision
noise, weight and confidence criteria. It checks these values against the
saved fit tables in `results/experiment1/`. It writes no data or result files.

**Expected console output**

~~~text
Experiment 1 | sub02
192 ratings | 592/600 choices retained
Rating alpha = 0.005855
RASE w = 0.975 | negative log likelihood = 905.3912 | BIC = 1836.3165
PASS | Recomputed values agree with the released fits.
~~~

**Expected runtime.** About 5–15 seconds on a desktop CPU, including Python
startup. A first run in the isolated environment took 13.5 seconds. Three runs
in the existing analysis environment took 3.3–5.0 seconds. If the check fails,
verify that the input tables, saved fits and settings come from the same release.

## Instructions for use

### Analyse the supplied data

The demo checks one participant at a fixed set of model parameters. For a
quick analysis of a full cohort, run the following in a **working copy**.
It replaces `results/experiment1/participants.csv`.

~~~powershell
.\.venv\Scripts\python.exe scripts/fit_rating_stage.py --experiment exp1
~~~

Expect 47 participants and 31 analysed, with 6, 8 and 2 excluded at successive
stages. The test run took about 6 seconds. Replace `exp1` with `exp2` for
56 participants and 41 analysed. For all stages, see [Refitting the models](#refitting-the-models).

### Analyse a new dataset with the same task design

1. Make a separate working copy. Preserve the released data, results and any
   previous analysis outputs elsewhere. Start with empty `results/experiment1/`
   and `results/experiment2/` directories to avoid reusing old fits.
2. Prepare `ratings.csv` and `choices.csv` as described in [data/README.md](data/README.md).
   Place them in `data/experiment1/` for a horizontal layout or `data/experiment2/`
   for a triangular layout. Use the same participant identifiers in both tables.
   Each participant in this design rates 64 items three times, then completes
   600 choices with confidence from 1 to 4. Use milliseconds for response times.
3. If starting from original-format jsPsych logs for both experiments, the
   command below creates both sets of tables, replacing any existing CSVs.
   Keep raw files outside the public repository. Verify one uniquely matched
   choice and confidence row per trial before conversion.

   ~~~powershell
   .\.venv\Scripts\python.exe scripts/preprocess_raw_data.py --exp1 PATH_TO_EXP1_LOGS --exp2 PATH_TO_EXP2_LOGS
   ~~~

4. Check the screen layout, RT window and exclusion rules in `valconf/config.py`.
   Run steps 1–5 below in order, appending `--experiment exp1` or `--experiment exp2`
   to each command for one dataset. Review the participant table before fitting.
   The manuscript notebooks expect both study datasets and the perceptual results.
   Adapt them before using them for a different design.

### Reproducing the reported analyses

For a quick check of the released analyses, keep the supplied `results/` tables.
Follow [Redrawing the figures](#redrawing-the-figures) for the main and
supplementary panels. The individual notebooks contain the statistical tests.
For a new fit, use a separate copy with empty value-task result directories.
Keep the perceptual table for Figure 7, or regenerate it as described below.

| Quantity | Where to check it |
| --- | --- |
| Exclusions and rating variability | Step 1, `participants.csv` and Figure 2 notebook |
| Choice, response time, confidence by rank and Phi | Figure 3–4 notebook, including `table_fig3_stats.csv` |
| Confidence slopes, Bayes factors, group-curve RMSE and regression coefficients | Figure 5 notebook and the CSVs in `figures/output/` |
| Model comparisons | `confidence_fits.csv` and Figure 6. Subtract the minimum BIC per participant, then average within each experiment. |
| Perceptual comparison and fitted weights | Figure 7 notebook and [perceptual re-analysis](#perceptual-re-analysis) |
| Recovery and individual differences | Step 5, `FigureS_recovery.ipynb` and `FigureS_w_vs_slope.ipynb` |

**Reference results from the supplied fits.** The RASE mean difference from
each participant's minimum BIC is 2.11 in Experiment 1 and 9.71 in Experiment 2.
RASE has the lowest BIC for 20/31 and 22/41 participants. Top2Diff has the
lowest BIC for 15/15 in the perceptual table. The standalone Figure 5 and 6
notebooks at commit `b239852` also print differences from the lowest group
mean. For the reported comparison use the participant-level calculation above.

**Version details.** The supplied predictions use 20,000 draws per trial for
evidence models and 1,000 for probability models. The submitted Figure 5 RASE
slope tests used 1,000 prediction draws. To check those tests, set
the `n_sim` entry of `PREDICTION` to 1,000 in `valconf/config.py` in a separate copy, keep
the prediction seed at 0 and rerun step 4 and the Figure 5 notebook. This
setting is separate from the 10,000 fitting draws.

The released probability models approximate the two inner integrals with
normal CDFs evaluated using the noise at each observed sample. Reproducing
this release therefore checks that approximation. The bounded, value-dependent
integral in the manuscript requires a separate calculation.

---

## Redrawing the figures

The following PowerShell commands regenerate Figures 2–7 and S1–S3 from the
supplied tables in the full analysis environment. No food images, participant
logs or external perceptual data are needed for these nine figures.

~~~powershell
$env:MPLBACKEND = "Agg"
.\.venv\Scripts\python.exe -m IPython -c "%run figures/Manuscript_Figures_2_to_7.ipynb"
~~~

Expect 9 PDFs and 9 PNGs in `figures/output/manuscript/`. This took about
52 seconds in the tested analysis environment. Existing exports with the
same names are replaced. For interactive use, start a new terminal and run
`.\.venv\Scripts\python.exe -m jupyterlab` from the repository root.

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

Run the individual panel and analysis notebooks below with `figures/` as the
working directory. Run the combined notebook first, or create `figures/output/`
before starting, as some notebooks write CSVs before saving the first figure.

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

The individual analysis notebooks print statistics for their figures. Several
also export CSV tables to `figures/output/`. Every figure cell begins with a
settings block (sizes, labels, axis limits, text sizes).

---

## Refitting the models

**Use a separate copy for a fresh fit.** The scripts write to `results/`.
Steps 2, 3 and 5 reuse saved work and can finish without fitting any new models
when the supplied tables are present. Step 2 with `--refit` can replace the
entire decision table even when a subset is requested. For a new run, copy
`data/`, `valconf/`, `scripts/` and `requirements.txt` to an empty working
directory and run the commands there. No old result tables are needed.
Run steps 1–5 in order. The table gives approximate runtimes.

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

For the Experiment 1 wording, the saved confidence screens used “How confident
are you that this was the best option for you?” The public task script and
Figure 1 notebook use different wording. Treat the posted task as an example
implementation while its version history is checked.

The food images come from Food-pics Extended (Blechert et al., 2019) and are not redistributed.
`experiment/stimuli.csv` lists the 64 foods by their Food-pics image number, and
`experiment/prepare_stimuli.py` copies them into the task folders after you download the
database (see [`experiment/README.md`](experiment/README.md)). They are needed only to run the
tasks and to draw Figure 1.

## Perceptual re-analysis

`perceptual_reanalysis/fit_rase_xue2026.ipynb` fits RASE, Top2Diff and PE to Experiment 1 of
Xue, Shekhar and Rahnev (2026). For the original data, see the [Xue et al. archive](https://osf.io/sr9j4/) and
[`perceptual_reanalysis/README.md`](perceptual_reanalysis/README.md). The resulting table, used
by Figure 7, is in `results/perceptual/`. For a full refit, include the
additional Top2Diff and RASE runs for participant 15 in the final section
of the notebook. The final cell writes `results/perceptual/model_comparison.csv`.

---

## Citation

If you use this code or data, please cite the paper above.

## License

Code: [MIT](LICENSE).

## Contact

Bogeng Song, School of Psychological and Brain Sciences, Georgia Institute of Technology
(bsong91@gatech.edu).
