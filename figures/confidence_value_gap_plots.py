"""House-style figures for the human confidence value/gap regressions.

The functions accept the tidy tables written by the companion analysis notebook.
They do not refit models or alter the shared ``figstyle`` module. Returned figures
remain open for notebook display; exported single-panel figures are closed after
saving. Confidence remains on its original 1--4 scale for every figure.
"""

from __future__ import annotations

import re
import textwrap

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

import figstats as S
import figstyle as F


# --------------------------- editable figure settings -----------------------
LABEL_SIZE = 8.0
TICK_SIZE = 7.0
TEXT_SIZE = 7.0
TITLE_SIZE = 8.0
STAR_SIZE = 11.0
PANEL_SIZE_MM = (70.0, 60.0)
BAR_WIDTH = 0.58
DOT_SIZE = 6.0
DOT_WIDTH = 0.17
DOT_ALPHA = 0.65
SHOW_NS = True

FOREST_LABEL_SIZE = 7.5
FOREST_TICK_SIZE = 7.0
FOREST_TITLE_SIZE = 7.5
FOREST_ROW_MM = 3.4
FOREST_BASE_HEIGHT_MM = 42.0
FOREST_COLUMN_MM = 48.0
FOREST_POINT_SIZE = 8.0
FOREST_CI_LINEWIDTH = 0.7

PREDICTOR_ORDER = ("absolute", "relative")
EXPERIMENT_ORDER = ("exp1", "exp2")
COHORT_ORDER = ("exp1", "exp2", "pooled")
COHORT_LABEL = {
    "exp1": "Experiment 1",
    "exp2": "Experiment 2",
    "pooled": "Both experiments",
}
FILE_PREFIX = "fig_conf_value_gap"
# ---------------------------------------------------------------------------


def _style(forest=False):
    if forest:
        F.text_sizes(FOREST_LABEL_SIZE, FOREST_TICK_SIZE, FOREST_TICK_SIZE,
                     FOREST_TICK_SIZE, title=FOREST_TITLE_SIZE)
    else:
        F.text_sizes(LABEL_SIZE, TICK_SIZE, TICK_SIZE, TEXT_SIZE,
                     title=TITLE_SIZE)


def _wrap(value, width=22):
    """Wrap long human-readable labels while respecting explicit line breaks."""
    return "\n".join(textwrap.fill(line, width=width, break_long_words=False,
                                   break_on_hyphens=False)
                     for line in str(value).splitlines())


def _model_order(models):
    return list(models)


def _label(models, regression, predictor):
    key = "absolute_label" if predictor == "absolute" else "relative_label"
    return models[regression].get(key, predictor.title())


def _coefficient_label(scale):
    if scale == "z":
        return "Confidence coefficient\n(per predictor SD)"
    if scale == "per10":
        return "Confidence coefficient\n(per 10 rating points)"
    raise ValueError("scale must be 'z' or 'per10'")


def _cohort_color(cohort):
    return F.EXP_COLOR.get(cohort, F.INK)


def _finite(values):
    a = np.asarray(values, dtype=float).ravel()
    return a[np.isfinite(a)]


def _row(table, **conditions):
    if table is None or table.empty:
        return None
    keep = np.ones(len(table), dtype=bool)
    for key, value in conditions.items():
        if key not in table:
            return None
        keep &= table[key].eq(value).to_numpy()
    result = table.loc[keep]
    if len(result) > 1:
        raise ValueError(f"Non-unique summary row for {conditions}")
    return None if result.empty else result.iloc[0]


def _significance(p):
    if not np.isfinite(p):
        return "n/a"
    return S.star(p)


def _summary_limits(values):
    """Reserve separate rows for tests against zero and the paired contrast."""
    v = _finite(values)
    low = min(0.0, float(v.min())) if len(v) else 0.0
    high = max(0.0, float(v.max())) if len(v) else 1.0
    span = max(high - low, 0.08)
    return {
        "ylim": (low - 0.07 * span, high + 0.40 * span),
        "star_y": high + 0.075 * span,
        "bracket_y": high + 0.235 * span,
    }


def _format_bar_axis(ax, models, regression, cohort, scale, limits):
    ax.set_ylim(*limits["ylim"])
    ax.set_xlim(-0.52, 1.52)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([_wrap(_label(models, regression, p), width=21)
                        for p in PREDICTOR_ORDER])
    ax.set_ylabel(_coefficient_label(scale))
    ax.set_title(COHORT_LABEL.get(cohort, cohort) + "\n" +
                 _wrap(models[regression].get("label", regression), width=32), pad=4)
    ax.axhline(0, color=F.CHANCE_COLOR, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    F.tidy(ax)


def _mark_zero(ax, position, p, limits):
    label = _significance(p)
    if label != "n.s." or SHOW_NS:
        S.mark(ax, position, limits["star_y"], label, star_size=STAR_SIZE,
               fontsize=TEXT_SIZE, color=F.INK)


def _mark_contrast(ax, contrast, limits, p_column="p_holm"):
    if contrast is None:
        return
    label = _significance(float(contrast[p_column]))
    if label != "n.s." or SHOW_NS:
        S.bracket(ax, 0.03, 0.97, limits["bracket_y"], label,
                  fontsize=TEXT_SIZE, star_size=STAR_SIZE, tick=0.025,
                  pad=0.015, color=F.INK)


def _ols_panel(ax, coefs, group, contrasts, models, experiment, regression,
               scale, limits, p_column="p_holm", *, show_bars=True, marker=None):
    _format_bar_axis(ax, models, regression, experiment, scale, limits)
    color = _cohort_color(experiment)
    for position, predictor in enumerate(PREDICTOR_ORDER):
        summary = _row(group, exp=experiment, regression=regression,
                       scale=scale, predictor=predictor)
        if summary is None:
            continue
        data = coefs.loc[(coefs.exp == experiment) &
                         (coefs.regression == regression) &
                         (coefs.scale == scale) &
                         (coefs.predictor == predictor), "beta"].to_numpy(float)
        if show_bars:
            ax.bar(position, float(summary.mean_beta), width=BAR_WIDTH,
                   facecolor=color, edgecolor="none", zorder=2)
        error = float(summary["sem"])
        if np.isfinite(error) or not show_bars:
            mean_style = {"fmt": "none"} if show_bars else {
                "fmt": "o", "color": color, "markersize": 4.2,
                "markeredgecolor": "white", "markeredgewidth": 0.6,
            }
            ax.errorbar(position, float(summary.mean_beta),
                        yerr=error if np.isfinite(error) else None, ecolor=F.INK,
                        elinewidth=0.8, capsize=1.8, capthick=0.8, zorder=6, **mean_style)
        F.subject_dots(ax, position, data, seed=position, width=DOT_WIDTH,
                       marker=marker if marker is not None else F.EXP_STYLE[experiment]["marker"],
                       side="right" if show_bars else "both", size=DOT_SIZE, alpha=DOT_ALPHA)
        _mark_zero(ax, position, float(summary[p_column]), limits)
    if scale == "z":
        _mark_contrast(ax, _row(contrasts, exp=experiment,
                               regression=regression, scale=scale), limits, p_column)


def plot_ols_coefficients(coefs, group, contrasts, models, scale="z",
                          save_panels=True):
    """Mean participant OLS slopes, SEM, dots, and corrected group tests.

    Stars above individual bars test each coefficient against zero. In the
    standardized-predictor figure only, a bracket tests absolute minus relative
    coefficients using the supplied paired participant-level comparison.
    """
    _style()
    selected = coefs.loc[(coefs.scale == scale) &
                         coefs.predictor.isin(PREDICTOR_ORDER)]
    experiments = [e for e in EXPERIMENT_ORDER if e in selected.exp.unique()]
    regressions = _model_order(models)
    if not experiments or not regressions:
        raise ValueError("No OLS coefficients available for the requested figure")
    selected_group = group.loc[(group.scale == scale) &
                               group.predictor.isin(PREDICTOR_ORDER)]
    limits = _summary_limits(np.concatenate([
        selected.beta.to_numpy(float),
        (selected_group.mean_beta + selected_group["sem"]).to_numpy(float),
        (selected_group.mean_beta - selected_group["sem"]).to_numpy(float),
    ]))
    fig, axes = plt.subplots(len(experiments), len(regressions), squeeze=False,
                             figsize=(len(regressions) * PANEL_SIZE_MM[0] * F.MM,
                                      len(experiments) * PANEL_SIZE_MM[1] * F.MM))
    for row, experiment in enumerate(experiments):
        for col, regression in enumerate(regressions):
            _ols_panel(axes[row, col], coefs, group, contrasts, models,
                       experiment, regression, scale, limits)
    fig.tight_layout(h_pad=2.0, w_pad=2.0)
    F.save(fig, f"{FILE_PREFIX}_ols_{scale}")
    if save_panels:
        for experiment in experiments:
            for regression in regressions:
                panel, ax = plt.subplots(figsize=tuple(v * F.MM for v in PANEL_SIZE_MM))
                _ols_panel(ax, coefs, group, contrasts, models, experiment,
                           regression, scale, limits)
                panel.tight_layout()
                F.save(panel, f"{FILE_PREFIX}_ols_{scale}_{experiment}_{regression}")
                plt.close(panel)
    return fig


def _mixed_panel(ax, coefs, contrasts, models, cohort, regression, limits):
    _format_bar_axis(ax, models, regression, cohort, "z", limits)
    color = _cohort_color(cohort)
    subset = coefs.loc[(coefs.cohort == cohort) &
                       (coefs.regression == regression)]
    converged = (not subset.empty and subset.converged.fillna(False).astype(bool).all())
    available = False
    for position, predictor in enumerate(PREDICTOR_ORDER):
        row = _row(coefs, cohort=cohort, regression=regression, predictor=predictor)
        if row is None or not np.isfinite(float(row.beta)):
            continue
        available = True
        beta = float(row.beta)
        ax.bar(position, beta, width=BAR_WIDTH, facecolor=color,
               edgecolor="none", zorder=2)
        ci = np.asarray([row.ci_low, row.ci_high], dtype=float)
        if np.isfinite(ci).all():
            ax.errorbar(position, beta,
                        yerr=np.maximum(0, [[beta - ci[0]], [ci[1] - beta]]),
                        fmt="none", ecolor=F.INK, elinewidth=0.8,
                        capsize=1.8, capthick=0.8, zorder=6)
        if converged:
            _mark_zero(ax, position, float(row.p_holm), limits)
    if not available:
        ax.text(0.5, 0.5, "Fit unavailable", transform=ax.transAxes,
                ha="center", va="center", color=F.MUTED, fontsize=TEXT_SIZE)
    elif not converged:
        ax.text(0.5, 0.89, "Convergence not established", transform=ax.transAxes,
                ha="center", va="center", color=F.MUTED, fontsize=TEXT_SIZE)
    else:
        _mark_contrast(ax, _row(contrasts, cohort=cohort,
                               regression=regression), limits)


def plot_mixed_coefficients(coefs, contrasts, models, save_panels=True):
    """Mixed-model fixed slopes with 95% CIs; no participant dots.

    Stars test fixed coefficients against zero. Brackets use the covariance-aware
    fixed-effect contrast supplied by the analysis. Nonconverged fits do not
    receive inferential significance marks.
    """
    _style()
    coefs = coefs.loc[coefs.predictor.isin(PREDICTOR_ORDER)].copy()
    cohorts = [c for c in COHORT_ORDER if c in coefs.cohort.unique()]
    regressions = _model_order(models)
    if not cohorts or not regressions:
        raise ValueError("No mixed-model coefficients available")
    limits = _summary_limits(np.concatenate([
        coefs.beta.to_numpy(float), coefs.ci_low.to_numpy(float),
        coefs.ci_high.to_numpy(float)]))
    fig, axes = plt.subplots(len(cohorts), len(regressions), squeeze=False,
                             figsize=(len(regressions) * PANEL_SIZE_MM[0] * F.MM,
                                      len(cohorts) * PANEL_SIZE_MM[1] * F.MM))
    for row, cohort in enumerate(cohorts):
        for col, regression in enumerate(regressions):
            _mixed_panel(axes[row, col], coefs, contrasts, models,
                         cohort, regression, limits)
    fig.tight_layout(h_pad=2.0, w_pad=2.0)
    F.save(fig, f"{FILE_PREFIX}_mixed")
    if save_panels:
        for cohort in cohorts:
            for regression in regressions:
                panel, ax = plt.subplots(figsize=tuple(v * F.MM for v in PANEL_SIZE_MM))
                _mixed_panel(ax, coefs, contrasts, models, cohort, regression, limits)
                panel.tight_layout()
                F.save(panel, f"{FILE_PREFIX}_mixed_{cohort}_{regression}")
                plt.close(panel)
    return fig


def _subject_key(value):
    parts = re.split(r"(\d+)", str(value))
    return tuple((0, int(p)) if p.isdigit() else (1, p.lower()) for p in parts)


def _forest_subjects(table):
    people = table[["sub_uid", "sub_id"]].drop_duplicates("sub_uid")
    order = sorted(range(len(people)), key=lambda i: _subject_key(people.iloc[i].sub_id))
    return people.iloc[order].reset_index(drop=True)


def _forest_figure(people, models, title, xlabel, note):
    columns = [(regression, predictor) for regression in _model_order(models)
               for predictor in PREDICTOR_ORDER]
    height = (FOREST_BASE_HEIGHT_MM + FOREST_ROW_MM * len(people)) * F.MM
    width = max(1, len(columns)) * FOREST_COLUMN_MM * F.MM
    fig, axes = plt.subplots(1, len(columns), figsize=(width, height),
                             sharey=True, squeeze=False)
    axes = axes.ravel()
    yy = np.arange(len(people))
    for i, (ax, (regression, predictor)) in enumerate(zip(axes, columns)):
        ax.axvline(0, color=F.CHANCE_COLOR, lw=0.7, ls=(0, (3, 2)), zorder=1)
        ax.set_title(_wrap(models[regression].get("label", regression), width=25) +
                     "\n" + _wrap(_label(models, regression, predictor), width=23), pad=5)
        ax.set_yticks(yy)
        if i == 0:
            ax.set_yticklabels(people.sub_id.astype(str))
            ax.set_ylabel("Participant")
        else:
            ax.tick_params(axis="y", labelleft=False)
        ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_ylim(len(people) - 0.45, -0.55)
        F.tidy(ax)
    fig.suptitle(title, fontsize=FOREST_LABEL_SIZE + 0.5, y=0.99)
    fig.supxlabel(xlabel, fontsize=FOREST_LABEL_SIZE, y=0.045 if note else 0.025)
    if note:
        fig.text(0.5, 0.012, note, ha="center", va="bottom",
                 fontsize=FOREST_TICK_SIZE - 0.5, color=F.MUTED)
    fig.tight_layout(rect=(0, 0.075 if note else 0.045, 1, 0.96), w_pad=1.2)
    return fig, axes, columns, yy


def plot_individual_ols(coefs, models, scale="z"):
    """Participant OLS coefficients and 95% CIs, one four-column figure per experiment."""
    _style(forest=True)
    figures = {}
    for experiment in EXPERIMENT_ORDER:
        data = coefs.loc[(coefs.exp == experiment) & (coefs.scale == scale) &
                         coefs.predictor.isin(PREDICTOR_ORDER)].copy()
        if data.empty:
            continue
        people = _forest_subjects(data)
        xlabel = _coefficient_label(scale).replace("\n", " ")
        fig, axes, columns, yy = _forest_figure(
            people, models, COHORT_LABEL[experiment] + " - individual OLS coefficients",
            xlabel, "Points: participant estimates; horizontal lines: 95% confidence intervals.")
        color = _cohort_color(experiment)
        for ax, (regression, predictor) in zip(axes, columns):
            rows = data.loc[(data.regression == regression) &
                            (data.predictor == predictor)].set_index("sub_uid")
            if not rows.index.is_unique:
                raise ValueError("Duplicate OLS coefficient for one participant")
            rows = rows.reindex(people.sub_uid)
            beta = rows.beta.to_numpy(float)
            lo, hi = rows.ci_low.to_numpy(float), rows.ci_high.to_numpy(float)
            good_ci = np.isfinite(beta) & np.isfinite(lo) & np.isfinite(hi)
            ax.hlines(yy[good_ci], lo[good_ci], hi[good_ci], color=color,
                      lw=FOREST_CI_LINEWIDTH, alpha=0.65, zorder=2)
            good = np.isfinite(beta)
            ax.scatter(beta[good], yy[good], s=FOREST_POINT_SIZE, color=color,
                       marker=F.EXP_STYLE[experiment]["marker"], zorder=3)
        limits = _finite(data[["beta", "ci_low", "ci_high"]].to_numpy())
        if len(limits):
            lo, hi = min(0.0, limits.min()), max(0.0, limits.max())
            pad = 0.055 * max(hi - lo, 0.08)
            for ax in axes:
                ax.set_xlim(lo - pad, hi + pad)
        F.save(fig, f"{FILE_PREFIX}_individual_ols_{scale}_{experiment}")
        figures[experiment] = fig
    return figures


def plot_individual_mixed(subjects, models, cohort="pooled"):
    """Conditional participant slopes (fixed + shrunken random effects), without CIs.

    The point estimates are not independent OLS fits. Dashed colored vertical
    lines show the corresponding fixed slope; the gray reference marks zero.
    """
    _style(forest=True)
    figures = {}
    selected = subjects.loc[(subjects.cohort == cohort) &
                            subjects.predictor.isin(PREDICTOR_ORDER)].copy()
    for experiment in EXPERIMENT_ORDER:
        data = selected.loc[selected.exp == experiment].copy()
        if data.empty:
            continue
        people = _forest_subjects(data)
        fig, axes, columns, yy = _forest_figure(
            people, models,
            COHORT_LABEL[experiment] + " - mixed-model participant coefficients (" +
            COHORT_LABEL.get(cohort, cohort).lower() + " fit)",
            _coefficient_label("z").replace("\n", " "),
            "Conditional coefficients (fixed + shrunken random slopes); dashed lines: fixed effects.")
        color = _cohort_color(experiment)
        for ax, (regression, predictor) in zip(axes, columns):
            rows = data.loc[(data.regression == regression) &
                            (data.predictor == predictor)].set_index("sub_uid")
            if not rows.index.is_unique:
                raise ValueError("Duplicate mixed coefficient for one participant")
            rows = rows.reindex(people.sub_uid)
            beta = rows.beta.to_numpy(float)
            good = np.isfinite(beta)
            ax.scatter(beta[good], yy[good], s=FOREST_POINT_SIZE, color=color,
                       marker=F.EXP_STYLE[experiment]["marker"], zorder=3)
            fixed = _finite(rows.fixed_effect.to_numpy(float))
            if len(fixed):
                if not np.allclose(fixed, fixed[0], rtol=1e-8, atol=1e-10):
                    raise ValueError("Fixed coefficient varies within one cohort/predictor")
                ax.axvline(fixed[0], color=color, lw=0.9, ls=F.DASH, zorder=2)
        limits = _finite(data[["beta", "fixed_effect"]].to_numpy())
        if len(limits):
            lo, hi = min(0.0, limits.min()), max(0.0, limits.max())
            pad = 0.055 * max(hi - lo, 0.08)
            for ax in axes:
                ax.set_xlim(lo - pad, hi + pad)
        F.save(fig, f"{FILE_PREFIX}_individual_mixed_{cohort}_{experiment}")
        figures[experiment] = fig
    return figures


# Separate title-free panels for manuscript assembly.
def plot_ols_separate(coefs, group, contrasts, models, scale="z", p_column="p_holm",
                      *, ylabel=None, show_bars=True, marker=None):
    """Export a title-free coefficient panel per experiment and specification."""
    _style()
    selected = coefs[(coefs.scale == scale) & coefs.regression.isin(models)]
    limits = _summary_limits(selected.beta.to_numpy())
    figures = {}
    for exp in EXPERIMENT_ORDER:
        for regression in models:
            fig, ax = plt.subplots(figsize=tuple(v * F.MM for v in PANEL_SIZE_MM))
            _ols_panel(ax, coefs, group, contrasts, models, exp, regression, scale, limits,
                       p_column, show_bars=show_bars, marker=marker)
            if ylabel is not None:
                ax.set_ylabel(ylabel)
            ax.set_title("")
            fig.tight_layout()
            stem = f"{FILE_PREFIX}_ols_{scale}_{exp}_{regression}_notitle"
            F.save(fig, stem)
            figures[stem] = fig
    return figures


def plot_mixed_separate(coefs, contrasts, models):
    _style()
    selected = coefs[coefs.regression.isin(models)]
    limits = _summary_limits(selected[["beta", "ci_low", "ci_high"]].to_numpy())
    figures = {}
    for cohort in COHORT_ORDER:
        for regression in models:
            fig, ax = plt.subplots(figsize=tuple(v * F.MM for v in PANEL_SIZE_MM))
            _mixed_panel(ax, coefs, contrasts, models, cohort, regression, limits)
            ax.set_title("")
            fig.tight_layout()
            stem = f"{FILE_PREFIX}_mixed_{cohort}_{regression}_notitle"
            F.save(fig, stem)
            figures[stem] = fig
    return figures


def plot_individual_separate(table, models, *, scale="z", cohort=None):
    """One coefficient forest per figure; conditional mixed estimates have no OLS CIs."""
    _style(forest=True)
    is_mixed = cohort is not None
    selected = table[table.cohort == cohort] if is_mixed else table[table.scale == scale]
    selected = selected[selected.regression.isin(models) & selected.predictor.isin(PREDICTOR_ORDER)]
    limits = _finite(selected[["beta"] if is_mixed else ["beta", "ci_low", "ci_high"]].to_numpy())
    lo, hi = min(0., limits.min()), max(0., limits.max())
    pad = .06 * max(hi - lo, .08)
    figures = {}
    for exp in EXPERIMENT_ORDER:
        for regression in models:
            for predictor in PREDICTOR_ORDER:
                data = selected[(selected.exp == exp) & (selected.regression == regression) &
                                (selected.predictor == predictor)].copy()
                people = _forest_subjects(data)
                rows = data.set_index("sub_uid").reindex(people.sub_uid)
                yy = np.arange(len(people))
                fig, ax = plt.subplots(figsize=(70 * F.MM,
                    (24 + FOREST_ROW_MM * len(people)) * F.MM))
                color = _cohort_color(exp)
                ax.axvline(0, color=F.MUTED, lw=.7, ls=(0, (3, 2)))
                if is_mixed:
                    ax.axvline(rows.fixed_effect.iloc[0], color=color, ls=F.DASH, lw=.9)
                else:
                    ax.hlines(yy, rows.ci_low, rows.ci_high, color=color,
                              alpha=.65, lw=FOREST_CI_LINEWIDTH)
                ax.scatter(rows.beta, yy, s=FOREST_POINT_SIZE, color=color,
                           marker=F.EXP_STYLE[exp]["marker"], zorder=3)
                ax.set_yticks(yy); ax.set_yticklabels(people.sub_id)
                ax.tick_params(axis="y", length=0)
                ax.set_ylim(len(people) - .45, -.55)
                ax.set_xlim(lo - pad, hi + pad)
                ax.set_ylabel("Participant")
                ax.set_xlabel(_wrap(_label(models, regression, predictor).replace("\n", " "), 26) +
                              " coefficient\n(per predictor SD)")
                F.tidy(ax);fig.tight_layout()
                kind = f"mixed_{cohort}" if is_mixed else f"ols_{scale}"
                stem = f"{FILE_PREFIX}_individual_{kind}_{exp}_{regression}_{predictor}_notitle"
                F.save(fig, stem);figures[stem] = fig
    return figures
