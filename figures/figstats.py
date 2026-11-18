"""
Statistics helpers for the manuscript figures: within-participant tests, multiple-comparison
correction, correlations compared across experiments, and significance brackets for bar plots.

Used by the figure notebooks in this folder.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps
from matplotlib.transforms import offset_copy


# ============================================================
# TESTS
# ============================================================

def holm(p):
    """Holm-Bonferroni adjusted p-values, in the input order."""
    p = np.asarray(p, float)
    order, adj, running = np.argsort(p), np.empty_like(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def rm_anova_oneway(Y):
    """
    One-way repeated-measures ANOVA. Y: participants x conditions; participants with any missing
    condition are dropped (complete cases).

    Returns F, df1, df2, p, the Greenhouse-Geisser epsilon with its corrected p, partial eta squared
    and n. With three conditions sphericity can fail, so report the GG-corrected p (it equals the
    uncorrected one when epsilon = 1).
    """
    Y = np.asarray(Y, float)
    Y = Y[np.all(np.isfinite(Y), axis=1)]
    n, k = Y.shape
    grand = Y.mean()
    ss_cond = n * ((Y.mean(axis=0) - grand) ** 2).sum()
    ss_subj = k * ((Y.mean(axis=1) - grand) ** 2).sum()
    ss_err = ((Y - grand) ** 2).sum() - ss_cond - ss_subj
    df1, df2 = k - 1, (k - 1) * (n - 1)
    F = (ss_cond / df1) / (ss_err / df2)
    S = np.cov(Y, rowvar=False)
    C = S - S.mean(axis=0) - S.mean(axis=1)[:, None] + S.mean()     # double-centred covariance
    eps = float(np.trace(C) ** 2 / ((k - 1) * np.sum(C ** 2)))
    eps = min(1.0, max(1.0 / (k - 1), eps))
    return {"F": float(F), "df1": df1, "df2": df2, "p": float(sps.f.sf(F, df1, df2)),
            "eps_gg": eps, "df1_gg": df1 * eps, "df2_gg": df2 * eps,
            "p_gg": float(sps.f.sf(F, df1 * eps, df2 * eps)),
            "eta_p2": float(ss_cond / (ss_cond + ss_err)), "n": n}


def paired_tests(Y, pairs, names):
    """
    Paired t-tests between columns of Y (participants x conditions) for each (i, j) in pairs, on
    the participants who have both. Holm-corrected across the pairs. Cohen's dz = mean difference /
    SD of the differences.
    """
    Y = np.asarray(Y, float)
    rows = []
    for i, j in pairs:
        ok = np.isfinite(Y[:, i]) & np.isfinite(Y[:, j])
        diff = Y[ok, i] - Y[ok, j]
        t, p = sps.ttest_rel(Y[ok, i], Y[ok, j])
        rows.append({"a": names[i], "b": names[j], "i": i, "j": j, "n": int(ok.sum()),
                     "mean_a": Y[ok, i].mean(), "mean_b": Y[ok, j].mean(), "diff": diff.mean(),
                     "t": float(t), "df": int(ok.sum()) - 1, "p": float(p),
                     "dz": float(diff.mean() / diff.std(ddof=1))})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p)
    return out


def one_sample(v, mu=0.0):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    t, p = sps.ttest_1samp(v, mu)
    return {"t": float(t), "df": len(v) - 1, "p": float(p), "d": float((v.mean() - mu) / v.std(ddof=1)),
            "mean": v.mean(), "sd": v.std(ddof=1), "n": len(v)}


def compare_correlations(r1, n1, r2, n2):
    """
    Two independent correlations (one per experiment).
    diff_*: Fisher z test of r1 = r2.  comb_*: fixed-effect combined r (Fisher z weighted by n - 3)
    with its 95% CI and p.
    """
    z1, z2 = np.arctanh(r1), np.arctanh(r2)
    w1, w2 = n1 - 3, n2 - 3
    zd = (z1 - z2) / np.sqrt(1 / w1 + 1 / w2)
    zc = (w1 * z1 + w2 * z2) / (w1 + w2)
    se = 1 / np.sqrt(w1 + w2)
    return {"diff_z": float(zd), "diff_p": float(2 * sps.norm.sf(abs(zd))),
            "comb_r": float(np.tanh(zc)), "comb_lo": float(np.tanh(zc - 1.96 * se)),
            "comb_hi": float(np.tanh(zc + 1.96 * se)), "comb_p": float(2 * sps.norm.sf(abs(zc / se)))}


def consistency_verdict(r1, p1, r2, p2, alpha=0.05):
    """Plain-language label for how a correlation behaves across the two experiments."""
    s1, s2 = p1 < alpha, p2 < alpha
    same = np.sign(r1) == np.sign(r2)
    if same and s1 and s2:
        return "Replicates"
    if same and (s1 or s2):
        return f"Same direction; significant in Exp {1 if s1 else 2} only"
    if not same and (s1 or s2):
        return "Opposite directions"
    return "Same direction, n.s. in both" if same else "n.s. in both"


# ============================================================
# DRAWING
# ============================================================

def star(p, ns="n.s."):
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ns


def bracket(ax, x1, x2, y, text, tick=0.03, lw=0.6, fontsize=6.5, color="#222222", pad=0.005,
            star_size=None):
    """A significance bracket from x1 to x2 at height y (data units), label centred above it.
    `tick` and `pad` are fractions of the y-axis span. Stars are drawn at `star_size`
    (default fontsize + 1.5), any other label ("n.s.") at `fontsize`."""
    span = np.diff(ax.get_ylim())[0]
    h = tick * span
    ax.plot([x1, x1, x2, x2], [y - h, y, y, y - h], color=color, lw=lw, clip_on=False, zorder=8)
    is_star = text.strip("*") == ""
    size = (star_size or fontsize + 1.5) if is_star else fontsize
    ax.text((x1 + x2) / 2, y + pad * span, text, ha="center", va="bottom", fontsize=size,
            color=color, clip_on=False, zorder=8, transform=_star_shift(ax, size) if is_star else ax.transData)


def mark(ax, x, y, text, star_size=10.0, fontsize=7.0, color="#222222", **kw):
    """A significance mark with no bracket (e.g. a test against 0) centred at (x, y), data units.
    Stars at `star_size`, any other label ("n.s.") at `fontsize`."""
    is_star = text.strip("*") == ""
    size = star_size if is_star else fontsize
    ax.text(x, y, text, ha="center", va="bottom", fontsize=size, color=color, clip_on=False, zorder=8,
            transform=_star_shift(ax, size) if is_star else ax.transData, **kw)


def _star_shift(ax, size):
    """Data coordinates moved down by half the font size: an asterisk sits in the top half of its
    line, so this puts the stars right above y (at any star size), level with "n.s." beside them."""
    return offset_copy(ax.transData, fig=ax.figure, y=-0.5 * size, units="points")


# ============================================================
# REPORTING
# ============================================================

def apa_p(p, label="p"):
    """'p < .001' or 'p = .012' (APA: no leading zero)."""
    return f"{label} < .001" if p < .001 else f"{label} = {p:.3f}".replace("0.", ".", 1)


def apa_t(t, df, p, d=None, d_name="d", holm=False):
    """'t(30) = 8.84, p < .001, dz = 1.59' -- with holm=True the p is labelled as Holm-corrected."""
    s = f"t({int(df)}) = {t:.2f}, {apa_p(p, 'p(Holm)' if holm else 'p')}"
    return s + (f", {d_name} = {d:.2f}" if d is not None else "")


def apa_anova(av, gg=True):
    """'F(2, 60) = 812.40, p < .001, GG eps = .74, partial eta^2 = .96' from rm_anova_oneway."""
    nz = lambda v: f"{v:.2f}".replace("0.", ".", 1)      # bounded by 1: no leading zero
    s = f"F({av['df1']}, {av['df2']}) = {av['F']:.2f}, "
    if gg:
        s += f"{apa_p(av['p_gg'], 'p(GG)')}, GG eps = {nz(av['eps_gg'])}, "
    else:
        s += f"{apa_p(av['p'])}, "
    return s + f"partial eta^2 = {nz(av['eta_p2'])}"


def stacked_brackets(ax, tests, y0, step, show_ns=True, inset=0.05, **kw):
    """
    Draw one bracket per row of `tests` (columns i, j, and p_holm or p). Short brackets go lowest;
    brackets that do not overlap share a level (e.g. 1-2 and 2-3), others go `step` higher.
    Each bracket is pulled in by `inset` at both ends so neighbours never touch.
    Returns the height of the highest bracket drawn (or y0 - step if none).
    """
    pcol = "p_holm" if "p_holm" in tests else "p"
    levels = []                                   # per level: list of (lo, hi) already drawn
    top = y0 - step
    for _, r in tests.assign(width=(tests.j - tests.i).abs()).sort_values("width").iterrows():
        label = star(r[pcol])
        if label == "n.s." and not show_ns:
            continue
        lo, hi = sorted((r.i, r.j))
        lo, hi = lo + inset, hi - inset
        k = 0
        while k < len(levels) and any(lo < b and a < hi for a, b in levels[k]):
            k += 1
        if k == len(levels):
            levels.append([])
        levels[k].append((lo, hi))
        y = y0 + k * step
        bracket(ax, lo, hi, y, label, **kw)
        top = max(top, y)
    return top
