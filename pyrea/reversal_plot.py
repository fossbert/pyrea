"""Figures for the inversion of a module of regulators (after Alvarez et al., Nat Genet 2018, Figs 2 and 5; Mundi et al., Cancer Discov 2023, Fig. 2).

All functions draw into one Axes (``ax=``; created if missing) and return it; statistics are put in by the ``add_*`` functions, so that a panel stays clean.
Colours: red = activated regulators of the module, blue = inactivated; the regulators of a signature run from the most **inactivated** (left) to the most **activated** (right),
so that an inversion shows as the red bars on the left and the blue ones on the right.
"""

from __future__ import annotations

from typing import Optional, Sequence

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from .figstyle import FONT, small, panel_size, PANEL_W, MAX_H
from .reversal import Module, module_reversal

__all__ = ["plot_reversal", "add_reversal_stats", "plot_reversal_stack", "plot_reversal_summary", "plot_fidelity", "plot_regulator_targets"]

UP_COLOR = "#AC3220"        # activated regulators (red)
DOWN_COLOR = "#2F6690"      # inactivated regulators (blue)


def _fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "p = n/a"
    return "p < 1e-300" if p < 1e-300 else (f"p = {p:.1e}".replace("e-0", "e-").replace("e+0", "e+") if p < 0.01 else f"p = {p:.2f}")


def _ranked(signature: pd.Series) -> tuple:
    """Regulators ordered from the most inactivated to the most activated: (names, values)."""
    s = signature.dropna().astype(float).sort_values()
    return s.index.astype(str), s.to_numpy()


def _positions(names: pd.Index, regs: Sequence[str]) -> np.ndarray:
    pos = pd.Series(np.arange(len(names)), index=names)
    return pos.reindex([g for g in regs if g in pos.index]).dropna().to_numpy().astype(int)


def _running_sum(values: np.ndarray, hits: np.ndarray, weight: float = 1.0) -> np.ndarray:
    """Weighted KS running sum along the regulators of the signature (ordered from the most inactivated to the most activated)."""
    n = len(values)
    inc = np.full(n, -1.0 / max(n - len(hits), 1))
    w = np.abs(values[hits]) ** weight
    inc[hits] = w / w.sum() if w.sum() > 0 else 1.0 / len(hits)
    return np.cumsum(inc)


@small
def plot_reversal(signature: pd.Series, module: Module, ax=None, curves: bool = True, gradient: bool = True, title: Optional[str] = None,
                  label_regulators: Optional[Sequence[str]] = None, up_color: str = UP_COLOR, down_color: str = DOWN_COLOR):
    """One signature (regulator -> activity, e.g. the NES of a compound) with the module: two rows of bars give the positions of the activated (red, top) and the inactivated (blue, bottom)
    regulators of the module among all regulators of the signature, the running sums (``curves``) show where the enrichment builds up (dashed: the peak), a colour strip (``gradient``) the signature itself.

    Inversion: red bars to the left (the activated regulators are inactivated by the compound), blue bars to the right. Put NES and p into the panel with :func:`add_reversal_stats`.
    ``label_regulators``: names written above the bars.
    """
    names, vals = _ranked(signature)
    n = len(names)
    up, dn = _positions(names, module.up), _positions(names, module.down)
    if ax is None:
        _, ax = plt.subplots(figsize=panel_size())
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_xticks([])
    if curves:
        for hits, col in ((up, up_color), (dn, down_color)):
            if len(hits):
                rs = _running_sum(vals, hits)
                ax.plot(np.arange(n), rs, color=col, lw=1.2)
                es = int(np.abs(rs).argmax())
                ax.plot([es, es], [0, rs[es]], color=col, lw=0.7, ls="--")
        ax.axhline(0, color="0.3", lw=0.5)
        ax.set_ylabel("enrichment score", fontsize=FONT["label"])
        ax.tick_params(labelsize=FONT["tick"])
    else:
        ax.set_yticks([])
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    top = ax.inset_axes([0, 1.01, 1, 0.16], sharex=ax)
    for hits, col, y0 in ((up, up_color, 0.5), (dn, down_color, 0.0)):
        if len(hits):
            top.vlines(hits, y0 + 0.03, y0 + 0.47, color=col, lw=0.9)
    top.set_ylim(0, 1)
    top.axis("off")
    if label_regulators:
        for g in label_regulators:
            if g in names:
                i = int(np.flatnonzero(names == g)[0])
                col = up_color if g in module.up else down_color
                top.annotate(g, (i, 1.0), xytext=(0, 2), textcoords="offset points", rotation=90, fontsize=FONT["note"], color=col, ha="center", va="bottom", annotation_clip=False)
    if gradient:
        strip = ax.inset_axes([0, -0.11, 1, 0.07], sharex=ax)
        lim = np.nanpercentile(np.abs(vals), 98) or 1.0
        strip.imshow(vals[None, :], aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, extent=(-0.5, n - 0.5, 0, 1))
        strip.axis("off")
        ax.annotate("most inactivated", (0, -0.17), xycoords="axes fraction", fontsize=FONT["note"], ha="left", va="top", color="0.25")
        ax.annotate("most activated", (1, -0.17), xycoords="axes fraction", fontsize=FONT["note"], ha="right", va="top", color="0.25")
    if title:
        ax.set_title(title, loc="left", fontsize=FONT["title"], pad=22 + (18 if label_regulators else 0))
    ax._reversal = (names, vals, up, dn)
    return ax


@small
def add_reversal_stats(ax, nes: float, p: float, loc: str = "upper right", label: bool = True, fontsize: float = FONT["note"] + 0.5):
    """Write NES and p (and the verdict, ``label``: inversion or mimicry) into a panel of :func:`plot_reversal`."""
    verdict = "inversion" if nes < 0 else "mimicry"
    col = DOWN_COLOR if nes < 0 else UP_COLOR
    x, ha = (0.98, "right") if "right" in loc else (0.02, "left")
    y, va = (0.97, "top") if "upper" in loc else (0.03, "bottom")
    txt = f"NES {nes:.2f}\n{_fmt_p(p)}" + (f"\n{verdict}" if label else "")
    ax.text(x, y, txt, transform=ax.transAxes, ha=ha, va=va, fontsize=fontsize, color="0.15", linespacing=1.25,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col, lw=0.8))
    return ax


@small
def plot_reversal_stack(signatures: pd.DataFrame, module: Module, ax=None, stats: Optional[pd.DataFrame] = None, order: str = "nes", n: Optional[int] = None,
                        labels: Optional[Sequence[str]] = None, up_color: str = UP_COLOR, down_color: str = DOWN_COLOR, show_stats: bool = True):
    """Many signatures under each other (Mundi 2023, Fig. 2B): one row per signature (``signatures``: regulators x signatures, e.g. the compounds of a cell line), the activated regulators of the module
    as red bars in the upper half of the row, the inactivated ones as blue bars in the lower half, NES and p at the right. ``stats`` is the output of :func:`module_reversal` (computed
    with the analytic p if not given). ``order="nes"``: strongest inversion at the top (``"mimic"``: strongest mimicry at the top; ``"given"``: as in ``signatures``); ``n`` keeps the first rows.
    """
    st = module_reversal(signatures, module, n_random=0) if stats is None else stats
    cols = list(st.index.intersection(signatures.columns)) if order == "given" else list(st.loc[st.index.isin(signatures.columns)].sort_values("nes", ascending=(order != "mimic")).index)
    if order == "given":
        cols = [c for c in signatures.columns if c in st.index]
    if n:
        cols = cols[:n]
    if not cols:
        raise ValueError("No signature to draw")
    if ax is None:
        _, ax = plt.subplots(figsize=panel_size(rows=len(cols), row_h=0.17, bottom=0.55))
    nrow = len(cols)
    nreg = int(signatures[cols].dropna(how="any").shape[0])
    ax.set_xlim(0, nreg)
    ax.set_ylim(nrow, 0)
    lab = {c: c for c in cols} if labels is None else dict(zip(cols, labels))
    for r, c in enumerate(cols):
        names, vals = _ranked(signatures[c].dropna())
        up, dn = _positions(names, module.up), _positions(names, module.down)
        ax.add_patch(plt.Rectangle((0, r + 0.06), len(names), 0.88, fc="0.96", ec="0.75", lw=0.4))
        if len(up):
            ax.vlines(up + 0.5, r + 0.1, r + 0.5, color=up_color, lw=0.8)
        if len(dn):
            ax.vlines(dn + 0.5, r + 0.5, r + 0.9, color=down_color, lw=0.8)
    ax.set_yticks(np.arange(nrow) + 0.5, [lab[c] for c in cols], fontsize=FONT["tick"])
    ax.set_xticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(axis="y", length=0)
    if show_stats:
        for r, c in enumerate(cols):
            nes, p = st.loc[c, "nes"], st.loc[c, "p_inversion" if st.loc[c, "nes"] < 0 else "p_mimic"] if "p_inversion" in st else st.loc[c, "p_analytic"]
            ax.text(1.01, r + 0.5, f"{nes:.1f}", transform=ax.get_yaxis_transform(), fontsize=FONT["tick"], va="center", ha="left", color=down_color if nes < 0 else up_color, fontweight="bold")
            ax.text(1.12, r + 0.5, _fmt_p(float(p)).replace("p = ", ""), transform=ax.get_yaxis_transform(), fontsize=FONT["note"], va="center", ha="left", color="0.3")
        ax.text(1.01, -0.35, "NES", transform=ax.get_yaxis_transform(), fontsize=FONT["tick"], ha="left", va="bottom", color="0.2")
        ax.text(1.12, -0.35, "p", transform=ax.get_yaxis_transform(), fontsize=FONT["tick"], ha="left", va="bottom", color="0.2")
    ax.annotate("most inactivated", (0, 1.0), xycoords="axes fraction", xytext=(0, 3), textcoords="offset points", fontsize=FONT["note"], ha="left", va="bottom", color="0.25")
    ax.annotate("most activated", (1, 1.0), xycoords="axes fraction", xytext=(0, 3), textcoords="offset points", fontsize=FONT["note"], ha="right", va="bottom", color="0.25")
    return ax


@small
def plot_reversal_summary(result, n: int = 15, ax=None, direction: str = "inversion", label_col: Optional[str] = None, annotate: Optional[str] = "moa",
                          alpha: float = 0.05, cell_colors: Optional[dict] = None, star: str = "p"):
    """The ``n`` strongest compounds (or genes) of a :class:`~pyrea.ReversalResult`, most inverting at the top (``direction="mimic"``: most mimicking): the bar is the integrated ``z`` (negative = inversion),
    the dots the ``z`` of the cell lines, a star marks ``p < alpha`` (``star="q"``: ``q < alpha``). The one-sided columns of the permutation test (``p_inversion`` / ``q_inversion``, ``direction="mimic"``: ``p_mimic`` / ``q_mimic``) are used when the table has them, otherwise the two-sided ``p`` / ``q``; ``annotate``: a text column of the table (``"moa"``) written at the right."""
    t = result.top(n, direction)
    lab = label_col or ("compound" if "compound" in t.columns else "gene")
    labels = [f"{r[lab]}" + (f" ({r['dose']:g} uM)" if "dose" in t.columns and pd.notna(r.get("dose")) else "") + (f" [{r['kind']}]" if "kind" in t.columns else "") for _, r in t.iterrows()]
    if ax is None:
        _, ax = plt.subplots(figsize=panel_size(rows=len(t), row_h=0.15, bottom=0.8))
    y = np.arange(len(t))
    ax.barh(y, t["z"], color=[DOWN_COLOR if z < 0 else UP_COLOR for z in t["z"]], height=0.55, alpha=0.85)
    bc = result.by_cell
    idcol = "pert_id" if "pert_id" in bc.columns else "gene"
    cells = sorted(bc["cell"].unique())
    cmap = plt.get_cmap("tab10")
    colors = cell_colors or {c: cmap(i % 10) for i, c in enumerate(cells)}
    for i, (_, r) in enumerate(t.iterrows()):
        sub = bc[bc[idcol] == r[idcol]]
        if "dose" in t.columns and "dose" in sub.columns and pd.notna(r.get("dose")):
            sub = sub[sub["dose"] == r["dose"]]
        if "kind" in t.columns and "kind" in sub.columns:
            sub = sub[sub["kind"] == r["kind"]]
        for _, c in sub.iterrows():
            ax.plot(c["z"], i, "o", ms=3.2, color=colors[c["cell"]], mec="white", mew=0.3, zorder=3)
    if star not in ("p", "q"):
        raise ValueError("star must be 'p' or 'q'")
    scol = f"{star}_{'inversion' if direction == 'inversion' else 'mimic'}"
    scol = scol if scol in t.columns else star
    ax.set_yticks(y, [lab + (" *" if p < alpha else "") for lab, p in zip(labels, t[scol])], fontsize=FONT["tick"])
    ax.invert_yaxis()
    ax.axvline(0, color="0.3", lw=0.6)
    ax.set_xlabel("integrated z  (negative: module inverted)", fontsize=FONT["label"])
    ax.tick_params(axis="x", labelsize=FONT["tick"])
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    if annotate and annotate in t.columns:
        for i, v in enumerate(t[annotate].fillna("").astype(str)):
            ax.text(1.02, i, v[:34], transform=ax.get_yaxis_transform(), fontsize=5.5, va="center", ha="left", color="0.4")
    handles = [plt.Line2D([], [], marker="o", ls="", ms=3.5, color=colors[c], label=c) for c in cells]
    ax.legend(handles=handles, fontsize=FONT["note"], frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=min(len(cells), 4), handletextpad=0.2, columnspacing=0.8, borderaxespad=0.2)
    return ax


@small
def plot_fidelity(fid: pd.DataFrame, n: int = 25, ax=None, labels: Optional[pd.Series] = None, groups: Optional[pd.Series] = None, mark: Optional[Sequence[str]] = None,
                  color_by: Optional[pd.Series] = None, palette: Optional[dict] = None, alpha: float = 0.05, stars: bool = False):
    """Which cell lines carry the module (:func:`~pyrea.module_fidelity`)? Without ``groups``: the ``n`` lines with the highest NES as bars (``labels``: line -> name; ``color_by``: line -> category, e.g. the
    transcriptional subtype; ``mark``: lines to highlight with a ring, e.g. those in LINCS; ``stars=True`` adds a star to ``p_same < alpha``). With ``groups`` (line -> group, e.g. the lineage): the NES of all lines per group
    as strip + median, groups ordered by the median."""
    if ax is None:
        _, ax = plt.subplots(figsize=panel_size(rows=(min(n, len(fid)) if groups is None else fid.index.map(groups).nunique()), row_h=0.14, bottom=0.6))
    if groups is not None:
        g = pd.Series(groups).reindex(fid.index)
        order = fid["nes"].groupby(g).median().sort_values().index
        rng = np.random.default_rng(0)
        for i, name in enumerate(order):
            v = fid.loc[g == name, "nes"]
            ax.scatter(v, i + rng.uniform(-0.25, 0.25, len(v)), s=4, color="0.35", alpha=0.6, lw=0)
            ax.plot([v.median()] * 2, [i - 0.38, i + 0.38], color="crimson", lw=1.4)
        ax.set_yticks(range(len(order)), [f"{o} (n={int((g == o).sum())})" for o in order], fontsize=FONT["tick"])
        ax.axvline(0, color="0.3", lw=0.5)
        ax.set_xlabel("module NES (positive: carries the module)", fontsize=FONT["label"])
    else:
        t = fid.sort_values("nes", ascending=False).head(n)
        pal = palette or {}
        cats = color_by.reindex(t.index) if color_by is not None else None
        if cats is not None and not pal:
            cmap = plt.get_cmap("Set2")
            pal = {c: cmap(i % 8) for i, c in enumerate(sorted(cats.dropna().unique()))}
        cols = [pal.get(cats.loc[i], "0.6") if cats is not None else UP_COLOR for i in t.index]
        y = np.arange(len(t))
        ax.barh(y, t["nes"], color=cols, height=0.65)
        names = [str(labels.get(i, i)) if labels is not None else str(i) for i in t.index]
        ax.set_yticks(y, names, fontsize=FONT["tick"])
        ax.invert_yaxis()
        if mark is not None:
            for i, idx in enumerate(t.index):
                if idx in set(mark):
                    ax.plot(t["nes"].iloc[i], i, "o", ms=6, mfc="none", mec="k", mew=0.8)
        if stars and "p_same" in t:
            for i, flag in enumerate(t["p_same"] < alpha):
                if flag:
                    ax.text(t["nes"].iloc[i], i, " *", va="center", fontsize=FONT["label"])
        ax.axvline(0, color="0.3", lw=0.5)
        ax.set_xlabel("module NES (positive: line carries the module)", fontsize=FONT["label"])
        if cats is not None:
            ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in pal.values()], labels=list(pal), fontsize=FONT["note"], frameon=False, loc="lower right")
    ax.tick_params(axis="x", labelsize=FONT["tick"])
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    return ax


def _regulon_table(regulon) -> pd.DataFrame:
    """The long regulon (``source``, ``target``, ``mor``) of a DataFrame (as read by :func:`pyrea.read_regulon_rds`)."""
    if not isinstance(regulon, pd.DataFrame) or not {"source", "target"} <= set(regulon.columns):
        raise ValueError("regulon: give a long-format DataFrame with the columns source, target and (optional) mor")
    r = regulon.copy()
    if "mor" not in r.columns:
        r["mor"] = 1.0
    return r


@small
def plot_regulator_targets(ges: pd.Series, pas: pd.Series, regulon, regulators: Optional[Sequence[str]] = None, n: int = 7, cells: str = "value", sort: str = "nes",
                           ax=None, up_color: str = UP_COLOR, down_color: str = DOWN_COLOR, labels: Sequence[str] = ("ACT", "EXPR"), nes_lim: float = 8.0,
                           bar_height: float = 0.3, bar_gap: float = 0.1, tick_step: Optional[int] = None):
    """Where do the targets of selected regulators lie in a gene expression signature, and what is the regulator's activity? (After Alvarez et al., Nat Genet 2018, Fig. 2; MARINa-style display.)

    The **gene expression signature** (``ges``: gene -> score, e.g. a DESeq2 Wald statistic or a z-score) runs along the x axis as a flat colour strip (top), from the most down-regulated
    (left) to the most up-regulated gene (right), like the other reversal figures. One framed row per regulator: the targets of the regulon are drawn at their position in the signature,
    the **positively regulated** ones (``mor`` >= 0) in red in the upper half of the row, the **negatively regulated** ones (``mor`` < 0) in blue in the lower half. A regulator that is activated in
    the signature has its red bars to the right and its blue bars to the left; an inactivated one shows the opposite. Two columns on the right give the **protein activity signature**
    (``pas``: regulator -> NES, e.g. from :func:`area_nes`; column ``ACT``) and the **expression of the regulator's own gene** in the signature (column ``EXPR``), so that a regulator whose
    activity changes while its own transcript does not (or does the opposite) stands out.

    Parameters
    ----------
    ges : Series
        Gene expression signature (gene -> score).
    pas : Series
        Protein activity signature (regulator -> NES).
    regulon : DataFrame
        Long regulon with ``source``, ``target`` and ``mor`` (``mor`` missing: all targets are drawn as positively regulated).
    regulators : sequence of str, optional
        Rows to draw, in this order (``sort="given"``); ``None``: the ``n`` regulators with the largest ``|NES|`` that have a regulon.
    n : int
        Number of regulators if ``regulators`` is not given.
    cells : {"value", "rank"}
        ``"value"`` (default): the columns show the NES and the signature score, coloured on a diverging scale; ``"rank"``: the rank (1 = most activated /
        up-regulated, the number of regulators / genes at the end), coloured by the percentile in discrete steps.
    sort : {"nes", "given"}
        ``"nes"`` (default): the most activated regulator at the top; ``"given"``: the order of ``regulators``.
    ax : Axes, optional
        Axes of the target bars (the colour strip and the columns are inset around it; leave ``~0.45`` of the figure width on the right for the columns). Created with its own margins if missing.
    up_color, down_color : str
        Colour of the positive and of the negative targets.
    labels : (str, str)
        Column titles.
    nes_lim : float
        NES at which the colour of the ``"value"`` column saturates (the score column saturates at its 98th percentile).
    bar_height, bar_gap : float
        Length of the target bars and the gap between the positive (upper) and the negative (lower) bars, in units of the row height (the frame has 0.86): shorter bars and a larger
        gap separate the two kinds of targets more clearly.
    tick_step : int, optional
        Spacing of the ticks on the x axis (rank in the signature, counted from the most down-regulated gene); default 10 000 for signatures of more than 20 000 genes, 5 000 from 10 000 genes, otherwise a round step.

    Returns the Axes; ``ax._targets`` holds the rows (regulator, number of positive / negative targets in the signature, NES, score) for checks.
    """
    if cells not in ("value", "rank"):
        raise ValueError("cells must be 'value' or 'rank'")
    if sort not in ("nes", "given"):
        raise ValueError("sort must be 'nes' or 'given'")
    reg = _regulon_table(regulon)
    ges = ges.dropna().astype(float).sort_values()
    pas = pas.dropna().astype(float)
    if len(ges) == 0 or len(pas) == 0:
        raise ValueError("ges and pas must not be empty")
    avail = pas.index.intersection(reg["source"].unique())
    if regulators is None:
        rows = list(pas.reindex(avail).abs().sort_values(ascending=False).index[:n])
    else:
        rows = [g for g in regulators if g in set(reg["source"])]
        miss = [g for g in regulators if g not in set(rows)]
        if miss:
            import warnings
            warnings.warn(f"{len(miss)} regulator(s) without a regulon left out: {miss[:5]}")
    if not rows:
        raise ValueError("No regulator with a regulon to draw")
    if sort == "nes":
        rows = list(pas.reindex(rows).sort_values(ascending=False, na_position="last").index)
    nr, n_g = len(rows), len(ges)
    pos = pd.Series(np.arange(n_g), index=ges.index)
    if ax is None:
        h = float(np.clip(0.75 + nr * 0.17, 40 / 25.4, MAX_H))
        fig = plt.figure(figsize=(PANEL_W, h))
        ax = fig.add_axes([0.2, 0.3 / h, 0.5, (h - 0.3 - 0.42) / h])
    fig = ax.figure
    ax.set_xlim(-0.5, n_g - 0.5)
    ax.set_ylim(nr, 0)
    step = tick_step or (10000 if n_g > 20000 else 5000 if n_g >= 10000 else int(max(1, 10 ** np.floor(np.log10(max(n_g / 4, 1))))))
    ticks = [1] + list(range(step, n_g + 1, step))
    ax.set_xticks([k - 1 for k in ticks])
    ax.set_xticklabels([("1" if k == 1 else (f"{k // 1000}K" if k % 1000 == 0 else str(k))) for k in ticks], fontsize=FONT["tick"])
    ax.tick_params(axis="x", length=2, pad=1, width=0.5)
    ax.spines["bottom"].set_visible(False)
    ax.set_yticks(np.arange(nr) + 0.5)
    ax.set_yticklabels(rows, style="italic", fontsize=FONT["tick"])
    ax.tick_params(axis="y", length=0, pad=2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    info = []
    for i, g in enumerate(rows):
        r = reg[reg["source"] == g]
        r = r[r["target"].isin(pos.index)]
        pp = pos[r.loc[r["mor"] >= 0, "target"]].to_numpy()
        pn = pos[r.loc[r["mor"] < 0, "target"]].to_numpy()
        mid = i + 0.5
        ax.vlines(pp, mid - bar_gap / 2 - bar_height, mid - bar_gap / 2, color=up_color, lw=0.45)
        ax.vlines(pn, mid + bar_gap / 2, mid + bar_gap / 2 + bar_height, color=down_color, lw=0.45)
        ax.add_patch(Rectangle((-0.5, i + 0.07), n_g, 0.86, fill=False, ec="k", lw=0.5, clip_on=False, zorder=3))
        info.append({"regulator": g, "n_pos": len(pp), "n_neg": len(pn), "nes": pas.get(g, np.nan), "score": ges.get(g, np.nan)})
    strip = ax.inset_axes([0, 1.01, 1, 0.07])
    lim = float(np.nanpercentile(np.abs(ges.to_numpy()), 98)) or 1.0
    strip.imshow(ges.to_numpy()[None, :], aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, extent=(-0.5, n_g - 0.5, 0, 1))
    strip.set_xlim(-0.5, n_g - 0.5); strip.set_xticks([]); strip.set_yticks([])
    for sp in strip.spines.values():
        sp.set_linewidth(0.5)
    ax.annotate("most down", (0, 1.09), xycoords="axes fraction", fontsize=FONT["note"], ha="left", va="bottom", color="0.25")
    ax.annotate("most up", (1, 1.09), xycoords="axes fraction", fontsize=FONT["note"], ha="right", va="bottom", color="0.25")
    tab = pd.DataFrame(info).set_index("regulator")
    if cells == "value":
        cols = [(tab["nes"], nes_lim, "{:.1f}"), (tab["score"], lim, "{:.1f}")]
    else:
        n_a, n_e = len(pas), n_g
        ra = pas.rank(ascending=False).reindex(rows)
        re_ = ges.rank(ascending=False).reindex(rows)
        cols = [(ra, n_a, "{:.0f}"), (re_, n_e, "{:.0f}")]
    from matplotlib.colors import BoundaryNorm, ListedColormap
    steps = ListedColormap(plt.cm.RdBu_r(np.linspace(0.02, 0.98, 9)))
    norm = BoundaryNorm([0, .005, .02, .1, .4, .6, .9, .98, .995, 1.0], 9)
    for c, (v, scale, fmt) in enumerate(cols):
        a = ax.inset_axes([1.04 + c * 0.2, 0, 0.18, 1])
        a.set_xlim(0, 1)
        a.set_ylim(nr, 0)
        a.axis("off")
        vals = v.reindex(rows).to_numpy(dtype=float)
        for i, x in enumerate(vals):
            if np.isnan(x):
                a.add_patch(Rectangle((0.03, i + 0.07), 0.94, 0.86, fc="0.92", ec="k", lw=0.5, clip_on=False))
                a.text(0.5, i + 0.5, "n/a", ha="center", va="center", fontsize=FONT["note"], color="0.4")
                continue
            if cells == "value":
                col = plt.cm.RdBu_r(0.5 + 0.5 * np.clip(x / scale, -1, 1))
            else:
                col = steps(norm(1 - (x - 0.5) / scale))
            a.add_patch(Rectangle((0.03, i + 0.07), 0.94, 0.86, fc=col, ec="k", lw=0.5, clip_on=False))
            frac = (x - 0.5) / scale
            dark = abs(x) > 0.55 * scale if cells == "value" else (frac < 0.1 or frac > 0.9)
            txt = fmt.format(x)
            a.text(0.5, i + 0.5, txt, ha="center", va="center", fontsize=FONT["note"] * (0.8 if len(txt) >= 5 else 1.0), color="w" if dark else "k", fontweight="bold")
        a.text(0.2, -0.12, labels[c], rotation=45, ha="left", va="bottom", rotation_mode="anchor", fontsize=FONT["note"], clip_on=False)
    ax._targets = tab
    return ax
