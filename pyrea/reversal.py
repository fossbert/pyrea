"""Does a compound invert a module of regulators? (OncoTreat-style analysis; Alvarez et al., Nat Genet 2018, Mundi et al., Cancer Discov 2023)

A **module** is a set of the most activated (``up``) and most inactivated (``down``) regulators of a tumour state, e.g. the 25 + 25 regulators of the poor-survival /
EMT state (:func:`make_module`). A compound **inverts** the module if, in its protein activity signature (the NES of all regulators, :meth:`pyrea.LincsLibrary.compound_activity`),
the activated regulators are inactivated and the inactivated ones activated. This is tested with aREA, the module acting as a signed regulon (+1 for the activated,
-1 for the inactivated regulators): a **negative NES means inversion** (positive: the compound mimics the state).

The statistics follow the papers where they say what they do: the significance is computed **per condition** (compound x dose x replicate) and **integrated with Stouffer's method over
concentrations and replicates** (Alvarez 2018), the cell lines are summarised with the CMap maximum-quantile statistic (Subramanian 2017) or the Stouffer / Fisher style integration of Mundi 2023.
The analytic aREA p-values assume independent regulators, which the correlated regulators of a network violate (the NES of random regulator sets spread with an SD of ~2 instead of 1 in LINCS).
Two empirical corrections are offered: ``z`` standardises the NES against **random modules of the same size** drawn from the same signature (a module of strongly coupled regulators, like the EMT
candidates, varies far more between signatures than a random set: its z then has an SD of 3 and 40 % of the signatures reach p < 0.05), and ``z_rel`` against the **other signatures of the same cell
line and time** (the standardisation of all other compound functions of pyrea; the default for the integration over compounds, ``null="signatures"``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence, Union

import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm

from .area_numpy import _nes_of, rank_transform
from .lincs import LincsLibrary, LincsNetworks, RankedEffects, _bh, _stat_matrix, _summary_p

__all__ = ["Module", "make_module", "module_reversal", "reversal_compounds", "reversal_genes", "ReversalResult", "module_fidelity"]


@dataclass
class Module:
    """The most activated (``up``) and most inactivated (``down``) regulators of a state. ``scores``: the combined score of every candidate (the ranking the module was taken
    from), ``sources``: the individual lists, ``meta``: how it was made. ``regulon()`` is the module as a signed regulon for aREA."""

    up: list
    down: list
    scores: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    sources: Optional[pd.DataFrame] = None
    meta: dict = field(default_factory=dict)

    @property
    def regulators(self) -> list:
        return list(self.up) + list(self.down)

    def regulon(self) -> pd.DataFrame:
        return pd.DataFrame({"source": "module", "target": self.regulators, "mor": [1.0] * len(self.up) + [-1.0] * len(self.down), "likelihood": 1.0})

    def __repr__(self) -> str:
        return f"Module({len(self.up)} up, {len(self.down)} down; up: {', '.join(self.up[:4])}{'...' if len(self.up) > 4 else ''}; down: {', '.join(self.down[:4])}{'...' if len(self.down) > 4 else ''})"


def _scale_lists(df: pd.DataFrame, scale: str) -> pd.DataFrame:
    if scale == "none":
        return df
    out = df.copy()
    for c in df.columns:
        x = df[c]
        ok = x.notna()
        if scale == "mad":
            sd = 1.4826 * (x[ok] - x[ok].median()).abs().median()
            out[c] = x / sd if sd > 0 else x
        elif scale == "rank":                                              # equalise the distribution of the magnitudes, keep the sign
            r = x[ok].abs().rank(method="average")
            out.loc[ok, c] = np.sign(x[ok]) * norm.ppf(0.5 + 0.5 * (r - 0.5) / ok.sum())
        else:
            raise ValueError("scale must be 'auto', 'none', 'mad' or 'rank'")
    return out


def make_module(scores: "pd.Series | pd.DataFrame | Mapping[str, pd.Series]", n_up: int = 25, n_down: int = 25, regulators: Optional[Sequence[str]] = None,
                require_same_sign: bool = True, min_lists: Optional[int] = None, scale: str = "auto") -> Module:
    """The module of the ``n_up`` most positive and ``n_down`` most negative regulators of a ranking.

    Parameters
    ----------
    scores : Series (regulator -> score), DataFrame (regulators x lists) or dict name -> Series
        One ranking (e.g. NES of the EMT subtype against the rest) or several (e.g. msVIPER of the EMT subtype and the aREA of the survival signature). Several lists are
        combined per regulator by Stouffer's method (sum of the scores over the lists present / sqrt(number of lists present)).
    n_up, n_down : int
        Size of the module (the papers use 25 + 25; the result is stable for 10-200).
    regulators : sequence of str, optional
        Only these regulators can enter (those with a usable regulon in the network used for the compounds, e.g. ``net.regulators()``).
    require_same_sign : bool
        With several lists: a regulator needs the same sign in all lists it appears in (an inconsistent regulator cannot enter).
    min_lists : int, optional
        A regulator must be present in at least this many lists (default: all).
    scale : {"auto", "none", "mad", "rank"}
        Stouffer's method assumes that the lists are on one scale. msVIPER scores are not: the NES of a large analysis (survival, 1 371 regulators) spans -9 to +13, that of a small
        subtype comparison only -3.4 to +3.5 (saturated), so the first list would decide the module. ``"mad"`` divides every list by its robust SD, ``"rank"`` replaces the magnitude of every score
        by the normal quantile of its rank within the list (the sign is kept) so that all lists count equally. ``"none"``: as given. ``"auto"`` (default): ``"rank"``
        when several lists are combined, ``"none"`` for a single ranking (where the scale does not matter for the order).
    """
    df = pd.DataFrame(dict(scores)) if isinstance(scores, Mapping) else (scores.to_frame("score") if isinstance(scores, pd.Series) else scores.copy())
    df = df.apply(pd.to_numeric, errors="coerce")
    df.index = df.index.astype(str)
    if scale == "auto":
        scale = "rank" if df.shape[1] > 1 else "none"
    df = _scale_lists(df, scale)
    if regulators is not None:
        df = df.loc[df.index.intersection(list(map(str, regulators)))]
    k = df.notna().sum(axis=1)
    need = df.shape[1] if min_lists is None else int(min_lists)
    df = df[k >= need]
    if require_same_sign and df.shape[1] > 1:
        sg = np.sign(df)
        df = df[sg.max(axis=1) == sg.min(axis=1)]                              # all lists that have the regulator agree on the sign
    n = df.notna().sum(axis=1)
    comb = (df.sum(axis=1, skipna=True) / np.sqrt(n.replace(0, np.nan))).dropna().sort_values()
    up = list(comb[comb > 0].tail(n_up).index[::-1])
    down = list(comb[comb < 0].head(n_down).index)
    if len(up) < n_up or len(down) < n_down:
        import warnings
        warnings.warn(f"The ranking offers {len(up)} positive and {len(down)} negative regulators (asked for {n_up} + {n_down})")
    return Module(up, down, comb[::-1], df if df.shape[1] > 1 else None, {"n_up": n_up, "n_down": n_down, "lists": list(df.columns), "require_same_sign": require_same_sign, "scale": scale})


def _random_nes(t1, t2, rows: np.ndarray, n_up: int, n_down: int, n_random: int, rng) -> np.ndarray:
    out = np.empty((n_random, t2.shape[1]))
    mor = np.r_[np.ones(n_up), -np.ones(n_down)]
    lik = np.ones(n_up + n_down)
    for r in range(n_random):
        idx = rng.choice(rows, size=n_up + n_down, replace=False)
        out[r] = _nes_of(t1, t2, idx.astype(np.int32), mor, lik)
    return out


def module_reversal(signatures: pd.DataFrame, module: Module, n_random: int = 1000, seed: int = 0, min_present: int = 2) -> pd.DataFrame:
    """aREA of the module on protein activity signatures: ``signatures`` is regulators x signatures (e.g. NES of all regulators per compound).

    Returns one row per signature: ``nes`` (negative: the signature inverts the module, positive: it mimics it), ``z`` the NES standardised against ``n_random`` random modules of
    the same size (drawn from the other regulators of the signature), ``p_inversion`` (one-sided empirical p of an NES at least as negative), ``p_mimic``, ``p_analytic`` (aREA,
    one-sided inversion), ``n_up`` / ``n_down`` (module regulators present). Regulators with a missing value in any signature are left out.
    """
    A = signatures.dropna(axis=0, how="any")
    A = A.loc[~A.index.duplicated()]
    names = pd.Index(A.index.astype(str))
    pos = pd.Series(np.arange(len(names)), index=names)
    up = [g for g in module.up if g in pos.index]
    dn = [g for g in module.down if g in pos.index]
    if len(up) + len(dn) < min_present:
        raise ValueError(f"Only {len(up) + len(dn)} of the module regulators are in the signatures (min_present={min_present})")
    t1, t2 = rank_transform(A.to_numpy())
    idx = pos[up + dn].to_numpy().astype(np.int32)
    mor = np.r_[np.ones(len(up)), -np.ones(len(dn))]
    nes = _nes_of(t1, t2, idx, mor, np.ones(len(idx)))
    others = np.setdiff1d(np.arange(len(names)), idx)
    if len(others) < len(idx):
        raise ValueError("Too few other regulators for random modules")
    out = pd.DataFrame({"nes": nes, "n_up": len(up), "n_down": len(dn)}, index=A.columns)
    out["p_analytic"] = norm.cdf(nes)
    if n_random and n_random > 0:
        null = _random_nes(t1, t2, others, len(up), len(dn), int(n_random), np.random.default_rng(seed))
        sd = null.std(axis=0, ddof=1)
        out["z"] = (nes - null.mean(axis=0)) / np.where(sd > 0, sd, np.nan)
        out["p_inversion"] = (1 + (null <= nes[None, :]).sum(axis=0)) / (n_random + 1)
        out["p_mimic"] = (1 + (null >= nes[None, :]).sum(axis=0)) / (n_random + 1)
    else:
        out["z"] = nes
        out["p_inversion"] = out["p_analytic"]
        out["p_mimic"] = 1 - out["p_analytic"]
    return out


@dataclass
class ReversalResult:
    """Result of :func:`reversal_compounds`: ``table`` (one row per compound, or per compound and dose with ``dose="each"``; ``z`` negative = inversion, ``p`` the p of the integrated
    statistic, ``q`` Benjamini-Hochberg, ``n_cells``, ``n_signatures``, ``frac_inverting`` = share of the signatures with a negative module NES), ``by_cell`` (compound x cell line),
    ``by_signature`` (every signature), ``module`` and ``meta``."""

    table: pd.DataFrame
    by_cell: pd.DataFrame
    by_signature: pd.DataFrame
    module: Module
    meta: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        return f"ReversalResult({len(self.table)} compounds; {self.meta.get('n_signatures')} signatures; cells {self.meta.get('cells')}; dose={self.meta.get('dose')}, integrate={self.meta.get('integrate')})"

    def top(self, n: int = 20, direction: str = "inversion") -> pd.DataFrame:
        """The ``n`` compounds that invert the module most (``direction="mimic"``: that mimic it most)."""
        return self.table.sort_values("z", ascending=(direction == "inversion")).head(n).reset_index(drop=True)

    def effects(self) -> RankedEffects:
        """The table as :class:`RankedEffects` (``down()`` = strongest inversion) for :func:`pyrea.compound_set_enrichment`."""
        return RankedEffects(self.table.copy(), {"what": f"{self.meta.get('what', 'compounds')} inverting the module", "summary": self.meta.get("summary")})


def _stouffer(z: np.ndarray, w: Optional[np.ndarray] = None) -> float:
    z = np.asarray(z, dtype=float)
    ok = np.isfinite(z)
    if not ok.any():
        return np.nan
    w = np.ones(ok.sum()) if w is None else np.asarray(w, dtype=float)[ok]
    return float((w * z[ok]).sum() / np.sqrt((w ** 2).sum()))


def _permutation_p(use: pd.DataFrame, zcol: str, gkeys: Sequence[str], blocks: Sequence[str], summary: str, n_perm: int, seed: int) -> pd.DataFrame:
    """Permutation p of the compound / gene statistic. Null hypothesis: the identity of the perturbation does not matter. Within every block (cell line, time, kind) the
    ``z`` values (with their weights) of the signatures are shuffled among the signatures, the integration (Stouffer) and the summary over the cell lines are repeated, and the
    permuted statistics are compared with the observed ones (counters only, nothing is stored). Group sizes and the cell lines in which a group was measured stay as observed.
    Returns one row per group with ``p_inversion`` (permuted statistic <= observed) and ``p_mimic`` (>=), both ``(1 + count) / (n_perm + 1)``."""
    gid = use.groupby(list(gkeys), dropna=False).ngroup().to_numpy()
    first = use.assign(_g=gid).drop_duplicates("_g").sort_values("_g")
    P = int(gid.max()) + 1
    cells = pd.factorize(use["cell"])[0]
    C = int(cells.max()) + 1
    z = use[zcol].to_numpy(dtype=float)
    w = use["w"].to_numpy(dtype=float)
    bad = ~np.isfinite(z)
    z = np.where(bad, 0.0, z)
    w = np.where(bad, 0.0, w)
    code = gid * C + cells
    bid = use.groupby(list(blocks), dropna=False).ngroup().to_numpy()
    blk = [np.flatnonzero(bid == b) for b in range(int(bid.max()) + 1)]

    def stat(zz, ww):
        sw = np.bincount(code, weights=ww * zz, minlength=P * C).reshape(P, C)
        s2 = np.bincount(code, weights=ww ** 2, minlength=P * C).reshape(P, C)
        M = np.full((P, C), np.nan)
        pos = s2 > 0
        M[pos] = sw[pos] / np.sqrt(s2[pos])
        return _stat_matrix(M, summary)[0]

    obs = stat(z, w)
    le = np.zeros(P)
    ge = np.zeros(P)
    rng = np.random.default_rng(seed)
    for _ in range(n_perm):
        zz, ww = z.copy(), w.copy()
        for ix in blk:
            pi = rng.permutation(ix)
            zz[ix], ww[ix] = z[pi], w[pi]
        st = stat(zz, ww)
        le += st <= obs
        ge += st >= obs
    out = first[list(gkeys)].reset_index(drop=True)
    out["p_inversion"] = (1 + le) / (n_perm + 1)
    out["p_mimic"] = (1 + ge) / (n_perm + 1)
    return out


def _reversal_core(lib: LincsLibrary, networks: LincsNetworks, module: Module, sel: pd.DataFrame, keycol: str, dose: str, integrate: str, summary: str, weight: Optional[str],
                   null: str, n_random: int, min_cells: int, regulators, size: int, n_jobs: int, seed: int, extra_group: Sequence[str] = (), order: str = "module", p: str = "empirical", n_perm: int = 100_000, network_map=None) -> tuple:
    """Shared engine of :func:`reversal_compounds` and :func:`reversal_genes`: module NES per signature, standardisation, integration over the signatures of a group within a cell line, over the cell lines."""
    sel = sel.assign(key=sel[keycol].astype(str))
    if network_map is not None:                                              # signatures of one network next to each other: every block then needs only its own network
        net_key = [tuple(network_map.get(c, network_map.get(l, ()))) for c, l in zip(sel["cell"], sel["lineage"])]
        sel = sel.iloc[sorted(range(len(sel)), key=lambda i: (net_key[i], sel["cell"].iloc[i]))]
    ids_all = list(sel.index)
    parts, acts = [], []
    for a in range(0, len(ids_all), size):
        act = lib.activity(ids_all[a:a + size], networks, regulators=regulators, n_jobs=n_jobs, network_map=network_map)
        parts.append(module_reversal(act, module, n_random=n_random, seed=seed))
        if order == "activity":
            acts.append(act.astype("float32"))
    A = pd.concat(acts, axis=1) if order == "activity" else None
    sig = pd.concat(parts).loc[ids_all].join(sel[["key", "cell", "time", "dose"] + list(extra_group)])
    gcols = ["cell", "time"] + list(extra_group)
    grp = sig.groupby(gcols, dropna=False)["nes"]
    sig["z_rel"] = (sig["nes"] - grp.transform("mean")) / grp.transform("std").replace(0, np.nan)
    zcol = "z_rel" if null == "signatures" else "z"
    sig["w"] = lib.signature_strength(ids_all)["ss"].reindex(sig.index).clip(lower=1).to_numpy() if weight == "ss" else 1.0
    if dose in ("min", "max"):
        ref = sig.groupby(["cell", "key"] + list(extra_group))["dose"].transform("min" if dose == "min" else "max")
        use = sig[(sig["dose"] == ref) | (sig["dose"].isna() & ref.isna())]
    else:
        use = sig
    keys = ["cell", "key"] + list(extra_group) + (["dose"] if dose == "each" else [])
    zint = None
    if order == "activity":                      # integrate the regulator activity of a group first, then test the module on the integrated profile
        cols = []
        for key, g in use.groupby(keys, dropna=False):
            X = A[g.index].to_numpy(dtype=float)
            if integrate == "stouffer":
                w = g["w"].to_numpy(dtype=float)
                v = (np.nan_to_num(X) * w).sum(axis=1) / np.sqrt((w ** 2).sum())
            else:
                v = np.nanmedian(X, axis=1)
            cols.append(v)
        gi = use.groupby(keys, dropna=False).ngroup()
        first = use.assign(_g=gi.to_numpy()).drop_duplicates("_g").set_index("_g").sort_index()
        Agg = pd.DataFrame(np.column_stack(cols), index=A.index, columns=first.index)
        r = module_reversal(Agg, module, n_random=n_random, seed=seed)
        r = r.join(first[["cell", "time"] + list(extra_group)])
        gg = r.groupby(gcols, dropna=False)["nes"]
        r["z_rel"] = (r["nes"] - gg.transform("mean")) / gg.transform("std").replace(0, np.nan)
        zint = r[zcol].to_dict()
    rows = []
    for key, g in use.groupby(keys, dropna=False):
        if zint is not None:
            zc = zint[int(gi.loc[g.index[0]])]
        else:
            zc = _stouffer(g[zcol].to_numpy(), g["w"].to_numpy()) if integrate == "stouffer" else float(np.nanmedian(g[zcol].to_numpy()))
        rows.append(dict(zip(keys, key if isinstance(key, tuple) else (key,)), z=zc, n_signatures=len(g), frac_inverting=float((g["nes"] < 0).mean()),
                         doses=",".join(f"{d:g}" for d in sorted(g["dose"].dropna().unique()))))
    bycell = pd.DataFrame(rows)
    gkeys = ["key"] + list(extra_group) + (["dose"] if dose == "each" else [])
    M = bycell.pivot_table(index=gkeys, columns="cell", values="z")
    stat, k = _stat_matrix(M.to_numpy(), summary)
    tab = pd.DataFrame({"z": stat, "z_stouffer": _stat_matrix(M.to_numpy(), "stouffer")[0], "z_median": M.median(axis=1).to_numpy(), "n_cells": k}, index=M.index)
    tab["p"] = _summary_p(stat, k, bycell["z"].to_numpy(), summary)
    if p == "permutation":
        if order != "module" or integrate != "stouffer":
            raise ValueError("p='permutation' needs order='module' and integrate='stouffer'")
        pp = _permutation_p(use, zcol, gkeys, gcols, summary, n_perm, seed)
        tab = tab.reset_index().merge(pp, on=gkeys, how="left").set_index(gkeys)
        tab["p"] = np.minimum(1.0, 2 * np.minimum(tab["p_inversion"], tab["p_mimic"]))
        tab["q_inversion"] = _bh(tab["p_inversion"].to_numpy())
        tab["q_mimic"] = _bh(tab["p_mimic"].to_numpy())
        floor = len(tab) / (n_perm + 1)
        if floor >= 0.05:
            warnings.warn(f"{len(tab)} groups and {n_perm} permutations: the smallest attainable q is {floor:.3f}; use a larger n_perm for q < 0.05")
    tab = tab.join(bycell.groupby(gkeys).agg(n_signatures=("n_signatures", "sum"), frac_inverting=("frac_inverting", "mean")))
    tab = tab[tab["n_cells"] >= min_cells].reset_index()
    tab["q"] = _bh(tab["p"].to_numpy())
    return tab, bycell, sig


def _mapped(sel: pd.DataFrame, network_map) -> pd.DataFrame:
    """Keep the signatures whose cell line (looked up first) or lineage is in ``network_map``; the others have no network of their own and are left out."""
    if network_map is None:
        return sel
    return sel[sel["cell"].isin(network_map) | sel["lineage"].isin(network_map)]


def _check(dose, integrate, weight, null, n_random, order="module", p="empirical"):
    if p not in ("empirical", "permutation"):
        raise ValueError("p must be 'empirical' or 'permutation'")
    if order not in ("module", "activity"):
        raise ValueError("order must be 'module' or 'activity'")
    if dose not in ("pool", "min", "max", "each"):
        raise ValueError("dose must be 'pool', 'min', 'max' or 'each'")
    if integrate not in ("stouffer", "median"):
        raise ValueError("integrate must be 'stouffer' or 'median'")
    if weight not in (None, "ss"):
        raise ValueError("weight must be None or 'ss'")
    if null not in ("signatures", "random_modules"):
        raise ValueError("null must be 'signatures' or 'random_modules'")
    if null == "random_modules" and not n_random:
        raise ValueError("null='random_modules' needs n_random > 0")


def reversal_compounds(lib: LincsLibrary, networks: LincsNetworks, module: Module, cells: "str | Sequence[str] | None" = None,
                       lineage: "str | Sequence[str] | None" = None, times: Optional[Sequence[float]] = (24,), min_dose: Optional[float] = None,
                       dose: str = "pool", integrate: str = "stouffer", summary: str = "maxquantile", weight: Optional[str] = None,
                       null: str = "signatures", n_random: int = 1000, min_cells: int = 1, regulators: Optional[Sequence[str]] = None, size: int = 1500, n_jobs: int = 1,
                       seed: int = 0, qc_pass: bool = True, order: str = "module", p: str = "empirical", n_perm: int = 100_000,
                       network_map=None) -> ReversalResult:
    """Which compounds invert the module in the chosen cell lines?

    For every compound signature the protein activity of all regulators (aREA over the networks) is tested against the module (:func:`module_reversal`); the standardised
    result ``z`` (negative = inversion) of the signatures is integrated

    1. **within a cell line** over the doses and replicates of a compound (``integrate="stouffer"``, default: Stouffer's method as in Alvarez 2018, ``sum(w z) / sqrt(sum(w^2))``;
       ``"median"``: the median), optionally weighted by the signature strength (``weight="ss"``, :meth:`~pyrea.LincsLibrary.signature_strength`; the weaker a signature, the less it counts);
    2. **over the cell lines** with ``summary`` (CMap maximum-quantile statistic by default; ``"stouffer"``).

    ``dose``: ``"pool"`` all doses of a compound go into step 1; ``"min"`` / ``"max"`` only the lowest / highest dose of the compound in the cell line; ``"each"`` every dose is its own row
    (no integration over doses; the table has a ``dose`` column). ``times`` as in the other compound functions (24 h by default). ``null``: ``"signatures"`` (default)
    integrates ``z_rel``, the module NES standardised against the other signatures of the same cell line and time; ``"random_modules"`` integrates ``z``, the NES standardised against ``n_random``
    random modules of the same size (see the module docstring: too narrow for a coherent module).
    ``p``: ``"empirical"`` (default) the p of the summary from the pooled per-line values; ``"permutation"`` shuffles the signatures among the compounds within every cell line
    and time (``n_perm``, default 100 000; counters only), repeats integration and summary, and gives ``p_inversion`` / ``p_mimic`` and the BH values ``q_inversion`` / ``q_mimic``
    (``p`` is two-sided, ``q`` from it); needs ``order="module"`` and ``integrate="stouffer"``. The smallest attainable q is ``N / (n_perm + 1)`` (a warning if that is >= 0.05).
    ``order``: ``"module"`` (default) tests the module on every signature and integrates the results (above); ``"activity"`` first integrates the **regulator activity** (NES) of
    the signatures of a compound within the cell line (Stouffer or median, ``weight`` as above; per dose with ``dose="each"``), then tests the module once on this integrated
    profile and standardises against the profiles of the other compounds of the cell line and time (less noise per test; opposite effects of different doses can cancel).
    The module regulators must be regulators of ``networks`` (``module.regulators`` vs ``networks.regulators()``): all regulators of the networks form the ranking (``regulators`` limits it).
    ``network_map`` (dict cell line or lineage -> network names, see :meth:`~pyrea.LincsLibrary.activity`): every signature is measured with the network(s) of its own cell line; **cell lines
    that are not in the map are left out** (no network of their own). The cell lines used are in ``meta["cells"]``.
    """
    _check(dose, integrate, weight, null, n_random, order, p)
    sel = lib.signatures("cp", cell=cells, lineage=lineage, times=None if times is None else list(times), min_dose=min_dose, qc_pass=qc_pass)
    sel = _mapped(sel, network_map)
    if sel.empty:
        raise ValueError("No compound signatures for this selection")
    sel = sel.assign(pid=(sel["pert_id"] if "pert_id" in sel else sel["pert"]).astype(str))
    tab, bycell, sig = _reversal_core(lib, networks, module, sel, "pid", dose, integrate, summary, weight, null, n_random, min_cells, regulators, size, n_jobs, seed, order=order, p=p, n_perm=n_perm, network_map=network_map)
    info = lib.compound_info(tab["key"])
    tab = tab.rename(columns={"key": "pert_id"})
    tab.insert(1, "compound", info["cmap_name"].to_numpy())
    tab["moa"], tab["target"] = info["moa"].to_numpy(), info["target"].to_numpy()
    tab = tab.sort_values("z").reset_index(drop=True)
    bycell = bycell.rename(columns={"key": "pert_id"})
    bycell.insert(1, "compound", lib.compound_info(bycell["pert_id"])["cmap_name"].to_numpy())
    sig = sig.rename(columns={"key": "pert_id"})
    meta = {"dose": dose, "integrate": integrate, "summary": summary, "weight": weight, "null": null, "order": order, "p": p, "n_perm": n_perm, "times": None if times is None else list(times), "n_random": n_random,
            "n_signatures": len(sig), "cells": sorted(sel["cell"].unique()), "module": repr(module), "what": "compounds"}
    return ReversalResult(tab, bycell, sig.reset_index(names="sig_id"), module, meta)


def reversal_genes(lib: LincsLibrary, networks: LincsNetworks, module: Module, kinds: Sequence[str] = ("xpr", "oe"), cells: "str | Sequence[str] | None" = None,
                   lineage: "str | Sequence[str] | None" = None, integrate: str = "stouffer", summary: str = "maxquantile", weight: Optional[str] = None,
                   null: str = "signatures", n_random: int = 1000, min_cells: int = 1, regulators: Optional[Sequence[str]] = None, size: int = 1500, n_jobs: int = 1,
                   seed: int = 0, qc_pass: bool = True, order: str = "module", p: str = "empirical", n_perm: int = 100_000,
                       network_map=None) -> ReversalResult:
    """Which genetic perturbations invert (``xpr``: knockout) or mimic the module, and which genes mimic it when overexpressed (``oe``)? As :func:`reversal_compounds` for the
    perturbation of a gene: the module NES of every signature is standardised within cell line and kind, the signatures of a gene (constructs, replicates) in a cell line are
    integrated (Stouffer or median), the cell lines summarised (CMap statistic). The table has one row per gene and ``kind``; ``in_module`` flags the genes of the module itself. A **knockout that
    inverts** the module and an **overexpression that mimics** it point at upstream drivers of the state.

    ``kinds``: ``"xpr"`` (CRISPR knockout), ``"oe"`` (overexpression), ``"sh"`` (shRNA constructs) and ``"shcgs"`` (shRNA consensus gene signatures; they have no QC code and are not
    filtered). Do not give ``"sh"`` and ``"shcgs"`` together: the consensus is built from the constructs, a gene would be counted twice.
    ``network_map`` as in :func:`reversal_compounds` (cell lines without a network of their own are left out; this holds for ``sh`` and ``shcgs`` as well)."""
    _check("pool", integrate, weight, null, n_random, order, p)
    parts, rows = [], []
    for kind in kinds:
        s = _mapped(lib.signatures(kind, cell=cells, lineage=lineage, qc_pass=qc_pass), network_map)
        if s.empty:
            continue
        parts.append(s.assign(key=s["pert"].astype(str), kind_=s["kind"]))
    if not parts:
        raise ValueError(f"No signatures of the kinds {list(kinds)} for this selection")
    sel = pd.concat(parts)
    tab, bycell, sig = _reversal_core(lib, networks, module, sel, "key", "pool", integrate, summary, weight, null, n_random, min_cells, regulators, size, n_jobs, seed,
                                      extra_group=("kind_",), order=order, p=p, n_perm=n_perm, network_map=network_map)
    tab = tab.rename(columns={"key": "gene", "kind_": "kind"})
    tab["in_module"] = tab["gene"].str.upper().isin([g.upper() for g in module.regulators])
    tab = tab.sort_values("z").reset_index(drop=True)
    bycell = bycell.rename(columns={"key": "gene", "kind_": "kind"})
    sig = sig.rename(columns={"key": "gene", "kind_": "kind"})
    meta = {"dose": "pool", "integrate": integrate, "summary": summary, "weight": weight, "null": null, "order": order, "p": p, "n_perm": n_perm, "kinds": list(kinds), "n_random": n_random, "n_signatures": len(sig),
            "cells": sorted(sel["cell"].unique()), "module": repr(module), "what": "genes"}
    return ReversalResult(tab, bycell, sig.reset_index(names="sig_id"), module, meta)


def module_fidelity(module: Module, activity: pd.DataFrame, reference: Optional[Sequence[str]] = None, n_random: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Does a cell line (or tumour) carry the module in its baseline activity (OncoMatch, Mundi 2023)? ``activity`` is regulators x lines (NES, e.g. :func:`pyrea.cell_line_activity`);
    every regulator is turned into a differential activity (z across ``reference`` columns, default: all columns) and the module is tested with aREA. Returns one row per line:
    ``nes`` (positive: the line has the state of the module), ``z`` (against random modules), ``p_same`` (one-sided empirical p of the same state), ``p_analytic``, sorted by ``nes``."""
    ref = activity if reference is None else activity[list(reference)]
    mu, sd = ref.mean(axis=1), ref.std(axis=1).replace(0, np.nan)
    D = activity.sub(mu, axis=0).div(sd, axis=0)
    r = module_reversal(D, module, n_random=n_random, seed=seed)
    out = r.rename(columns={"p_mimic": "p_same", "p_inversion": "p_opposite"})
    out["p_analytic"] = 1 - out["p_analytic"]                           # one-sided: the line has the state of the module
    return out.sort_values("nes", ascending=False)
