"""Loader for the PRISM Repurposing drug screens of the DepMap portal (Corsello et al., Nat Cancer 2020).

Two datasets are read into one shape, **cell lines (``ModelID``, ACH-...) x compounds**:

- the **primary** screen (:func:`read_prism_primary`): ~4 500 compounds, one dose (2.5 uM), replicate-collapsed log2 fold change against DMSO
  (more negative = stronger loss of viability);
- the **secondary** screen (:func:`read_prism_secondary`): 8-dose curves, area under the curve (``auc``, lower = more sensitive), ``ic50`` and ``ec50``.

Compounds are identified by ``compound_id``, the first 13 characters of the Broad id (``BRD-K12345678``), i.e. without the batch suffix. This is also
how compounds are named in LINCS (``pert_id``), so a LINCS result (:func:`pyrea.tf_in_compounds`, column ``pert_id``) joins directly.

The files are downloaded from the DepMap portal (PRISM Repurposing) and are not part of the package.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np
import pandas as pd

__all__ = ["PrismData", "read_prism_primary", "read_prism_secondary"]

_INFO = ("name", "moa", "target", "phase", "indication", "disease.area")
#: priority of the screens of the secondary file when a compound was measured in several (the README recommends MTS010)
SECONDARY_SCREENS = ("MTS010", "MTS006", "MTS005", "HTS002")


@dataclass
class PrismData:
    """Drug response of cell lines.

    ``matrix``: ``ModelID`` x ``compound_id`` (values see ``measure``). ``compounds``: one row per ``compound_id`` with ``name``, ``moa``, ``target``,
    ``phase``, ``indication`` and ``screen`` (the screen(s) the values come from). ``lines``: one row per ``ModelID`` with ``ccle_name``,
    ``primary_tissue`` and the STR flag. ``kind``: ``"primary"`` / ``"secondary"``; ``measure``: ``"logfold_change"``, ``"auc"``, ``"log10_ic50"``,
    ``"log10_ec50"``. For all measures **lower = more sensitive** except the number of lines in ``n_lines``.
    """

    matrix: pd.DataFrame
    compounds: pd.DataFrame
    lines: pd.DataFrame
    kind: str
    measure: str
    meta: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        return (f"PrismData({self.kind}, {self.measure}: {self.matrix.shape[0]} cell lines x {self.matrix.shape[1]} compounds, "
                f"{self.matrix.notna().mean().mean():.0%} filled)")

    def restrict(self, models: Optional[Sequence[str]] = None, compounds: Optional[Sequence[str]] = None, min_lines: int = 0,
                 min_compounds: int = 0) -> "PrismData":
        """Keep the cell lines ``models`` / compounds (ids or names) and drop compounds with fewer than ``min_lines`` values (and cell lines with
        fewer than ``min_compounds``)."""
        m = self.matrix
        if models is not None:
            m = m.loc[m.index.intersection(list(models))]
        if compounds is not None:
            names = set(map(str, compounds))
            keep = [c for c in m.columns if c in names or self.compounds.loc[c, "name"] in names]
            m = m[keep]
        m = m.loc[:, m.notna().sum() >= min_lines]
        m = m.loc[m.notna().sum(axis=1) >= min_compounds]
        return PrismData(m, self.compounds.reindex(m.columns), self.lines.reindex(m.index), self.kind, self.measure, dict(self.meta))

    def find(self, text: str) -> pd.DataFrame:
        """Compounds whose name, mechanism of action or target contains ``text`` (case-insensitive)."""
        c = self.compounds
        hit = np.zeros(len(c), dtype=bool)
        for col in ("name", "moa", "target"):
            if col in c:
                hit |= c[col].fillna("").str.contains(text, case=False, regex=False).to_numpy()
        return c[hit]


def _compound_id(broad_id: pd.Series) -> pd.Series:
    return broad_id.astype(str).str.slice(0, 13)


def _find(folder: Path, stem: str) -> Path:
    for cand in (folder / f"{stem}.csv", folder / f"{stem}.csv.gz"):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"{stem}.csv not found in {folder}")


def _lines(folder: Path, prefix: str, models: Sequence[str], drop_failed_str: bool) -> pd.DataFrame:
    f = _find(folder, f"{prefix}-screen-cell-line-info")
    info = pd.read_csv(f)
    info = info.drop_duplicates("depmap_id").set_index("depmap_id")
    ok = info["passed_str_profiling"].astype(str).str.upper().eq("TRUE") if "passed_str_profiling" in info else pd.Series(True, index=info.index)
    out = info.reindex(pd.Index(models))[["ccle_name", "primary_tissue", "secondary_tissue"]].copy()
    out["passed_str"] = ok.reindex(out.index).eq(True).to_numpy()
    return out


def _first(s: pd.Series):
    s = s.dropna()
    s = s[s.astype(str).str.upper() != "NA"]
    return s.iloc[0] if len(s) else np.nan


def read_prism_primary(source: "str | Path", dose: Optional[tuple] = (2.0, 3.0), screens: Optional[Sequence[str]] = None,
                       drop_failed_str: bool = True) -> PrismData:
    """Read the replicate-collapsed primary screen.

    Parameters
    ----------
    source : folder
        With ``primary-screen-replicate-collapsed-logfold-change.csv``, ``primary-screen-replicate-collapsed-treatment-info.csv`` and
        ``primary-screen-cell-line-info.csv``.
    dose : (low, high) in uM, or None
        Only conditions within the window are used (default 2.0-3.0 uM: the 2.5 uM of the screen; the rare other doses are left out). ``None`` keeps all.
    screens : sequence of str, optional
        Only these ``screen_id`` (``"HTS"``, ``"MTS004"``).
    drop_failed_str : bool
        Leave out cell lines that did not pass STR profiling.

    Returns
    -------
    PrismData
        ``matrix``: log2 fold change against DMSO, the mean over the conditions (batches, screens) of a compound.
    """
    folder = Path(source)
    mat = pd.read_csv(_find(folder, "primary-screen-replicate-collapsed-logfold-change"), index_col=0)
    mat.index.name = "ModelID"
    tr = pd.read_csv(_find(folder, "primary-screen-replicate-collapsed-treatment-info")).drop_duplicates("column_name").set_index("column_name")
    miss = mat.columns.difference(tr.index)
    if len(miss):
        warnings.warn(f"{len(miss)} columns of the matrix are not in the treatment info and are left out")
    tr = tr.reindex(mat.columns.intersection(tr.index))
    tr["compound_id"] = _compound_id(tr["broad_id"])
    keep = pd.Series(True, index=tr.index)
    if dose is not None:
        keep &= tr["dose"].between(dose[0], dose[1])
    if screens is not None:
        keep &= tr["screen_id"].isin(list(screens))
    tr = tr[keep]
    if tr.empty:
        raise ValueError("No condition left after the dose / screen selection")
    lines = _lines(folder, "primary", mat.index, drop_failed_str)
    rows = lines.index[lines["passed_str"]] if drop_failed_str else lines.index
    mat = mat.loc[rows, tr.index]
    out = mat.T.groupby(tr["compound_id"].to_numpy()).mean().T
    out.columns.name = "compound_id"
    comp = tr.groupby("compound_id").agg({**{c: _first for c in _INFO if c in tr}, "screen_id": lambda s: ",".join(sorted(set(s))),
                                          "dose": "median", "broad_id": "nunique"})
    comp = comp.rename(columns={"screen_id": "screen", "broad_id": "n_batches"}).reindex(out.columns)
    return PrismData(out, comp, lines.loc[out.index], "primary", "logfold_change",
                     {"dose": dose, "n_conditions": len(tr), "dropped_str": int((~lines["passed_str"]).sum()) if drop_failed_str else 0})


def read_prism_secondary(source: "str | Path", screens: Sequence[str] = ("MTS010", "MTS006", "MTS005"), measure: str = "auc",
                         min_r2: Optional[float] = None, drop_failed_str: bool = True) -> PrismData:
    """Read the dose-response parameters of the secondary screen.

    Parameters
    ----------
    source : folder
        With ``secondary-screen-dose-response-curve-parameters.csv`` and ``secondary-screen-cell-line-info.csv``.
    screens : sequence of str
        Screens in order of priority. A compound measured in several screens is taken from the first one (the README recommends ``MTS010``).
        The file also holds the primary screen in curve form (``HTS002``, 1 395 compounds); it is not used by default so that the primary data are not
        counted twice; add ``"HTS002"`` to use it.
    measure : {"auc", "ic50", "ec50"}
        ``auc``: area under the viability curve (lower = more sensitive; ~1 = no effect). ``ic50`` / ``ec50`` are returned as log10 (uM), missing where
        the curve does not reach the level.
    min_r2 : float, optional
        Leave out curves with a lower r². Not applied by default: curves of inactive compounds are flat and have a low r² although their AUC is valid, so
        a filter removes inactive combinations and biases the data towards sensitive ones. 24 % of all curves have a negative r².
    drop_failed_str : bool
        Leave out cell lines that did not pass STR profiling.
    """
    if measure not in ("auc", "ic50", "ec50"):
        raise ValueError("measure must be 'auc', 'ic50' or 'ec50'")
    folder = Path(source)
    cols = ["broad_id", "depmap_id", "screen_id", "auc", "ic50", "ec50", "r2", "name", "moa", "target", "phase", "indication", "passed_str_profiling"]
    f = _find(folder, "secondary-screen-dose-response-curve-parameters")
    d = pd.read_csv(f, usecols=lambda c: c in cols, low_memory=False)
    d = d[d["screen_id"].isin(list(screens))]
    if d.empty:
        raise ValueError(f"No rows of the screens {list(screens)}")
    if drop_failed_str and "passed_str_profiling" in d:
        d = d[d["passed_str_profiling"].astype(str).str.upper().eq("TRUE")]
    if min_r2 is not None:
        d = d[d["r2"] >= min_r2]
    d = d.assign(compound_id=_compound_id(d["broad_id"]))
    rank = {s: i for i, s in enumerate(screens)}
    best = d.assign(_r=d["screen_id"].map(rank)).groupby("compound_id")["_r"].transform("min")
    d = d[d["_r"].eq(best)] if "_r" in d else d[d["screen_id"].map(rank).eq(best)]
    val = d[measure]
    if measure != "auc":
        val = np.log10(val.where(val > 0))
    d = d.assign(value=val)
    mat = d.groupby(["depmap_id", "compound_id"])["value"].mean().unstack()
    mat.index.name = "ModelID"
    comp = d.groupby("compound_id").agg({**{c: _first for c in _INFO if c in d}, "screen_id": lambda s: ",".join(sorted(set(s)))}).rename(columns={"screen_id": "screen"})
    comp = comp.reindex(mat.columns)
    lines = _lines(folder, "secondary", mat.index, drop_failed_str)
    name = {"auc": "auc", "ic50": "log10_ic50", "ec50": "log10_ec50"}[measure]
    return PrismData(mat, comp, lines.reindex(mat.index), "secondary", name, {"screens": list(screens), "min_r2": min_r2})
