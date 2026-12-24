"""Regulator activity in LINCS L1000 signatures: overexpression (OE), CRISPR knockout (XPR) and compound (CP) perturbations.

The level 5 signatures of the CLUE ``beta`` release (``level5_beta_trt_{oe,xpr,cp}_n..x12328.gctx``: moderated z-scores of 12 328 genes per
signature) are read from disk in blocks (:class:`LincsLibrary`, HDF5 via ``h5py``, nothing is loaded into memory as a whole). The activity of a
regulator in a signature is its aREA enrichment score (:func:`pyrea.area_nes`, identical to ``viper``): the signatures are already differential, so
no further signature step is needed. Several networks are integrated like metaVIPER (:func:`pyrea.metaviper`); the networks (:class:`LincsNetworks`)
can be chosen per cell line or lineage, so analyses specific for a tumour type are possible.

Questions this answers for a candidate (e.g. ZEB1 or ZCCHC24):

- :func:`tf_response`: does the activity of the regulator fall when its own gene is knocked out (XPR) and rise when it is overexpressed (OE)?
- :func:`perturbation_targets`: which other regulators change when the gene is perturbed (top X)?
- :func:`perturbed_by`: for a regulator whose gene has no perturbation: the perturbation of which genes changes its activity most?
- :func:`tf_in_compounds`: which compounds raise or lower its activity, and which mechanisms of action are enriched?
- :func:`compound_targets`: the reverse: which regulators does a compound change?
- :func:`module_effects` / :func:`module_compounds`: the same questions for a module (weighted mean NES) of several regulators.
- :func:`effect_concordance`: do two regulators respond alike to the same perturbations, more than random regulator pairs of the network?
"""

from __future__ import annotations

import hashlib
import pickle
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, false_discovery_control, mannwhitneyu, norm, spearmanr

from .area_numpy import compact_regulons, metaviper, rank_transform, _nes_of

__all__ = ["LincsLibrary", "LincsNetworks", "RankedEffects", "TfResponse", "tf_response", "perturbation_targets", "perturbed_by",
           "perturbation_specificity", "tf_in_compounds", "compound_set_enrichment", "effect_concordance", "EffectConcordance", "DEFAULT_LINEAGE_MAP", "scan_regulators", "module_score", "module_effects", "module_compounds", "compound_targets", "CompoundMatrices", "signature_strength"]

_KINDS = {"trt_oe": "oe", "trt_xpr": "xpr", "trt_cp": "cp", "oe": "oe", "xpr": "xpr", "cp": "cp"}
_REQUIRED = ("sig_id", "cell_iname")
_SIG_COLUMNS = ("sig_id", "pert_type", "cell_iname", "cmap_name", "pert_iname", "pert_id", "pert_idose", "pert_itime", "pct_self_rank_q25", "tas",
                "cc_q75", "qc_pass", "is_hiq", "nsample", "ss_ngene")


def _read_table(x, usecols=None) -> pd.DataFrame:
    if isinstance(x, pd.DataFrame):
        return x.copy()
    if usecols is not None:                                   # the real siginfo has 1.2 million rows and 40 columns: read what is needed
        header = pd.read_csv(x, sep="\t", nrows=0).columns
        usecols = [c for c in header if c in usecols]
    return pd.read_csv(x, sep="\t", low_memory=False, usecols=usecols)


def _number(s) -> float:
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(s))
    return float(m.group()) if m else np.nan


def _bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    q = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if ok.sum():
        q[ok] = false_discovery_control(p[ok], method="bh")
    return q


# ---------------------------------------------------------------------- the library of signatures
# Tissue of cell lines whose ``cell_lineage`` is "unknown" in cellinfo_beta.txt and that are not in CCLE/DepMap (checked against DepMap ``Model.csv``: only
# HAP1 is). Immortalised, normal or well-known lines; patient-derived pools (XC.*, MCLF*), iPS and stem cells stay unknown. Names are those of the LINCS lineages.
DEFAULT_LINEAGE_MAP = {
    "HEK293T": "kidney", "HPTEC": "kidney", "AALE": "lung", "1HAE": "lung", "HUH751": "liver", "LHSAR": "prostate", "C42": "prostate",
    "HME": "breast", "HMELZ": "breast", "HAP1": "haematopoietic_and_lymphoid_tissue", "CD34": "haematopoietic_and_lymphoid_tissue",
}
_UNKNOWN_LINEAGE = {"", "unknown", "nan", "none"}


class LincsLibrary:
    """Signatures of the LINCS L1000 level 5 files, read from disk on demand.

    Parameters
    ----------
    siginfo : path or DataFrame
        ``siginfo_beta.txt`` (tab-separated): at least ``sig_id`` and ``cell_iname`` and the name of the perturbation (``pert_iname`` or
        ``cmap_name``: the gene symbol of an OE / XPR signature, the name of a compound); optional ``pert_type`` (signatures whose type does not fit the
        file, e.g. controls, are left out), ``pert_id``, ``pert_idose``, ``pert_itime`` (strings such as ``"10 uM"`` and ``"24 h"``, also read as
        numbers) and the quality columns ``qc_pass`` / ``is_hiq`` / ``pct_self_rank_q25`` / ``tas``. Only the columns named here are read from a file
        (the beta file has 40 columns and 1.2 million rows). Only signatures found in the given matrix files are kept.
    geneinfo : path or DataFrame
        ``geneinfo_beta.txt``: ``gene_id`` (the row ids of the matrices), ``gene_symbol``, optional ``feature_space``.
    oe, xpr, cp : path, optional
        The ``.gctx`` files (overexpression, CRISPR knockout, compound).
    cellinfo : path or DataFrame, optional
        ``cellinfo_beta.txt``: ``cell_iname``, ``cell_lineage``, ``primary_disease`` (for lineage selections and ``network_map``).
    compoundinfo : path or DataFrame, optional
        ``compoundinfo_beta.txt``: ``pert_id``, ``cmap_name``, ``target``, ``moa`` (annotation of compound results).
    lineage_map : mapping cell line -> lineage, optional
        Lineage for cell lines whose ``cell_lineage`` is unknown in ``cellinfo`` (81 of 245 in the beta file, mostly patient-derived pools, normal and
        stem cells that are not in CCLE). ``None``: :data:`DEFAULT_LINEAGE_MAP` (HEK293T, AALE, HUH751, LHSAR, ...); a mapping replaces the default for the
        lines it names (it also overrides known lineages); ``{}`` switches the completion off.
    qc_pass : bool
        **Standard quality filter** (default ``True``): signatures with a CLUE ``qc_pass`` below ``qc_min`` (default: ``qc_pass > 0``) are removed when the
        library is built, so that nothing in pyrea (selections, activity, scans, caches) ever sees them. What was removed is documented in :attr:`qc_report`
        (per kind) and :attr:`qc_by_cell`. ``False`` keeps all signatures (``signatures(qc_pass=True)`` can still filter per call). Without a ``qc_pass``
        column in ``siginfo`` nothing is filtered.
    qc_min : int
        The smallest ``qc_pass`` that counts as passed (default 1, i.e. ``qc_pass > 0``). In the beta file ``qc_pass`` is 1 (passed) or 0 (failed) for compounds
        and overexpression; knockouts also have 1 884 signatures with 2 and 1 840 with 3 (LCLC103H and HCC1806 only). These are not failures: all of them
        are ``is_hiq`` and they have the highest replicate correlation of the knockouts (median ``cc_q75`` 0.30 against 0.21 for 1 and 0.17 for 0).

    Attributes
    ----------
    sig : DataFrame
        One row per signature (index ``sig_id``): ``kind`` (``"oe"``, ``"xpr"``, ``"cp"``), ``pert`` (gene or compound name), ``cell``,
        ``lineage``, ``disease``, ``dose``, ``time`` (numbers, if the columns exist), ``pert_id`` and all columns of ``siginfo``.
    genes : pd.Index
        Gene symbols of the rows of the matrices (duplicated symbols are dropped, the first is kept).
    qc_report : DataFrame
        Per kind: ``n_total`` in the files, ``n_passed``, ``n_excluded`` and ``share_passed`` (None without a ``qc_pass`` column).
    qc_by_cell : DataFrame
        The same per cell line (columns ``(kind, n_total / n_passed)``).
    """

    def __init__(self, siginfo, geneinfo, oe=None, xpr=None, cp=None, cellinfo=None, compoundinfo=None, lineage_map=None, qc_pass: bool = True,
                 qc_min: int = 1):
        self.files = {k: Path(v) for k, v in (("oe", oe), ("xpr", xpr), ("cp", cp)) if v is not None}
        if not self.files:
            raise ValueError("Give at least one of oe, xpr, cp (a .gctx file)")
        si = _read_table(siginfo, _SIG_COLUMNS)
        miss = [c for c in _REQUIRED if c not in si.columns]
        if "pert_iname" not in si.columns and "cmap_name" not in si.columns:
            miss.append("pert_iname or cmap_name")
        if miss:
            raise ValueError(f"siginfo lacks the columns {miss}; it has {list(si.columns)[:15]}")
        if "pert_iname" not in si.columns:
            si["pert_iname"] = si["cmap_name"]
        si = si.drop_duplicates("sig_id").set_index("sig_id")
        gi = _read_table(geneinfo)
        if not {"gene_id", "gene_symbol"} <= set(gi.columns):
            raise ValueError("geneinfo needs the columns gene_id and gene_symbol")
        sym = gi.assign(gene_id=gi["gene_id"].astype(str)).drop_duplicates("gene_id").set_index("gene_id")
        self._cols, parts = {}, []
        import h5py
        for kind, f in self.files.items():
            with h5py.File(f, "r") as h:
                ids = pd.Index(np.char.decode(h["/0/META/COL/id"][:].astype("S")))
                rows = pd.Index(np.char.decode(h["/0/META/ROW/id"][:].astype("S")))
                shape = h["/0/DATA/0/matrix"].shape
            if shape != (len(ids), len(rows)):
                raise ValueError(f"{f.name}: the matrix has the shape {shape}, expected (signatures, genes) = {(len(ids), len(rows))}")
            if kind == next(iter(self.files)):
                self._row_ids = rows
                self._row_perm = {kind: np.arange(len(rows))}
            elif rows.equals(self._row_ids):
                self._row_perm[kind] = np.arange(len(rows))
            elif rows.is_unique and set(rows) == set(self._row_ids):                 # the same genes in another order (the beta files differ)
                self._row_perm[kind] = rows.get_indexer(self._row_ids)
            else:
                raise ValueError(f"{f.name}: the genes (rows) differ from those of the other files")
            known = ids.isin(si.index)
            part = si.reindex(ids[known]).copy()
            if "pert_type" in part:                                   # drop e.g. control signatures stored in the file
                fits = part["pert_type"].astype(str).map(_KINDS).eq(kind).to_numpy()
                known[np.flatnonzero(known)[~fits]] = False
                part = part[fits]
            part["kind"] = kind
            part["file_row"] = np.flatnonzero(known)
            parts.append(part)
            self._cols[kind] = len(ids)
        sig = pd.concat(parts)
        sig["pert"] = sig["pert_iname"].astype(str)
        sig["cell"] = sig["cell_iname"].astype(str)
        sig["time"] = sig["pert_itime"].map(_number) if "pert_itime" in sig else np.nan
        sig["dose"] = sig["pert_idose"].map(_number) if "pert_idose" in sig else np.nan
        self.qc_report = self.qc_by_cell = None
        self._qc_min = int(qc_min)
        if "qc_pass" in sig.columns:
            ok = sig["qc_pass"] >= self._qc_min
            tot = sig.groupby("kind").size()
            self.qc_report = pd.DataFrame({"n_total": tot, "n_passed": ok.groupby(sig["kind"]).sum().astype(int)})
            self.qc_report["n_excluded"] = self.qc_report["n_total"] - self.qc_report["n_passed"]
            self.qc_report["share_passed"] = self.qc_report["n_passed"] / self.qc_report["n_total"]
            by = pd.DataFrame({"kind": sig["kind"], "cell": sig["cell_iname"].astype(str), "ok": ok})
            self.qc_by_cell = by.groupby(["cell", "kind"]).agg(n_total=("ok", "size"), n_passed=("ok", "sum")).unstack("kind", fill_value=0).astype(int)
            if qc_pass:
                sig = sig[ok]
                if sig.empty:
                    raise ValueError("No signature passed the quality filter (qc_pass)")
        self._qc_filtered = bool(qc_pass and self.qc_report is not None)
        syms = sym["gene_symbol"].reindex(self._row_ids)
        if syms.isna().any():
            raise ValueError(f"{int(syms.isna().sum())} gene ids of the matrices are not in geneinfo (e.g. {list(self._row_ids[syms.isna().to_numpy()][:3])})")
        keep = ~syms.duplicated().to_numpy()
        self._row_keep = np.flatnonzero(keep)
        self.genes = pd.Index(syms.to_numpy()[keep].astype(str))
        self.gene_space = (sym["feature_space"].reindex(self._row_ids).to_numpy()[keep] if "feature_space" in sym else None)
        self.cellinfo = None
        sig["lineage"] = ""
        sig["disease"] = ""
        if cellinfo is not None:
            ci = _read_table(cellinfo).drop_duplicates("cell_iname").set_index("cell_iname")
            self.cellinfo = ci
            if "cell_lineage" in ci:
                sig["lineage"] = sig["cell"].map(ci["cell_lineage"]).fillna("").astype(str)
            fill = pd.Series(DEFAULT_LINEAGE_MAP if lineage_map is None else {}, dtype=object)
            known = sig["lineage"].str.lower().isin(_UNKNOWN_LINEAGE)
            sig.loc[known, "lineage"] = sig.loc[known, "cell"].map(fill).fillna(sig.loc[known, "lineage"])
            if lineage_map:
                over = sig["cell"].map(pd.Series(dict(lineage_map), dtype=object))
                sig["lineage"] = over.fillna(sig["lineage"])
            if "primary_disease" in ci:
                sig["disease"] = sig["cell"].map(ci["primary_disease"]).fillna("").astype(str)
        self.compoundinfo = None
        if compoundinfo is not None:
            co = _read_table(compoundinfo).drop_duplicates("pert_id").set_index("pert_id")
            self.compoundinfo = co
        self.sig = sig
        if len(sig) == 0:
            raise ValueError("No signature of siginfo is in the matrix files (sig_id mismatch)")

    def __repr__(self) -> str:
        c = self.sig["kind"].value_counts().to_dict()
        qc = ""
        if self.qc_report is not None:
            qc = f"; QC: {int(self.qc_report['n_excluded'].sum())} excluded" if self._qc_filtered else "; QC filter off"
        return f"LincsLibrary({', '.join(f'{k}: {v} signatures' for k, v in c.items())}; {len(self.genes)} genes{qc})"

    # ------------------------------------------------------------------ selecting
    def signatures(self, kind: Optional[str] = None, gene: Optional[str] = None, cell: "str | Sequence[str] | None" = None,
                   lineage: "str | Sequence[str] | None" = None, compound: Optional[str] = None, exclude_gene: Optional[str] = None,
                   times: Optional[Sequence[float]] = None, min_dose: Optional[float] = None, qc_pass: Optional[bool] = None) -> pd.DataFrame:
        """Signatures (rows of ``sig``) of a kind (``"oe"``, ``"xpr"``, ``"cp"``), perturbed gene or compound (name or ``pert_id``), cell lines
        or lineages; ``times`` (hours) and ``min_dose`` for compounds; ``exclude_gene`` leaves the signatures of a gene out; ``qc_pass=True`` keeps the
        signatures that passed the CLUE quality control (``qc_pass`` at least ``qc_min``, i.e. > 0; no effect if siginfo has no such column). A library built with the standard
        filter (``qc_pass=True``, the default) only holds passed signatures, so this argument matters only for ``LincsLibrary(..., qc_pass=False)``."""
        s = self.sig
        if qc_pass and "qc_pass" in s.columns:
            s = s[s["qc_pass"] >= self._qc_min]
        if kind is not None:
            s = s[s["kind"] == _KINDS.get(kind, kind)]
        if gene is not None:
            s = s[s["pert"].str.upper() == str(gene).upper()]
        if exclude_gene is not None:
            s = s[s["pert"].str.upper() != str(exclude_gene).upper()]
        if compound is not None:
            s = s[(s["pert"].str.lower() == str(compound).lower()) | (s.get("pert_id", pd.Series("", index=s.index)).astype(str) == str(compound))]
        if cell is not None:
            s = s[s["cell"].isin([cell] if isinstance(cell, str) else list(cell))]
        if lineage is not None:
            s = s[s["lineage"].isin([lineage] if isinstance(lineage, str) else list(lineage))]
        if times is not None:
            s = s[s["time"].isin(list(times))]
        if min_dose is not None:
            s = s[s["dose"] >= min_dose]
        return s

    # ------------------------------------------------------------------ reading
    def _read_rows(self, kind: str, rows: np.ndarray, gap: int = 32) -> np.ndarray:
        import h5py
        order = np.argsort(rows, kind="stable")
        srt = rows[order]
        cols = self._row_perm[kind][self._row_keep]                            # columns of the file in the order of the genes
        out = np.empty((len(srt), len(cols)), dtype=np.float32)
        with h5py.File(self.files[kind], "r") as h:
            ds = h["/0/DATA/0/matrix"]
            i = 0
            while i < len(srt):
                j = i
                while j + 1 < len(srt) and srt[j + 1] - srt[j] <= gap:
                    j += 1
                block = ds[srt[i]:srt[j] + 1, :]
                out[i:j + 1] = block[srt[i:j + 1] - srt[i]][:, cols]
                i = j + 1
        res = np.empty_like(out)
        res[order] = out
        return res

    def read(self, sig_ids: Sequence[str]) -> pd.DataFrame:
        """Signatures as a DataFrame genes x ``sig_ids`` (float32)."""
        ids = list(sig_ids)
        if not ids:
            raise ValueError("No signatures given")
        missing = [i for i in ids if i not in self.sig.index]
        if missing:
            raise ValueError(f"Unknown signature id(s): {missing[:3]}")
        meta = self.sig.loc[ids]
        out = np.empty((len(ids), len(self.genes)), dtype=np.float32)
        for kind, g in meta.groupby("kind"):
            pos = meta.index.get_indexer(g.index)
            out[pos] = self._read_rows(kind, g["file_row"].to_numpy())
        return pd.DataFrame(out.T, index=self.genes, columns=ids)

    def signature_strength(self, sig_ids: Optional[Sequence[str]] = None, kind: Optional[str] = None, cells: "str | Sequence[str] | None" = None,
                           lineage: "str | Sequence[str] | None" = None, times: Optional[Sequence[float]] = None, size: int = 4000) -> pd.DataFrame:
        """Signature strength (SS) and an approximate transcriptional activity score (TAS) recomputed from the level 5 values (Subramanian et al. 2017).

        ``ss``: the number of the 978 landmark genes with ``|z * sqrt(nsample)| >= 2`` (the correction makes signatures of different replicate numbers
        comparable; ``nsample`` is the number of replicates in ``siginfo``, 1 if missing). Recomputed values agree with the ``ss_ngene`` column of the file
        (Spearman 0.94, MCF7) where it exists and fill the gap where it does not (the gastric lines of the project ``ASG``: ``ss_ngene``, ``tas`` and ``cc_q75``
        are 0 there, and ``nsample`` is 1: single measurements, no replicate consensus). ``tas = sqrt(ss * max(cc_q75, 0) / 978)`` is only given where the
        replicate correlation ``cc_q75`` is known (> 0), otherwise NaN.

        Parameters
        ----------
        sig_ids : sequence of str, optional
            Signatures; default: all signatures of the selection ``kind`` / ``cells`` / ``lineage`` / ``times`` (all signatures if none is given).

        Returns
        -------
        DataFrame indexed by ``sig_id``: ``kind``, ``cell``, ``time``, ``dose``, ``nsample``, ``ss`` (recomputed), ``ss_file`` (``ss_ngene``, NaN if missing or 0),
        ``cc_q75``, ``tas`` (recomputed), ``tas_file``.
        """
        if self.gene_space is None:
            raise ValueError("geneinfo has no feature_space column: the landmark genes are unknown")
        lm = np.asarray([str(x).lower() == "landmark" for x in self.gene_space])
        if lm.sum() == 0:
            raise ValueError("No landmark gene in the gene space of geneinfo")
        if sig_ids is None:
            ids = list(self.signatures(kind, cell=cells, lineage=lineage, times=times).index)
        else:
            ids = list(sig_ids)
        meta = self.sig.loc[ids]
        nrep = pd.to_numeric(meta["nsample"], errors="coerce") if "nsample" in meta else pd.Series(np.nan, index=meta.index)
        nrep = nrep.where(nrep >= 1, 1.0).fillna(1.0)
        ss = pd.Series(np.nan, index=ids)
        for block_ids, X in self.blocks(ids, size):
            z = X.to_numpy()[lm] * np.sqrt(nrep.loc[block_ids].to_numpy())[None, :]
            ss.loc[block_ids] = (np.abs(z) >= 2).sum(axis=0)
        out = pd.DataFrame({"kind": meta["kind"], "cell": meta["cell"], "time": meta["time"], "dose": meta["dose"], "nsample": nrep, "ss": ss.reindex(meta.index)})
        out["ss_file"] = pd.to_numeric(meta["ss_ngene"], errors="coerce").where(lambda x: x > 0) if "ss_ngene" in meta else np.nan
        cc = pd.to_numeric(meta["cc_q75"], errors="coerce").where(lambda x: x > 0) if "cc_q75" in meta else pd.Series(np.nan, index=meta.index)
        out["cc_q75"] = cc
        out["tas"] = np.sqrt(out["ss"] * cc / 978.0)
        out["tas_file"] = pd.to_numeric(meta["tas"], errors="coerce").where(lambda x: x > 0) if "tas" in meta else np.nan
        return out.loc[ids]

    def blocks(self, sig_ids: Sequence[str], size: int = 2000):
        """Yield ``(ids, matrix)`` blocks (genes x signatures) of at most ``size`` signatures; the ids are read in file order within a kind."""
        meta = self.sig.loc[list(sig_ids)]
        for kind, g in meta.groupby("kind", sort=False):
            g = g.sort_values("file_row")
            for a in range(0, len(g), size):
                part = g.iloc[a:a + size]
                yield list(part.index), pd.DataFrame(self._read_rows(kind, part["file_row"].to_numpy()).T, index=self.genes, columns=list(part.index))

    def compound_info(self, pert_ids: Iterable[str]) -> pd.DataFrame:
        """``cmap_name``, ``target`` and ``moa`` of compounds (empty strings if ``compoundinfo`` was not given)."""
        ids = list(pert_ids)
        if self.compoundinfo is None:
            return pd.DataFrame({"cmap_name": "", "target": "", "moa": ""}, index=ids)
        co = self.compoundinfo.reindex(ids)
        return pd.DataFrame({c: co[c].fillna("").astype(str) if c in co else "" for c in ("cmap_name", "target", "moa")}, index=ids)

    # ------------------------------------------------------------------ compound matrices
    def _compound_selection(self, cells, lineage, times, min_dose, dose, qc_pass):
        sel = self.signatures("cp", cell=cells, lineage=lineage, times=None if times is None else list(times), min_dose=min_dose, qc_pass=qc_pass)
        if sel.empty:
            raise ValueError("No compound signatures for this selection")
        if dose not in ("pool", "max", "each"):
            raise ValueError("dose must be 'pool', 'max' or 'each'")
        pid = sel["pert_id"].astype(str) if "pert_id" in sel else sel["pert"].astype(str)
        sel = sel.assign(_cid=pid.to_numpy())
        split_time = sel["time"].nunique(dropna=False) > 1
        if dose == "max":
            top = sel.groupby(["cell", "_cid"])["dose"].transform("max")
            sel = sel[(sel["dose"] == top) | (sel["dose"].isna() & top.isna())]

        def key(c, d, t):
            k = c
            if dose == "each":
                k += f"|{d:g}uM" if pd.notna(d) else "|NA"
            if split_time:
                k += f"|{t:g}h" if pd.notna(t) else "|NA"
            return k

        return sel.assign(_key=[key(a, b, c) for a, b, c in zip(sel["_cid"], sel["dose"], sel["time"])]), split_time

    def _collapse(self, sel, reader, features, how, min_signatures, size):
        """Summarise the signatures of every column key (``_key``) in every cell line; ``reader(ids)`` returns features x signatures. A key is never
        split between two reads of at most ``size`` signatures."""
        mats, counts = {}, {}
        for cell, g in sel.groupby("cell", sort=True):
            g = g.sort_values(["_key", "file_row"])
            keys = g["_key"].to_numpy()
            starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
            ends = np.r_[starts[1:], len(g)]
            sizes = ends - starts
            cols, vals, n_sig, idx_box = [], [], [], []
            batch, batch_n = [], 0

            def flush():
                nonlocal batch, batch_n
                if not batch:
                    return
                ids = [i for k in batch for i in g.index[starts[k]:ends[k]]]
                X = reader(ids)
                idx_box.append(X.index)
                pos = 0
                for k in batch:
                    n = int(sizes[k])
                    blk = X.iloc[:, pos:pos + n]
                    vals.append((blk.median(axis=1) if how == "median" else blk.mean(axis=1)).to_numpy(dtype=np.float32))
                    cols.append(keys[starts[k]])
                    n_sig.append(n)
                    pos += n
                batch, batch_n = [], 0

            for k in np.flatnonzero(sizes >= min_signatures):
                if batch and batch_n + sizes[k] > size:
                    flush()
                batch.append(k)
                batch_n += int(sizes[k])
            flush()
            if cols:
                mats[str(cell)] = pd.DataFrame(np.column_stack(vals), index=features if features is not None else idx_box[-1], columns=cols)
                counts[str(cell)] = pd.Series(n_sig, index=cols, name="n_signatures")
        if not mats:
            raise ValueError(f"No compound with at least {min_signatures} signature(s) in a cell line")
        return mats, counts

    def _compound_info(self, sel, mats, dose, split_time):
        first = sel.drop_duplicates("_key").set_index("_key")
        allkeys = sorted({c for m in mats.values() for c in m.columns})
        ci = self.compound_info([k.split("|")[0] for k in allkeys])
        info = pd.DataFrame({"pert_id": [k.split("|")[0] for k in allkeys], "compound": ci["cmap_name"].to_numpy(), "moa": ci["moa"].to_numpy(),
                             "target": ci["target"].to_numpy()}, index=allkeys)
        info["dose"] = first["dose"].reindex(allkeys).to_numpy() if dose == "each" else np.nan
        info["time"] = first["time"].reindex(allkeys).to_numpy() if split_time else (float(sel["time"].iloc[0]) if sel["time"].notna().any() else np.nan)
        return info

    def compound_matrix(self, cells: "str | Sequence[str] | None" = None, lineage: "str | Sequence[str] | None" = None,
                        times: Optional[Sequence[float]] = (24,), min_dose: Optional[float] = None, dose: str = "pool", how: str = "median",
                        min_signatures: int = 1, size: int = 2000, qc_pass: bool = True) -> "CompoundMatrices":
        """One **genes x compounds matrix per cell line** of the level 5 compound signatures (the moderated z-scores of the file, no further processing).

        Several signatures of a compound in a cell line (replicates, doses, plates) are summarised per gene (``how``). The cell lines are kept
        apart: effects are cell-line specific and the files are standardised per plate, not across cell lines. The result feeds aREA directly
        (``pr.area_nes(cm["AGS"], regulon)``); for the activity of the compounds themselves see :meth:`compound_activity`.

        Parameters
        ----------
        cells, lineage : selection of the cell lines (``cells`` by name, ``lineage`` e.g. ``"stomach"``).
        times : hours (default ``(24,)``; ``None``: all). With more than one time in the selection the time becomes part of the column key.
        min_dose : keep only doses >= ``min_dose`` (uM).
        dose : {"pool", "max", "each"}
            ``"pool"``: all doses of a compound in one column; ``"max"``: only the highest dose of each compound in the cell line; ``"each"``: one column
            per compound and dose.
        how : {"median", "mean"}
            Summary over the signatures of a column.
        min_signatures : int
            Columns with fewer signatures are left out.
        size : int
            Signatures read at a time (memory: ~50 KB per signature); a compound is never split between reads.
        qc_pass : bool
            Keep only the signatures that passed the CLUE quality control.

        Returns
        -------
        :class:`CompoundMatrices`
        """
        if how not in ("median", "mean"):
            raise ValueError("how must be 'median' or 'mean'")
        sel, split_time = self._compound_selection(cells, lineage, times, min_dose, dose, qc_pass)
        mats, counts = self._collapse(sel, self.read, self.genes, how, min_signatures, size)
        return CompoundMatrices(mats, self._compound_info(sel, mats, dose, split_time), counts,
                                {"how": how, "dose": dose, "times": None if times is None else list(times), "min_dose": min_dose, "min_signatures": min_signatures,
                                 "n_signatures": len(sel), "value": "level 5 moderated z-score", "rows": "genes"})

    def compound_activity(self, networks: "LincsNetworks", cells: "str | Sequence[str] | None" = None, lineage: "str | Sequence[str] | None" = None,
                          times: Optional[Sequence[float]] = (24,), min_dose: Optional[float] = None, dose: str = "pool", how: str = "median",
                          regulators: Optional[Sequence[str]] = None, use: Optional[Sequence[str]] = None,
                          network_map: Optional[Mapping[str, Sequence[str]]] = None, mvws: float = 1.0, min_signatures: int = 1, size: int = 2000,
                          qc_pass: bool = True, n_jobs: int = 1) -> "CompoundMatrices":
        """One **regulators x compounds matrix of NES per cell line**: the aREA activity of every regulator (:meth:`activity`, all networks integrated like
        metaVIPER) in every signature, summarised per compound and cell line by the median (``how``) over replicates, doses and plates.

        Same selection arguments as :meth:`compound_matrix` (24 h by default). The values are NES, not standardised: use
        :meth:`CompoundMatrices.zscore` for the z of every regulator against the other compounds of the same cell line (what :func:`tf_in_compounds` ranks).
        ``regulators`` limits the rows (much faster); ``n_jobs`` threads for the ranking. All regulators of 23 networks need a few seconds per 100 signatures.
        """
        if how not in ("median", "mean"):
            raise ValueError("how must be 'median' or 'mean'")
        sel, split_time = self._compound_selection(cells, lineage, times, min_dose, dose, qc_pass)
        feats = {}

        def reader(ids):
            A = self.activity(ids, networks, regulators=regulators, use=use, network_map=network_map, mvws=mvws, size=size, n_jobs=n_jobs)
            feats["idx"] = A.index
            return A

        mats, counts = self._collapse(sel, reader, None, how, min_signatures, size)
        return CompoundMatrices(mats, self._compound_info(sel, mats, dose, split_time), counts,
                                {"how": how, "dose": dose, "times": None if times is None else list(times), "min_dose": min_dose, "min_signatures": min_signatures,
                                 "n_signatures": len(sel), "value": "NES (aREA, networks integrated like metaVIPER)", "rows": "regulators",
                                 "networks": list(networks.names if use is None else use)})

    # ------------------------------------------------------------------ activity
    def activity(self, sig_ids: Sequence[str], networks: "LincsNetworks", regulators: Optional[Sequence[str]] = None,
                 use: Optional[Sequence[str]] = None, network_map: Optional[Mapping[str, Sequence[str]]] = None, mvws: float = 1.0,
                 per_network: bool = False, size: int = 2000, n_jobs: int = 1):
        """Activity (NES) of regulators in signatures: aREA of every network, integrated like metaVIPER.

        Parameters
        ----------
        sig_ids : sequence of str
        networks : LincsNetworks
        regulators : sequence of str, optional
            Default: all regulators of the networks (``use``).
        use : sequence of str, optional
            Names of the networks to use (default: all).
        network_map : dict, optional
            ``cell line or lineage -> network names``: a signature is integrated over the networks of its cell line (looked up first) or of its
            lineage only (**tumour-line-specific** activity); signatures of cells that are not in the map use all of ``use``.
        mvws : float
            Weight exponent of metaVIPER (``w = |NES| ** mvws``).
        per_network : bool
            Return a dict network -> DataFrame instead of the integrated DataFrame.
        n_jobs : int
            Threads for the computation of the blocks (the ranking of 12 328 genes per signature is the slow step and runs ~2.5x faster with 4-8 threads;
            the file is still read by one thread). Each block in flight needs ~1 GB at ``size=4000``.

        Returns
        -------
        DataFrame regulators x signatures (the order of ``sig_ids``), or a dict.
        """
        ids = list(sig_ids)
        use = list(networks.names) if use is None else list(use)
        unknown = [n for n in use if n not in networks.regs]
        if unknown:
            raise ValueError(f"Unknown network(s) {unknown}; available: {networks.names}")
        meta = self.sig.loc[ids]
        sel = {n: {r: v for r, v in networks.regs[n].items() if regulators is None or r in set(map(str, regulators))} for n in use}
        regs = list(dict.fromkeys(r for n in use for r in sel[n]))
        if not regs:
            raise ValueError("None of the regulators is in the networks (with enough targets among the LINCS genes)")
        if regulators is not None:
            lost = sorted(set(map(str, regulators)) - set(regs))
            if lost:
                warnings.warn(f"Regulators without a usable regulon in the networks: {lost}")
        pos = {r: i for i, r in enumerate(regs)}
        allowed_all = None
        if network_map is not None:
            allowed_all = np.ones((len(use), len(ids)), dtype=bool)
            for j, (cell, lin) in enumerate(zip(meta["cell"], meta["lineage"])):
                names = network_map.get(cell, network_map.get(lin))
                if names is not None:
                    allowed_all[:, j] = [n in set(names) for n in use]
        out = np.full((len(regs), len(ids)), np.nan)
        per = {n: np.full((len(regs), len(ids)), np.nan) for n in use} if per_network else None
        col = {sid: j for j, sid in enumerate(ids)}
        def work(block_ids, Xb):
            t1, t2 = rank_transform(Xb)
            arr = np.full((len(use), len(regs), len(block_ids)), np.nan)
            for k, n in enumerate(use):
                for r, comp in sel[n].items():
                    arr[k, pos[r], :] = _nes_of(t1, t2, *comp)
            js = np.array([col[b] for b in block_ids])
            allowed = None if allowed_all is None else allowed_all[:, js]
            return js, arr, metaviper(arr, mvws=mvws, allowed=allowed)

        def store(res):
            js, arr, integ = res
            out[:, js] = integ
            if per_network:
                for k, n in enumerate(use):
                    per[n][:, js] = arr[k]

        if n_jobs <= 1:
            for block_ids, X in self.blocks(ids, size):
                store(work(block_ids, X.to_numpy()))
        else:
            from collections import deque
            from concurrent.futures import ThreadPoolExecutor
            pending = deque()
            with ThreadPoolExecutor(int(n_jobs)) as ex:
                for block_ids, X in self.blocks(ids, size):                    # the (single-threaded) file reading stays in this thread
                    pending.append(ex.submit(work, block_ids, X.to_numpy()))
                    while len(pending) > int(n_jobs):                          # at most n_jobs + 1 blocks in memory
                        store(pending.popleft().result())
                while pending:
                    store(pending.popleft().result())
        if per_network:
            return {n: pd.DataFrame(v, index=regs, columns=ids) for n, v in per.items()}
        return pd.DataFrame(out, index=regs, columns=ids)


@dataclass
class CompoundMatrices:
    """Result of :meth:`LincsLibrary.compound_matrix` (rows = genes) and :meth:`LincsLibrary.compound_activity` (rows = regulators): ``matrices`` (dict cell line -> DataFrame rows x compounds), ``compounds`` (one row per column key:
    ``pert_id``, ``compound`` name, ``moa``, ``target``, ``dose``, ``time``), ``n_signatures`` (dict cell line -> Series of the signatures per column),
    ``meta``. ``cm["AGS"]`` is the matrix of a cell line; ``cm.cells`` lists them; ``cm.stack()`` joins all into one genes x (cell|compound) matrix."""

    matrices: dict
    compounds: pd.DataFrame
    n_signatures: dict
    meta: dict = field(default_factory=dict)

    @property
    def cells(self) -> list:
        return list(self.matrices)

    def __getitem__(self, cell: str) -> pd.DataFrame:
        return self.matrices[cell]

    def __repr__(self) -> str:
        return "CompoundMatrices(" + ", ".join(f"{c}: {m.shape[1]} compounds" for c, m in self.matrices.items()) + f"; {len(self.matrices[next(iter(self.matrices))])} {self.meta.get('rows', 'genes')})"

    def zscore(self) -> "CompoundMatrices":
        """The same matrices with every row standardised across the compounds of its cell line (``(x - mean) / sd``): the z of a regulator (or gene) against the
        other compounds of the cell line, as ranked by :func:`tf_in_compounds`."""
        z = {c: m.sub(m.mean(axis=1), axis=0).div(m.std(axis=1).replace(0, np.nan), axis=0) for c, m in self.matrices.items()}
        return CompoundMatrices(z, self.compounds, self.n_signatures, {**self.meta, "value": "z across the compounds of the cell line"})

    def stack(self, sep: str = "|") -> pd.DataFrame:
        """All matrices side by side, columns ``cell|compound`` (a compound missing in a cell line is simply absent)."""
        return pd.concat({c: m for c, m in self.matrices.items()}, axis=1).set_axis(
            [f"{c}{sep}{k}" for c, m in self.matrices.items() for k in m.columns], axis=1)


# ---------------------------------------------------------------------- the networks
class LincsNetworks:
    """Regulons of several networks restricted to the genes of a :class:`LincsLibrary`.

    Parameters
    ----------
    library : LincsLibrary (or a sequence of gene symbols)
    networks : dict name -> path (``.rds``) or long-format regulon DataFrame, or a sequence of paths (named by the file stem)
        All networks are the default of every analysis; ``LincsLibrary.activity(use=...)`` and the ``networks=`` argument of the analyses select
        some (e.g. the network of a tumour type for the cell lines of that tumour type).
    minsize : int
        Minimum number of targets among the LINCS genes for a regulator to be used (VIPER's ``minsize``).
    regulators : sequence of str, optional
        Keep only these regulators (saves memory).
    cache_dir : path, optional
        The restricted regulons are cached per network (key: file, genes, ``minsize``, ``regulators``).
    regulon_reader : callable, optional
        ``reader(path) -> DataFrame`` instead of :func:`pyrea.read_regulon_rds`.

    Attributes
    ----------
    names : list of the network names; regs : dict network -> {regulator: (gene positions, mor, likelihood)}
    coverage : DataFrame, per network: regulators in the network, regulators usable (``minsize``) in LINCS.
    """

    def __init__(self, library, networks, minsize: int = 25, regulators: Optional[Sequence[str]] = None,
                 cache_dir: Union[str, Path, None] = None, regulon_reader=None):
        genes = list(library.genes if isinstance(library, LincsLibrary) else library)
        if isinstance(networks, Mapping):
            items = list(networks.items())
        else:
            items = [(Path(p).stem, p) for p in networks]
        if not items or len({n for n, _ in items}) != len(items):
            raise ValueError("Give networks with unique names (dict name -> path or DataFrame)")
        self.minsize, self.regs, rows = int(minsize), {}, []
        self.genes = genes                                         # the rows (gene order) the positions of the regulons refer to
        ghash = hashlib.sha1("|".join(genes).encode()).hexdigest()[:12]
        for name, item in items:
            f = None
            if cache_dir is not None and not isinstance(item, pd.DataFrame):
                st = Path(item).stat()
                key = hashlib.sha1(repr((str(Path(item).resolve()), st.st_size, st.st_mtime_ns, ghash, minsize,
                                         None if regulators is None else sorted(map(str, regulators)))).encode()).hexdigest()[:16]
                f = Path(cache_dir) / f"{''.join(c if c.isalnum() or c in '-_.' else '_' for c in str(name))}-{key}.pkl"
                if f.exists():
                    with open(f, "rb") as fh:
                        self.regs[str(name)], n_all = pickle.load(fh)
                    rows.append({"network": str(name), "n_regulators": n_all, "n_usable": len(self.regs[str(name)])})
                    continue
            if isinstance(item, pd.DataFrame):
                reg = item
            elif regulon_reader is not None:
                reg = regulon_reader(item)
            else:
                from .rbackend.regulon import read_regulon_rds
                reg = read_regulon_rds(item)
            n_all = int(reg["source"].nunique())
            self.regs[str(name)] = compact_regulons(reg, genes, minsize, regulators)
            rows.append({"network": str(name), "n_regulators": n_all, "n_usable": len(self.regs[str(name)])})
            if f is not None:
                f.parent.mkdir(parents=True, exist_ok=True)
                with open(f, "wb") as fh:
                    pickle.dump((self.regs[str(name)], n_all), fh)
        self.names = [r["network"] for r in rows]
        self.coverage = pd.DataFrame(rows)
        self._sizes = {n: {r: len(v[0]) for r, v in d.items()} for n, d in self.regs.items()}

    def __repr__(self) -> str:
        return f"LincsNetworks({len(self.names)} network(s), minsize={self.minsize})"

    def regulators(self) -> list:
        """All regulators with a usable regulon in at least one network."""
        return sorted({r for d in self.regs.values() for r in d})

    def tf_coverage(self, tf: str) -> pd.DataFrame:
        """Per network: the number of targets of ``tf`` among the LINCS genes (NaN: not usable, no regulon or below ``minsize``)."""
        return pd.DataFrame({"network": self.names, "n_targets": [self._sizes[n].get(tf, np.nan) for n in self.names]})


# ---------------------------------------------------------------------- results
@dataclass
class RankedEffects:
    """A ranked table of effects (result of :func:`perturbation_targets`, :func:`perturbed_by`, :func:`tf_in_compounds`).

    ``table``: one row per regulator / perturbed gene / compound, with ``z`` (Stouffer z over cell lines of the activity change, standardised within
    cell line: positive = activity rises), ``z_median``, ``n_cells``, ``n_signatures``, ``frac_same_sign`` (share of cell lines with the sign of
    ``z``) and for ``perturbed_by`` / ``tf_in_compounds`` a normal-approximation ``p`` and ``q`` (the signatures are not fully independent: a
    ranking, not a proof). ``meta``: the settings. ``up(n)`` / ``down(n)``: the n strongest rises / falls.
    """

    table: pd.DataFrame
    meta: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        return f"RankedEffects({len(self.table)} rows; {self.meta.get('what', '')})"

    def up(self, n: int = 25, **filters) -> pd.DataFrame:
        t = self._filter(**filters)
        return t.sort_values("z", ascending=False).head(n).reset_index(drop=True)

    def down(self, n: int = 25, **filters) -> pd.DataFrame:
        t = self._filter(**filters)
        return t.sort_values("z", ascending=True).head(n).reset_index(drop=True)

    def _filter(self, **filters) -> pd.DataFrame:
        t = self.table
        for k, v in filters.items():
            t = t[t[k] == v]
        return t


@dataclass
class TfResponse:
    """Result of :func:`tf_response`: ``table`` per signature (``nes``, ``expression_z`` of the gene itself, ``bg_percentile``,
    ``expected``), ``summary`` per kind, ``cells`` per kind and cell line (median activity and its percentile among the signatures of other
    genes in the same cell line), ``missing`` (kinds without signatures of the gene)."""

    table: pd.DataFrame
    summary: pd.DataFrame
    cells: pd.DataFrame
    missing: list = field(default_factory=list)


def _sample_background(lib: LincsLibrary, kind: str, cells: Iterable[str], exclude_gene: Optional[str], n: int, seed: int,
                       exclude_ids: Iterable[str] = (), qc_pass: bool = True) -> list:
    s = lib.signatures(kind, cell=sorted(set(cells)), exclude_gene=exclude_gene, qc_pass=qc_pass)
    s = s[~s.index.isin(set(exclude_ids))]
    if len(s) > n:
        s = s.sample(n, random_state=seed)
    return list(s.index)


# ---------------------------------------------------------------------- tf_response
def tf_response(lib: LincsLibrary, tf: str, networks: LincsNetworks, kinds: Sequence[str] = ("xpr", "oe"), cells: "str | Sequence[str] | None" = None,
                use: Optional[Sequence[str]] = None, network_map: Optional[Mapping[str, Sequence[str]]] = None, mvws: float = 1.0,
                background: int = 2000, seed: int = 0, qc_pass: bool = True) -> TfResponse:
    """Does the activity of a regulator fall when its gene is knocked out (XPR) and rise when it is overexpressed (OE)?

    The activity of ``tf`` is determined in the signatures of its own gene and compared with its activity in the signatures of **other genes in
    the same cell lines** (``background`` random signatures of the same kind): the question is not whether the activity changes but whether it
    changes more than by any perturbation. Expected direction: XPR negative, OE positive.

    Returns
    -------
    TfResponse
        ``table`` (per signature: ``nes``, ``expression_z`` of the gene itself, ``bg_percentile`` = share of the background in the same cell line
        with a lower activity, ``expected``: the activity moves in the expected direction), ``summary`` per kind (``n_signatures``, ``n_cells``,
        ``median_nes``, ``frac_expected`` of signatures and of cell lines, ``auc`` = probability that an own signature is more extreme in the
        expected direction than a background signature, ``z_cells`` / ``p_cells``: Stouffer over the cell lines of the percentile of the cell
        line's median activity among the background of that cell line, one-sided; ``expression_rho``: Spearman correlation of the gene's own level
        in the signature with the activity) and ``cells``.
    """
    rows, summ, cellrows, missing = [], [], [], []
    for kind in [_KINDS[k] for k in kinds]:
        own = lib.signatures(kind, gene=tf, cell=cells, qc_pass=qc_pass)
        if own.empty:
            missing.append(kind)
            continue
        expected = -1.0 if kind == "xpr" else 1.0
        act = lib.activity(list(own.index), networks, regulators=[tf], use=use, network_map=network_map, mvws=mvws).loc[tf]
        z = lib.read(list(own.index)).loc[tf] if tf in lib.genes else pd.Series(np.nan, index=own.index)
        bg_ids = _sample_background(lib, kind, own["cell"], tf, background, seed, qc_pass=qc_pass)
        if len(bg_ids) < 20:
            raise ValueError(f"Only {len(bg_ids)} background signatures of other genes in these cell lines")
        bg_act = lib.activity(bg_ids, networks, regulators=[tf], use=use, network_map=network_map, mvws=mvws).loc[tf]
        bg_cell = lib.sig.loc[bg_ids, "cell"]
        t = pd.DataFrame({"kind": kind, "cell": own["cell"], "time": own["time"], "nes": act, "expression_z": z.reindex(own.index)}, index=own.index)
        pooled = np.sort(bg_act.to_numpy())

        def pct(values, cell_names):
            res = []
            for v, c in zip(values, cell_names):
                b = bg_act[(bg_cell == c).to_numpy()].to_numpy()
                b = b if len(b) >= 20 else pooled
                res.append(float(np.mean(b < v) + 0.5 * np.mean(b == v)))
            return np.array(res)

        t["bg_percentile"] = pct(t["nes"], t["cell"])
        t["expected"] = np.sign(t["nes"]) == expected
        t.insert(0, "sig_id", t.index)
        rows.append(t)
        cm = t.groupby("cell")["nes"].median()
        cpct = pct(cm.to_numpy(), cm.index)
        zc = norm.ppf(np.clip(cpct, 1e-3, 1 - 1e-3)) * expected                         # in the expected direction: positive
        zs = zc.sum() / np.sqrt(len(zc))
        cellrows.append(pd.DataFrame({"kind": kind, "cell": cm.index, "n_signatures": t.groupby("cell").size().to_numpy(), "median_nes": cm.to_numpy(),
                                      "bg_percentile": cpct, "expected": np.sign(cm.to_numpy()) == expected}))
        own_dir = t["nes"].to_numpy() * expected
        bg_dir = bg_act.to_numpy() * expected
        u = mannwhitneyu(own_dir, bg_dir, alternative="greater")
        rho = spearmanr(t["expression_z"], t["nes"])[0] if t["expression_z"].notna().sum() >= 5 else np.nan
        summ.append({"kind": kind, "n_signatures": len(t), "n_cells": t["cell"].nunique(), "n_background": len(bg_ids), "median_nes": float(t["nes"].median()),
                     "frac_expected": float(t["expected"].mean()), "frac_cells_expected": float(np.mean(np.sign(cm.to_numpy()) == expected)),
                     "auc": float(u.statistic / (len(own_dir) * len(bg_dir))), "z_cells": float(zs), "p_cells": float(norm.sf(zs)),
                     "expression_rho": float(rho)})
    if not rows:
        raise ValueError(f"No signatures of {tf} for the kinds {list(kinds)}")
    return TfResponse(table=pd.concat(rows, ignore_index=True), summary=pd.DataFrame(summ), cells=pd.concat(cellrows, ignore_index=True), missing=missing)


# ---------------------------------------------------------------------- perturbation_targets
def perturbation_targets(lib: LincsLibrary, gene: str, networks: LincsNetworks, kind: str = "xpr", cells: "str | Sequence[str] | None" = None,
                         regulators: Optional[Sequence[str]] = None, use: Optional[Sequence[str]] = None,
                         network_map: Optional[Mapping[str, Sequence[str]]] = None, mvws: float = 1.0, background: int = 1500, min_cells: int = 1,
                         seed: int = 0, qc_pass: bool = True, summary: str = "maxquantile") -> RankedEffects:
    """Which regulators change their activity when ``gene`` is perturbed (``kind``: ``"xpr"`` knockout or ``"oe"`` overexpression)?

    The activity of all regulators of the networks (or ``regulators``) is determined in the signatures of the gene, each value is standardised
    against the activity of the same regulator in ``background`` signatures of **other genes in the same cell line** (``z`` per signature),
    the signatures of a cell line are summarised by their median and the cell lines by Stouffer's z. NES values of different regulators are not
    compared directly. Returns a :class:`RankedEffects` (``table`` with ``regulator``, ``z``, ``z_median``, ``n_cells``, ``n_signatures``, ``frac_same_sign``,
    ``self`` = the regulator of the perturbed gene itself; ``up()`` / ``down()``).
    """
    kind = _KINDS[kind]
    own = lib.signatures(kind, gene=gene, cell=cells, qc_pass=qc_pass)
    if own.empty:
        raise ValueError(f"No {kind} signatures of {gene}")
    act = lib.activity(list(own.index), networks, regulators=regulators, use=use, network_map=network_map, mvws=mvws)
    bg_ids = _sample_background(lib, kind, own["cell"], gene, background, seed, qc_pass=qc_pass)
    if len(bg_ids) < 20:
        raise ValueError(f"Only {len(bg_ids)} background signatures of other genes in these cell lines")
    bg = lib.activity(bg_ids, networks, regulators=list(act.index), use=use, network_map=network_map, mvws=mvws)
    bg_cell = lib.sig.loc[bg_ids, "cell"].to_numpy()
    pooled_m, pooled_s = bg.mean(axis=1), bg.std(axis=1).replace(0, np.nan)
    zsig = pd.DataFrame(index=act.index, columns=act.columns, dtype=float)
    for cell, g in own.groupby("cell"):
        sel = bg.loc[:, bg_cell == cell]
        m, s = (sel.mean(axis=1), sel.std(axis=1).replace(0, np.nan)) if sel.shape[1] >= 20 else (pooled_m, pooled_s)
        zsig[list(g.index)] = (act[list(g.index)].sub(m, axis=0)).div(s, axis=0)
    percell = zsig.T.groupby(own["cell"].to_numpy()).median().T
    stat, kk = _stat_matrix(percell.to_numpy(), summary)
    k = pd.Series(kk, index=percell.index)
    frac = ((np.sign(percell.to_numpy()) == np.sign(stat)[:, None]) & percell.notna().to_numpy()).sum(axis=1) / k.replace(0, np.nan).to_numpy()
    tab = pd.DataFrame({"regulator": act.index, "z": stat, "z_median": percell.median(axis=1).to_numpy(), "n_cells": k.to_numpy(),
                        "n_signatures": len(own), "frac_same_sign": frac, "self": act.index.str.upper() == str(gene).upper()})
    tab = tab[tab["n_cells"] >= min_cells].reset_index(drop=True)
    return RankedEffects(tab, {"what": f"regulators changed by {kind} of {gene}", "gene": gene, "kind": kind, "n_signatures": len(own),
                               "n_background": len(bg_ids), "cells": sorted(own["cell"].unique())})


# ---------------------------------------------------------------------- scans over many signatures
def _scan_file(lib: LincsLibrary, tf: str, sig_ids: Sequence[str], networks: LincsNetworks, use, network_map, mvws, cache_dir) -> Optional[Path]:
    if cache_dir is None:
        return None
    key = hashlib.sha1(repr((tf, hashlib.sha1("|".join(sig_ids).encode()).hexdigest(), sorted(networks.names if use is None else use),
                             networks.minsize, mvws, None if network_map is None else sorted((k, tuple(v)) for k, v in network_map.items()),
                             sorted((str(k), str(lib.files[k].stat().st_mtime_ns)) for k in set(lib.sig.loc[sig_ids, "kind"])))).encode()).hexdigest()[:20]
    return Path(cache_dir) / f"scan-{tf}-{key}.pkl"


def _scan(lib: LincsLibrary, tf: str, sig_ids: Sequence[str], networks: LincsNetworks, use, network_map, mvws, size, cache_dir, n_jobs: int = 1) -> pd.Series:
    f = _scan_file(lib, tf, sig_ids, networks, use, network_map, mvws, cache_dir)
    if f is not None and f.exists():
        with open(f, "rb") as fh:
            return pickle.load(fh)
    act = lib.activity(sig_ids, networks, regulators=[tf], use=use, network_map=network_map, mvws=mvws, size=size, n_jobs=n_jobs).loc[tf]
    if f is not None:
        f.parent.mkdir(parents=True, exist_ok=True)
        with open(f, "wb") as fh:
            pickle.dump(act, fh)
    return act


def scan_regulators(lib: LincsLibrary, regulators: Sequence[str], networks: LincsNetworks, kinds: Sequence[str] = ("xpr", "oe"),
                    cells: "str | Sequence[str] | None" = None, use: Optional[Sequence[str]] = None, network_map: Optional[Mapping[str, Sequence[str]]] = None,
                    mvws: float = 1.0, size: int = 4000, cache_dir: Union[str, Path, None] = None, qc_pass: bool = True, n_jobs: int = 1,
                    lineage: "str | Sequence[str] | None" = None, times: Optional[Sequence[float]] = None, min_dose: Optional[float] = None) -> dict:
    """Activity of **several regulators** in all signatures of the kinds with a single pass over the files.

    :func:`perturbed_by` / :func:`tf_in_compounds` read every signature for each regulator; reading and ranking the genes of a signature is the cost
    (minutes per pass for XPR, all regulators come for free), so ten regulators cost ten passes there and one here. With ``cache_dir`` the result is
    written in the cache of those functions: call this once with all regulators, then ``perturbed_by(lib, g, net, cache_dir=...)`` (same ``kinds`` /
    ``cells`` / ``use`` / ``network_map`` / ``mvws``) finds every regulator in the cache. Regulators already cached are not recomputed.

    Returns ``{kind: DataFrame regulators x signatures}`` (the cached ones are read, the others computed). ``n_jobs``: threads (see
    :meth:`LincsLibrary.activity`; 4-8 speed the ranking up ~2.5x).
    """
    out = {}
    regs = list(dict.fromkeys(map(str, regulators)))
    for kind in [_KINDS[k] for k in kinds]:
        s = lib.signatures(kind, cell=cells, lineage=lineage, times=times, min_dose=min_dose, qc_pass=qc_pass)
        if s.empty:
            continue
        ids = list(s.index)
        files = {g: _scan_file(lib, g, ids, networks, use, network_map, mvws, cache_dir) for g in regs}
        have = {g: pickle.load(open(f, "rb")) for g, f in files.items() if f is not None and f.exists()}
        need = [g for g in regs if g not in have]
        if need:
            act = lib.activity(ids, networks, regulators=need, use=use, network_map=network_map, mvws=mvws, size=size, n_jobs=n_jobs)
            for g in act.index:
                have[g] = act.loc[g]
                if files[g] is not None:
                    files[g].parent.mkdir(parents=True, exist_ok=True)
                    with open(files[g], "wb") as fh:
                        pickle.dump(act.loc[g], fh)
        out[kind] = pd.DataFrame({g: have[g] for g in regs if g in have}).T
    return out


# ---------------------------------------------------------------------- summary over the cell lines
SUMMARIES = ("maxquantile", "stouffer")


def _stat_matrix(M: np.ndarray, summary: str = "maxquantile", q_hi: float = 67.0, q_lo: float = 33.0) -> tuple:
    """Summary of the per-cell-line values of every row of ``M`` (groups x cell lines, NaN where a group was not measured): returns ``(stat, k)``.

    ``"maxquantile"``: the CMap statistic (Subramanian et al. 2017): the upper (``q_hi``) and lower (``q_lo``) quantile of the values; the one with the larger
    absolute value is kept (``Qhi`` if ``Qhi >= |Qlo|``). It is sensitive to a signal in a subset of the cell lines, unlike a mean or median.
    ``"stouffer"``: the sum divided by the square root of the number of cell lines."""
    if summary not in SUMMARIES:
        raise ValueError(f"summary must be one of {SUMMARIES}")
    M = np.asarray(M, dtype=float)
    ok = np.isfinite(M)
    k = ok.sum(axis=1)
    out = np.full(M.shape[0], np.nan)
    if summary == "stouffer":
        pos = k > 0
        out[pos] = np.where(ok, M, 0.0).sum(axis=1)[pos] / np.sqrt(k[pos])
        return out, k
    srt = np.sort(np.where(ok, M, np.inf), axis=1)                                  # missing values to the end
    for kk in np.unique(k[k > 0]):
        rows = np.flatnonzero(k == kk)
        A = srt[rows, :kk]

        def quant(p):
            pos = p / 100.0 * (kk - 1)
            lo, hi = int(np.floor(pos)), int(np.ceil(pos))
            return A[:, lo] * (1 - (pos - lo)) + A[:, hi] * (pos - lo)

        qh, ql = quant(q_hi), quant(q_lo)
        out[rows] = np.where(qh >= np.abs(ql), qh, ql)
    return out, k


def _summary_p(stat: np.ndarray, k: np.ndarray, pool: np.ndarray, summary: str, q_hi: float = 67.0, q_lo: float = 33.0, n_null: int = 100_000, seed: int = 0) -> np.ndarray:
    """Two-sided p of the summary: ``"stouffer"`` from the normal distribution (as before); ``"maxquantile"`` empirical: ``k`` per-cell-line values are drawn
    at random from ``pool`` (the per-cell-line values of all groups, which are already standardised within the cell line), the summary of every draw
    gives the null distribution for groups measured in ``k`` cell lines (the cell lines are treated as independent)."""
    stat = np.asarray(stat, dtype=float)
    if summary == "stouffer":
        return 2 * norm.sf(np.abs(stat))
    pool = np.asarray(pool, dtype=float)
    pool = pool[np.isfinite(pool)]
    p = np.full(len(stat), np.nan)
    if len(pool) == 0:
        return p
    rng = np.random.default_rng(seed)
    for kk in np.unique(k[k > 0]):
        null, _ = _stat_matrix(rng.choice(pool, size=(n_null, int(kk))), summary, q_hi, q_lo)
        a = np.sort(np.abs(null))
        rows = np.flatnonzero((k == kk) & np.isfinite(stat))
        p[rows] = (1 + (n_null - np.searchsorted(a, np.abs(stat[rows]), side="left"))) / (n_null + 1)
    return p


def _aggregate(df: pd.DataFrame, group: str, cell: str, min_cells: int, summary: str = "maxquantile", q_hi: float = 67.0, q_lo: float = 33.0) -> pd.DataFrame:
    """z per signature -> median per group and cell -> summary over the cells of a group (default: the CMap maximum-quantile statistic)."""
    pc = df.groupby([group, cell])["z"].median().rename("z_cell").reset_index()
    M = pc.pivot(index=group, columns=cell, values="z_cell")
    stat, k = _stat_matrix(M.to_numpy(), summary, q_hi, q_lo)
    stouffer, _ = _stat_matrix(M.to_numpy(), "stouffer")
    out = pd.DataFrame({"z": stat, "z_stouffer": stouffer, "z_median": M.median(axis=1).to_numpy(), "n_cells": k}, index=M.index)
    Mv = M.to_numpy()
    out["frac_same_sign"] = ((np.sign(Mv) == np.sign(stat)[:, None]) & np.isfinite(Mv)).sum(axis=1) / np.where(k > 0, k, np.nan)
    out = out.join(df.groupby(group).size().rename("n_signatures"))
    out["p"] = _summary_p(stat, k, pc["z_cell"].to_numpy(), summary, q_hi, q_lo)
    out = out[out["n_cells"] >= min_cells]
    return out.reset_index()


def _perturbation_table(s: pd.DataFrame, nes: pd.Series, kind: str, min_cells: int, summary: str = "maxquantile") -> pd.DataFrame:
    """Per perturbed gene: the activity (or module score) ``nes`` of the signatures ``s`` standardised within cell line and kind, median per cell line,
    Stouffer over the cell lines (the part of :func:`perturbed_by` after the scan)."""
    d = pd.DataFrame({"kind": kind, "gene": s["pert"], "cell": s["cell"], "nes": nes.reindex(s.index)}).dropna(subset=["nes"])
    grp = d.groupby(["kind", "cell"])["nes"]
    d["z"] = (d["nes"] - grp.transform("mean")) / grp.transform("std").replace(0, np.nan)
    agg = _aggregate(d.dropna(subset=["z"]), "gene", "cell", min_cells, summary)
    agg.insert(0, "kind", kind)
    agg["q"] = _bh(agg["p"].to_numpy())
    return agg


def _compound_table(lib: LincsLibrary, s: pd.DataFrame, nes: pd.Series, min_cells: int, summary: str = "maxquantile") -> pd.DataFrame:
    """Per compound: ``nes`` of the signatures ``s`` standardised within cell line and time, median per cell line, Stouffer over the cell lines, with
    name, mechanism of action and target (the part of :func:`tf_in_compounds` after the scan)."""
    pid = s["pert_id"].astype(str) if "pert_id" in s else s["pert"]
    d = pd.DataFrame({"pert_id": pid, "cell": s["cell"], "time": s["time"], "nes": nes.reindex(s.index)}).dropna(subset=["nes"])
    grp = d.groupby(["cell", "time"], dropna=False)["nes"]
    d["z"] = (d["nes"] - grp.transform("mean")) / grp.transform("std").replace(0, np.nan)
    agg = _aggregate(d.dropna(subset=["z"]), "pert_id", "cell", min_cells, summary)
    info = lib.compound_info(agg["pert_id"])
    agg.insert(1, "compound", info["cmap_name"].to_numpy())
    agg["moa"], agg["target"] = info["moa"].to_numpy(), info["target"].to_numpy()
    agg["q"] = _bh(agg["p"].to_numpy())
    return agg


def perturbed_by(lib: LincsLibrary, tf: str, networks: LincsNetworks, kinds: Sequence[str] = ("xpr", "oe"), cells: "str | Sequence[str] | None" = None,
                 use: Optional[Sequence[str]] = None, network_map: Optional[Mapping[str, Sequence[str]]] = None, mvws: float = 1.0,
                 min_cells: int = 2, size: int = 4000, cache_dir: Union[str, Path, None] = None, qc_pass: bool = True, n_jobs: int = 1,
                 summary: str = "maxquantile") -> RankedEffects:
    """The perturbation of which genes changes the activity of ``tf`` most (for regulators whose own gene has no perturbation)?

    The activity of ``tf`` is determined in **all** signatures of the kinds (``"xpr"`` knockout, ``"oe"`` overexpression; chunked, cached with
    ``cache_dir``), standardised within the cell line and kind (so a cell line with a high baseline does not dominate), summarised per perturbed gene
    by the median per cell line and Stouffer's z over cell lines (``min_cells`` cell lines are required). Returns a :class:`RankedEffects`:
    ``table`` with ``kind``, ``gene``, ``z`` (negative: the activity falls), ``z_median``, ``n_cells``, ``n_signatures``, ``frac_same_sign``, ``p`` and ``q``
    (normal approximation, Benjamini-Hochberg within a kind; replicate signatures are correlated, read ``q`` as a ranking aid).
    """
    parts = []
    for kind in [_KINDS[k] for k in kinds]:
        s = lib.signatures(kind, cell=cells, qc_pass=qc_pass)
        if s.empty:
            continue
        act = _scan(lib, tf, list(s.index), networks, use, network_map, mvws, size, cache_dir, n_jobs)
        agg = _perturbation_table(s, act, kind, min_cells, summary)
        agg["self"] = agg["gene"].str.upper() == str(tf).upper()
        parts.append(agg)
    if not parts:
        raise ValueError(f"No signatures of the kinds {list(kinds)}")
    return RankedEffects(pd.concat(parts, ignore_index=True), {"what": f"genes whose perturbation changes {tf}", "tf": tf, "kinds": [_KINDS[k] for k in kinds], "summary": summary})


def perturbation_specificity(lib: LincsLibrary, tf: str, genes: Sequence[str], networks: LincsNetworks, kind: str = "xpr",
                             cells: "str | Sequence[str] | None" = None, use: Optional[Sequence[str]] = None,
                             network_map: Optional[Mapping[str, Sequence[str]]] = None, mvws: float = 1.0, background: int = 1000,
                             seed: int = 0, qc_pass: bool = True, z_cut: float = 3.0) -> pd.DataFrame:
    """Is the change of ``tf`` after the perturbation of a gene specific, or does that perturbation change many regulators?

    A knockout of an essential gene (e.g. of a transcription or replication factor) shifts the state of the cell and with it the activity of hundreds
    of regulators; a hit of :func:`perturbed_by` among them says little about ``tf``. For every gene of ``genes`` (e.g. the top of :func:`perturbed_by`) the
    activity of **all** regulators is determined with :func:`perturbation_targets` and ``tf`` is placed among them: ``z`` of ``tf``, ``rank`` by ``|z|``
    among all regulators (1 = the regulator that changes most), ``percentile`` (rank / regulators; small = specific) and ``n_changed`` (regulators with
    ``|z| >= z_cut``: a large number means a broad response). Returns a DataFrame with one row per gene.
    """
    rows = []
    for g in genes:
        try:
            e = perturbation_targets(lib, g, networks, kind=kind, cells=cells, use=use, network_map=network_map, mvws=mvws,
                                     background=background, seed=seed, qc_pass=qc_pass)
        except ValueError:
            rows.append({"gene": g, "n_signatures": 0})
            continue
        t = e.table.dropna(subset=["z"])
        me = t[t["regulator"] == tf]
        if me.empty:
            rows.append({"gene": g, "n_signatures": e.meta["n_signatures"]})
            continue
        z = float(me["z"].iloc[0])
        rank = int(1 + (t["z"].abs() > abs(z)).sum())
        rows.append({"gene": g, "n_signatures": e.meta["n_signatures"], "n_cells": int(me["n_cells"].iloc[0]), "z": z, "rank": rank,
                     "n_regulators": len(t), "percentile": rank / len(t), "n_changed": int((t["z"].abs() >= z_cut).sum()),
                     "n_up": int((t["z"] >= z_cut).sum()), "n_down": int((t["z"] <= -z_cut).sum())})
    return pd.DataFrame(rows, columns=["gene", "n_signatures", "n_cells", "z", "rank", "n_regulators", "percentile", "n_changed", "n_up", "n_down"])


# ---------------------------------------------------------------------- compounds
def tf_in_compounds(lib: LincsLibrary, tf: str, networks: LincsNetworks, cells: "str | Sequence[str] | None" = None, lineage: "str | Sequence[str] | None" = None,
                    times: Optional[Sequence[float]] = (24,), min_dose: Optional[float] = None, use: Optional[Sequence[str]] = None,
                    network_map: Optional[Mapping[str, Sequence[str]]] = None, mvws: float = 1.0, min_cells: int = 2, size: int = 4000,
                    cache_dir: Union[str, Path, None] = None, qc_pass: bool = True, n_jobs: int = 1, summary: str = "maxquantile") -> RankedEffects:
    """Which compounds raise or lower the activity of ``tf`` (CP signatures)?

    Selection by ``cells`` / ``lineage`` / ``times`` (hours, **default 24 h**; ``None`` = all times, then the signatures of a compound at different times
    are pooled in one median) / ``min_dose``. The activity is standardised within cell line and time (dose and plate
    effects are not modelled), summarised per compound by the median per cell line and Stouffer's z over cell lines. ``table``: ``pert_id``,
    ``compound`` (``cmap_name``), ``moa``, ``target``, ``z``, ``z_median``, ``n_cells``, ``n_signatures``, ``frac_same_sign``, ``p``, ``q``. See
    :func:`compound_set_enrichment` for the mechanisms of action among the top compounds.
    """
    s = lib.signatures("cp", cell=cells, lineage=lineage, times=times, min_dose=min_dose, qc_pass=qc_pass)
    if s.empty:
        raise ValueError("No compound signatures for this selection")
    act = _scan(lib, tf, list(s.index), networks, use, network_map, mvws, size, cache_dir, n_jobs)
    agg = _compound_table(lib, s, act, min_cells, summary)
    return RankedEffects(agg, {"what": f"compounds changing {tf}", "tf": tf, "n_signatures": len(s), "summary": summary})


# ---------------------------------------------------------------------- modules of regulators
def module_score(activity: pd.DataFrame, genes: Optional[Sequence[str]] = None) -> pd.Series:
    """Score of a **module** of regulators per column (signature, cell line): the mean of their NES weighted by ``|NES|`` (``sum(NES*|NES|) / sum(|NES|)``),
    so that strongly active members count more and the score keeps the scale of a NES. ``activity``: regulators x signatures; ``genes``: the members
    (those not in ``activity`` are ignored); missing where no member has a value."""
    A = activity if genes is None else activity.loc[[g for g in dict.fromkeys(map(str, genes)) if g in activity.index]]
    if len(A) == 0:
        raise ValueError("None of the module genes is in the activity matrix")
    w = A.abs()
    return (A * w).sum(axis=0, min_count=1) / w.sum(axis=0, min_count=1)


def module_effects(lib: LincsLibrary, networks: LincsNetworks, genes: Sequence[str], kinds: Sequence[str] = ("xpr", "oe"),
                   cells: "str | Sequence[str] | None" = None, min_cells: int = 3, use: Optional[Sequence[str]] = None,
                   network_map: Optional[Mapping[str, Sequence[str]]] = None, mvws: float = 1.0, size: int = 4000,
                   cache_dir: Union[str, Path, None] = None, qc_pass: bool = True, n_jobs: int = 1, summary: str = "maxquantile") -> pd.DataFrame:
    """The perturbation of which genes changes a **module** of regulators (:func:`module_score` of ``genes``)? Like :func:`perturbed_by` for one regulator:
    the module score of the signatures is standardised within cell line and kind, summarised per perturbed gene by the median per cell line and
    Stouffer's z. All members are scanned in one pass (:func:`scan_regulators`; ``cache_dir`` is shared with :func:`perturbed_by`).

    Returns a DataFrame (``kind``, ``gene``, ``z``, ``z_median``, ``n_cells``, ``n_signatures``, ``frac_same_sign``, ``p``, ``q``, ``in_module``: the gene is a
    member). ``attrs["genes_used"]`` lists the members with a usable regulon.
    """
    genes = list(dict.fromkeys(map(str, genes)))
    scans = scan_regulators(lib, genes, networks, kinds=kinds, cells=cells, use=use, network_map=network_map, mvws=mvws, size=size, cache_dir=cache_dir,
                            qc_pass=qc_pass, n_jobs=n_jobs)
    if not scans:
        raise ValueError(f"No signatures of the kinds {list(kinds)}")
    parts, used = [], set()
    for kind, nes in scans.items():
        used |= set(nes.index)
        s = lib.signatures(kind, cell=cells, qc_pass=qc_pass)
        agg = _perturbation_table(s, module_score(nes), kind, min_cells, summary)
        agg["in_module"] = agg["gene"].str.upper().isin([g.upper() for g in genes])
        parts.append(agg)
    out = pd.concat(parts, ignore_index=True)
    out.attrs["genes_used"] = sorted(used)
    return out


def module_compounds(lib: LincsLibrary, networks: LincsNetworks, genes: Sequence[str], cells: "str | Sequence[str] | None" = None,
                     lineage: "str | Sequence[str] | None" = None, times: Optional[Sequence[float]] = (24,), min_dose: Optional[float] = None,
                     min_cells: int = 2, use: Optional[Sequence[str]] = None, network_map: Optional[Mapping[str, Sequence[str]]] = None,
                     mvws: float = 1.0, size: int = 4000, cache_dir: Union[str, Path, None] = None, qc_pass: bool = True, n_jobs: int = 1,
                     summary: str = "maxquantile") -> RankedEffects:
    """Which compounds raise or lower a **module** of regulators (:func:`module_score` of ``genes``)? Like :func:`tf_in_compounds` for one regulator (same
    standardisation within cell line and time, median per cell line, Stouffer's z; same selection arguments and shared cache), all members in one pass."""
    genes = list(dict.fromkeys(map(str, genes)))
    scans = scan_regulators(lib, genes, networks, kinds=["cp"], cells=cells, lineage=lineage, times=None if times is None else list(times), min_dose=min_dose,
                            use=use, network_map=network_map, mvws=mvws, size=size, cache_dir=cache_dir, qc_pass=qc_pass, n_jobs=n_jobs)
    if "cp" not in scans:
        raise ValueError("No compound signatures for this selection")
    s = lib.signatures("cp", cell=cells, lineage=lineage, times=None if times is None else list(times), min_dose=min_dose, qc_pass=qc_pass)
    agg = _compound_table(lib, s, module_score(scans["cp"]), min_cells, summary)
    return RankedEffects(agg, {"what": "compounds changing the module", "genes": genes, "genes_used": sorted(scans["cp"].index), "n_signatures": len(s)})


# ---------------------------------------------------------------------- the regulators a compound changes
def compound_targets(lib: LincsLibrary, compound: str, networks: LincsNetworks, cells: "str | Sequence[str] | None" = None,
                     lineage: "str | Sequence[str] | None" = None, times: Optional[Sequence[float]] = (24,), min_dose: Optional[float] = None,
                     regulators: Optional[Sequence[str]] = None, use: Optional[Sequence[str]] = None,
                     network_map: Optional[Mapping[str, Sequence[str]]] = None, mvws: float = 1.0, background: int = 400, min_cells: int = 1,
                     seed: int = 0, size: int = 2000, n_jobs: int = 1, qc_pass: bool = True, summary: str = "maxquantile") -> RankedEffects:
    """Which regulators change their activity when a **compound** is applied (the reverse of :func:`tf_in_compounds`)?

    The activity of all regulators of the networks (or ``regulators``) is determined in the signatures of the compound (``compound``: ``cmap_name`` or
    ``pert_id``; selection by ``cells`` / ``lineage`` / ``times`` / ``min_dose``) and in up to ``background`` signatures **of other compounds per cell line
    and time**; each value is standardised against the activity of the same regulator in that background (``z`` per signature), the signatures of a cell
    line are summarised by their median, the cell lines by Stouffer's z. Doses are pooled (select with ``min_dose`` or call once per dose).
    NES values of different regulators are not compared directly.

    Returns a :class:`RankedEffects`; ``table``: ``regulator``, ``z`` (positive: the activity rises), ``z_median``, ``n_cells``, ``n_signatures``,
    ``frac_same_sign``, ``p``, ``q`` (normal approximation, Benjamini-Hochberg over the regulators; replicate signatures are correlated: a ranking aid).
    ``up()`` / ``down()`` list the strongest rises / falls.
    """
    own = lib.signatures("cp", compound=compound, cell=cells, lineage=lineage, times=None if times is None else list(times), min_dose=min_dose, qc_pass=qc_pass)
    if own.empty:
        raise ValueError(f"No signatures of the compound {compound!r} for this selection")
    pool = lib.signatures("cp", cell=sorted(set(own["cell"])), times=None if times is None else list(times), qc_pass=qc_pass)
    key_own = own["pert_id"].astype(str) if "pert_id" in own else own["pert"]
    own_pid = set(key_own)
    pool_key = pool["pert_id"].astype(str) if "pert_id" in pool else pool["pert"]
    pool = pool[~pool_key.isin(own_pid) & (pool["pert"].str.lower() != str(compound).lower())]
    groups = own.groupby(["cell", "time"], dropna=False).size().index
    rng = np.random.default_rng(seed)
    bg_ids = []
    for cell, time in groups:
        g = pool[(pool["cell"] == cell) & (pool["time"].fillna(-1) == (-1 if pd.isna(time) else time))]
        bg_ids += list(g.index if len(g) <= background else g.sample(background, random_state=int(rng.integers(1 << 31))).index)
    if len(bg_ids) < 20:
        raise ValueError(f"Only {len(bg_ids)} background signatures of other compounds in these cell lines / times")
    act = lib.activity(list(own.index) + bg_ids, networks, regulators=regulators, use=use, network_map=network_map, mvws=mvws, size=size, n_jobs=n_jobs)
    a_own, a_bg = act[list(own.index)], act[bg_ids]
    bgm = lib.sig.loc[bg_ids, ["cell", "time"]]
    pooled_m, pooled_s = a_bg.mean(axis=1), a_bg.std(axis=1).replace(0, np.nan)
    z = pd.DataFrame(index=act.index, columns=a_own.columns, dtype=float)
    for (cell, time) in groups:
        sel = ((bgm["cell"] == cell) & (bgm["time"].fillna(-1) == (-1 if pd.isna(time) else time))).to_numpy()
        m, sd = (a_bg.loc[:, sel].mean(axis=1), a_bg.loc[:, sel].std(axis=1).replace(0, np.nan)) if sel.sum() >= 20 else (pooled_m, pooled_s)
        mine = own.index[(own["cell"] == cell) & (own["time"].fillna(-1) == (-1 if pd.isna(time) else time))]
        z[list(mine)] = (a_own[list(mine)].sub(m, axis=0)).div(sd, axis=0)
    percell = z.T.groupby(own["cell"].to_numpy()).median().T
    stat, kk = _stat_matrix(percell.to_numpy(), summary)
    k = pd.Series(kk, index=percell.index)
    frac = ((np.sign(percell.to_numpy()) == np.sign(stat)[:, None]) & percell.notna().to_numpy()).sum(axis=1) / k.replace(0, np.nan).to_numpy()
    tab = pd.DataFrame({"regulator": act.index, "z": stat, "z_median": percell.median(axis=1).to_numpy(), "n_cells": k.to_numpy(),
                        "n_signatures": len(own), "frac_same_sign": frac})
    tab["p"] = _summary_p(stat, kk, percell.to_numpy().ravel(), summary)
    tab = tab[tab["n_cells"] >= min_cells].reset_index(drop=True)
    tab["q"] = _bh(tab["p"].to_numpy())
    info = lib.compound_info(sorted(own_pid))
    return RankedEffects(tab, {"what": f"regulators changed by {compound}", "compound": compound, "n_signatures": len(own), "n_background": len(bg_ids), "summary": summary,
                               "cells": sorted(set(own["cell"])), "moa": "; ".join(sorted(set(info["moa"]) - {""})), "target": "; ".join(sorted(set(info["target"]) - {""}))})


def compound_set_enrichment(effects: RankedEffects, top: int = 100, direction: str = "down", column: str = "moa", min_size: int = 3) -> pd.DataFrame:
    """Which mechanisms of action (``column="moa"``) or targets (``"target"``) are enriched among the ``top`` compounds that lower (``direction="down"``)
    or raise (``"up"``) the activity? One-sided Fisher test against all compounds of the table, Benjamini-Hochberg. Terms are split at ``|``."""
    if direction not in ("up", "down"):
        raise ValueError("direction must be 'up' or 'down'")
    t = effects.table
    if column not in t.columns:
        raise ValueError(f"The table has no column {column!r}")
    order = t.sort_values("z", ascending=(direction == "down"))
    hit = set(order.head(top).index)
    terms = t[column].fillna("").astype(str).str.split("|")
    allterms = {x.strip() for lst in terms for x in lst if x.strip() and x.strip() != '""'}
    n, k = len(t), len(hit)
    rows = []
    for term in sorted(allterms):
        has = terms.map(lambda l: term in {x.strip() for x in l})
        a = int(has.loc[list(hit)].sum())
        tot = int(has.sum())
        if tot < min_size or a == 0:
            continue
        _, p = fisher_exact([[a, k - a], [tot - a, n - k - (tot - a)]], alternative="greater")
        rows.append({"term": term, "n_top": a, "n_total": tot, "fold": (a / k) / (tot / n), "p": p})
    out = pd.DataFrame(rows, columns=["term", "n_top", "n_total", "fold", "p"])
    if out.empty:
        return out.assign(q=[])
    out["q"] = _bh(out["p"].to_numpy())
    return out.sort_values("p", ignore_index=True)


@dataclass
class EffectConcordance:
    """Result of :func:`effect_concordance`: ``rho`` (Spearman of the effects of the pair over the perturbations), ``n`` perturbations, ``activity_rho``
    (correlation of the two activities over the signatures), ``random`` (DataFrame ``rho`` / ``activity_rho`` of the random pairs), ``p_random`` (share of
    random pairs with rho >= observed, +1 corrected), ``p_matched`` (the same among the random pairs whose activity correlation is closest to the
    observed one), ``percentile`` of the pair among the random pairs, ``effects`` (z per perturbation for both regulators)."""

    rho: float
    n: int
    activity_rho: float
    random: pd.DataFrame
    p_random: float
    p_matched: float
    percentile: float
    effects: pd.DataFrame
    meta: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        return (f"EffectConcordance({self.meta.get('a')}|{self.meta.get('b')}: rho={self.rho:.2f} over {self.n}; activity rho={self.activity_rho:.2f}; "
                f"p_random={self.p_random:.3g}, p_matched={self.p_matched:.3g})")


def effect_concordance(lib: LincsLibrary, tf_a: str, tf_b: str, networks: LincsNetworks, kind: str = "xpr", cells: "str | Sequence[str] | None" = None,
                       lineage: "str | Sequence[str] | None" = None, times: "Optional[Sequence[float]] | str" = "auto", use: Optional[Sequence[str]] = None,
                       network_map: Optional[Mapping[str, Sequence[str]]] = None, mvws: float = 1.0, min_cells: int = 1, n_random: int = 200,
                       n_matched: int = 50, seed: int = 0, size: int = 4000, qc_pass: bool = True, summary: str = "maxquantile") -> EffectConcordance:
    """Do two regulators respond alike to the same perturbations, more than random pairs of regulators of the same networks?

    ``kind``: ``"xpr"`` / ``"oe"`` (effects per perturbed gene) or ``"cp"`` (per compound). The activity of both regulators and of ``2 * n_random`` random
    other regulators is determined in the signatures of the selection (``cells``, ``lineage``, ``times``: ``"auto"`` = 24 h for compounds, all times for knockouts and
    overexpression; ``None`` = all), standardised within cell line (and time), summarised
    per perturbation like :func:`perturbed_by`; the Spearman correlation of the effects of the pair over the perturbations (the own gene of both regulators
    left out) is compared with that of ``n_random`` random regulator pairs.

    Regulators of the same network are correlated anyway (shared targets, shared baseline), so ``p_random`` alone overstates specificity: ``p_matched``
    compares only with the ``n_matched`` random pairs whose activity correlation over the signatures is closest to that of the pair.
    """
    kind = _KINDS[kind]
    if isinstance(times, str):                                                       # "auto": 24 h for compounds, all times for knockouts / overexpression
        times = (24,) if kind == "cp" else None
    s = lib.signatures(kind, cell=cells, lineage=lineage, times=times, qc_pass=qc_pass)
    if s.empty:
        raise ValueError("No signatures for this selection")
    allregs = [r for n in (networks.names if use is None else use) for r in networks.regs[n]]
    allregs = list(dict.fromkeys(allregs))
    pair = [str(tf_a), str(tf_b)]
    lost = [t for t in pair if t not in allregs]
    if lost:
        raise ValueError(f"No usable regulon for {lost} in the networks")
    pool = [r for r in allregs if r not in pair]
    if len(pool) < 2:
        raise ValueError("Too few other regulators for random pairs")
    rng = np.random.default_rng(seed)
    n_random = int(min(n_random, len(pool) // 2))
    draw = rng.choice(pool, size=2 * n_random, replace=False)
    regs = pair + list(draw)
    act = lib.activity(list(s.index), networks, regulators=regs, use=use, network_map=network_map, mvws=mvws, size=size)
    ids = list(s.index)
    gcol = "pert_id" if kind == "cp" and "pert_id" in s else "pert"
    d = pd.DataFrame({"gene": s[gcol].astype(str).to_numpy(), "cell": s["cell"].to_numpy(),
                      "grp": (s["cell"].astype(str) + "|" + s["time"].astype(str)).to_numpy() if kind == "cp" else s["cell"].to_numpy()}, index=ids)
    z = act.T.reindex(ids)
    z = (z - z.groupby(d["grp"]).transform("mean")) / z.groupby(d["grp"]).transform("std").replace(0, np.nan)
    per_cell = z.groupby([d["gene"].to_numpy(), d["cell"].to_numpy()]).median()
    ncell = pd.Series(1, index=per_cell.index).groupby(level=0).sum()
    eff = pd.DataFrame({r: _stat_matrix(per_cell[r].unstack().to_numpy(), summary)[0] for r in per_cell.columns}, index=per_cell.index.get_level_values(0).unique().sort_values())
    eff = eff[ncell.reindex(eff.index).to_numpy() >= min_cells]
    eff = eff[~eff.index.str.upper().isin([t.upper() for t in pair])]
    if len(eff) < 10:
        raise ValueError(f"Only {len(eff)} perturbations with {min_cells} cell lines")
    rk = eff.rank()
    r_eff = rk.corr(method="pearson")                                  # Spearman over the perturbations (missing values: pairwise)
    a_rk = act.T.rank().corr(method="pearson")
    rho, act_rho = float(r_eff.loc[pair[0], pair[1]]), float(a_rk.loc[pair[0], pair[1]])
    first, second = list(draw[:n_random]), list(draw[n_random:])
    rnd = pd.DataFrame({"a": first, "b": second,
                        "rho": [r_eff.loc[a, b] for a, b in zip(first, second)], "activity_rho": [a_rk.loc[a, b] for a, b in zip(first, second)]})
    p_random = (1 + float((rnd["rho"] >= rho).sum())) / (1 + len(rnd))
    near = rnd.iloc[(rnd["activity_rho"] - act_rho).abs().argsort()[:min(n_matched, len(rnd))]]
    p_matched = (1 + float((near["rho"] >= rho).sum())) / (1 + len(near))
    percentile = float((rnd["rho"] < rho).mean())
    return EffectConcordance(rho, len(eff), act_rho, rnd, p_random, p_matched, percentile, eff[pair],
                             {"a": pair[0], "b": pair[1], "kind": kind, "n_random": len(rnd), "n_matched": len(near)})


def signature_strength(lib: LincsLibrary, sig_ids: Optional[Sequence[str]] = None, **selection) -> pd.DataFrame:
    """Signature strength (SS) and approximate TAS of signatures: see :meth:`LincsLibrary.signature_strength`."""
    return lib.signature_strength(sig_ids, **selection)
