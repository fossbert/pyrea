"""Loader for the DepMap Public release files (expression, CRISPR gene effect, copy number, mutations, signatures, subtypes, models).

All tables are returned indexed by ``ModelID`` (``ACH-...``), rows = cell lines, columns = genes (symbols; the ``(entrez)`` suffix of the files is removed).
Files indexed by sequencing profile (expression, copy number, mutations, signatures) are reduced to the **default entry of each model**
(``IsDefaultEntryForModel == "Yes"``), so that every cell line occurs once. The files are downloaded from the DepMap portal and are not part of the package;
see :class:`DepMap` for the names. The drug screens (PRISM) have their own loader, :func:`pyrea.read_prism_primary`.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

__all__ = ["DepMap", "match_lincs_models", "cell_line_activity"]

_SUFFIX = re.compile(r" \((\d+)\)$")
_FILES = {
    "models": "Model", "expression": "OmicsExpressionTPMLogp1HumanProteinCodingGenes", "gene_effect": "CRISPRGeneEffect",
    "gene_effect_uncorrected": "CRISPRGeneEffectUncorrected", "copy_number": "OmicsCNGeneWGS", "damaging": "OmicsSomaticMutationsMatrixDamaging",
    "hotspot": "OmicsSomaticMutationsMatrixHotspot", "signatures": "OmicsGlobalSignatures", "subtypes": "OmicsInferredMolecularSubtypes",
    "confounders": "CRISPRConfounders", "compounds": "PortalCompounds", "profiles": "OmicsProfiles",
}


def _symbol(col: str) -> str:
    return _SUFFIX.sub("", str(col))


class DepMap:
    """The files of a DepMap release in one folder.

    Parameters
    ----------
    folder : path
        With (any of) ``Model.csv``, ``OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv``, ``CRISPRGeneEffect.csv`` (and ``CRISPRGeneEffectUncorrected.csv``),
        ``OmicsCNGeneWGS.csv``, ``OmicsSomaticMutationsMatrixDamaging.csv`` / ``...Hotspot.csv``, ``OmicsGlobalSignatures.csv``,
        ``OmicsInferredMolecularSubtypes.csv``, ``CRISPRConfounders.csv``, ``PortalCompounds.csv``.
    cache_dir : path, optional
        Whole matrices (all genes) are cached there as float32 pickles; reading a 400 MB csv takes ~30 s, the cache a few seconds.

    Methods return cell lines x genes tables (float32 for the large matrices). ``genes=`` limits the columns (fast: only these columns are read);
    ``models=`` / ``lineage=`` limit the rows.
    """

    def __init__(self, folder: "str | Path", cache_dir: "str | Path | None" = None):
        self.folder = Path(folder)
        self.cache_dir = None if cache_dir is None else Path(cache_dir)
        if not self.folder.is_dir():
            raise FileNotFoundError(f"{self.folder} is not a folder")
        self._models: Optional[pd.DataFrame] = None

    def __repr__(self) -> str:
        return f"DepMap({self.folder}; files: {', '.join(k for k in _FILES if self._path(k, False) is not None)})"

    def _path(self, key: str, must: bool = True) -> Optional[Path]:
        p = self.folder / f"{_FILES[key]}.csv"
        if p.exists():
            return p
        if must:
            raise FileNotFoundError(f"{p.name} not found in {self.folder}")
        return None

    # ------------------------------------------------------------------ models
    @property
    def models(self) -> pd.DataFrame:
        """``Model.csv`` indexed by ``ModelID`` (lineage, disease, subtype, names, ...)."""
        if self._models is None:
            self._models = pd.read_csv(self._path("models"), low_memory=False).drop_duplicates("ModelID").set_index("ModelID")
        return self._models

    def select_models(self, lineage: "str | Sequence[str] | None" = None, disease: "str | Sequence[str] | None" = None,
                      subtype: "str | Sequence[str] | None" = None, model_type: "str | Sequence[str] | None" = None) -> pd.Index:
        """``ModelID`` of the cell lines of an ``OncotreeLineage`` / ``OncotreePrimaryDisease`` / ``OncotreeSubtype`` / ``DepmapModelType`` (substrings,
        case-insensitive; a list means any of them)."""
        m = self.models
        keep = pd.Series(True, index=m.index)
        for col, val in (("OncotreeLineage", lineage), ("OncotreePrimaryDisease", disease), ("OncotreeSubtype", subtype), ("DepmapModelType", model_type)):
            if val is None:
                continue
            pats = [val] if isinstance(val, str) else list(val)
            col_s = m[col].fillna("").astype(str)
            keep &= pd.concat([col_s.str.contains(p, case=False, regex=False) for p in pats], axis=1).any(axis=1)
        return m.index[keep.to_numpy()]

    # ------------------------------------------------------------------ matrices
    def _matrix(self, key: str, genes: Optional[Iterable[str]], models: Optional[Sequence[str]], lineage, dtype=np.float32) -> pd.DataFrame:
        path = self._path(key)
        cache = None
        if genes is None and self.cache_dir is not None:
            cache = self.cache_dir / f"depmap-{key}-{path.stat().st_mtime_ns}.pkl"
            if cache.exists():
                full = pd.read_pickle(cache)
                return self._rows(full, models, lineage)
        header = pd.read_csv(path, nrows=0).columns
        first = header[0]
        meta = [c for c in header if not _SUFFIX.search(str(c)) and c != first]
        if first == "Unnamed: 0" or first == "":
            meta_idx = first
        else:
            meta_idx = first
        gene_cols = {c: _symbol(c) for c in header if _SUFFIX.search(str(c))}
        if genes is not None:
            want = list(dict.fromkeys(map(str, genes)))
            by_sym = {}
            for c, s in gene_cols.items():
                by_sym.setdefault(s, c)
            miss = [g for g in want if g not in by_sym]
            if miss:
                warnings.warn(f"{len(miss)} gene(s) not in {path.name}: {miss[:5]}")
            use = [by_sym[g] for g in want if g in by_sym]
        else:
            use = list(gene_cols)
        keep_meta = [c for c in ("ModelID", "IsDefaultEntryForModel") if c in header]
        id_col = "ModelID" if "ModelID" in header else first                     # CRISPR: the first column is the ModelID
        usecols = list(dict.fromkeys(([id_col] if id_col == first or id_col in header else []) + keep_meta + use))
        df = pd.read_csv(path, usecols=usecols, dtype={c: dtype for c in use}, low_memory=False)
        if "IsDefaultEntryForModel" in df:
            df = df[df["IsDefaultEntryForModel"].astype(str).eq("Yes")].drop(columns="IsDefaultEntryForModel")
        df = df.drop_duplicates(id_col).set_index(id_col)
        df.index.name = "ModelID"
        df = df.rename(columns=gene_cols)
        df = df.loc[:, ~df.columns.duplicated()]
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            df.to_pickle(cache)
        return self._rows(df, models, lineage)

    def _rows(self, df: pd.DataFrame, models, lineage) -> pd.DataFrame:
        if lineage is not None:
            df = df.loc[df.index.intersection(self.select_models(lineage=lineage))]
        if models is not None:
            df = df.loc[df.index.intersection(list(models))]
        return df

    def expression(self, genes=None, models=None, lineage=None) -> pd.DataFrame:
        """log2(TPM + 1) of the protein-coding genes (RNA-seq, unstranded). For VIPER / aREA transpose: ``dm.expression().T`` (genes x cell lines)."""
        return self._matrix("expression", genes, models, lineage)

    def gene_effect(self, genes=None, models=None, lineage=None, corrected: bool = True) -> pd.DataFrame:
        """CRISPR gene effect (Chronos; lower = more dependent, about -1 = median of common essential genes, 0 = non-essential). ``corrected=False``: the
        file without copy-number correction, scaling and removal of confounding components (``CRISPRGeneEffectUncorrected.csv``)."""
        return self._matrix("gene_effect" if corrected else "gene_effect_uncorrected", genes, models, lineage)

    def copy_number(self, genes=None, models=None, lineage=None) -> pd.DataFrame:
        """Relative copy number (WGS, linear scale; 1 = diploid)."""
        return self._matrix("copy_number", genes, models, lineage)

    def mutations(self, genes=None, kind: str = "damaging", models=None, lineage=None) -> pd.DataFrame:
        """Mutation matrix: ``kind="damaging"`` (likely loss of function) or ``"hotspot"`` (OncoKB / COSMIC tier 1 hot spot); 0 = none, 1 = heterozygous /
        subclonal, 2 = (near) homozygous (summed allele frequency > 0.95)."""
        if kind not in ("damaging", "hotspot"):
            raise ValueError("kind must be 'damaging' or 'hotspot'")
        return self._matrix(kind, genes, models, lineage, dtype=np.float32)

    # ------------------------------------------------------------------ tables
    def _table(self, key: str) -> pd.DataFrame:
        df = pd.read_csv(self._path(key), low_memory=False)
        if "IsDefaultEntryForModel" in df:
            df = df[df["IsDefaultEntryForModel"].astype(str).eq("Yes")]
        idc = "ModelID" if "ModelID" in df else df.columns[0]
        df = df.drop_duplicates(idc).set_index(idc)
        df.index.name = "ModelID"
        return df.drop(columns=[c for c in df.columns if c.startswith("Unnamed") or c in ("SequencingID", "ModelConditionID", "IsDefaultEntryForMC", "IsDefaultEntryForModel")])

    def signatures(self, models=None, lineage=None) -> pd.DataFrame:
        """Genomic signatures: ``MSIScore``, ``Ploidy``, ``CIN``, ``WGD``, ``LoHFraction``, ``Aneuploidy`` and the PAM50 scores (breast)."""
        return self._rows(self._table("signatures"), models, lineage)

    def subtypes(self, models=None, lineage=None) -> pd.DataFrame:
        """Inferred molecular subtypes (boolean: hot spots such as ``KRAS p.G12D``, fusions, ``MSI``, ``ERBB2 Amp``, ``Breast ER+``, ``PAM50 ...``, ``*_LoF``)."""
        return self._rows(self._table("subtypes"), models, lineage)

    def confounders(self, models=None, lineage=None) -> pd.DataFrame:
        """Screen properties that confound the CRISPR gene effect (doubling time, Cas9 activity, quality, library, screen type, growth pattern)."""
        return self._rows(self._table("confounders"), models, lineage)

    def compounds(self) -> pd.DataFrame:
        """``PortalCompounds.csv``: compound ids, names, targets, mechanism."""
        return pd.read_csv(self._path("compounds"), low_memory=False)

    def coverage(self, genes: Optional[Sequence[str]] = None) -> pd.DataFrame:
        """Number of cell lines per data type (and with all of them)."""
        sets = {"models": set(self.models.index)}
        for k in ("expression", "gene_effect", "copy_number", "damaging"):
            if self._path(k, False) is not None:
                sets[k] = set(self._matrix(k, genes or ["TP53"], None, None).index)
        out = pd.DataFrame({"n": {k: len(v) for k, v in sets.items()}})
        out.loc["all"] = len(set.intersection(*sets.values()))
        return out


def match_lincs_models(cellinfo: "pd.DataFrame | str | Path", models: "pd.DataFrame | DepMap") -> pd.Series:
    """Map the LINCS cell lines (``cell_iname`` of ``cellinfo_beta.txt``, or a :class:`pyrea.LincsLibrary`'s ``cellinfo``) to ``ModelID``.

    Names are compared without punctuation and case (``cell_iname`` and ``cell_alias`` against ``StrippedCellLineName``, ``CellLineName``, the
    ``CCLEName`` before the first underscore and the cellosaurus ``RRID``). Unmatched cell lines are not in the result.
    """
    ci = cellinfo if isinstance(cellinfo, pd.DataFrame) else pd.read_csv(cellinfo, sep="\t", low_memory=False)
    if ci.index.name == "cell_iname":
        ci = ci.reset_index()
    m = models.models if isinstance(models, DepMap) else models
    if m.index.name != "ModelID":
        m = m.set_index("ModelID")
    norm = lambda s: re.sub(r"[^A-Z0-9]", "", str(s).upper())
    key = {}
    for col in ("StrippedCellLineName", "CellLineName", "CCLEName", "RRID"):
        if col not in m:
            continue
        for mid, v in m[col].items():
            if pd.notna(v):
                key.setdefault(norm(str(v).split("_")[0] if col == "CCLEName" else v), mid)
    out = {}
    for _, r in ci.iterrows():
        names = [r["cell_iname"]] + (str(r["cell_alias"]).split("|") if "cell_alias" in ci and pd.notna(r.get("cell_alias")) else [])
        if "cellosaurus_id" in ci and pd.notna(r.get("cellosaurus_id")):
            names.append(r["cellosaurus_id"])
        for n in names:
            if norm(n) in key:
                out[r["cell_iname"]] = key[norm(n)]
                break
    return pd.Series(out, name="ModelID", dtype=object)


def cell_line_activity(expression: pd.DataFrame, networks, regulators: Optional[Sequence[str]] = None, use: Optional[Sequence[str]] = None,
                       mvws: float = 1.0, signature: str = "mad", block: int = 400, per_network: bool = False,
                       network_map: Optional[Mapping[str, Sequence[str]]] = None) -> pd.DataFrame:
    """Regulator activity (aREA / VIPER NES) of every cell line, integrated over several networks like metaVIPER (:func:`pyrea.metaviper`).

    Parameters
    ----------
    expression : DataFrame, genes x cell lines (``DepMap.expression().T``)
        The signature of a gene is its expression relative to the other cell lines **of this matrix**: select the cell lines first (all of them, or one
        lineage) to decide against which cohort activity is measured.
    networks : :class:`pyrea.LincsNetworks`
        Built on the genes of the expression matrix: ``pr.LincsNetworks(list(expression.index), {name: path, ...}, cache_dir=...)`` (the class only needs a
        list of gene symbols; the networks are cut to these genes and to regulators with ``minsize`` targets).
    regulators : sequence of str, optional
        Only these regulators.
    use : sequence of str, optional
        Names of the networks to integrate (default: all).
    mvws : float
        Weight exponent of metaVIPER (``w = |NES| ** mvws``).
    signature : {"mad", "none"}
        ``"mad"``: per gene ``(x - median) / MAD`` across the cell lines (VIPER's default; a constant gene gets 0). ``"none"``: the matrix is used as given.
    block : int
        Cell lines per block (memory).
    per_network : bool
        Return a dict network -> DataFrame instead of the integrated one.
    network_map : dict, optional
        ``cell line -> network names``: every cell line is measured with the network(s) of its own tumour type only; **cell lines that are not in the map are left out** of the
        result (they have no network of their own). The signature (``"mad"``) is still taken against all cell lines of ``expression`` (select them beforehand to change that).

    Returns
    -------
    DataFrame regulators x cell lines (NaN where no network has the regulator).
    """
    from .area_numpy import metaviper, rank_transform, _nes_of
    genes = list(networks.genes)
    if not set(genes) <= set(expression.index):
        raise ValueError("The networks were built on genes that are not all in the expression matrix; build them with list(expression.index)")
    X = expression.reindex(genes).to_numpy(dtype=np.float64)
    if not np.isfinite(X).all():
        raise ValueError("The expression matrix must not contain missing values")
    if signature == "mad":
        med = np.median(X, axis=1, keepdims=True)
        mad = 1.4826 * np.median(np.abs(X - med), axis=1, keepdims=True)
        sd = X.std(axis=1, keepdims=True)
        scale = np.where(mad > 0, mad, sd)
        X = np.where(scale > 0, (X - med) / np.where(scale > 0, scale, 1.0), 0.0)
    elif signature != "none":
        raise ValueError("signature must be 'mad' or 'none'")
    use = list(networks.names) if use is None else list(use)
    sel = {n: {r: v for r, v in networks.regs[n].items() if regulators is None or r in set(map(str, regulators))} for n in use}
    regs = list(dict.fromkeys(r for n in use for r in sel[n]))
    if not regs:
        raise ValueError("None of the regulators has a usable regulon in the networks")
    pos = {r: i for i, r in enumerate(regs)}
    n_s = X.shape[1]
    out = np.full((len(regs), n_s), np.nan)
    per = {n: np.full((len(regs), n_s), np.nan) for n in use} if per_network else None
    for a in range(0, n_s if network_map is None else 0, block):                   # (with a network_map the blocks are computed below)
        t1, t2 = rank_transform(X[:, a:a + block])
        arr = np.full((len(use), len(regs), t1.shape[1]), np.nan)
        for k, n in enumerate(use):
            for r, comp in sel[n].items():
                arr[k, pos[r], :] = _nes_of(t1, t2, *comp)
        out[:, a:a + block] = metaviper(arr, mvws=mvws)
        if per_network:
            for k, n in enumerate(use):
                per[n][:, a:a + block] = arr[k]
    cols = list(expression.columns)
    if network_map is not None:
        unknown = sorted({n for v in network_map.values() for n in v} - set(use))
        if unknown:
            raise ValueError(f"network_map names networks that are not used: {unknown}; used: {use}")
        keep = [j for j, c in enumerate(cols) if c in network_map]
        allowed = np.zeros((len(use), n_s), dtype=bool)
        for j in keep:
            allowed[:, j] = [n in set(network_map[cols[j]]) for n in use]
        Xk, allowed = X[:, keep], allowed[:, keep]                       # only the lines with a network are computed
        n_k = len(keep)
        arr_all = np.full((len(use), len(regs), n_k), np.nan)
        for a in range(0, n_k, block):
            t1, t2 = rank_transform(Xk[:, a:a + block])
            for k, n in enumerate(use):
                if not allowed[k, a:a + block].any():
                    continue
                for r, comp in sel[n].items():
                    arr_all[k, pos[r], a:a + block] = _nes_of(t1, t2, *comp)
        keep_cols = [cols[j] for j in keep]
        if per_network:
            return {n: pd.DataFrame(arr_all[k], index=regs, columns=keep_cols) for k, n in enumerate(use)}
        return pd.DataFrame(metaviper(arr_all, mvws=mvws, allowed=allowed), index=regs, columns=keep_cols)
    if per_network:
        return {n: pd.DataFrame(v, index=regs, columns=cols) for n, v in per.items()}
    return pd.DataFrame(out, index=regs, columns=cols)
