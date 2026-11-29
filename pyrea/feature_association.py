"""Association of regulator activity with genomic features across samples (cell lines), adjusted for covariates such as the lineage.

For every feature a linear model ``activity ~ feature + covariates`` is fitted (Frisch-Waugh-Lovell: both are residualised on the covariates, the model is
fitted on the residuals; many features at once). The effect is reported in standard deviations of the activity: for a binary feature (mutation) the
difference between mutated and wild-type samples, for a continuous feature (copy number, ploidy) the slope of the **ranks** on the ranks (a partial
Spearman-like coefficient).
"""

from __future__ import annotations

from typing import Optional, Sequence, Union

import numpy as np
import pandas as pd
from scipy.stats import rankdata, t as t_dist

__all__ = ["activity_associations"]


def _bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if ok.any():
        from scipy.stats import false_discovery_control
        out[ok] = false_discovery_control(p[ok], method="bh")
    return out


def _basis(covariates: Optional[pd.DataFrame], index: pd.Index) -> np.ndarray:
    cols = [np.ones((len(index), 1))]
    if covariates is not None:
        cv = covariates.reindex(index)
        if isinstance(cv, pd.Series):
            cv = cv.to_frame()
        cols.append(cv.to_numpy(dtype=float))
    Z = np.hstack(cols)
    Q, r = np.linalg.qr(Z)
    keep = np.abs(np.diag(r)) > 1e-8 * max(1.0, np.abs(np.diag(r)).max())                    # drop collinear columns (e.g. a full set of dummies)
    return Q[:, keep]


def activity_associations(activity: "pd.Series | pd.DataFrame", features: pd.DataFrame, covariates: "pd.DataFrame | pd.Series | None" = None,
                          min_n: int = 10, direction: Optional[str] = None) -> pd.DataFrame:
    """Which genomic features go with a high or low activity of a regulator?

    Parameters
    ----------
    activity : Series (samples) or DataFrame (regulators x samples)
        The activity of one or several regulators.
    features : DataFrame, samples x features
        Binary (0/1; mutation, amplification) or continuous (copy number, ploidy) columns. Samples are matched by name; a sample with a missing value
        of a feature is left out of that feature only.
    covariates : DataFrame or Series, optional
        Samples x covariates (e.g. ``pd.get_dummies(lineage)`` for a lineage effect). The samples without a covariate value are dropped.
    min_n : int
        A binary feature needs at least ``min_n`` samples with 1 and with 0; a continuous one at least ``min_n`` samples with a value that differ.
    direction : optional
        Not used (reserved).

    Returns
    -------
    DataFrame (long)
        ``regulator``, ``feature``, ``kind`` (``binary`` / ``continuous``), ``n``, ``n_positive`` (binary), ``beta`` (SD of activity: mutated minus
        wild type, or the slope of ranks on ranks), ``se``, ``t``, ``p``, ``q`` (Benjamini-Hochberg over the features of the regulator and the kind),
        sorted by ``p`` within regulator. The activity is standardised in the samples used (SD units); a feature is tested on all samples that
        have a value for it.
    """
    act = activity.to_frame().T if isinstance(activity, pd.Series) else activity
    if isinstance(activity, pd.Series):
        act.index = [activity.name or "activity"]
    cov = covariates
    samples = act.columns.intersection(features.index)
    if cov is not None:
        cvdf = cov.to_frame() if isinstance(cov, pd.Series) else cov
        samples = samples.intersection(cvdf.index[cvdf.notna().all(axis=1)])
    if len(samples) < 3 * min_n:
        raise ValueError(f"Only {len(samples)} samples in common (min_n={min_n})")
    F = features.loc[samples].to_numpy(dtype=float)
    fn = np.array(features.columns, dtype=object)
    finite = np.isfinite(F)
    Fz = np.where(finite, F, 0.0)
    binary = np.array([set(np.unique(F[finite[:, j], j])) <= {0.0, 1.0} for j in range(F.shape[1])])
    Q = _basis(cov, samples)
    q = Q.shape[1]
    results = []
    for kind, idx in (("binary", np.flatnonzero(binary)), ("continuous", np.flatnonzero(~binary))):
        if len(idx) == 0:
            continue
        X = Fz[:, idx].copy()
        M = finite[:, idx]
        if kind == "binary":
            npos, nneg = (X * M).sum(axis=0), ((1 - X) * M).sum(axis=0)
            ok = (npos >= min_n) & (nneg >= min_n)
        else:
            X = np.where(M, X, np.nan)
            Xr = np.full_like(X, 0.0)
            for j in range(X.shape[1]):
                m = M[:, j]
                if m.sum() >= min_n:
                    Xr[m, j] = rankdata(X[m, j])
                    Xr[m, j] = (Xr[m, j] - Xr[m, j].mean())
            X = Xr
            ok = (M.sum(axis=0) >= min_n) & (X.std(axis=0) > 0)
            npos = np.full(X.shape[1], np.nan)
        idx, X, M, npos = idx[ok], X[:, ok], M[:, ok], npos[ok]
        if len(idx) == 0:
            continue
        # missing values of a feature: those samples get 0 in X and in the weights; residualise with the complete matrix (approximate when few are missing)
        X = X - Q @ (Q.T @ X)
        X = np.where(M, X, 0.0)
        n_used = M.sum(axis=0)
        sxx = (X * X).sum(axis=0)
        for reg in act.index:
            y = act.loc[reg, samples].to_numpy(dtype=float)
            if not np.isfinite(y).all():
                raise ValueError(f"Missing values in the activity of {reg}")
            if kind == "continuous":
                y = rankdata(y)
            y = (y - y.mean()) / y.std()
            y = y - Q @ (Q.T @ y)
            sxy = X.T @ y
            beta = sxy / sxx
            rss = (y @ y) - beta * sxy
            df = n_used - q - 1
            se = np.sqrt(np.maximum(rss, 0) / df / sxx)
            tt = beta / se
            p = 2 * t_dist.sf(np.abs(tt), df)
            if kind == "continuous":                                       # slope of ranks on ranks, in correlation units
                sd_x = np.sqrt(sxx / n_used)
                sd_y = y.std()
                corr = beta * sd_x / sd_y
                b = corr
            else:
                b = beta
            d = pd.DataFrame({"regulator": reg, "feature": fn[idx], "kind": kind, "n": n_used, "n_positive": npos, "beta": b, "se": se, "t": tt, "p": p})
            d["q"] = _bh(d["p"].to_numpy())
            results.append(d)
    if not results:
        raise ValueError("No feature passed the min_n filter")
    return pd.concat(results, ignore_index=True).sort_values(["regulator", "p"]).reset_index(drop=True)
