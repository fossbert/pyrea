import numpy as np
import pandas as pd
import pytest

import pyrea as pr


def _world(seed=0, n=400):
    rng = np.random.default_rng(seed)
    lin = rng.choice(["a", "b", "c"], n)
    ids = [f"S{i}" for i in range(n)]
    mut_true = (rng.random(n) < 0.3).astype(float)
    # lineage confounding: lineage "b" has more of the confounded mutation and a higher activity
    conf = ((rng.random(n) < 0.15) | (lin == "b") & (rng.random(n) < 0.6)).astype(float)
    cn = rng.normal(size=n)
    act = 1.0 * mut_true + 0.8 * (lin == "b") + 0.5 * cn + rng.normal(size=n) * 0.7
    feats = pd.DataFrame({"TRUE": mut_true, "CONF": conf, "NULL": (rng.random(n) < 0.3).astype(float), "RARE": (np.arange(n) < 4).astype(float), "CN": cn}, index=ids)
    return pd.Series(act, index=ids, name="REG"), feats, pd.get_dummies(pd.Series(lin, index=ids)).astype(float)


def test_adjusted_effects_recover_truth_and_remove_lineage_confounding():
    act, feats, cov = _world()
    raw = pr.activity_associations(act, feats).set_index("feature")
    adj = pr.activity_associations(act, feats, covariates=cov).set_index("feature")
    assert "RARE" not in adj.index                                              # fewer than min_n positives
    assert adj.loc["TRUE", "p"] < 1e-10 and 0.8 < adj.loc["TRUE", "beta"] < 1.6    # ~1 / SD(activity) ~ 1.1
    assert raw.loc["CONF", "p"] < 0.05 or abs(raw.loc["CONF", "beta"]) > abs(adj.loc["CONF", "beta"])   # the lineage effect leaks without the covariates
    assert adj.loc["CONF", "p"] > 0.01 and adj.loc["NULL", "p"] > 0.01
    assert adj.loc["CN", "kind"] == "continuous" and adj.loc["CN", "beta"] > 0.3 and adj.loc["TRUE", "kind"] == "binary"
    assert (adj["q"] >= adj["p"] - 1e-12).all()


def test_matches_ols_and_handles_several_regulators():
    act, feats, cov = _world(1)
    two = pd.DataFrame({"R1": act, "R2": -act}).T
    res = pr.activity_associations(two, feats[["TRUE", "NULL"]], covariates=cov).set_index(["regulator", "feature"])
    assert np.isclose(res.loc[("R1", "TRUE"), "beta"], -res.loc[("R2", "TRUE"), "beta"])
    X = np.column_stack([np.ones(len(act)), feats["TRUE"], cov.iloc[:, 1:]])
    y = ((act - act.mean()) / act.std(ddof=0)).to_numpy()
    b, rss, *_ = np.linalg.lstsq(X, y, rcond=None)
    s2 = rss[0] / (len(y) - X.shape[1])
    se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
    assert np.isclose(res.loc[("R1", "TRUE"), "beta"], b[1], rtol=1e-6) and np.isclose(res.loc[("R1", "TRUE"), "se"], se, rtol=1e-6)


def test_missing_values_and_errors():
    act, feats, cov = _world(2)
    f = feats.copy()
    f.loc[f.index[:20], "TRUE"] = np.nan
    r = pr.activity_associations(act, f, covariates=cov).set_index("feature")
    assert r.loc["TRUE", "n"] == len(act) - 20
    with pytest.raises(ValueError, match="in common"):
        pr.activity_associations(act.iloc[:10], feats)
    with pytest.raises(ValueError, match="min_n"):
        pr.activity_associations(act, feats[["RARE"]])
