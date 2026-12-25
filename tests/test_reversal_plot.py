import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import pyrea as pr


@pytest.fixture()
def sigs():
    rng = np.random.default_rng(0)
    regs = [f"R{i}" for i in range(150)]
    A = pd.DataFrame(rng.normal(size=(150, 6)), index=regs, columns=[f"s{i}" for i in range(6)])
    mod = pr.Module(up=regs[:8], down=regs[8:16])
    A.iloc[:8, :2] -= 3.0                                                       # s0, s1 invert the module
    A.iloc[8:16, :2] += 3.0
    A.iloc[:8, 2] += 3.0                                                        # s2 mimics it
    return A, mod


def test_plot_reversal_places_the_bars_and_stats(sigs):
    A, mod = sigs
    fig, ax = plt.subplots()
    out = pr.plot_reversal(A["s0"], mod, ax=ax, label_regulators=["R0", "R9"])
    assert out is ax
    names, vals, up, dn = ax._reversal
    assert len(names) == 150 and np.all(np.diff(vals) >= 0) and len(up) == 8 and len(dn) == 8
    assert up.max() < 75 and dn.min() > 75                                       # inversion: activated regulators to the left, inactivated ones to the right
    r = pr.module_reversal(A, mod, n_random=100, seed=1)
    pr.add_reversal_stats(ax, r.loc["s0", "nes"], r.loc["s0", "p_inversion"])
    assert any("inversion" in t.get_text() for t in ax.texts)
    f2, ax2 = plt.subplots()
    pr.plot_reversal(A["s2"], mod, ax=ax2, curves=False, gradient=False)
    assert ax2._reversal[2].min() > 75                                           # mimicry: activated regulators to the right
    pr.plot_reversal(A["s1"], mod)                                               # creates its own figure
    plt.close("all")


def test_plot_reversal_stack_orders_by_nes(sigs):
    A, mod = sigs
    ax = pr.plot_reversal_stack(A, mod, n=4)
    labs = [t.get_text() for t in ax.get_yticklabels()]
    nes = pr.module_reversal(A, mod, n_random=0)["nes"]
    assert labs == list(nes.sort_values().index[:4]) and labs[0] in ("s0", "s1")
    mim = pr.plot_reversal_stack(A, mod, order="mimic", n=2)
    assert mim.get_yticklabels()[0].get_text() == "s2"
    with pytest.raises(ValueError, match="No signature"):
        pr.plot_reversal_stack(A[[]], mod, stats=pr.module_reversal(A, mod, n_random=0).iloc[:0])
    plt.close("all")


def test_plot_reversal_summary_and_fidelity():
    t = pd.DataFrame({"pert_id": [f"B{i}" for i in range(6)], "compound": list("abcdef"), "z": [-3.0, -2.0, -1.0, 0.5, 1.5, 2.5], "p": [0.001, 0.01, 0.2, 0.7, 0.1, 0.01],
                      "moa": ["x"] * 6})
    bc = pd.DataFrame([(f"B{i}", c, t.z[i] + d) for i in range(6) for c, d in (("L1", 0.2), ("L2", -0.2))], columns=["pert_id", "cell", "z"])
    res = pr.ReversalResult(t, bc, pd.DataFrame(), pr.Module(["A"], ["B"]), {"what": "compounds"})
    ax = pr.plot_reversal_summary(res, n=4)
    labels = [x.get_text() for x in ax.get_yticklabels()]
    assert labels[0].startswith("a") and labels[0].endswith("*") and len(labels) == 4 and len(ax.patches) == 4
    mim = pr.plot_reversal_summary(res, n=2, direction="mimic")
    assert mim.get_yticklabels()[0].get_text().startswith("f")
    t2 = t.assign(p_inversion=[0.2, 0.001, 0.2, 0.2, 0.2, 0.2], q_inversion=[0.2, 0.2, 0.01, 0.2, 0.2, 0.2], p_mimic=0.5, q_mimic=0.5)      # one-sided columns are used when present
    r2 = pr.ReversalResult(t2, bc, pd.DataFrame(), pr.Module(["A"], ["B"]), {"what": "compounds"})
    lp = [x.get_text() for x in pr.plot_reversal_summary(r2, n=3).get_yticklabels()]
    lq = [x.get_text() for x in pr.plot_reversal_summary(r2, n=3, star="q").get_yticklabels()]
    assert [x.endswith("*") for x in lp] == [False, True, False] and [x.endswith("*") for x in lq] == [False, False, True]
    assert not any(x.get_text().endswith("*") for x in pr.plot_reversal_summary(r2, n=2, direction="mimic").get_yticklabels())
    with pytest.raises(ValueError):
        pr.plot_reversal_summary(r2, star="x")
    fid = pd.DataFrame({"nes": np.linspace(8, -4, 30), "p_same": np.r_[np.full(10, 0.001), np.full(20, 0.5)]}, index=[f"L{i}" for i in range(30)])
    ax = pr.plot_fidelity(fid, n=5, labels=pd.Series({f"L{i}": f"line {i}" for i in range(30)}), color_by=pd.Series("A", index=fid.index), mark=["L1"])
    assert [x.get_text() for x in ax.get_yticklabels()][0] == "line 0" and len(ax.patches) >= 5
    grp = pd.Series(["x"] * 15 + ["y"] * 15, index=fid.index)
    ax = pr.plot_fidelity(fid, ax=plt.subplots()[1], groups=grp)
    assert [x.get_text() for x in ax.get_yticklabels()][-1].startswith("x")        # the group with the higher median is at the top
    plt.close("all")


def test_plot_regulator_targets_places_targets_and_columns():
    rng = np.random.default_rng(1)
    genes = [f"G{i}" for i in range(400)]
    ges = pd.Series(rng.normal(size=400), index=genes)
    rows = []
    for reg, sign in (("TF1", 1), ("TF2", -1)):                                  # TF1 activated (positive targets up, negative targets down), TF2 inactivated
        pos, neg = genes[:40] if reg == "TF1" else genes[40:80], genes[80:100] if reg == "TF1" else genes[100:120]
        ges[pos] += 2.0 * sign
        ges[neg] -= 2.0 * sign
        rows += [{"source": reg, "target": t, "mor": 1.0} for t in pos] + [{"source": reg, "target": t, "mor": -1.0} for t in neg]
    regulon = pd.DataFrame(rows)
    pas = pd.Series({"TF1": 6.0, "TF2": -5.0, "TF3": 0.5})
    ax = pr.plot_regulator_targets(ges, pas, regulon)                            # n=7, only TF1 and TF2 have a regulon
    assert list(ax._targets.index) == ["TF1", "TF2"]                             # sorted by NES: the most activated at the top
    assert ax._targets.loc["TF1", "n_pos"] == 40 and ax._targets.loc["TF1", "n_neg"] == 20
    assert ax._targets.loc["TF1", "nes"] == 6.0 and np.isnan(ax._targets.loc["TF1", "score"])       # the regulator's own gene is not in the signature
    assert [x.get_text() for x in ax.get_xticklabels()] == ["1", "100", "200", "300", "400"]      # 400 genes: round step of 100
    f2, ax2 = plt.subplots(figsize=(3, 2))
    with pytest.warns(UserWarning, match="without a regulon"):
        out = pr.plot_regulator_targets(ges, pas, regulon, regulators=["TF2", "TF1", "TFX"], cells="rank", sort="given", ax=ax2)
    assert out is ax2 and list(ax2._targets.index) == ["TF2", "TF1"]             # TFX has no regulon: left out with a warning
    with pytest.raises(ValueError):
        pr.plot_regulator_targets(ges, pas, regulon, cells="bad")
    with pytest.raises(ValueError):
        pr.plot_regulator_targets(ges, pas, regulon.rename(columns={"source": "tf"}))
    plt.close("all")
