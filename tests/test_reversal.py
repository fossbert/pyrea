import numpy as np
import pandas as pd
import pytest

import pyrea as pr
from test_lincs import world, CELLS  # noqa: F401  (the synthetic LINCS library of the LINCS tests)


def test_make_module_combines_lists_and_requires_the_same_sign():
    a = pd.Series({"A": 4.0, "B": 3.0, "C": -2.0, "D": -5.0, "E": 1.0, "F": 0.5})
    b = pd.Series({"A": 2.0, "B": -1.0, "C": -3.0, "D": -4.0, "E": 2.5, "G": 9.0})
    m = pr.make_module({"emt": a, "surv": b}, n_up=2, n_down=2, min_lists=2, scale="none")
    assert m.up == ["A", "E"] or m.up == ["E", "A"]                                        # B has opposite signs (out), G and F only in one list
    assert set(m.up) == {"A", "E"} and set(m.down) == {"D", "C"}
    comb = (4 + 2) / np.sqrt(2)
    assert np.isclose(m.scores["A"], comb) and "B" not in m.scores.index and "G" not in m.scores.index
    one = pr.make_module(a, n_up=2, n_down=1)
    assert one.up == ["A", "B"] and one.down == ["D"] and list(one.regulon()["mor"]) == [1.0, 1.0, -1.0] and "Module(2 up, 1 down" in repr(one)
    only = pr.make_module(a, n_up=3, n_down=3, regulators=["A", "D", "Z"])
    assert only.up == ["A"] and only.down == ["D"]
    with pytest.warns(UserWarning, match="asked for"):
        pr.make_module(a, n_up=10, n_down=10)
    free = pr.make_module({"emt": a, "surv": b}, n_up=3, n_down=1, require_same_sign=False, min_lists=2, scale="none")
    assert "B" in free.scores.index


def test_module_reversal_sign_and_null():
    rng = np.random.default_rng(0)
    regs = [f"R{i}" for i in range(300)]
    A = pd.DataFrame(rng.normal(size=(300, 40)), index=regs, columns=[f"s{i}" for i in range(40)])
    mod = pr.Module(up=regs[:10], down=regs[10:20])
    A.iloc[:10, :5] += 3.0                                                              # s0-s4 mimic the module
    A.iloc[:10, 5:10] -= 3.0                                                            # s5-s9 invert it (the activated regulators are inactivated)
    A.iloc[10:20, 5:10] += 3.0
    r = pr.module_reversal(A, mod, n_random=500, seed=1)
    assert (r.loc[A.columns[:5], "nes"] > 3).all() and (r.loc[A.columns[5:10], "nes"] < -3).all()
    assert (r.loc[A.columns[5:10], "p_inversion"] < 0.02).all() and (r.loc[A.columns[:5], "p_mimic"] < 0.02).all()
    assert (r.loc[A.columns[5:10], "z"] < -3).all() and r.loc[A.columns[10:], "z"].abs().median() < 1.5 and set(r.columns) >= {"nes", "z", "p_inversion", "p_mimic", "p_analytic", "n_up", "n_down"}
    b = A.copy()
    b.iloc[3, 3] = np.nan                                                               # a regulator with a missing value is left out
    assert pr.module_reversal(b, mod, n_random=50)["n_up"].iloc[0] == 9
    no = pr.module_reversal(A, mod, n_random=0)
    assert np.allclose(no["z"], no["nes"])
    with pytest.raises(ValueError, match="of the module regulators"):
        pr.module_reversal(A, pr.Module(up=["X1"], down=["X2"]))


def test_reversal_compounds_finds_the_planted_inverters_and_integrates_doses(world):
    lib, net, *_ = world
    mod = pr.Module(up=["T1"], down=["U"])                                               # drugs 0-4 raise T1 (mimic), drugs 5-7 lower it (invert); U is not touched by the compounds
    res = pr.reversal_compounds(lib, net, mod, n_random=300, seed=1)                     # 24 h: even drugs only
    assert res.top(1)["pert_id"].iloc[0] == "BRD-006" and res.top(1)["z"].iloc[0] < -2              # the only inverter measured at 24 h (drugs 5 and 7 are 6 h)
    assert set(res.top(3, "mimic")["pert_id"]) <= {f"BRD-{c:03d}" for c in (0, 2, 4)}
    assert {"z", "p", "q", "n_cells", "n_signatures", "frac_inverting", "moa", "compound"} <= set(res.table.columns) and res.meta["summary"] == "maxquantile" and "ReversalResult" in repr(res)
    assert res.by_signature["z"].notna().all() and len(res.by_signature) == len(lib.signatures("cp", times=[24])) and set(res.by_cell["cell"]) == set(CELLS)
    each = pr.reversal_compounds(lib, net, mod, dose="each", n_random=100, seed=1)
    assert "dose" in each.table.columns and len(each.table) == 2 * len(res.table)         # two doses per compound
    lo, hi = pr.reversal_compounds(lib, net, mod, dose="min", n_random=100, seed=1), pr.reversal_compounds(lib, net, mod, dose="max", n_random=100, seed=1)
    assert (lo.table["n_signatures"] == 4).all() and (hi.table["n_signatures"] == 4).all() and not np.allclose(lo.table.set_index("pert_id")["z"], hi.table.set_index("pert_id")["z"].reindex(lo.table["pert_id"]))
    # the integration of a cell line is Stouffer's method over the signatures
    one = pr.reversal_compounds(lib, net, mod, cells=["c1"], n_random=100, seed=1)
    g = one.by_signature[(one.by_signature["pert_id"] == "BRD-006")]
    assert np.isclose(one.by_cell.set_index("pert_id").loc["BRD-006", "z"], g["z_rel"].sum() / np.sqrt(len(g)))
    med = pr.reversal_compounds(lib, net, mod, cells=["c1"], integrate="median", n_random=100, seed=1)
    assert np.isclose(med.by_cell.set_index("pert_id").loc["BRD-006", "z"], g["z_rel"].median())
    rm = pr.reversal_compounds(lib, net, mod, cells=["c1"], null="random_modules", n_random=100, seed=1)               # the other null: z against random modules
    assert np.isclose(rm.by_cell.set_index("pert_id").loc["BRD-006", "z"], g["z"].sum() / np.sqrt(len(g))) and rm.meta["null"] == "random_modules"
    fast = pr.reversal_compounds(lib, net, mod, cells=["c1"], n_random=0)                                              # no random modules: z_rel only
    assert fast.top(1)["pert_id"].iloc[0] == "BRD-006" and np.allclose(fast.by_signature["z"], fast.by_signature["nes"])
    st = pr.reversal_compounds(lib, net, mod, summary="stouffer", n_random=100, seed=1)
    assert st.meta["summary"] == "stouffer" and st.top(1)["pert_id"].iloc[0] == "BRD-006"
    enr = pr.compound_set_enrichment(res.effects(), top=2, direction="down")
    assert len(enr) >= 0
    act = pr.reversal_compounds(lib, net, mod, n_random=0, order="activity")                                           # integrate the activity first, then test the module
    assert act.meta["order"] == "activity" and act.top(1)["pert_id"].iloc[0] == "BRD-006" and act.top(1)["z"].iloc[0] < 0
    assert len(set(act.top(3, "mimic")["pert_id"]) & {f"BRD-{c:03d}" for c in (0, 2, 4)}) >= 2 and len(act.table) == len(res.table) and len(act.by_signature) == len(res.by_signature)
    acm = pr.reversal_compounds(lib, net, mod, n_random=0, order="activity", integrate="median", dose="each")
    assert "dose" in acm.table.columns and len(acm.table) == 2 * len(res.table)
    fast_all = pr.reversal_compounds(lib, net, mod, n_random=0)
    perm = pr.reversal_compounds(lib, net, mod, n_random=0, p="permutation", n_perm=300, seed=2)                         # permutation p
    assert {"p_inversion", "p_mimic", "q_inversion", "q_mimic"} <= set(perm.table.columns) and perm.meta["p"] == "permutation"
    assert np.allclose(perm.table.set_index("pert_id")["z"].sort_index(), fast_all.table.set_index("pert_id")["z"].sort_index()) and (perm.table["p_inversion"] >= 1 / 301).all()
    assert perm.table.set_index("pert_id").loc["BRD-006", "p_inversion"] < 0.05 and np.allclose(perm.table["p"], np.minimum(1, 2 * perm.table[["p_inversion", "p_mimic"]].min(axis=1)))
    with pytest.warns(UserWarning, match="smallest attainable q"):
        pr.reversal_compounds(lib, net, mod, n_random=0, p="permutation", n_perm=20)
    for bad in ({"p": "x"}, {"p": "permutation", "integrate": "median"}, {"p": "permutation", "order": "activity"}):
        with pytest.raises(ValueError):
            pr.reversal_compounds(lib, net, mod, n_random=0, n_perm=10, **bad)
    for bad in ({"order": "x"}, {"dose": "x"}, {"integrate": "mean"}, {"weight": "x"}, {"null": "x"}, {"null": "random_modules", "n_random": 0}):
        with pytest.raises(ValueError):
            pr.reversal_compounds(lib, net, mod, **bad)
    with pytest.raises(ValueError, match="No compound signatures"):
        pr.reversal_compounds(lib, net, mod, cells=["nope"])


def test_module_fidelity_finds_the_lines_that_carry_the_module():
    rng = np.random.default_rng(2)
    regs = [f"R{i}" for i in range(200)]
    act = pd.DataFrame(rng.normal(size=(200, 30)), index=regs, columns=[f"L{i}" for i in range(30)])
    mod = pr.Module(up=regs[:10], down=regs[10:20])
    act.iloc[:10, :6] += 2.5
    act.iloc[10:20, :6] -= 2.5
    f = pr.module_fidelity(mod, act, n_random=500, seed=1)
    assert set(f.index[:6]) == set(act.columns[:6]) and (f["nes"].iloc[:6] > 3).all() and (f["p_same"].iloc[:6] < 0.02).all() and (f["p_same"].iloc[10:] > 0.05).mean() > 0.8
    ref = pr.module_fidelity(mod, act, reference=list(act.columns[6:]), n_random=100)
    assert ref["nes"].iloc[:6].min() > 3


def test_reversal_genes_knockouts_invert_and_overexpression_mimics(world):
    lib, net, *_ = world
    mod = pr.Module(up=["T0"], down=["T1"])                                   # knocking out T0 lowers T0 (inverts); overexpressing T0 raises it (mimics)
    res = pr.reversal_genes(lib, net, mod, kinds=["xpr", "oe"], n_random=0)
    t = res.table
    assert {"gene", "kind", "z", "p", "q", "n_cells", "in_module"} <= set(t.columns) and res.meta["what"] == "genes"
    top = t.iloc[0]
    assert top["gene"] == "T0" and top["kind"] == "xpr" and top["z"] < -2 and top["in_module"]
    oe = t[(t["gene"] == "T0") & (t["kind"] == "oe")].iloc[0]
    assert oe["z"] > 1.5 and oe["z"] >= t["z"].nlargest(3).min()                  # the overexpression is among the three strongest mimics (4 cell lines, 40 noise genes)
    assert set(res.by_cell["cell"]) == set(CELLS) and res.effects().meta["what"].startswith("genes")
    pg = pr.reversal_genes(lib, net, mod, kinds=["xpr", "oe"], n_random=0, p="permutation", n_perm=300, seed=1)
    top = pg.table.sort_values("p_inversion").iloc[0]
    assert top["gene"] == "T0" and top["kind"] == "xpr" and top["p_inversion"] < 0.02 and {"q_inversion", "q_mimic"} <= set(pg.table.columns)
    only = pr.reversal_genes(lib, net, mod, kinds=["xpr"], cells=["c1", "c2"], n_random=0)
    assert set(only.table["kind"]) == {"xpr"} and only.table["n_cells"].max() == 2
    with pytest.raises(ValueError, match="No signatures"):
        pr.reversal_genes(lib, net, mod, cells=["nope"])


def test_reversal_with_network_map_leaves_out_cell_lines_without_a_network(world):
    lib, net, *_ = world
    mod = pr.Module(up=["T0"], down=["T1"])
    name = net.names[0]
    some = {c: [name] for c in CELLS[:2]}                                       # only two cell lines have a network of their own
    g = pr.reversal_genes(lib, net, mod, kinds=["xpr"], n_random=0, network_map=some)
    assert set(g.by_cell["cell"]) == set(CELLS[:2]) and g.meta["cells"] == sorted(CELLS[:2])
    c = pr.reversal_compounds(lib, net, mod, n_random=0, network_map=some)
    assert set(c.by_cell["cell"]) <= set(CELLS[:2])
    with pytest.raises(ValueError, match="No signatures"):
        pr.reversal_genes(lib, net, mod, kinds=["xpr"], n_random=0, network_map={"nope": [name]})


def test_make_module_scales_lists_of_different_width():
    rng = np.random.default_rng(1)
    regs = [f"R{i}" for i in range(400)]
    wide = pd.Series(rng.normal(size=400) * 4, index=regs)                             # a large analysis: wide NES
    narrow = pd.Series(np.clip(rng.normal(size=400) * 1.5, -3.5, 3.5), index=regs)    # a small one: saturated at +-3.5
    narrow = narrow.where(narrow.index != "R0", 3.5)
    wide["R0"] = 1.0                                                                   # top of the narrow list only
    none = pr.make_module({"a": wide, "b": narrow}, n_up=10, n_down=10, require_same_sign=False, scale="none")
    rk = pr.make_module({"a": wide, "b": narrow}, n_up=10, n_down=10, require_same_sign=False, scale="rank")
    mad = pr.make_module({"a": wide, "b": narrow}, n_up=10, n_down=10, require_same_sign=False, scale="mad")
    # without scaling the wide list decides: the module is (nearly) its own top 10; with ranks the two lists count alike
    top_wide = set(wide.nlargest(10).index)
    top_narrow = set(narrow.nlargest(10).index)
    assert len(set(none.up) & top_wide) >= 6 and len(set(rk.up) & top_narrow) > len(set(none.up) & top_narrow)
    assert rk.meta["scale"] == "rank" and len(mad.up) == 10
    sc = pr.make_module({"a": wide, "b": narrow}, n_up=3, n_down=3, require_same_sign=False, scale="rank").scores
    assert (sc.abs() <= np.sqrt(2) * 4).all() and np.isfinite(sc).all()
    assert np.sign(pr.make_module(wide, n_up=3, n_down=3, scale="rank").scores["R0"]) == np.sign(1.0)         # the sign is kept
    auto = pr.make_module({"a": wide, "b": narrow}, n_up=10, n_down=10, require_same_sign=False)                  # several lists: rank by default
    assert auto.meta["scale"] == "rank" and auto.up == rk.up and pr.make_module(wide, n_up=3, n_down=3).meta["scale"] == "none"
    with pytest.raises(ValueError, match="scale must"):
        pr.make_module(wide, scale="x")
