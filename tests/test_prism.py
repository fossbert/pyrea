import numpy as np
import pandas as pd
import pytest

import pyrea as pr

MODELS = ["ACH-1", "ACH-2", "ACH-3", "ACH-4"]


@pytest.fixture()
def folder(tmp_path):
    cols = ["BRD-K0000001A-001-01-1::2.5::HTS", "BRD-K0000001A-002-01-1::2.5::MTS004", "BRD-K0000002B-001-01-1::2.5::HTS",
            "BRD-K0000003C-001-01-1::0.6::HTS"]
    rng = np.random.default_rng(0)
    mat = pd.DataFrame(rng.normal(size=(4, 4)), index=MODELS, columns=cols)
    mat.to_csv(tmp_path / "primary-screen-replicate-collapsed-logfold-change.csv")
    pd.DataFrame({"column_name": cols, "broad_id": [c.split("::")[0] for c in cols], "name": ["drugA", "drugA", "drugB", "drugC"],
                  "dose": [2.5, 2.5, 2.5, 0.6], "screen_id": ["HTS", "MTS004", "HTS", "HTS"], "moa": ["mTOR inhibitor", "mTOR inhibitor", "x", "y"],
                  "target": ["MTOR", "MTOR", np.nan, np.nan], "phase": "Launched"}).to_csv(tmp_path / "primary-screen-replicate-collapsed-treatment-info.csv", index=False)
    info = pd.DataFrame({"row_name": MODELS, "depmap_id": MODELS, "ccle_name": [m + "_X" for m in MODELS], "primary_tissue": "lung",
                         "secondary_tissue": "lung_a", "passed_str_profiling": [True, True, True, False]})
    info.to_csv(tmp_path / "primary-screen-cell-line-info.csv", index=False)
    info.to_csv(tmp_path / "secondary-screen-cell-line-info.csv", index=False)
    rows = []
    for scr, comp in [("MTS010", "BRD-K0000001A"), ("HTS002", "BRD-K0000001A"), ("HTS002", "BRD-K0000002B")]:
        for i, m in enumerate(MODELS):
            rows.append(dict(broad_id=comp + "-001-01-1", depmap_id=m, screen_id=scr, auc=0.1 * (i + 1) + (5 if scr == "HTS002" else 0), ic50=[1.0, 10.0, np.nan, 2.0][i],
                             ec50=1.0, r2=[0.9, -0.1, 0.8, 0.8][i], name="drugA" if comp.endswith("1A") else "drugB", moa="mTOR inhibitor", target="MTOR",
                             phase="Launched", indication="NA", passed_str_profiling=m != "ACH-4"))
    pd.DataFrame(rows).to_csv(tmp_path / "secondary-screen-dose-response-curve-parameters.csv", index=False)
    return tmp_path


def test_primary_collapses_batches_dose_and_drops_failed_str(folder):
    p = pr.read_prism_primary(folder)
    assert p.kind == "primary" and p.measure == "logfold_change"
    assert list(p.matrix.index) == MODELS[:3]                                  # ACH-4 failed STR
    assert list(p.matrix.columns) == ["BRD-K0000001A", "BRD-K0000002B"]        # 0.6 uM condition left out, batches collapsed
    raw = pd.read_csv(folder / "primary-screen-replicate-collapsed-logfold-change.csv", index_col=0)
    assert np.allclose(p.matrix["BRD-K0000001A"], raw.iloc[:3, :2].mean(axis=1))
    assert p.compounds.loc["BRD-K0000001A", "screen"] == "HTS,MTS004" and p.compounds.loc["BRD-K0000001A", "n_batches"] == 2
    assert pr.read_prism_primary(folder, dose=None).matrix.shape[1] == 3
    assert pr.read_prism_primary(folder, drop_failed_str=False).matrix.shape[0] == 4
    with pytest.raises(ValueError, match="No condition"):
        pr.read_prism_primary(folder, screens=["NOPE"])


def test_secondary_priority_of_screens_measures_and_filters(folder):
    s = pr.read_prism_secondary(folder)                                        # default: MTS screens only
    assert list(s.matrix.columns) == ["BRD-K0000001A"] and list(s.matrix.index) == MODELS[:3]
    assert np.allclose(s.matrix["BRD-K0000001A"], [0.1, 0.2, 0.3])             # no r2 filter: the curve with r2 < 0 is kept
    both = pr.read_prism_secondary(folder, screens=("MTS010", "HTS002"))
    assert set(both.matrix.columns) == {"BRD-K0000001A", "BRD-K0000002B"}
    assert np.allclose(both.matrix["BRD-K0000001A"], [0.1, 0.2, 0.3])          # the compound comes from MTS010, not HTS002
    assert both.matrix["BRD-K0000002B"].min() > 5
    assert "ACH-2" not in pr.read_prism_secondary(folder, min_r2=0.5).matrix.index          # its only curve has r2 < 0.5
    ic = pr.read_prism_secondary(folder, measure="ic50")
    assert ic.measure == "log10_ic50" and np.isclose(ic.matrix.loc["ACH-1", "BRD-K0000001A"], 0.0) and np.isnan(ic.matrix.loc["ACH-3", "BRD-K0000001A"])
    with pytest.raises(ValueError, match="measure"):
        pr.read_prism_secondary(folder, measure="x")


def test_restrict_and_find(folder):
    p = pr.read_prism_primary(folder)
    assert list(p.restrict(models=["ACH-1", "ACH-3", "ACH-9"]).matrix.index) == ["ACH-1", "ACH-3"]
    assert list(p.restrict(compounds=["drugB"]).matrix.columns) == ["BRD-K0000002B"]
    assert list(p.find("mtor").index) == ["BRD-K0000001A"]
    assert "3 cell lines" in repr(p)
