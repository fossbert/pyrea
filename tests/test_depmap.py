import numpy as np
import pandas as pd
import pytest

import pyrea as pr


@pytest.fixture()
def folder(tmp_path):
    ids = ["ACH-1", "ACH-2", "ACH-3", "ACH-4"]
    pd.DataFrame({"ModelID": ids, "CellLineName": ["A-1", "B 2", "C3", "D4"], "StrippedCellLineName": ["A1", "B2", "C3", "D4"],
                  "OncotreeLineage": ["Esophagus/Stomach", "Lung", "Esophagus/Stomach", "Lung"], "OncotreePrimaryDisease": ["Gastric", "NSCLC", "Esophageal", "NSCLC"],
                  "OncotreeSubtype": "x", "DepmapModelType": ["STAD", "LUAD", "ESCA", "LUAD"], "CCLEName": [f"{n}_TISSUE" for n in ["A1", "B2", "C3", "D4"]],
                  "RRID": ["CVCL_1", "CVCL_2", "CVCL_3", "CVCL_4"]}).to_csv(tmp_path / "Model.csv", index=False)
    rng = np.random.default_rng(1)
    # expression: one row per sequencing profile, ACH-2 has two (only the default is used)
    e = pd.DataFrame({"SequencingID": ["s1", "s2", "s2b", "s3", "s4"], "ModelConditionID": "mc", "ModelID": ["ACH-1", "ACH-2", "ACH-2", "ACH-3", "ACH-4"],
                      "IsDefaultEntryForMC": "Yes", "IsDefaultEntryForModel": ["Yes", "Yes", "No", "Yes", "Yes"],
                      "ZEB1 (6935)": [1.0, 2.0, 99.0, 3.0, 4.0], "ZCCHC24 (219654)": [5.0, 6.0, 99.0, 7.0, 8.0], "TP53 (7157)": rng.normal(size=5)})
    e.to_csv(tmp_path / "OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv")
    pd.DataFrame({"": ["ACH-1", "ACH-2", "ACH-4"], "ZEB1 (6935)": [-0.1, -0.5, 0.2], "TP53 (7157)": [0.0, 0.1, 0.2]}).set_index("").to_csv(tmp_path / "CRISPRGeneEffect.csv")
    m = pd.DataFrame({"SequencingID": ["s1", "s2", "s3"], "ModelID": ["ACH-1", "ACH-2", "ACH-3"], "ModelConditionID": "mc", "IsDefaultEntryForModel": "Yes",
                      "IsDefaultEntryForMC": "Yes", "TP53 (7157)": [0.0, 2.0, 1.0]})
    m.to_csv(tmp_path / "OmicsSomaticMutationsMatrixDamaging.csv")
    pd.DataFrame({"SequencingID": ["s1", "s2"], "ModelID": ["ACH-1", "ACH-2"], "ModelConditionID": "mc", "IsDefaultEntryForModel": "Yes", "IsDefaultEntryForMC": "Yes",
                  "MSIScore": [1.0, 30.0], "Ploidy": [2.0, 3.0]}).to_csv(tmp_path / "OmicsGlobalSignatures.csv")
    pd.DataFrame({"ModelID": ["ACH-1", "ACH-2"], "MSI": [False, True]}).to_csv(tmp_path / "OmicsInferredMolecularSubtypes.csv", index=False)
    return tmp_path


def test_matrices_default_entry_genes_and_rows(folder):
    dm = pr.DepMap(folder)
    e = dm.expression()
    assert list(e.index) == ["ACH-1", "ACH-2", "ACH-3", "ACH-4"] and set(e.columns) == {"ZEB1", "ZCCHC24", "TP53"}
    assert e.loc["ACH-2", "ZEB1"] == 2.0 and e.dtypes["ZEB1"] == np.float32            # the default entry, not the 99 of the second profile
    assert list(dm.expression(["ZEB1"]).columns) == ["ZEB1"]
    assert list(dm.expression(lineage="stomach").index) == ["ACH-1", "ACH-3"]
    assert list(dm.expression(models=["ACH-4", "ACH-9"]).index) == ["ACH-4"]
    with pytest.warns(UserWarning, match="not in"):
        assert list(dm.expression(["ZEB1", "NOPE"]).columns) == ["ZEB1"]
    g = dm.gene_effect(["ZEB1"])
    assert list(g.index) == ["ACH-1", "ACH-2", "ACH-4"] and g.index.name == "ModelID"
    assert dm.mutations(["TP53"]).loc["ACH-2", "TP53"] == 2
    with pytest.raises(ValueError, match="kind"):
        dm.mutations(kind="x")
    with pytest.raises(FileNotFoundError):
        dm.copy_number()


def test_tables_selection_and_cache(folder, tmp_path):
    dm = pr.DepMap(folder, cache_dir=tmp_path / "cache")
    assert list(dm.signatures().columns) == ["MSIScore", "Ploidy"] and list(dm.subtypes().index) == ["ACH-1", "ACH-2"]
    assert list(dm.select_models(lineage="lung")) == ["ACH-2", "ACH-4"]
    assert list(dm.select_models(lineage=["lung", "stomach"], model_type="LUAD")) == ["ACH-2", "ACH-4"]
    a = dm.expression()
    assert list((tmp_path / "cache").glob("depmap-expression-*.pkl"))
    b = dm.expression()                                                                   # from the cache
    pd.testing.assert_frame_equal(a, b)
    assert "ACH-1" in repr(dm) or "expression" in repr(dm)


def test_match_lincs_models(folder):
    dm = pr.DepMap(folder)
    ci = pd.DataFrame({"cell_iname": ["A1", "B-2", "X9", "HEKX"], "cell_alias": [np.nan, np.nan, np.nan, "D4|other"], "cellosaurus_id": [np.nan] * 4})
    m = pr.match_lincs_models(ci, dm)
    assert m.to_dict() == {"A1": "ACH-1", "B-2": "ACH-2", "HEKX": "ACH-4"}
