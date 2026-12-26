# DepMap and PRISM: cell-line data

DepMap cell lines are identified by `ModelID` (`ACH-...`). The files are downloaded from the DepMap portal (release 26Q3 and the PRISM Repurposing
download) into one folder and are not part of the package.

## Omics, CRISPR and annotation: `DepMap`

```python
dm = pr.DepMap("../Shared/data/depmap", cache_dir="results/depmap_cache")     # the cache holds whole matrices as float32 (csv: ~30 s, cache: seconds)
dm.expression(["ZEB1", "ZCCHC24"])             # cell lines x genes, log2(TPM+1); dm.expression().T = genes x cell lines for VIPER / aREA
dm.gene_effect(["ZEB1"], lineage="stomach")    # CRISPR Chronos effect (corrected=False: the uncorrected file)
dm.copy_number(["ERBB2"]); dm.mutations(["TP53"]); dm.mutations(["KRAS"], kind="hotspot")      # 0 / 1 / 2 (homozygous)
dm.signatures(); dm.subtypes(); dm.confounders(); dm.models; dm.compounds()
dm.select_models(lineage="stomach")            # ModelIDs by OncotreeLineage / Disease / Subtype / DepmapModelType (substring)
dm.coverage()                                  # cell lines per data type and with all of them
pr.match_lincs_models(lib.cellinfo, dm)        # LINCS cell_iname -> ModelID
```

Files of the release folder: `Model`, `OmicsExpressionTPMLogp1HumanProteinCodingGenes`, `CRISPRGeneEffect` (`...Uncorrected`), `OmicsCNGeneWGS`,
`OmicsSomaticMutationsMatrixDamaging` / `...Hotspot`, `OmicsGlobalSignatures`, `OmicsInferredMolecularSubtypes`, `CRISPRConfounders`, `PortalCompounds`.
Every table is reduced to the **default entry of each model** (`IsDefaultEntryForModel`), so each cell line occurs once. Gene columns lose the `(entrez)` suffix.
The gene effect is Chronos corrected for copy number and scaled (0 = non-essential, -1 = median of common essentials); the file is also cleaned of confounding
principal components, which can dampen real lineage signal: compare with `corrected=False`. 1 214 of 2 554 models have expression, gene effect, copy number and mutations.

## Regulator activity of the cell lines: `cell_line_activity`

```python
expr = dm.expression().T                                                      # genes x cell lines
nets = pr.LincsNetworks(list(expr.index), net_paths, minsize=25, cache_dir="results/depmap_networks")   # the networks cut to the DepMap genes
act = pr.cell_line_activity(expr, nets)                                       # regulators x cell lines, ~1 min for 2 130 lines and 23 networks
act_lineage = pr.cell_line_activity(expr[dm.select_models(lineage="stomach").intersection(expr.columns)], nets)   # relative to one lineage
```

aREA NES (identical to `viper`, see `pyrea.area_nes`) of every network, integrated like metaVIPER (`mvws`, `use=` for a subset of the networks). The signature of a gene is its
expression relative to the other cell lines **of the matrix** (`signature="mad"`): decide with the selection of the cell lines against which cohort activity is measured
(all lines: pan-line; one lineage: within-lineage). The result goes directly into `pr.activity_specificity` etc.; lineage as covariate: `pd.get_dummies(lineage)`.

**One network per tumour type: `network_map`.** `pr.cell_line_activity(expr, nets, network_map={"ACH-000001": ["STAD"], "ACH-000002": ["BRCA"]})` measures every cell line with
the network(s) of its own tumour type only (`ModelID` -> network names, subset of `use`); **cell lines that are not in the map are left out** of the result (they have no
network of their own), and only the lines of the map are computed. The signature (`"mad"`) is still taken against all lines of `expr`: select them beforehand to change the
reference. A `ValueError` names networks in the map that are not among the networks used.

## Genomic features and activity: `activity_associations`

```python
F = pd.concat([(dm.mutations() > 0).astype(float).add_suffix("_damaging"), dm.subtypes().astype(float)], axis=1)      # samples x features, binary or continuous
cov = pd.get_dummies(lineage).astype(float).join(burden)                                                                # lineage dummies + further covariates
res = pr.activity_associations(act.loc[["ZCCHC24", "ZEB1"]], F, covariates=cov, min_n=10)                              # long table, sorted by p per regulator
```

A linear model `activity ~ feature + covariates` per feature (many at once, Frisch-Waugh-Lovell). `beta` is in SD of the activity (binary feature: mutated minus wild type;
continuous feature: slope of ranks on ranks, a partial Spearman coefficient), with `se`, `t`, `p` and `q` (Benjamini-Hochberg per regulator and kind). A binary feature needs
`min_n` samples with and without; missing feature values drop a sample from that feature only. **Always adjust for the lineage**, and for mutation-rich cell lines
(microsatellite instable, hypermutated) add `MSIScore` and the log mutation count: otherwise hundreds of passenger genes of MSI lines (ACVR2A, RPL22, ARID1A, KMT2B/C, ...) come out as hits.
Dependencies (`dm.gene_effect()`, continuous: partial Spearman) use the same function; adjust for the lineage and the screen properties (`dm.confounders()`: library, growth pattern, `ScreenNNMD`).
Negative `beta`: higher activity, more dependent on the gene. Run the scan on `gene_effect(corrected=False)` too: the corrected file is cleaned of confounding principal components.
Genome-wide copy number gives thousands of hits (chromosome arms move together): use it for chosen loci, not as a scan.

## Drug response: PRISM Repurposing (`read_prism_primary`, `read_prism_secondary`)

```python
p = pr.read_prism_primary("../Shared/data/depmap")                   # 568 lines x ~4 500 compounds, log2 fold change vs DMSO at 2.5 uM
s = pr.read_prism_secondary("../Shared/data/depmap")                 # 480 lines x 210 compounds, AUC of the dose-response curve
s_ic = pr.read_prism_secondary("../Shared/data/depmap", measure="ic50")   # log10 IC50 (uM), missing where the curve does not reach 50 %
p.matrix, p.compounds, p.lines        # ModelID x compound_id, name / moa / target / phase / screen, ccle_name / tissue / STR flag
p.restrict(models=model_ids, min_lines=30)    # a cell-line selection; compounds with too few values dropped
p.find("mtor")                                # compounds by name, mechanism of action or target
```

- **Lower = more sensitive** for every measure (negative log fold change, small AUC, small IC50). A positive correlation of an activity with the response
  therefore means: high activity, **resistant**.
- **Compound id** = the Broad id without the batch suffix (`BRD-K12345678`), the same id as `pert_id` in LINCS: a compound table of
  `tf_in_compounds` joins to `p.compounds` / `p.matrix.columns` directly.
- Primary: several conditions of a compound (batches, the screens HTS and MTS004) are averaged; only conditions within `dose=(2.0, 3.0)` uM are used.
  Cell lines that failed STR profiling are dropped (`drop_failed_str=False` keeps them).
- Secondary: the file holds four screens. A compound measured in several is taken from the first of `screens` (default `("MTS010", "MTS006", "MTS005")`, the
  README recommends MTS010). `HTS002` is the primary screen in curve form (1 395 compounds); it is not used by default so that the primary data are not
  counted twice. About 210 compounds remain, 208 of them also in the primary screen.
- No `r2` filter by default: curves of inactive compounds are flat and have a low r² although the AUC is valid; a filter removes inactive combinations
  (24 % of all curves have a negative r²). `min_r2=` is available.
