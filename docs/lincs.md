[pyrea](../README.md) · [documentation index](../README.md#documentation)

# Regulator activity in LINCS perturbation signatures (`pyrea.lincs`)

The level 5 signatures of the CLUE **beta** release (LINCS L1000; moderated z-scores of 12 328 genes per signature) contain overexpression (**OE**), CRISPR
knockout (**XPR**), shRNA knockdown (**SH**, with the consensus signatures **SHCGS**) and compound (**CP**) perturbations. `pyrea.lincs` determines the activity of regulators in them and answers, for a candidate such as ZEB1
or ZCCHC24:

1. Does the activity of the regulator fall when its own gene is knocked out and rise when it is overexpressed? (`tf_response`)
2. Which other regulators change when the gene is perturbed (top X)? (`perturbation_targets`)
3. For genes **without** a perturbation of their own: the perturbation of which genes changes the activity most? (`perturbed_by`)
4. Which compounds raise or lower the activity, and which mechanisms of action are enriched? (`tf_in_compounds`, `compound_set_enrichment`)

## Files and opening the library

Needed from CLUE: the `level5_beta_trt_{oe,xpr,sh,cp}_n..x12328.gctx` matrices and `siginfo_beta.txt`, `geneinfo_beta.txt`; optional `cellinfo_beta.txt` (lineage of
the cell lines) and `compoundinfo_beta.txt` (mechanism of action, targets).

```python
from pathlib import Path
d = Path("~/Downloads").expanduser()
lib = pr.LincsLibrary(d / "siginfo_beta.txt", d / "geneinfo_beta.txt",
                      oe=d / "level5_beta_trt_oe_n34171x12328.gctx", xpr=d / "level5_beta_trt_xpr_n142901x12328.gctx",
                      sh=d / "level5_beta_trt_sh_n238351x12328.gctx",                       # shRNA: constructs ("sh") and consensus gene signatures ("shcgs")
                      cp=d / "level5_beta_trt_cp_...gctx",                                    # when the download is complete
                      cellinfo=d / "cellinfo_beta.txt", compoundinfo=d / "compoundinfo_beta.txt")
lib.signatures("xpr", gene="ZEB1", qc_pass=True)         # metadata of the signatures (cell line, time, dose, quality, lineage, ...)
lib.read(ids)                                             # genes x signatures (float32), read from disk on demand
```

**shRNA (`sh=`).** The shRNA matrix (10.95 GB, 238 351 columns) is one file that holds three kinds of signatures, which `LincsLibrary` separates by the `pert_type` of
`siginfo` (`lib.sig["kind"]`; `lib.sig["file"]` is the file the column is read from): `trt_sh` = **`"sh"`** (single constructs, 177 263), `trt_sh.cgs` = **`"shcgs"`** (consensus gene signatures over
the constructs of a gene, 36 720) and `trt_sh.css` (seed-sequence consensus signatures, 24 368; ignored, because they do not belong to one gene). Use `kinds=["sh"]` for the constructs (110 302 pass `qc_pass`) or
`kinds=["shcgs"]` for the consensus (17 cell lines); do not pool them, a gene would be counted twice. `shcgs` has `qc_pass = 0` throughout (the consensus carries no quality code), so it is **exempt from the QC filter**
(`signatures(qc_pass=True)` keeps all of it; `qc_report` shows it as 100 %). Knockdown and knockout both expect a **fall** of the regulator in `tf_response`. ZCCHC24 has no perturbation in any LINCS type;
ZEB1 is covered (27 `sh` constructs in 9 lines, 20 `xpr` in 10).

The matrices are read from disk in blocks with `h5py` (nothing is loaded as a whole; the XPR matrix has 6.5 GB). Only the needed columns of `siginfo` are read
(the beta file has 1.2 million rows and 40 columns). The name of the perturbation is `pert_iname` or `cmap_name` (the gene symbol for OE and XPR); signatures in a
file whose `pert_type` does not fit (controls) are left out; files that list the 12 328 genes in a different order are aligned. `lib.sig` is the table of all
signatures (`kind`, `pert`, `cell`, `lineage`, `disease`, `time`, `dose`, quality columns).

**Quality.** `qc_pass=True` keeps the signatures that passed the CLUE quality control (`qc_pass == 1`); it is the **default** of all analyses
(`qc_pass=False` uses everything; no effect without the column).

## Networks and the activity (aREA, metaVIPER)

The activity of a regulator in a signature is the aREA enrichment of its regulon in the signature: the genes of the signature are ranked, the targets enter with
mode of regulation and likelihood, the result is the normalised enrichment score (NES). The signatures are already differential (z-scores against the plate
controls), so no signature step is applied (`method="none"`). The calculation is `pr.area_nes`, a numpy implementation that is tested to equal `viper::viper` (also
for regulons above 1000 targets); it is needed because the XPR matrix alone has 140 000 signatures.

```python
net = pr.LincsNetworks(lib, net_paths, minsize=25, cache_dir="results/lincs_networks")     # dict name -> .rds path or regulon DataFrame
net.coverage; net.tf_coverage("ZEB1")        # regulators usable in LINCS (>= minsize targets among its 12 328 genes), targets of a regulator per network
act = lib.activity(sig_ids, net, regulators=["ZEB1", "ZCCHC24"])                          # regulators x signatures
```

- **All networks are the default** and are integrated like metaVIPER, as `viper` does with a list of regulons: for every regulator and signature the weighted mean of the
  NES of the networks that contain it, with weights `|NES| ** mvws` (`pr.metaviper`, tested against `viper` with a list of regulons; `viper_activity` accepts a dict of
  regulons too). `per_network=True` returns the NES of every network.
- **Tumour-line-specific analyses.** `use=["BRCA", "STAD"]` restricts the networks, and `network_map={"breast": ["BRCA"], "MCF7": ["BRCA"], "colon": ["COAD"]}` integrates
  only the networks of the cell line (looked up first) or of its lineage (`cellinfo` `cell_lineage`) for each signature; cell lines that are not in the map use all networks.
  The cell lines of a tumour type are selected with `cells=` / `lineage=`.
  In the activity functions (`activity`, `perturbed_by`, `scan_regulators`, ...) a cell line that is not in the map is integrated over all networks of `use`. In
  `reversal_genes` and `reversal_compounds` the map is **strict**: `network_map=` measures every signature with the network of its own cell line and **leaves out the cell
  lines that are not in the map** (no network of their own); `meta["cells"]` lists the lines used. With a map the signatures of one network are processed together,
  so that each block computes only its own network.
  81 of the 245 cell lines have an unknown lineage in `cellinfo_beta.txt` (patient-derived pools, normal and stem cells, hardly any of them in CCLE/DepMap). `LincsLibrary(..., lineage_map=)` completes
  them: by default `pr.DEFAULT_LINEAGE_MAP` (HEK293T, HPTEC, AALE, 1HAE, HUH751, LHSAR, C42, HME, HMELZ, HAP1, CD34); a mapping of your own overrides it, `{}` switches it off.
- The NES of **one regulator** is comparable between signatures; NES of different regulators are only roughly comparable (the size of the regulon enters). The analyses
  therefore standardise every regulator against its own background (below).

## 1. Activity in the own perturbation: `tf_response`

```python
r = pr.tf_response(lib, "ZEB1", net, kinds=["xpr", "oe"], background=2000, seed=1)
r.summary     # per kind: n_signatures, n_cells, median_nes, frac_expected, auc, z_cells, p_cells, expression_rho
r.table       # per signature: nes, expression_z (the gene's own level in the signature), bg_percentile, expected
r.cells       # per kind and cell line: median activity and its percentile among the signatures of other genes in this cell line
```

Expected direction: XPR negative, OE positive. The activity is compared with its activity in `background` signatures of **other genes in the same cell lines** (same kind), so the
question is whether the change is larger than the one of an arbitrary perturbation (baselines of cell lines and plates cancel). `auc` is the probability that an own signature
is more extreme in the expected direction than a background signature; `z_cells` / `p_cells` are Stouffer's z over the cell lines of the percentile of the cell line's median
among the background of that cell line (one-sided); `expression_rho` correlates the gene's own level in the signature with the activity (the gene itself is not in its regulon,
so this is an independent check of the network).

## 2. Which regulators change when a gene is perturbed: `perturbation_targets`

```python
e = pr.perturbation_targets(lib, "ZEB1", net, kind="xpr", background=1500)
e.down(25); e.up(25)          # regulator, z, z_median, n_cells, n_signatures, frac_same_sign, self
```

The activity of all regulators in the signatures of the gene is standardised against the activity of the same regulator in the background signatures of other genes in the same
cell line (`z` per signature); the signatures of a cell line are summarised by their median and the cell lines by the CMap statistic (`summary`, see below; `min_cells` cell lines). `self` marks the regulator of
the perturbed gene.

## 3. Genes without a perturbation: which perturbations change the regulator? `perturbed_by`

```python
res = pr.perturbed_by(lib, "ZCCHC24", net, kinds=["xpr", "oe"], min_cells=3, cache_dir="results/lincs_scans")
res.down(25, kind="xpr"); res.up(25, kind="oe")        # kind, gene, z, z_median, n_cells, n_signatures, frac_same_sign, p, q, self
```

The activity of the regulator is determined in **all** signatures of the kind (chunked; one scan per regulator and kind is cached), standardised within the cell line and kind (a
cell line with a high baseline does not dominate), summarised per perturbed gene (median per cell line, CMap statistic over cell lines, at least `min_cells`). `p` is a normal
approximation and `q` Benjamini-Hochberg within a kind; replicate and guide signatures are correlated, so read `q` as an aid for the ranking.

### Specific or a broad response? `perturbation_specificity`

The knockout of an essential gene (transcription, replication, translation) shifts the state of the cell and with it the activity of hundreds of regulators; such a hit of
`perturbed_by` says little about the regulator. `perturbation_specificity` places the regulator among **all** regulators for the signatures of each hit:

```python
hits = list(res.down(10, kind="xpr")["gene"]) + list(res.up(10, kind="xpr")["gene"])
pr.perturbation_specificity(lib, "ZCCHC24", hits, net, kind="xpr")
# gene, n_signatures, n_cells, z, rank (by |z| among all regulators), n_regulators, percentile (small = specific), n_changed (|z| >= 3), n_up, n_down
```

A hit is specific if the regulator is among the few that change (small `percentile`, small `n_changed`); a broad response (hundreds of regulators with `|z| >= 3`) points to a
generic cell-state change. Cost: one `perturbation_targets` per gene (all regulators, all networks).

## 4. Compounds: `tf_in_compounds`

```python
c = pr.tf_in_compounds(lib, "ZEB1", net, lineage="breast", times=[24], min_dose=1.0, min_cells=3)
c.up(25); c.down(25)                                   # pert_id, compound, moa, target, z, n_cells, ...
pr.compound_set_enrichment(c, top=100, direction="down", column="moa")     # mechanisms of action among the strongest decreases
```

Selection by `cells`, `lineage`, `times` (hours), `min_dose`. The activity is standardised within cell line and time (dose and plate effects are not modelled), summarised per compound
(median per cell line, CMap statistic over cell lines). The enrichment splits `moa` / `target` at `|` and tests the top compounds against all compounds of the table (one-sided Fisher test,
Benjamini-Hochberg).

## What the results do and do not say

- The activity is inferred from the signature, not measured. A fall of the activity after the knockout of its own gene (question 1) is a check of the network and of the knockdown in that cell
  line; a missing fall does not show that the regulator is inactive (the regulon may not hold in the cell line).
- Only 12 328 genes are in the signatures (978 measured, the rest inferred); regulons are cut to them (`net.tf_coverage`). Regulators with few targets left are not scored.
- Perturbation signatures of different genes in one cell line share plate and batch effects; the standardisation within the cell line removes the baseline, not every structure.
- The z values are descriptive. They rank candidates; replicates (guides, constructs, doses) are not independent.

## Example (CLUE beta, pan-cancer TF networks of 23 TCGA cohorts, `qc_pass`)

Which perturbations exist: ZEB1 has 20 XPR and no OE signatures (10 cell lines), SNAI2 20 XPR and 18 OE, **ZCCHC24, GRHL2 and HNF1A have none** (ZEB2: 20 XPR, 1 OE). The
LINCS genes cover 69 to 440 targets of ZEB1 and 73 to 466 of ZCCHC24 per network.

- **Own perturbation (`tf_response`).** The activity responds only weakly in the expected direction: ZEB1 XPR median NES +0.39 (frac. expected 0.5, AUC 0.51, `p_cells` 0.38), SNAI2 XPR
  -0.81 (`p_cells` 0.045) and OE +0.43 (0.076), TP53 OE +1.1 (69 % expected, AUC 0.65, `p_cells` 0.35). Networks from tumours, a single-signature z-score and cell lines in which the regulator
  is little active limit what a knockout can show; a missing fall is not evidence of an inactive regulator.
- **Regulators changed by ZEB1 XPR (`perturbation_targets`, 20 signatures, 10 cell lines).** The epithelial regulators rise: OVOL1 (z 3.8), GRHL1, IRX4, ELF3, OVOL2, GRHL3, GRHL2 (z 3.1), SOX9 -
  the known antagonism of ZEB1 with OVOL and GRHL2. (z values are not corrected for the 1 700 regulators tested.)
- **Genes that change ZCCHC24 (`perturbed_by`, 5 157 XPR and 2 507 OE genes, about 9 minutes with 23 networks, then cached).** The activity rises most after XPR of TRRAP, CCNA2, RBBP6, COPA,
  RRM2, XPO1 and BRAF, and falls after XPR of NRG1, LAG3, DUSP7, RASAL2 and TP53. **`perturbation_specificity` shows that most are broad responses**: 200 to 970 of 1 688 regulators change
  with the same perturbation (essential genes). More specific: DUSP7 (rank 10 of 1 688, only 39 regulators change), LAG3 (rank 10, 236), BRAF (rank 6, 202), RBBP6 (rank 14, 344). BRAF and
  DUSP7 point in opposite MAPK directions (BRAF XPR up, DUSP7 XPR down); other MAPK genes (KRAS, RAF1, MAP2K2: up; MAPK3: down) lean the same way but none passes `q < 0.1`, so this is a lead, not
  a result.
- **Compounds (`tf_in_compounds`, ZEB1, MCF7 / A549 / HT29 at 24 h: 75 000 signatures, 8 600 compounds, 3 minutes).** No single compound passes the correction (three cell lines), but the
  mechanisms of action are informative: among the compounds that raise ZEB1 activity **MTOR inhibitors** (5 of 15, `q` 0.0005), **PI3K inhibitors** (3 of 16, 0.05) and IGF-1 inhibitors (2 of 6,
  0.05) are enriched.


## Do two regulators respond alike? `effect_concordance`

```python
r = pr.effect_concordance(lib, "ZCCHC24", "ZEB1", net_stad, kind="xpr", cells=["AGS"], n_random=200)
r                      # rho over the perturbations, activity rho, p_random, p_matched
r.random               # the random regulator pairs (rho, activity_rho)
```

Spearman correlation of the effects of both regulators over all perturbed genes (`kind="xpr"`/`"oe"`) or compounds (`"cp"`, with `lineage=` / `times=`), compared with `n_random` random pairs of other
regulators of the same networks. Regulators of one network respond alike for trivial reasons (shared targets, shared baseline activity), so `p_random` is lenient; `p_matched` compares only with the random pairs
whose activity correlation over the signatures is closest to that of the pair (`n_matched`). A concordance that beats these pairs is evidence for shared upstream control.

## Speed: many regulators, one pass (`scan_regulators`, `n_jobs`)

`perturbed_by` / `tf_in_compounds` read and rank every signature once **per regulator**: for XPR (130 000 signatures) a pass takes ~8 minutes, the activity of ten regulators
costs the same as that of one (the ranking of the 12 328 genes dominates, not the regulons). Compute all regulators you need in one pass and the later calls find them in the cache:

```python
pr.scan_regulators(lib, regulators, net, kinds=["xpr", "oe"], cache_dir="results/lincs_scans", n_jobs=6)    # ~4 min for 10 regulators (XPR + OE), once
pb = {g: pr.perturbed_by(lib, g, net, kinds=["xpr", "oe"], min_cells=3, cache_dir="results/lincs_scans") for g in regulators}   # now cache hits
```

The cache key is the same as that of `perturbed_by` (same `kinds`, `cells`, `use`, `network_map`, `mvws`), existing caches are reused, only missing regulators are computed. `n_jobs` (threads, also in
`LincsLibrary.activity`, `perturbed_by`, `tf_in_compounds`) speeds up the ranking ~2.5x at 4-8 threads (about 1 GB of memory per block in flight at `size=4000`). The normal quantiles of aREA now use
`scipy.special.ndtri` (same values, ~25 % faster ranking).

## The regulators a compound changes: `compound_targets`

```python
r = pr.compound_targets(lib, "entinostat", net, cells=["MCF7", "A549", "HT29", "A375", "PC3"], times=[24], min_cells=3, n_jobs=6)    # name or pert_id
r.up(15); r.down(15)        # regulator, z, z_median, n_cells, n_signatures, frac_same_sign, p, q
r.meta["moa"], r.meta["target"]
```

The reverse of `tf_in_compounds`: the activity of **all** regulators is determined in the signatures of the compound and in up to `background` (400) signatures of other compounds per cell line and time;
every regulator is standardised against that background, the signatures of a cell line are summarised by the median and the cell lines by the CMap statistic. Doses are pooled (`min_dose=` or one call per dose).
All regulators of 23 networks take a few minutes (the NES of ~1 700 regulators in ~2 000 signatures); with `regulators=[...]` it takes seconds. Example (5 lines, 24 h): the HDAC inhibitor entinostat
raises FOXC1, MSX2, SNAI1, WNT5A (z 3.9-4.5, q 0.01-0.02) and also ZEB1 (z 3.0) and ZCCHC24 (z 3.3); the mTOR inhibitor AZD-8055 gives ZEB1 +1.2 and ZCCHC24 +0.9 (not significant against 2 000 background signatures).
`q` is over ~1 700 regulators and the signatures are correlated: a ranking aid.

## A module of regulators: `reversal_genes`, `reversal_compounds`

A set of regulators (for example candidates that go together) is a `pr.Module` (all `up`, or with a `down` side); the perturbations that raise or lower it come from the reversal functions (aREA of the module on the activity of every signature, see the next section), `z > 0`: the perturbation raises the module, `z < 0`: it lowers it. `scan_regulators` caches the activity of chosen regulators for `perturbed_by` and `tf_in_compounds`.

```python
mod = pr.Module(up=["ZEB1", "ZCCHC24", "SNAI2"], down=[])
g = pr.reversal_genes(lib, net, mod, kinds=["xpr", "oe"], min_cells=3)                                  # which gene perturbations move the module
c = pr.reversal_compounds(lib, net, mod, lineage="breast", times=[24], min_cells=2, p="permutation")   # which compounds
pr.compound_set_enrichment(c.effects(), top=100, direction="up")
# every cell line with the network of its tumour type, lines without a network left out
nm = {"A549": ["LUAD"], "MCF7": ["BRCA"], "HT29": ["COAD"]}
g = pr.reversal_genes(lib, net, mod, kinds=["xpr"], network_map=nm)
```

## The compound signatures as matrices: `compound_matrix`

```python
cm = lib.compound_matrix(lineage="stomach", times=[24])         # one genes x compounds matrix per cell line (AGS, IM95, MKN45)
cm                                                              # CompoundMatrices(AGS: 96 compounds, IM95: 119 compounds, MKN45: 119 compounds; 12327 genes)
cm["AGS"]                                                       # DataFrame genes x compounds (columns: BRD-K... ids)
cm.compounds                                                    # per column: pert_id, compound name, moa, target, dose, time
cm.n_signatures["AGS"]                                          # signatures behind every column
cm.stack()                                                      # all lines side by side, columns "cell|compound"

reg = pr.read_regulon_rds("TF_network.rds")                     # your own aREA on the values
nes = {cell: pr.area_nes(m, reg, minsize=25) for cell, m in cm.matrices.items()}      # regulators x compounds per cell line
```

The values are the **level 5 moderated z-scores** of the CLUE beta files (differential expression against the plate controls, comparable between signatures), not log fold changes; log fold changes
are the lower levels, not part of the download. Replicates, doses and plates of a compound in a cell line are summarised per gene (`how="median"|"mean"`); `dose="pool"` (default) pools all doses,
`"max"` takes the highest dose of every compound in the cell line, `"each"` makes a column per compound and dose (`BRD-K...|10uM`); with several times in the selection the time is part of the column key
(`BRD-K...|24h`). The cell lines are never pooled: effects are cell-line specific. `min_signatures` leaves out sparse columns; `size` limits the signatures read at a time (~50 KB each; a compound is never split
between reads).

## The compound activity matrix: `compound_activity`, and 24 h as the default

```python
ca = lib.compound_activity(net_stad, lineage="stomach", n_jobs=6)    # per cell line: regulators x compounds, NES (aREA), median over doses / replicates
ca["AGS"]                                                           # DataFrame regulators x compounds (columns: BRD-K... ids); ca.compounds has name / moa / target
ca.zscore()["AGS"]                                                  # every regulator standardised across the compounds of the cell line (what tf_in_compounds ranks)
lib.compound_activity(net, cells=["AGS", "IM95"], regulators=["ZCCHC24", "ZEB1"])      # a few regulators: seconds
```

The simple matrix of this page: for each cell line one table regulators x compounds. The NES of every signature is computed with aREA (all networks integrated like metaVIPER), then the signatures of a compound in a cell line (all doses,
replicates, plates) are summarised by the **median**; the cell lines are not pooled. Selection and `dose` / `how` / `min_signatures` as in `compound_matrix`. All compound functions
(`tf_in_compounds`, `compound_matrix`, `compound_activity`, `compound_targets`, `reversal_compounds`, and `effect_concordance` for compounds) use **24 h by default** (`times=None` = all times; with several times the signatures of a
compound at different times are pooled in one median in `tf_in_compounds`, the time is part of the column key in `compound_matrix` / `compound_activity`). Reason: in five cell lines with 6 h and 24 h signatures
the time explains almost none of the variance of the NES of a compound within a cell line (a global shift ~0, compound-specific time effects 2-6 %), the dose trend 5-14 % of the variance within compound and time,
and identical conditions (same compound, time and dose) agree only with r ~ 0.2-0.4 (ZCCHC24 0.26-0.44).


## Standard quality filter

`LincsLibrary(...)` removes the signatures that did not pass the CLUE quality control (`qc_pass`) **when the library is built**; nothing downstream (selections, activity, scans, caches, `compound_matrix`, ...) ever sees them.

```python
lib = pr.LincsLibrary(...)                 # qc_pass=True: keeps qc_pass > 0   -> repr shows the number of excluded signatures
lib.qc_report                              # per kind: n_total, n_passed, n_excluded, share_passed
lib.qc_by_cell                             # the same per cell line
pr.LincsLibrary(..., qc_pass=False)        # keep everything (signatures(qc_pass=True) still filters per call)
pr.LincsLibrary(..., qc_min=2)             # a stricter threshold (default qc_min=1, i.e. qc_pass > 0)
```

In the beta files (895 332 perturbation signatures) 75 % pass with the standard filter `qc_pass > 0`: compounds 70.8 % (510 270 of 720 216), overexpression 75.0 % (25 632 of 34 171), knockouts 95.0 % (133 876 of 140 945).
`qc_pass` is 0 (failed) or 1 (passed) for compounds and overexpression. Knockouts also hold 1 884 signatures with 2 and 1 840 with 3, only in LCLC103H and HCC1806. They are **not failures**: all of them are `is_hiq`, and their replicate correlation
(`cc_q75`, median 0.30-0.31) and TAS (0.18) are higher than those of the passed signatures with 1 (0.21 / 0.15) and the failed ones with 0 (0.17 / 0.13), which is why they are kept: the filter is simply `qc_pass > 0`. (The
Qcodes -1 to 3 of the dpeak peak calling of the L1000 assay describe single measurements, not these signature-level codes; a mapping between the two is not documented in the files.)
The stomach lines: AGS 10 227 of 10 643 knockouts and 532 of 708 compounds, IM95 332 of 361, MKN-45 317 of 361 (no 2 or 3 among them). The selection of the analyses so far (`qc_pass == 1` per call) is the same for all lines except LCLC103H and HCC1806
(knockouts); caches of scans that include those two lines (all-line knockout scans) are computed again once, everything else stays valid. Without a `qc_pass` column in `siginfo` nothing is filtered (`qc_report` is `None`).


## Summary over the cell lines: the CMap statistic (default)

Wherever the cell lines of a perturbation are combined (`perturbed_by`, `tf_in_compounds`, `perturbation_targets`, `compound_targets`, `reversal_genes`, `reversal_compounds`, `effect_concordance`), `summary="maxquantile"` is the
default: the **maximum quantile statistic of the CMap** (Subramanian et al., Cell 2017). The per-cell-line values (median over the signatures of the cell line, standardised within the cell line) are summarised by their
upper (67th) and lower (33rd) quantile, and the one with the larger absolute value is kept (`Qhi` if `Qhi >= |Qlo|`, else `Qlo`). Unlike a mean, a median or Stouffer's z it is sensitive to a signal in a **subset** of the cell lines
(a compound that acts in two of five lines is not averaged away); a signal that is the same in all lines gives the same value as any other summary. It is on the scale of the per-line values (not multiplied by the square root of the number of lines).

```python
pr.tf_in_compounds(lib, "ZEB1", net, lineage="breast")                       # summary="maxquantile": z = CMap statistic, z_stouffer = the former z (also in the table)
pr.tf_in_compounds(lib, "ZEB1", net, lineage="breast", summary="stouffer")   # the sum of the per-line values / sqrt(number of lines), as before
```

`p` is **empirical**: for a group seen in `k` cell lines, `k` per-cell-line values are drawn at random from all per-cell-line values of the table (100 000 draws), their summary is the null distribution (the cell lines are treated as independent);
`q` is Benjamini-Hochberg over the groups. This replaces the normal approximation of Stouffer's z, which was conservative because medians over a few signatures vary less than a standard normal (SD of the per-line values ~0.8). On the five core lines
(ZCCHC24, 5 406 compounds) the two statistics rank the compounds alike (Spearman 0.94-0.96), and 46 compounds reach q < 0.1 (26 with q < 0.05) against 33 (13) with Stouffer.
`RankedEffects.meta["summary"]` records the choice.

## Signature strength: `signature_strength`

```python
ss = lib.signature_strength(lineage="stomach", times=[24])          # or pr.signature_strength(lib, sig_ids)
ss[["cell", "dose", "nsample", "ss", "ss_file", "cc_q75", "tas", "tas_file"]]
```

`ss` = the number of the 978 landmark genes with `|z * sqrt(nsample)| >= 2` (CMap's signature strength, Subramanian et al. 2017), recomputed from the level 5 values. For the core lines it reproduces the `ss_ngene` column of the file exactly (Spearman 1.00), and the TAS
(`sqrt(ss * cc_q75 / 978)`, where `cc_q75`, the replicate correlation, is known). It also exists where the file has none: the gastric lines (project `ASG`) have `nsample = 1` (single measurements, no replicate consensus) and
`ss_ngene`, `tas`, `cc_q75` of 0, so `tas` is NaN there while `ss` is defined. In the gastric lines (24 h) the median `ss` is 38 [10th-90th percentile 16-291] against 114 [59-398] in the five core lines, and it rises with the dose
(median 26-35 at 0.12 uM, 35-42 at 1.11 uM, 67-100 at 10 uM): at the lowest dose many signatures are barely active. CMap calls a signature transcriptionally active at TAS >= 0.2.

## Does a compound invert a module? OncoTreat-style reversal (`make_module`, `reversal_compounds`)

After OncoTreat (Alvarez et al., Nat Genet 2018; Mundi et al., Cancer Discov 2023): a **module** of the 25 most activated and the 25 most inactivated regulators of a state (here: poor survival and EMT) is tested against the protein activity
signature of every compound; a compound **inverts** the module when the activated regulators are inactivated and the inactivated ones activated. The test is aREA with the module as a signed regulon (+1 activated, -1 inactivated);
**negative NES = inversion**, positive = the compound mimics the state.

```python
mod = pr.make_module({"emt": nes_emt, "survival": nes_surv}, n_up=25, n_down=25, regulators=net.regulators())    # two rankings -> one module
res = pr.reversal_compounds(lib, net_stad, mod, lineage="stomach")                  # 24 h, all doses pooled, Stouffer within the line, CMap statistic over the lines
res.top(15)                                                                         # most inverting (z < 0); res.top(15, "mimic"): the compounds that mimic the state
res.by_cell, res.by_signature                                                        # per cell line, per signature (nes, z, z_rel, p_inversion, p_mimic, ...)
pr.compound_set_enrichment(res.effects(), top=30, direction="down")                  # mechanisms among the most inverting
pr.module_fidelity(mod, act_dm)                                                      # which cell lines carry the module at baseline (OncoMatch)?
```

- **`make_module`** takes one ranking (Series) or several (dict / DataFrame, e.g. the msVIPER NES of the EMT subtype against the rest across cohorts and the aREA of the Cox z-scores of the survival signature). Several lists are combined per regulator with Stouffer's
  method, a regulator needs the same sign in all lists (`require_same_sign`) and is only taken if it has a usable regulon in the network (`regulators=`). The papers use 25 + 25 (stable for 10 to 200). msVIPER scores of different analyses are not on one scale (a
  survival analysis with 1 371 regulators: NES -9 to +13; a small subtype comparison: -3.4 to +3.5, saturated), and Stouffer's sum would then be decided by the wide list: `scale="rank"` replaces the magnitude of each score by the normal quantile of its rank within its list
  (sign kept), `"mad"` divides by the robust SD, `"none"` leaves the scores as given. The default `"auto"` is `"rank"` when several lists are combined and `"none"` for one ranking. With the survival and EMT-subtype lists of `msViper_Analysis_Subtypes_TCGAst.xlsx` (sheets 1 and 2, score = second-to-last column) all ten EMT candidates are in the
  25 up regulators with every scale; the `rank` module shares 25 of 25 / 25 of 25 up / down regulators with itself and 16-17 / 13-14 with the `none` / `mad` modules; the down side holds proliferation regulators (E2F family, FOXM1, MYBL2, TOP2A: low in the
  genomically stable subtype) next to epithelial ones (GRHL2, HNF1A, KLF5, IRF6, ELF3), which matters for what an inversion means.
- **`module_reversal(signatures, module)`** is the core (regulators x signatures in, one row per signature out): `nes`, `z` (against random modules of the same size), `p_inversion`, `p_mimic`, `p_analytic`.
- **`p="permutation"`** (`reversal_compounds`, `reversal_genes`): the signatures are shuffled among the compounds (genes) within every cell line, time and kind (`n_perm`, default 100 000; only counters are kept), integration and CMap statistic are repeated; the table gets `p_inversion`, `p_mimic` (one-sided) and `q_inversion`, `q_mimic` (BH); `p` is two-sided. The smallest attainable q is `N / (n_perm + 1)`, a warning says when that is >= 0.05 (a scan of 5 000 genes needs `n_perm` of about 1 000 000, a few minutes). Needs `order="module"` and Stouffer integration. The signatures of a line are treated as exchangeable (plate and batch effects are not modelled; several guides of one gene are no independent observations). Single-line scans (knockouts in AGS) get usable p and q this way.
- **`order`** (`reversal_compounds`, `reversal_genes`): `"module"` (default) tests the module on every signature and integrates the results; `"activity"` first integrates the regulator activity of a compound within the cell line (Stouffer or median over doses and replicates), tests the module once on the integrated profile and standardises against the other compounds of the line. In the gastric lines both agree closely (Spearman rho 0.98 of z, 22 of the 25 strongest inverters shared).
- **`reversal_compounds`** follows the papers: the result is computed **per condition** (signature of a compound at a dose in a cell line) and **integrated with Stouffer's method over doses and replicates** (Alvarez 2018; `integrate="median"` for the median;
  `weight="ss"` weights the signatures by their strength, see `signature_strength`), then over the cell lines with the CMap maximum-quantile statistic (`summary`). `dose="pool"` (default) uses all doses, `"min"` / `"max"` the lowest / highest of each
  compound and cell line, `"each"` gives one row per compound and dose.
- **Null:** the NES of a module of strongly coupled regulators varies between signatures much more than that of random regulator sets (EMT candidates: SD of the random-module z is 3.2 and 40 % of the signatures reach p < 0.05), so the default
  standardises the module NES against the other signatures of the same cell line and time (`z_rel`, `null="signatures"`, as in all other compound functions); `null="random_modules"` uses the random modules.
- **`reversal_genes`**: the same for genetic perturbations (`kinds=["xpr", "oe", "sh", "shcgs"]`): per gene and kind, standardised within the cell line, integrated over constructs and replicates, summarised over the cell lines;
  `in_module` flags the genes of the module. A knockout that inverts the module, or an overexpression that mimics it, points at an upstream driver (in the gastric lines only AGS has knockouts, none has overexpression). Knockout (`xpr`) and knockdown (`sh`) agree little per gene: for the STAD module the Spearman correlation of the gene-level z over the 2 090 genes tested in both is 0.05 (same cell line and gene: 0.03), the shared hits are core-essential genes whose loss slows proliferation, so read a single gene from one technology with care.
- **Figures** (`pyrea.reversal_plot`, one Axes per function, statistics added by `add_*`): `plot_reversal(profile, module, ax)` one profile with the module (barcode of the activated regulators in red and the inactivated ones in blue,
  running sums, a colour strip of the profile; `add_reversal_stats(ax, nes, p)` writes NES, p and the verdict into the panel); `plot_reversal_stack(profiles, module, ax)` many profiles under each other (Mundi 2023, Fig. 2B); `plot_reversal_summary(result, ax)`
  the strongest compounds or genes with the cell lines as dots; `plot_regulator_targets(ges, pas, regulon, regulators, ax)` (not tied to LINCS) the targets of selected regulators in a gene expression signature, see below; `plot_fidelity(fid, ax)` cell lines by module NES (bars with the subtype as colour and LINCS lines marked, or strips by group). The regulators of a profile run from the most **inactivated**
  (left) to the most activated (right): an inversion shows as red bars to the left and blue bars to the right. The older `GseaReg` plot also takes a module regulon (`mod.regulon()`); its legend names are set with `target_labels=("activated MRs", "inactivated MRs")`.
- **`module_fidelity`**: aREA of the module on the differential activity of cell lines or tumours (every regulator standardised across the lines): which lines carry the state, and are therefore suitable to test an inversion. The three gastric lines of LINCS are
  G-INT lines with low activity of the EMT candidates (module rank 78, 101 and 137 of 137 lines), where an inversion is hardly testable.
- **Example** (gastric lines AGS, IM95, MKN45, STAD network, a module of the ten EMT candidates up and ten epithelial regulators down): 825 signatures, 119 compounds; the most inverting are quizartinib (z -2.0), moxifloxacin, selumetinib, azathioprine, orciprenaline
  (q >= 0.54), the most mimicking panobinostat (z 2.8, q 0.035) and the HDAC inhibitor entinostat (z 2.2); the ranking from the lowest dose agrees with the pooled one with Spearman 0.68, from the highest dose with 0.76; the weighting by signature strength with 0.94.
