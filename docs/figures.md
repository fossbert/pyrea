# Figure size and text standard

The plot functions of pyrea are made for manuscripts: a single panel fits **70 mm width** (about 1/3 of an A4 page) and **at most 74 mm height** (1/4 of the page) and keeps its text at 5.5-7 pt at that size, so that it can be placed without rescaling.

| | size | text |
|---|---|---|
| single panel (`plot_*`, `ax=None`) | 70 mm x 62 mm; matrices and forest plots follow the number of rows / columns (rows 3.5 mm, up to 74 mm, taller only with many rows) | axis labels 6.5 pt, tick labels 6 pt, annotations 5.5 pt, panel title 7 pt |
| overview (`plot_comutation`, `plot_phenocopy`, `plot_mps_traits`, ...) | panels of 70 mm, at most 180 mm wide (A4 text block) | as above, panel letters 8 pt |

```python
import pyrea as pr

pr.panel_size()                       # (2.76, 2.44) inch: the default figsize of a panel
pr.panel_size(rows=12)                # a forest / bar plot with 12 rows
pr.overview_size(3, 1)                # 3 panels in one row within 180 mm
fig, ax = plt.subplots(figsize=pr.panel_size())
with pr.small_style():                # the matching matplotlib style for your own panels
    ...
```

All plot functions draw into a given `ax` (the size is then yours) and use the small style internally, so that text that is not sized explicitly follows the standard. The statistics are put in with the `add_*` functions, so that a panel stays clean. The numbers are in `pyrea.figstyle` (`PANEL_W`, `PANEL_H`, `MAX_H`, `TEXT_W`, `FONT`).


## Targets of selected regulators in a signature (`plot_regulator_targets`)

Where do the targets of a regulator lie in a gene expression signature (GES), and what is the regulator's activity (PAS)? One row per regulator: the targets at their position in the GES
(flat colour strip on top, most down to most up), each row in its own frame, **positive targets** (`mor >= 0`) in red in the upper half, **negative targets** in blue in the lower half; two columns of boxed cells on the right give the
rank of the regulator's activity (`ACT`; 1 = most activated) and of its own gene in the GES (`EXPR`), so that a regulator whose activity moves while its transcript does not stands out. 70 mm wide, text 5.5-7 pt.

```python
nes = pr.area_nes(ges.to_frame("sig"), regulon, minsize=25)["sig"]                 # PAS: regulator -> NES
ax = pr.plot_regulator_targets(ges, nes, regulon, ["ZCCHC24", "ZEB1", "TSHZ3", "FOXM1", "E2F2"])      # ges: gene -> score (e.g. the DESeq2 Wald statistic)
pr.plot_regulator_targets(ges, nes, regulon, n=7, cells="value")                  # the 7 largest |NES|; NES and score instead of ranks
ax._targets                                                                        # n positive / negative targets, NES and score of every row
```

`regulators=None` takes the `n` regulators with the largest `|NES|`; `sort="nes"` (default) puts the most activated regulator at the top, `sort="given"` keeps the order. `cells="rank"` (default) shows the rank with discrete percentile colours, `cells="value"` the NES and the score on a diverging scale
(NES saturates at `nes_lim`, the score at its 98th percentile). With `ax=` the bars are drawn into your Axes; the strip and the two columns are inset above and to the right of it
(leave about 45 % of the figure width free on the right).
