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
