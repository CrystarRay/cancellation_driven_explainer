# ReLoSwap experimental figures

**ReLoSwap (Reference-Local Swap Search)** is the presentation name for the frozen historical feature explainer archived under the method ID `P6`. Each numbered figure is available as an editable vector PDF and a 320 dpi PNG. Lower retention error means the retained features more closely reproduce the factual prediction.

| Figure | What the figure measures | Plotted records |
|---|---|---|
| [1 · Main comparison](figure_01.pdf) · [PNG](figure_01.png) | Search, ranking and sanity controls across four raw-feature settings. Hatched bars denote TGAT. Forward greedy has its own two-link panel with a matched ReLoSwap comparison. Read bar heights against the axis of their panel. | `data/means.csv`, `data/matched_greedy.csv` |
| [2 · Feature budget](figure_02.pdf) · [PNG](figure_02.png) | Error as the number of retained historical coordinates increases from 4 to 32. Represents all four candidate widths and all 24 links per dataset. | `data/by_k.csv` |
| [3 · Fidelity and runtime](figure_03.pdf) · [PNG](figure_03.png) | Four-link end-to-end timing study at 72 candidates and four retained coordinates. Circles around points identify nondominated observations among the 16 methods profiled. ReLoSwap reaches this frontier on Reddit TGAT. | `data/runtime.csv` |
| [4 · Ablation](figure_04.pdf) · [PNG](figure_04.png) | Six executed one-component changes on the original pruning cohort. Using a factual-state gradient decreases mean error on Wikipedia and increases it on Reddit. | `data/pruning.csv` |
| [5 · Candidate width](figure_05.pdf) · [PNG](figure_05.png) | Error at 72, 288, 576 and 1,152 eligible coordinates. The four setting-specific curves show how the relative advantage changes as additional historical coordinates become eligible for replacement. | `data/by_width.csv` |
| [6 · Withheld references](figure_06.pdf) · [PNG](figure_06.png) | All 24 link-level observations for each displayed method and setting, with median and interquartile range. UCI uses derived input channels. Several baselines have lower mean withheld error than ReLoSwap. | `data/query_means.csv` |
| [7 · Paired intervals](figure_07.pdf) · [PNG](figure_07.png) | ReLoSwap minus comparator in mean in-panel error, with query and chronological-block 95% intervals. Both intervals favor ReLoSwap against Gradient + Search on all four raw-feature settings. | `data/paired.csv` |
| [8 · Win/loss matrix](figure_08.pdf) · [PNG](figure_08.png) | Separate in-panel and withheld outcomes for every comparator and budget tier in the benchmark coverage table. Partial comparisons are starred. The derived-feature UCI results include supported losses. | `data/heatmap.csv`, `data/coverage.csv`, `data/paired.csv` |

## Standalone presentation curves

Each file contains one chart on a white background. The orange curve shows ReLoSwap. Shading is a pointwise 95% target-link bootstrap interval for the mean retention error. Smaller errors indicate better retention. The plotted means and intervals are stored in `data/curve_intervals.csv`.

| Setting | Retained feature budget | Candidate width |
|---|---|---|
| Wikipedia TGN | [PNG](single_panels/figure_02_wiki_TGN.png) · [PDF](single_panels/figure_02_wiki_TGN.pdf) | [PNG](single_panels/figure_05_wiki_TGN.png) · [PDF](single_panels/figure_05_wiki_TGN.pdf) |
| Wikipedia TGAT | [PNG](single_panels/figure_02_wiki_TGAT.png) · [PDF](single_panels/figure_02_wiki_TGAT.pdf) | [PNG](single_panels/figure_05_wiki_TGAT.png) · [PDF](single_panels/figure_05_wiki_TGAT.pdf) |
| Reddit TGN | [PNG](single_panels/figure_02_reddit_TGN.png) · [PDF](single_panels/figure_02_reddit_TGN.pdf) | [PNG](single_panels/figure_05_reddit_TGN.png) · [PDF](single_panels/figure_05_reddit_TGN.pdf) |
| Reddit TGAT | [PNG](single_panels/figure_02_reddit_TGAT.png) · [PDF](single_panels/figure_02_reddit_TGAT.pdf) | [PNG](single_panels/figure_05_reddit_TGAT.png) · [PDF](single_panels/figure_05_reddit_TGAT.pdf) |

**Method labels.** IG denotes Integrated Gradients. Singleton ranks exact one-coordinate replacement effects. Owen uses the pinned author solver adapted to the fixed-topology historical feature game. One-path is the separate grouped permutation approximation. A search suffix indicates the common subset-search wrapper. A ranking's top-k retention measures the selected subset rather than numerical attribution accuracy.

**Reproduction.** In this directory, run `python plot.py` to redraw from the included CSVs. Run `python extract.py` first inside the original repository to rebuild them from the archived native outcomes. The scripts require Python 3.10+, NumPy, pandas, Matplotlib and Pillow. The exact hashes and checks are described in [data validation](DATA_VALIDATION.md).
