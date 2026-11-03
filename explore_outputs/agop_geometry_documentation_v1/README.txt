AGOP Geometry in TGN -- complete research discussion document
============================================================
Date: 2026-11-03

START HERE
  summary_en.pdf Concise all-English explanation for a colleague.
  summary_en.tex Editable source for that explanation; compile with pdfLaTeX.
  talk_script_en.txt Short plain-English speaking script.

DETAILED TECHNICAL RECORD (earlier version)
  main.pdf       Compiled Chinese report with an English abstract/talk script.
  main.tex       Full editable LaTeX source.
  figures/       Seven vector-PDF figures plus high-resolution PNG previews.
  tables/        Nine TeX tables generated from saved measurements.

Scope
  This report explains the completed full-history geometry diagnostic and the
  subsequent geometry-based event explainer versus native MemExplainer study.
  It does not run new experiments. Experimental outputs remain unchanged.
  The positive geometry result and mixed downstream results are kept separate.

Compile locally
  pdflatex -interaction=nonstopmode -halt-on-error summary_en.tex
  pdflatex -interaction=nonstopmode -halt-on-error summary_en.tex

  For the detailed Chinese technical record:
  xelatex -interaction=nonstopmode -halt-on-error main.tex
  xelatex -interaction=nonstopmode -halt-on-error main.tex

  Alternatively, with a working TeX bundle:
  tectonic main.tex

  Requires a TeX installation with ctex, fontspec, amsmath, amssymb, bm,
  booktabs, array, tabularx, longtable, graphicx, xcolor, enumitem, caption,
  placeins, fancyhdr, xurl and hyperref. Noto CJK fonts are used when found;
  otherwise the document uses Fandol fonts bundled with TeX Live.

Overleaf
  Upload the source ZIP, choose XeLaTeX, and select main.tex as the main file.
  Uploaded PDFs and tables are sufficient; Python is not needed to compile.

Regenerate figures and tables (optional)
  python -m pip install -r requirements.txt
  python make_figures.py

  The script verifies SHA256 hashes of the bundled snapshots, then reads CSV
  and JSON data locally. It does not load a TGN, train, fit AGOP or select events.
  Diagrams 01 and 02 are explanatory schematics. Figures 03--07 show measured
  data. Matplotlib source is provided for all figures, including the diagrams.

Data and audit
  SOURCE_DATA.json records the original workspace paths and snapshot hashes.
  data/geometry/ contains the 20-node experiment's data, protocol and audits.
  data/events/ contains the 60-query comparison, all 6600 rows, and diagnostics.
  data/provenance/ includes checkpoint provenance and the local replay/selection
  implementation snapshots. These are evidence, not standalone runnable models.
  The raw model checkpoint and large gradient caches remain in the workspace's
  original experiment directories; they are not required to rebuild this report.

Reading order for discussion with Calli
  1. What node memory is, and what the gradient is taken with respect to.
  2. Which queries are averaged to form AGOP and what its directions mean.
  3. Why remove the mean axis and compare equal-dimensional random spaces.
  4. Held-out gradient coverage and actual small-perturbation responses.
  5. How singleton replay effects connect geometry to historical events.
  6. Exact meanings of strict deletion and memory-only replay.
  7. All budgets, paired uncertainty, rank reduction and present limitations.

External references
  TGN: https://arxiv.org/abs/2006.10637
  MemExplainer: https://arxiv.org/abs/2607.07716
  AGOP/RFM background: https://arxiv.org/abs/2401.04553
  References provide background. Numerical findings come from local artifacts.

The report is an experiment record for discussion, not a claim of paper-level
reproduction, cross-model superiority, validated novelty or causal semantics.
