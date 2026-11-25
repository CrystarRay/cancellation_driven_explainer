# Reproduce Project P

From the Project P directory, run the commands below. The shared workspace contains historical experiment source, raw Wikipedia features, original temporal neighbor indices, frozen checkpoints and prefix banks. The Reddit loader accepts the archived QIEA-TGX tree through P_QIEA. The native author fixtures accept P_SOTA_ARCHIVE and P_MEM_ARCHIVE. Python package and data paths, checkpoint SHA256s and the exception for the Reddit dtype repair are recorded in the runtime and Reddit manifests. Keep upstream experiment directories in place.

```bash
./run.sh source/explainer_p.py 134655 --seed 11 -k 8 --out /tmp/wiki-explanation.json
./run.sh source/explainer_p.py 577884 --dataset reddit -k 8 --out /tmp/reddit-explanation.json
./run.sh source/verify_api.py
./run.sh source/analysis_p.py
./run.sh source/extra_analysis.py
./run.sh source/figures_p.py
./run.sh source/report_p.py
./run.sh source/release_p.py
```

A fresh full run uses `reproduce.sh /absolute/path/to/new-workspace`. It creates a new output tree, links shared upstream assets, copies the Project P source and reruns enrollment, discovery, development, freezing and confirmation in order. Provide a new destination. Frozen score files and prior experiments stay in place. Baseline seeds and structural selection order are deterministic. Runtime and RSS depend on hardware and contention. Some upstream loaders retain absolute archive paths as recorded in earlier experiments. The fitting references, shared checkpoint files and author dependencies are needed to replay from scratch; this artifact does not redistribute all external checkpoints or Wikipedia/Reddit features.

`runs/{dev,test}/QUERY_SEED` and `runs/reddit/QUERY` contain credit arrays, masks, actual candidate probe logits, method-specific runtime/call counts, final signed removal and retention records. The binary score archive maps eligible indices back to (event ID, original raw column). `traces/api_*.json` are standalone explanations with the full registered panel outputs and address maps. `tables/feature_selections.csv` materializes all selected addresses. Full small games are stored in `traces/discovery_*.npz`. Figures 1 and 10 are conceptual; the other 13 use measurement tables.

The original-host TGNNSHAP smoke test uses the archived native virtual environment and reduced feature sampling on an early chronological example. MemExplainer uses the archived original architecture checkpoint, with an independent replay of the author attribution body. See `source/original_examples.py`. The common-game TGNNSHAP solver calls FEX4's pinned implementation. The shared TemGX environment, the original-host virtual environment and the MemExplainer source checkout have distinct dependencies. The authors’ full published benchmark scores are outside the set of reproduced measurements.

The API can also serve later native event IDs outside the locked study cohort. It finds two recent distinct structural neighbors or accepts an explicit pair via `explain(query_id, donors=(first, second))`. For Wikipedia the supplied donors must belong to the actual memory/readout dependency graph; Reddit supports directly visible donors. A custom, already qualified historical game may be supplied with the history argument. These serving modes reuse the frozen optimizer. Two additional out-of-cohort examples exercise both model families and are excluded from the confirmation statistics. [Wikipedia example](traces/serving_smoke_wikipedia.json) · [Reddit example](traces/serving_smoke_reddit.json)

Run `./run.sh source/test_p.py` to check every measured six-mask search trace, retained-world verification and public output cardinality. The model-world archives under each query directory store all unique locked selections and their four keep/three removal logits, deduplicated across methods and budgets. Their checksums appear in `tables/world_archive.csv`.
