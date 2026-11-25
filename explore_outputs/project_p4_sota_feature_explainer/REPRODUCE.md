# Reproduce and inspect P4

From the directory containing this file, one command explains a frozen native link and writes its verified feature selection to a new file. The two examples use the same structural enrollment as independent testing.

    ./run.sh source/explainer4.py wiki 144936 --seed 11 -k 8 --out /tmp/p4-wikipedia-example.json
    ./run.sh source/explainer4.py reddit 605754 -k 8 --out /tmp/p4-reddit-example.json

To use Python, place this experiment's source directory on the import path and use the pinned environment.

    from explainer4 import TemporalFeatureExplainerP4
    explainer = TemporalFeatureExplainerP4("wiki", seed=11, feature_budget=8, compute_budget=19)
    result = explainer.explain(144936)
    print(result["selected_features"], result["retention_results"]["panel_mean"])

For another native query, pass a validated enrollment dictionary as history. It contains the dataset, native target ID, endpoints, timestamp, batch, original donor event IDs, eligible columns, and distinct historical fitting and verification donor ID lists. Use the structural/time rules in core4.enroll and the cohort manifest. The registered API uses a supported dataset and seed to resolve the corresponding frozen predictor. The compute budget caps selection worlds. Independent verification costs are returned separately.

## Reproduce the experiments

The following command executes qualification, enumeration, breadth-first development, selection, combination, refinement, pruning, freezing, confirmation, supplemental controls and reporting, in a fresh sibling of this experiment.

    bash reproduce.sh ../project_p4_replica

Use the pinned TemGX Python environment described in the checkpoint manifest or supply its interpreter through S4_PYTHON. P4_WORKERS controls the main native benchmark worker process count. These are deterministic compute workers for functions on fixed inputs. The host must have the native Wikipedia and Reddit data, both frozen-model repositories, prior P/P2/P3 and H1/S4 source and shared native replay contexts available at the registered filesystem paths. Check the model hashes before running a relocated installation. The retained native model/data dependencies are local research assets. Setup on a machine without those assets requires restoring them. The study uses a single research agent and CPU-native PyTorch execution.

A full repeat generates new latency measurements and a new time-stamped freeze manifest. Development's first gradient-wrapper acquisition charged an extra redundant backward; the released driver reuses that gradient. Feature selections agreed with the identical common solver. The measured original development costs are preserved. Selection, pruning and confirmation used the deduplicated wrapper. Deterministic rankings, candidate masks and native logits are the reproducibility targets; wall time varies with host load. The additional pair diagnostic uses archived development pair worlds and 24 fresh singleton worlds for each game.

The frozen API returns within-query value-disjoint verification. The supplementary cross-cohort donor audit is a separate verifier. Run source/reference_audit4.py and source/strict4.py with the launcher after generating the reference manifest. Its run folders store stricter donor IDs, projected values, exact keep/remove logits, and fresh verification costs. [Strict donor results](tables/strict_summary.csv)

## Inspect or regenerate results

    ./run.sh source/figures4.py
    ./run.sh source/reports4.py
    ./run.sh source/release4.py

Each runs/PHASE/DATASET_QUERY_SEED_WIDTH directory contains metrics.csv, native.npz with factual logit, features, masks, keep/remove logits and references, credits.npz containing original signed estimates, selections.json and trace.json. In the native arrays event identity is events[column // 172] and its raw coordinate is column % 172. The columns of keep and remove use reference indices 0, 1, 2 followed by available indices starting at 25. Exact games additionally have oracle.json and oracle.npz. Tables aggregate common results and keep per-query, per-seed, per-budget, paired and block-bootstrap statistics. Mask indices inside trace files address cols, not raw feature indices directly.

[API](source/explainer4.py) · [Algorithm](FINAL_ALGORITHM.md) · [Protocol](PROTOCOL.md) · [Frozen model identities](CHECKPOINT_MANIFEST.json) · [Selection lock](locks/freeze.json) · [Wikipedia example](examples/wiki_144936.json) · [Reddit example](examples/reddit_605754.json)
