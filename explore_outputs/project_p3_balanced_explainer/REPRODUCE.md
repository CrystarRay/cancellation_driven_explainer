# Reproduce and inspect historical explanations

Run these commands from this experiment directory.

./run.sh source/explainer_p3.py wiki 143165 --seed 11 -k 8 --out /tmp/p3-wiki.json
    ./run.sh source/explainer_p3.py reddit 596311 -k 8 --out /tmp/p3-reddit.json
    ./run.sh source/release_checks3.py
    ./run.sh source/figures3.py
    bash reproduce.sh ../project_p3_replica

The last command creates a fresh sibling experiment and executes the tree from qualification through confirmation. The native P/P2/H1/S4 sources, datasets, checkpoints and historical caches must be accessible. The launcher uses the existing TemGX environment; set S4_PYTHON for a compatible interpreter. P3_WORKERS controls benchmark worker processes. No worker makes research decisions.

The raw native arrays contain factual values, eligible columns, references, mask bits and keep/remove logits. For absolute column c, the event is events[c // 172] and the raw feature is c % 172. Native output columns use references 0, 1, 2, then 25 through 32. Selection and signed contributions are stored separately. [Software versions](locks/software.json) · [Checkpoint manifest](locks/models.json) · [Query manifest](locks/cohorts.json)
