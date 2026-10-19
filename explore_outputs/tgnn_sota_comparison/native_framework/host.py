"""Load the pinned, unmodified TGNNSHAP evaluator; no metric reimplementation."""
import hashlib
import importlib
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
HOST = ROOT / "sources/TGNNSHAP"
HOST_COMMIT = "0d9bbb0236ac19cb3ba2541f6745f074d45ddf1d"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_host():
    commit = subprocess.check_output(
        ["git", "-C", str(HOST), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(HOST), "diff", "HEAD", "--", "*.py", "*.yaml"], text=True)
    if commit != HOST_COMMIT or dirty:
        raise RuntimeError("Host revision or tracked Python/config sources changed")
    return {"repository": "https://github.com/ds-jrg/TGNNSHAP",
            "commit": commit,
            "evaluator_sha256": sha256(HOST / "Evaluation/explain_and_evaluate.py")}


def load_host(dataset="Wikipedia", device="cpu", checkpoint=None, data_folder=None):
    verify_host()
    from shap_compat import install
    install()
    # Upstream Config is a singleton and reads relative paths at import time.
    os.chdir(HOST)
    sys.path.insert(0, str(HOST))
    from Config.config import CONFIG
    config = CONFIG(dataset)
    config.model.device = device
    config.tempME.device = device
    if checkpoint is not None:
        config.model.trained_model_path = str(Path(checkpoint).resolve())
    if data_folder is not None:
        config.data.folder = str(Path(data_folder).resolve())
    argv = sys.argv
    try:
        sys.argv = ["native-host", "--dataset", dataset, "--explainer", "shapley_event"]
        native = importlib.import_module("Evaluation.explain_and_evaluate")
    finally:
        sys.argv = argv
    return native, config
