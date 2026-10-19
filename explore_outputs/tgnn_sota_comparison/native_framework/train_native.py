"""Run unchanged native training in a fresh output directory."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

from host import HOST, sha256, verify_host

parser = argparse.ArgumentParser()
parser.add_argument("--output", required=True, type=Path)
parser.add_argument("--data-folder", required=True, type=Path)
args = parser.parse_args()
output, data_folder = args.output.resolve(), args.data_folder.resolve()
output.mkdir(parents=True, exist_ok=False)
provenance = verify_host()
sys.path.insert(0, str(HOST))
os.chdir(HOST)
from Config.config import CONFIG
config = CONFIG("Wikipedia")
config.data.folder = str(data_folder)
import torch
torch.set_num_threads(4)
assert torch.cuda.is_available(), "Native training requires the allocated GPU"
from DyGLib.train_link_prediction import train
from DyGLib.utils.DataLoader import get_link_prediction_data
manifest = {"host": provenance, "model": asdict(config.model), "train": asdict(config.train),
            "data": asdict(config.data), "status": "running",
            "training_source_sha256": sha256(HOST / "DyGLib/train_link_prediction.py")}
(output / "training_manifest.json").write_text(json.dumps(manifest, indent=2))
data = get_link_prediction_data(val_ratio=config.train.val_ratio,
                               test_ratio=config.train.test_ratio, node_dim=config.model.node_dim)
# Native trainer removes its relative checkpoint directory before starting.
# Running in a new output directory confines that behavior to this run.
os.chdir(output)
train(config.model, config.data, config.train, *data)
manifest["status"] = "complete"
manifest["checkpoint_sha256"] = sha256(output / config.model.trained_model_path)
(output / "training_manifest.json").write_text(json.dumps(manifest, indent=2))
