"""Select the fixed-size box graph and CPU reference for this run."""
import json
import os
from pathlib import Path


def scenario_for_mode(root):
    mode = os.getenv("GRAY_CROP_MODE", "small")
    if mode not in ("fit", "small"):
        raise ValueError("GRAY_CROP_MODE must be fit or small")
    config = json.loads((Path(root) / "scenario.json").read_text())
    models = {record["stem"]: record for record in config["models"]}
    box = "gray-boxes-b3" if mode == "fit" else "gray-boxes-b3-small"
    config.update(crop_mode=mode, crop_input_wh=[768,480] if mode=="fit" else [336,336],
                  models=[models["gray-heatmap"], models[box]])
    return config
