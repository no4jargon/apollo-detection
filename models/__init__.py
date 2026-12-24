"""Architecture entry points for Apollo."""

from models.avid_yolo26_p2 import AvidYolo26P2
from models.convnext_yolox import ConvNeXtYOLOX


MODELS = {"avid_yolo26_p2": AvidYolo26P2, "convnext_yolox": ConvNeXtYOLOX}


def build_model(config):
    settings = config["model"]
    architecture = settings["architecture"]
    if architecture not in MODELS:
        raise ValueError(f"Unknown architecture: {architecture}")
    return MODELS[architecture](settings)
