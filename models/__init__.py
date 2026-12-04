"""Architecture entry points for Apollo."""

from models.avid_yolo26_p2 import AvidYolo26P2


MODELS = {"avid_yolo26_p2": AvidYolo26P2}


def build_model(config):
    settings = config["model"]
    architecture = settings["architecture"]
    if architecture not in MODELS:
        raise ValueError(f"Unknown architecture: {architecture}")
    return MODELS[architecture](settings)
