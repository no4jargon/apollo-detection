"""Export the two frozen AOT alternatives using the original training code.

Use the upstream checkout at UPSTREAM_REVISION with hydrated data/models files,
timm==0.4.12 and effdet==0.2.4. Run once on the export host. Jetson packages
already include the exported ONNX networks.
"""
import argparse
import gc
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import yaml


UPSTREAM_REVISION = "3ca2f45193a98918122c75ff7fbfe7bb0aa07f88"
MODELS = {
    "gernet": (
        "120_gernet_m_b2_all",
        "6b451e054a6b479efb71c99850539a499cc80c4ac94f3435fea0d96423d49934",
        "gernet-pair-1920x1216.onnx",
    ),
    "dla": (
        "120_dla60_256_sgd_all_rerun",
        "7a1c91a58019298572c14b56eb27c655702c1839763fd470777e8d959dae0cba",
        "dla-three-pairs-512.onnx",
    ),
}


class ProposalNet(torch.nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, pair):
        # Original multi-level BiFPN uses nearest 2x upsampling, requiring
        # alignment of every level through stride 128. Keep (0,0) fixed.
        padded = torch.cat((pair, pair.new_zeros(1, 2, 64, 1920)), dim=2)
        probability = self.network(padded)["mask"].sigmoid()
        return probability[:, :, :152, :240]


class CropNet(torch.nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, pair):
        result = self.network(pair)
        return result["mask"].sigmoid(), result["offset"], result["size"]


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sample_input(directory, stage):
    channels = []
    for filename in ("aligned-previous.png", "frame1.png"):
        plane = cv2.imread(str(directory / filename), cv2.IMREAD_GRAYSCALE)
        if plane is None or plane.shape != (1216, 1920):
            raise ValueError(f"Missing native-size image: {filename}")
        channels.append(plane)
    pair = np.stack(channels)
    if stage == "gernet":
        return torch.from_numpy(pair[None]).float().div_(255)
    proposals = json.loads((directory / "predictions.json").read_text())["proposals"]
    crops = []
    for proposal in proposals:
        x0, y0, x1, y1 = proposal["crop_xyxy"]
        crops.append(pair[:, y0:y1, x0:x1])
    batch = np.stack(crops)
    if batch.shape != (3, 2, 512, 512):
        raise ValueError(f"Invalid native crop batch shape: {batch.shape}")
    return torch.from_numpy(batch).float().div_(255)


def merge_maxpool_padding(model):
    # The training library implements TensorFlow SAME max pooling with an explicit
    # -inf Pad. ONNX MaxPool natively ignores padded elements. Folding the two
    # nodes also keeps the nonfinite fill out of a TensorRT precision conversion.
    from onnx import numpy_helper
    initializers = {i.name: i for i in model.graph.initializer}
    candidates = {n.output[0]: n for n in model.graph.node if n.op_type == "Pad"}
    remove = set()
    for pool in model.graph.node:
        pad = candidates.get(pool.input[0]) if pool.input else None
        if pool.op_type != "MaxPool" or pad is None:
            continue
        extents = numpy_helper.to_array(initializers[pad.input[1]])
        fill = numpy_helper.to_array(initializers[pad.input[2]])
        if not np.array_equal(extents, [0, 0, 0, 0, 0, 0, 1, 1]) or not np.isneginf(fill).all():
            raise ValueError("Unexpected SAME pooling padding")
        if sum(pad.output[0] in n.input for n in model.graph.node) != 1:
            raise ValueError("Unexpected shared padding")
        target = next(a for a in pool.attribute if a.name == "pads")
        if list(target.ints) != [0, 0, 0, 0]:
            raise ValueError("Unexpected explicit MaxPool padding")
        target.ints[:] = [0, 0, 1, 1]
        pool.input[0] = pad.input[0]
        remove.add(pad.name)
    if len(remove) != 18:
        raise ValueError("Expected 18 static BiFPN max pools")
    keep = [n for n in model.graph.node if n.name not in remove]
    del model.graph.node[:]
    model.graph.node.extend(keep)
    used = {v for n in keep for v in n.input}
    keep_initializers = [item for item in model.graph.initializer if item.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(keep_initializers)


def export(stage, checkout, sample_dir, out):
    import models_segmentation
    import timm
    from timm.models.layers import set_layer_config

    stem, expected_hash, filename = MODELS[stage]
    checkpoint = checkout / "data" / "models" / (stem + "_2220.pth")
    if sha256(checkpoint) != expected_hash:
        raise ValueError(f"Wrong AOT checkpoint: {checkpoint}")
    conf_file = checkout / "seg_tracker" / "experiments" / (stem + ".yaml")
    config = yaml.safe_load(conf_file.read_text())["model_params"]
    target = out / filename
    # Use native/exportable PyTorch primitives for the smooth activations.
    with set_layer_config(exportable=True):
        network = getattr(models_segmentation, config["model_cls"])(config, pretrained=False)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    network.load_state_dict(state["model_state_dict"], strict=True)
    del state
    model = (ProposalNet(network) if stage == "gernet" else CropNet(network)).eval()
    names = ["probability"] if stage == "gernet" else ["probability", "offset", "size"]
    sample = sample_input(sample_dir, stage)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = torch.get_num_threads()
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC

    with tempfile.TemporaryDirectory(dir=out) as temporary, torch.inference_mode():
        graph = Path(temporary) / filename
        expected = model(sample)
        expected = [expected] if stage == "gernet" else list(expected)
        expected = [value.numpy().copy() for value in expected]
        torch.onnx.export(model, sample, str(graph), input_names=["pair"], output_names=names,
                          dynamo=False, opset_version=17, do_constant_folding=True)
        if stage == "gernet":
            # Constant-fold the shape subgraphs at the fixed export dimensions.
            folded = Path(temporary) / "folded.onnx"
            opts.optimized_model_filepath = str(folded)
            compile_session = ort.InferenceSession(str(graph), sess_options=opts, providers=["CPUExecutionProvider"])
            del compile_session
            opts.optimized_model_filepath = ""
            compiled = onnx.load(folded)
            if any(node.domain not in ("", "ai.onnx") for node in compiled.graph.node):
                raise ValueError("Unexpected nonportable provider operator")
            merge_maxpool_padding(compiled)
            onnx.save(compiled, str(graph))
            del compiled
        onnx.checker.check_model(str(graph))
        session = ort.InferenceSession(str(graph), sess_options=opts, providers=["CPUExecutionProvider"])
        if session.get_inputs()[0].shape != list(sample.shape):
            raise ValueError("Unexpected ONNX input dimensions")
        measurements = {}
        for name, actual, reference in zip(names, session.run(names, {"pair": sample.numpy()}), expected, strict=True):
            output = next(meta for meta in session.get_outputs() if meta.name == name)
            if output.shape != list(reference.shape):
                raise ValueError(f"Nonstatic or inconsistent output {name}: {output.shape}")
            np.testing.assert_allclose(actual, reference, atol=0.0002, rtol=0.0003)
            if not np.isfinite(actual).all():
                raise ValueError(f"Nonfinite values in {name}")
            measurements[name] = dict(shape=list(actual.shape), max_abs_error=float(np.abs(actual-reference).max()))
        del session
        graph.replace(target)
    receipt = {
        "file": filename,
        "sha256": sha256(target),
        "source_revision": UPSTREAM_REVISION,
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": expected_hash,
        "architecture": config["model_cls"],
        "input": list(sample.shape),
        "preprocessing": "aligned previous and current grayscale, scaled to [0,1]",
        "internal_padding": "64 zero rows at bottom, cropped off the output" if stage == "gernet" else "none",
        "opset": 17,
        "torch_version": str(torch.__version__),
        "timm_version": timm.__version__,
        "onnxruntime_version": ort.__version__,
        "verification": "ONNX Runtime CPU FP32 vs strict-loaded upstream PyTorch CPU FP32 on bundled pair or native crops",
        "outputs": measurements,
    }
    target.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--sample", required=True, type=Path, help="Native reference containing aligned-previous.png, frame1.png and predictions.json")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--stage", choices=["gernet", "dla", "both"], default="both")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str((args.source / "seg_tracker").resolve()))
    torch.set_num_threads(4)
    for stage in (("dla", "gernet") if args.stage == "both" else (args.stage,)):
        export(stage, args.source, args.sample, args.out)
        gc.collect()
