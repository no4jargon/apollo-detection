"""Export fixed-batch gray-boxes-b1-small and gray-boxes-b3-small ONNX graphs."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models import build_model
from utils.export_onnx import compare_detections


class CandidatesWrapper(torch.nn.Module):
    def __init__(self, model, batch_size: int):
        super().__init__()
        self.model = model
        self.batch_size = int(batch_size)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.model.export_candidates(images)[0].reshape(self.batch_size, 50, 6)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.inference_mode()
def export_box_onnx(
    model,
    *,
    batch_size: int,
    out_path: Path,
    sample_tensor: torch.Tensor | None = None,
) -> dict:
    model.eval()
    if sample_tensor is None:
        torch.manual_seed(0)
        sample_tensor = torch.rand(batch_size, 1, 336, 336, dtype=torch.float32)
    wrapped = CandidatesWrapper(model, batch_size).eval()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_path.parent) as tmp:
        temp = Path(tmp) / out_path.name
        torch.onnx.export(
            wrapped,
            (sample_tensor,),
            str(temp),
            input_names=["images"],
            output_names=["candidates"],
            opset_version=17,
            dynamo=False,
            do_constant_folding=False,
        )
        graph = onnx.load(str(temp))
        onnx.checker.check_model(graph)
        if any("heatmap_head" in n.name for n in graph.graph.node):
            raise RuntimeError(f"Unused heatmap_head found in {out_path.name}")

        sess = ort.InferenceSession(str(temp), sess_options=opts, providers=["CPUExecutionProvider"])
        (inp,) = sess.get_inputs()
        (outp,) = sess.get_outputs()
        assert (inp.name, inp.shape) == ("images", [batch_size, 1, 336, 336]), inp
        assert (outp.name, outp.shape) == ("candidates", [batch_size, 50, 6]), outp
        (actual,) = sess.run(None, {"images": sample_tensor.numpy()})
        expected = wrapped(sample_tensor).numpy()
        if actual.shape != (batch_size, 50, 6) or not np.isfinite(actual).all():
            raise ValueError(f"Invalid ONNX output shape/finiteness for {out_path.name}")

        parity = []
        for i in range(batch_size):
            single = model.export_candidates(sample_tensor[i : i + 1])[0].numpy()
            chk = compare_detections(single, actual[i : i + 1])
            chk["vs_torch_batch"] = compare_detections(expected[i : i + 1], actual[i : i + 1])
            chk["batch_index"] = i
            parity.append(chk)

        temp.replace(out_path)
    return {
        "file": out_path.name,
        "sha256": sha256_file(out_path),
        "bytes": out_path.stat().st_size,
        "input_shape": [batch_size, 1, 336, 336],
        "output_shape": [batch_size, 50, 6],
        "operators": dict(sorted(Counter(n.op_type for n in graph.graph.node).items())),
        "parity": parity,
    }


def export_from_checkpoint(checkpoint_path: Path, out_dir: Path, sample_tensor: torch.Tensor | None = None) -> dict:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    cfg = payload["config"]
    model = build_model(cfg)
    model.load_state_dict(payload["model"], strict=True)
    model.eval()
    report = {
        "source_checkpoint": str(checkpoint_path),
        "source_checkpoint_sha256": sha256_file(checkpoint_path),
        "epoch": payload.get("epoch"),
        "best_score": payload.get("best_score"),
        "graphs": [],
    }
    for batch_size, name in ((1, "gray-boxes-b1-small.onnx"), (3, "gray-boxes-b3-small.onnx")):
        tensor = sample_tensor[:batch_size] if (sample_tensor is not None and len(sample_tensor) >= batch_size) else None
        report["graphs"].append(export_box_onnx(model, batch_size=batch_size, out_path=out_dir / name, sample_tensor=tensor))
    (out_dir / "graph-verification.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    rep = export_from_checkpoint(args.checkpoint, args.out_dir)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
