#!/usr/bin/env python3
"""Run 9 CPU smoke tests (Apollo Detection Project).

All checks run on the Mac CPU with the REAL checkpoints and the REAL frozen
CamFlow model:

1. Checkpoint loading — SHA-256 verified; both models load the upstream
   graphs strictly and every tensor transfers (W32 1846/1846; W48 1846
   upstream, 1844 into the Run 9 model, fc_cls replaced by the class head).
2. One forward+backward pass per model at reduced size with loss-shape
   assertions (focal heatmap loss for W32; objectness/offset/size/class
   losses for W48).
3. Resume test — train 2 steps, save, reload, one more step; the result must
   equal an uninterrupted 3-step run bit-for-bit (model, optimizer,
   scheduler, loss sequence).  Both models.
4. Target builder unit test against tasks/heatmaps.py.
5. CamFlow smoke — frozen model on the reference demo pair: full-frame flow
   compared against the reference bundle's saved flow, then the production
   ROI affine path on the same pair.
6. Evaluation structure — evaluate_frames on synthetic frames produces the
   required metrics structure (proposal coverage, AP50, recall, FP/frame,
   confusion, synthetic/real breakdown).

Run:  PYTHONPATH=run9-jarvis python -m train.smoke [--quick] [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import torch

from . import config
from .camflow_align import CamFlowAligner
from .config import RunConfig
from .datasets import InMemorySource, pair_key
from .eval import evaluate_frames
from .targets import detection_targets, focal_heatmap_loss, two_class_heatmap_targets
from .trainers import Run9Trainer
from .w32_model import load_w32
from .w48_model import load_w48

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))


class SmokeResults:
    def __init__(self):
        self.checks: list[dict] = []
        self.failures = 0

    def check(self, name: str, fn) -> None:
        started = time.monotonic()
        try:
            detail = fn() or {}
        except Exception as error:  # noqa: BLE001 - report every failure
            self.failures += 1
            self.checks.append({
                "name": name, "ok": False, "seconds": round(time.monotonic() - started, 2),
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(limit=8),
            })
            print(f"FAIL {name}: {error}", flush=True)
            return
        self.checks.append({"name": name, "ok": True,
                            "seconds": round(time.monotonic() - started, 2), **detail})
        print(f"PASS {name}", flush=True)

    @property
    def ok(self) -> bool:
        return self.failures == 0


def make_synthetic_frames(pairs, height=160, width=96, seed=7):
    rng = np.random.default_rng(seed)
    frames, boxes = {}, {}
    for i, pair in enumerate(pairs):
        for stem in (pair["prev"], pair["curr"]):
            key = (pair["dataset"], pair["sequence"], stem)
            if key in frames:
                continue
            base = rng.integers(0, 256, (height, width), dtype=np.uint8)
            frames[key] = cv2.GaussianBlur(base, (5, 5), 0)
            boxes[key] = [{
                "class": "bird" if i % 2 == 0 else "non-bird",
                "bbox": [0.5, 0.45, 0.2, 0.25],
            }]
    return InMemorySource(frames, boxes)


def make_pairs(count=4):
    pairs = []
    for i in range(count):
        pairs.append({
            "dataset": "syn", "sequence": f"s{i}",
            "prev": f"f{i}", "curr": f"f{i}",  # identity pairs: no alignment needed
            "identity": True, "split": "train", "synthetic": True,
            "prev_status": "annotated", "curr_status": "annotated",
        })
    return pairs


def states_equal(model_a, model_b) -> None:
    for (ka, va), (kb, vb) in zip(model_a.items(), model_b.items(), strict=True):
        if ka != kb:
            raise AssertionError(f"state key mismatch: {ka} != {kb}")
        if isinstance(va, torch.Tensor):
            if not torch.equal(va.detach().cpu(), vb.detach().cpu()):
                raise AssertionError(f"tensor differs: {ka}")
        elif isinstance(va, dict):
            states_equal(va, vb)
        elif va != vb:
            raise AssertionError(f"value differs: {ka} {va!r} != {vb!r}")


def compare_metrics_rows(path_a: Path, path_b: Path, expected: int) -> dict:
    rows_a = [json.loads(line) for line in path_a.read_text().splitlines() if line.strip()]
    rows_b = [json.loads(line) for line in path_b.read_text().splitlines() if line.strip()]
    if len(rows_a) != len(rows_b) or len(rows_a) < expected:
        raise AssertionError(f"metrics row counts differ: {len(rows_a)} vs {len(rows_b)}")
    compared = 0
    for a, b in zip(rows_a, rows_b, strict=True):
        for key in ("step", "loss", "lr"):
            if a.get(key) != b.get(key):
                raise AssertionError(f"metrics {key} differ at step {a.get('step')}: "
                                     f"{a.get(key)!r} != {b.get(key)!r}")
        compared += 1
    return {"compared_rows": compared}


# ------------------------------------------------------------------------- tests


def test_checkpoint_loading(results: SmokeResults, ctx: dict) -> None:
    def verify():
        for label, path, expected in (
            ("w32", config.W32_CKPT, config.W32_SHA256),
            ("w48", config.W48_CKPT, config.W48_SHA256),
        ):
            actual = config.sha256_file(path)
            if actual != expected:
                raise AssertionError(f"{label} digest {actual} != {expected}")
        model32, report32 = load_w32(device="cpu")
        model48, report48 = load_w48(device="cpu")
        ctx["model32"], ctx["model48"] = model32, model48
        assert report32["transferred"] == 1846 and not report32["missing"] \
            and not report32["mismatched"], report32
        assert report48["checkpoint_tensors"] == 1846, report48
        assert report48["replaced"] == ["fc_cls.weight", "fc_cls.bias"], report48
        assert report48["transferred"] == 1844, report48
        assert report48["fresh_heads"] == ["class_head.weight", "class_head.bias"], report48
        return {
            "w32_transferred": report32["transferred"],
            "w48_transferred": report48["transferred"],
            "w48_replaced": report48["replaced"],
        }

    results.check("checkpoints: SHA-256 + exact tensor transfer (both models)", verify)


def test_forward_backward(results: SmokeResults, ctx: dict) -> None:
    def w32_step():
        model = ctx["model32"].train()
        pair = torch.randn(1, 2, 192, 256)
        boxes = [{"class": "bird", "bbox": [0.5, 0.4, 0.1, 0.1]},
                 {"class": "non-bird", "bbox": [0.3, 0.6, 0.08, 0.12]}]
        target = two_class_heatmap_targets([boxes], (192, 256), stride=8)
        mask = torch.ones(1, 1, 24, 32)
        output = model(pair)
        assert tuple(output["heatmap"].shape) == (1, 2, 24, 32), output["heatmap"].shape
        assert tuple(target.shape) == (1, 2, 24, 32), target.shape
        loss = focal_heatmap_loss(output["heatmap"], target, mask)
        assert loss.ndim == 0 and torch.isfinite(loss), loss
        loss.backward()
        grads = [model.heatmap.weight.grad, model.graph.base_model.conv1.weight.grad]
        assert all(g is not None and torch.isfinite(g).all() for g in grads)
        return {"loss": round(float(loss.detach()), 6), "map": list(output["heatmap"].shape)}

    def w48_step():
        model = ctx["model48"].train()
        crop = 512
        pair = torch.randn(1, 2, crop, crop)
        targets = detection_targets([{"class": "bird", "bbox": [256.0, 240.0, 40.0, 30.0]}],
                                    crop=crop, content=np.ones((crop, crop), dtype=bool))
        targets = {k: v.unsqueeze(0) for k, v in targets.items()}  # batch dim as in w48_collate
        output = model(pair)
        assert tuple(output["objectness"].shape) == (1, 1, 64, 64)
        assert tuple(output["offset"].shape) == (1, 2, 64, 64)
        assert tuple(output["size"].shape) == (1, 2, 64, 64)
        assert tuple(output["class_logits"].shape) == (1, 2, 64, 64)
        from .targets import detection_loss

        loss, parts = detection_loss(output, targets)
        assert loss.ndim == 0 and torch.isfinite(loss), loss
        loss.backward()
        grads = [model.class_head.weight.grad, model.graph.base_model.conv1.weight.grad,
                 model.graph.fc_mask.weight.grad]
        assert all(g is not None and torch.isfinite(g).all() for g in grads)
        return {"loss": round(float(loss.detach()), 6),
                "parts": {k: round(float(v), 6) for k, v in parts.items()}}

    results.check("W32 forward+backward, focal loss shapes", w32_step)
    results.check("W48 forward+backward, detection loss shapes", w48_step)


def test_targets_vs_reference(results: SmokeResults) -> None:
    def compare():
        # Load tasks/heatmaps.py as a standalone module: importing it through
        # the tasks package would execute tasks/__init__.py, which pulls in
        # the YOLOX/pycocotools stack that the Run 9 environment does not need.
        import importlib.util

        reference_path = PROJECT / "tasks" / "heatmaps.py"
        spec = importlib.util.spec_from_file_location("tasks_heatmaps_reference", reference_path)
        reference_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reference_module)
        reference = reference_module.gaussian_heatmap_targets

        rng = np.random.default_rng(11)
        cases = 0
        for batch, shape, image_shape, scale in (
            (2, (40, 60), (320, 480), 3.0),
            (1, (20, 32), (160, 256), 2.0),
            (3, (19, 27), (152, 216), 3.0),
        ):
            for trial in range(3):
                n_boxes = int(rng.integers(0, 5))
                boxes = torch.tensor(rng.uniform(0.05, 0.95, (n_boxes, 4)), dtype=torch.float32)
                indices = torch.randint(0, batch, (n_boxes,), dtype=torch.long) if n_boxes else \
                    torch.zeros(0, dtype=torch.long)
                from .targets import gaussian_heatmap_targets as mine

                expected = reference(boxes, indices, batch, shape, image_shape, scale)
                actual = mine(boxes, indices, batch, shape, image_shape, scale)
                if not torch.allclose(expected, actual, atol=1e-6, rtol=1e-6):
                    raise AssertionError(f"target mismatch case {cases}: "
                                         f"max diff {(expected - actual).abs().max().item():.3g}")
                cases += 1
        return {"cases": cases}

    results.check("target builder vs tasks/heatmaps.py", compare)


def resume_run(cfg: RunConfig, pairs, source, proposal_pool, max_steps) -> Run9Trainer:
    trainer = Run9Trainer(cfg, device="cpu", quiet=True)
    trainer.train(pairs, source, proposal_pool=proposal_pool, resume=True, max_steps=max_steps)
    return trainer


def test_resume(results: SmokeResults, ctx: dict) -> None:
    def w32_resume():
        pairs = make_pairs()
        source = make_synthetic_frames(pairs)
        base = ctx["out"] / "resume" / "w32"
        run_a = RunConfig(model="w32", out_dir=str(base / "a"), epoch_pairs=1,
                          batch_pairs=1, accum_pairs=1, epochs=3, warmup_steps=0,
                          save_every_steps=1000, eval_every_steps=0, mine_every_steps=0,
                          log_every_steps=1000, seed=20261211)
        run_b = RunConfig(model="w32", out_dir=str(base / "b"), epoch_pairs=1,
                          batch_pairs=1, accum_pairs=1, epochs=3, warmup_steps=0,
                          save_every_steps=1000, eval_every_steps=0, mine_every_steps=0,
                          log_every_steps=1000, seed=20261211)
        torch.manual_seed(0)
        trainer_a = resume_run(run_a, pairs, source, None, 3)
        trainer_b1 = resume_run(run_b, pairs, source, None, 2)
        del trainer_b1
        torch.manual_seed(0)
        trainer_b2 = resume_run(run_b, pairs, source, None, 3)
        if trainer_a.step != 3 or trainer_b2.step != 3:
            raise AssertionError(f"unexpected final steps {trainer_a.step}/{trainer_b2.step}")
        states_equal(trainer_a.model.state_dict(), trainer_b2.model.state_dict())
        states_equal(trainer_a.optimizer.state_dict(), trainer_b2.optimizer.state_dict())
        compare_metrics_rows(run_a.metrics_path(), run_b.metrics_path(), 3)
        return {"steps": trainer_a.step, "config": "w32"}

    def w48_resume():
        pairs = make_pairs()
        source = make_synthetic_frames(pairs)
        pool = {pair_key(pairs[1]): [{"crop": [0, 0, 96, 96], "score": 0.5,
                                      "class": 0, "pair": pairs[1]}]}
        base = ctx["out"] / "resume" / "w48"
        run_a = RunConfig(model="w48", out_dir=str(base / "a"), epoch_crops=16,
                          batch_crops=8, accum_crops=2, epochs=3, crop=128, object_jitter=32,
                          warmup_steps=0, save_every_steps=1000, eval_every_steps=0,
                          mine_every_steps=0, log_every_steps=1000, seed=20261211)
        run_b = RunConfig(model="w48", out_dir=str(base / "b"), epoch_crops=16,
                          batch_crops=8, accum_crops=2, epochs=3, crop=128, object_jitter=32,
                          warmup_steps=0, save_every_steps=1000, eval_every_steps=0,
                          mine_every_steps=0, log_every_steps=1000, seed=20261211)
        torch.manual_seed(0)
        trainer_a = resume_run(run_a, pairs, source, pool, 3)
        trainer_b1 = resume_run(run_b, pairs, source, pool, 2)
        del trainer_b1
        torch.manual_seed(0)
        trainer_b2 = resume_run(run_b, pairs, source, pool, 3)
        if trainer_a.step != 3 or trainer_b2.step != 3:
            raise AssertionError(f"unexpected final steps {trainer_a.step}/{trainer_b2.step}")
        states_equal(trainer_a.model.state_dict(), trainer_b2.model.state_dict())
        states_equal(trainer_a.optimizer.state_dict(), trainer_b2.optimizer.state_dict())
        compare_metrics_rows(run_a.metrics_path(), run_b.metrics_path(), 3)
        return {"steps": trainer_a.step, "config": "w48"}

    results.check("resume test: W32 2+1 steps == 3 uninterrupted steps", w32_resume)
    results.check("resume test: W48 2+1 steps == 3 uninterrupted steps", w48_resume)


def test_camflow(results: SmokeResults, ctx: dict) -> None:
    def smoke():
        demo = config.FRAME_ALIGN_ROOT / "camflow-demo-inputs"
        previous = cv2.imread(str(demo / "previous.png"), cv2.IMREAD_GRAYSCALE)
        current = cv2.imread(str(demo / "current.png"), cv2.IMREAD_GRAYSCALE)
        if previous is None or current is None or previous.shape != current.shape:
            raise RuntimeError(f"Could not read the CamFlow demo pair under {demo}")
        aligner_full = CamFlowAligner(side_margin=0.0, bottom_fraction=1.0)
        flow, mask = aligner_full.compute_flow(previous, current,
                                               (0, 0, current.shape[1], current.shape[0]))
        if not np.isfinite(flow).all() or not np.isfinite(mask).all():
            raise AssertionError("nonfinite CamFlow output")
        reference = np.load(config.FRAME_ALIGN_ROOT / "camflow-output" / "flow_backward.npy")
        if flow.shape != reference.shape:
            raise AssertionError(f"flow shape {flow.shape} != reference {reference.shape}")
        max_diff = float(np.abs(flow - reference).max())
        if not np.allclose(flow, reference, atol=1e-3):
            raise AssertionError(f"flow differs from the reference bundle (max diff {max_diff:.3g})")
        aligner = CamFlowAligner()
        result = aligner.align_pair(previous, current)
        if result.aligned.shape != current.shape or result.aligned.dtype != np.uint8:
            raise AssertionError("aligned output has the wrong shape/dtype")
        if not np.isfinite(result.affine).all():
            raise AssertionError("nonfinite affine")
        if result.qc.get("valid_fraction", 0) <= 0:
            raise AssertionError("the affine warp has no valid pixels")
        return {"flow_max_diff_vs_reference": max_diff,
                "affine": np.round(result.affine, 4).tolist(),
                "valid_fraction": result.qc["valid_fraction"],
                "fit_method": result.qc["fit_method"],
                "roi_mae_before_after": [
                    result.qc.get("roi_mae_before"), result.qc.get("roi_mae_after")]}

    results.check("CamFlow: frozen model, reference flow match + ROI affine path", smoke)


def test_eval_structure(results: SmokeResults, ctx: dict) -> None:
    def smoke():
        model32 = ctx["model32"].eval()
        model48 = ctx["model48"].eval()
        frames = []
        for i in range(2):
            rng = np.random.default_rng(20 + i)
            if i == 0:
                # Smooth bright sky-like background (luma ~195, low gradient)
                current = np.full((192, 320), 195, dtype=np.uint8)
            else:
                # Cluttered high-frequency busy background
                current = rng.integers(0, 256, (192, 320), dtype=np.uint8)
            aligned = current.copy()
            frames.append({
                "aligned": aligned, "current": current, "warp_valid": np.ones_like(current, bool),
                "gt_boxes": [
                    {"class": "bird", "bbox_xyxy": [140.0, 80.0, 170.0, 105.0]},
                    {"class": "non-bird", "bbox_xyxy": [60.0, 40.0, 82.0, 58.0]},
                ],
                "synthetic": bool(i),
            })
        cfg = RunConfig(model="w32")
        metrics = evaluate_frames(cfg, model32, model48, frames, device="cpu")
        required = ["totals", "proposal_top3_whole_box_coverage", "ap50", "recall",
                    "precision", "false_positives_per_scoreable_frame", "synthetic", "real",
                    "by_background", "by_box_background"]
        for key in required:
            if key not in metrics:
                raise AssertionError(f"eval metrics missing {key!r}")
        for group in ("synthetic", "real"):
            for key in ("frames", "gt", "tp", "fp", "fn", "recall",
                        "false_positives_per_scoreable_frame", "confusion"):
                if key not in metrics[group]:
                    raise AssertionError(f"eval metrics[{group}] missing {key!r}")
        for bg in ("sky", "busy"):
            if bg not in metrics["by_background"] or bg not in metrics["by_box_background"]:
                raise AssertionError(f"eval background slices missing {bg!r}")
            for key in ("frames", "gt", "tp", "fp", "fn", "ap50", "recall", "precision",
                        "false_positives_per_scoreable_frame", "proposal_top3_center_coverage",
                        "proposal_top3_whole_box_coverage", "confusion"):
                if key not in metrics["by_background"][bg]:
                    raise AssertionError(f"eval by_background[{bg}] missing {key!r}")
            for key in ("frames_with_gt", "gt", "tp", "fp", "fn", "ap50", "recall", "precision",
                        "proposal_top3_center_coverage", "proposal_top3_whole_box_coverage", "confusion"):
                if key not in metrics["by_box_background"][bg]:
                    raise AssertionError(f"eval by_box_background[{bg}] missing {key!r}")
        if metrics["by_background"]["sky"]["frames"] != 1 or metrics["by_background"]["busy"]["frames"] != 1:
            raise AssertionError(f"expected 1 sky + 1 busy frame, got {metrics['by_background']}")
        if (metrics["by_box_background"]["sky"]["gt"] + metrics["by_box_background"]["busy"]["gt"]
                != metrics["totals"]["gt"]):
            raise AssertionError("by_box_background GT counts did not partition totals['gt']")
        (ctx["out"] / "eval-metrics-example.json").write_text(
            json.dumps(metrics, indent=2, allow_nan=False) + "\n")
        return {"frames": metrics["totals"]["frames"], "ap50": metrics["ap50"]}

    results.check("eval.py: required metrics structure on synthetic frames", smoke)


# ------------------------------------------------------------------------- main


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
                        default=config.RUN9_ROOT / "tests" / "agent-e")
    parser.add_argument("--skip-camflow", action="store_true")
    parser.add_argument("--skip-resume", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--quick", action="store_true",
                        help="Skip the large forward/backward passes")
    args = parser.parse_args()

    torch.set_num_threads(min(8, torch.get_num_threads()))
    cv2.setNumThreads(2)
    torch.manual_seed(0)
    np.random.seed(0)

    args.out.mkdir(parents=True, exist_ok=True)
    results = SmokeResults()
    ctx: dict = {"out": args.out}
    started = time.monotonic()

    test_checkpoint_loading(results, ctx)
    if not args.quick:
        test_forward_backward(results, ctx)
    test_targets_vs_reference(results)
    if not args.skip_resume:
        test_resume(results, ctx)
    if not args.skip_camflow:
        test_camflow(results, ctx)
    if not args.skip_eval:
        test_eval_structure(results, ctx)

    report = {
        "run9": "agent-e self-test",
        "ok": results.ok,
        "seconds": round(time.monotonic() - started, 2),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "checks": results.checks,
        "checkpoints": {
            "w32": {"path": str(config.W32_CKPT), "sha256": config.W32_SHA256},
            "w48": {"path": str(config.W48_CKPT), "sha256": config.W48_SHA256},
        },
    }
    report_path = args.out / "smoke-report.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    # Small production-layout artifact proving the self-test (MODULES.md note).
    summary_path = config.OUT_DIR / "agent-e-self-test.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(
        {"ok": results.ok, "seconds": report["seconds"],
         "checks": [{"name": c["name"], "ok": c["ok"]} for c in results.checks],
         "report": str(report_path)}, indent=2, allow_nan=False) + "\n")
    print(f"\n{'ALL SMOKE CHECKS PASSED' if results.ok else 'SMOKE FAILED'} "
          f"({len(results.checks)} checks, {report['seconds']}s)")
    print(f"report: {report_path}")
    return 0 if results.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
