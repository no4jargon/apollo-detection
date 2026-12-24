"""AVID box/class criterion and size-stratified detection metrics."""

from contextlib import redirect_stdout
from functools import partial
import io
import math
from types import SimpleNamespace

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import torch
from ultralytics.utils.loss import BboxLoss, E2ELoss, v8DetectionLoss
from ultralytics.utils.tal import TaskAlignedAssigner


def pack_targets(batch):
    """Pack normalized xywh boxes and aligned per-object metadata."""
    images = batch["images"]
    height, width = images.shape[-2:]
    divisor = images.new_tensor((width, height, width, height), dtype=torch.float32)
    boxes, labels, indices, bird_flags = [], [], [], []
    annotated = [target.get("annotated", True) for target in batch["targets"]]
    for index, target in enumerate(batch["targets"]):
        if not annotated[index]:
            continue
        xyxy = target["boxes"].to(images.device, dtype=torch.float32)
        center = (xyxy[:, :2] + xyxy[:, 2:]) / 2
        size = xyxy[:, 2:] - xyxy[:, :2]
        boxes.append(torch.cat((center, size), dim=1) / divisor)
        labels.append(target["labels"].to(images.device).reshape(-1, 1))
        indices.append(torch.full((len(xyxy),), index, device=images.device, dtype=torch.long))
        is_bird = target.get("is_bird")
        if is_bird is None:
            is_bird = torch.zeros(len(xyxy), device=images.device, dtype=torch.bool)
        bird_flags.append(is_bird.to(images.device))
    packed = {
        "bboxes": torch.cat(boxes) if boxes else images.new_empty((0, 4), dtype=torch.float32),
        "cls": torch.cat(labels) if labels else images.new_empty((0, 1), dtype=torch.long),
        "batch_idx": torch.cat(indices) if indices else images.new_empty((0,), dtype=torch.long),
        "is_bird": torch.cat(bird_flags) if bird_flags else images.new_empty((0,), dtype=torch.bool),
    }
    return packed, torch.tensor(annotated, dtype=torch.bool, device=images.device)


def wasserstein_box_distance(predicted, target):
    # For axis-aligned boxes, squared center and half-side error is half the summed corner error.
    return torch.linalg.vector_norm(predicted.float() - target.float(), dim=-1, keepdim=True) / math.sqrt(2)


class WassersteinBoxLoss(BboxLoss):
    def __init__(self, reg_max, nwd_constant, nwd_weight):
        super().__init__(reg_max)
        self.nwd_constant = nwd_constant
        self.nwd_weight = nwd_weight

    def forward(
        self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores,
        target_scores_sum, fg_mask, imgsz, stride,
    ):
        ciou, distance = super().forward(
            pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores,
            target_scores_sum, fg_mask, imgsz, stride,
        )
        batch_indices, anchor_indices = fg_mask.nonzero(as_tuple=True)
        foreground = batch_indices, anchor_indices
        pixel_stride = stride[anchor_indices]
        wasserstein = wasserstein_box_distance(
            pred_bboxes[foreground].float() * pixel_stride,
            target_bboxes[foreground].float() * pixel_stride,
        )
        weights = target_scores[foreground].sum(-1, keepdim=True)
        nwd = (-torch.expm1(-wasserstein / self.nwd_constant) * weights).sum() / target_scores_sum
        return ciou.lerp(nwd, self.nwd_weight), distance


class WassersteinAssigner(TaskAlignedAssigner):
    def __init__(self, *, nwd_constant, **kwargs):
        super().__init__(**kwargs)
        self.nwd_constant = nwd_constant

    def iou_calculation(self, gt_bboxes, pd_bboxes):
        return torch.exp(-wasserstein_box_distance(pd_bboxes, gt_bboxes) / self.nwd_constant).squeeze(-1)


class LocalizationDetectionLoss(v8DetectionLoss):
    def __init__(self, model, tal_topk=10, tal_topk2=None, *, box_loss, assignment, nwd_constant):
        super().__init__(model, tal_topk, tal_topk2)
        if box_loss != "ciou":
            nwd_weight = 1.0 if box_loss == "nwd" else 0.5
            self.bbox_loss = WassersteinBoxLoss(self.reg_max, nwd_constant, nwd_weight).to(self.device)
        if assignment == "nwd":
            stock = self.assigner
            self.assigner = WassersteinAssigner(
                nwd_constant=nwd_constant, topk=stock.topk, num_classes=stock.num_classes,
                alpha=stock.alpha, beta=stock.beta, stride=stock.stride, eps=stock.eps, topk2=stock.topk2,
            )


class BoxClassLoss:
    def __init__(self, detector, settings, epochs):
        box_loss = settings.get("box_loss", "blend")
        assignment = settings.get("assignment", "stock")
        nwd_constant = float(settings.get("nwd_constant", 15.21))
        if box_loss not in ("ciou", "nwd", "blend") or assignment not in ("stock", "nwd"):
            raise ValueError(f"Unsupported box loss or assignment: {box_loss}, {assignment}")
        if not math.isfinite(nwd_constant) or nwd_constant <= 0:
            raise ValueError("nwd_constant must be finite and positive")
        detector.args = SimpleNamespace(
            box=float(settings.get("box_gain", 7.5)),
            cls=float(settings.get("cls_gain", 0.5)),
            dfl=float(settings.get("dfl_gain", 1.5)),
            epochs=epochs,
        )
        self.criterion = E2ELoss(
            detector, loss_fn=partial(
                LocalizationDetectionLoss, box_loss=box_loss, assignment=assignment, nwd_constant=nwd_constant,
            )
        )

    def __call__(self, predictions, packed, annotation_mask):
        if not annotation_mask.any():
            zero = sum((head["boxes"].float().sum() + head["scores"].float().sum()) * 0
                       for head in predictions.values())
            # Rank-local supervision can be empty. Other ranks still reduce these slots.
            return zero, dict.fromkeys(self.criterion.one2one.loss_names, zero.detach())
        if not annotation_mask.all():
            packed = dict(packed, batch_idx=annotation_mask.long().cumsum(0)[packed["batch_idx"]] - 1)
            predictions = {
                branch: {
                    "boxes": head["boxes"][annotation_mask],
                    "scores": head["scores"][annotation_mask],
                    # These tensors provide feature shape and dtype to the criterion.
                    "feats": head["feats"],
                }
                for branch, head in predictions.items()
            }
        loss, terms = self.criterion(predictions, packed)
        # Ultralytics returns gain-scaled terms multiplied by the local batch size.
        count = predictions["one2many"]["boxes"].shape[0]
        return loss.sum() / count, terms

    def advance_epoch(self):
        self.criterion.update()

    def state_dict(self):
        return {"updates": self.criterion.updates, "o2m": self.criterion.o2m, "o2o": self.criterion.o2o}

    def load_state_dict(self, state):
        self.criterion.updates = state["updates"]
        self.criterion.o2m = state["o2m"]
        self.criterion.o2o = state["o2o"]


# Fractions of original frame area. Right-open bins give each box one size bucket.
AREA_BUCKETS = (
    ("AP50", 0.0, None),
    ("AP50_area_lt_1pct", 0.0, 0.01),
    ("AP50_area_1_5pct", 0.01, 0.05),
    ("AP50_area_5_10pct", 0.05, 0.10),
    ("AP50_area_10_25pct", 0.10, 0.25),
    ("AP50_area_ge_25pct", 0.25, None),
)

# Size is sqrt(box area), in resized input pixels or original frame pixels.
PIXEL_BUCKETS = (
    ("lt8", 0, 8**2),
    ("8_16", 8**2, 16**2),
    ("16_32", 16**2, 32**2),
    ("ge32", 32**2, None),
)


def original_detections(rows, geometry):
    """Clip model xyxy detections to the source image and discard degenerate boxes."""
    source = rows.detach().cpu().float().clone()
    source[:, :4] = geometry.to_original(source[:, :4])
    return source[
        source.isfinite().all(dim=1) & (source[:, 2] > source[:, 0]) & (source[:, 3] > source[:, 1])
    ]


def _annotation(image_id, label, xyxy, image_area):
    x1, y1, x2, y2 = xyxy
    width, height = x2 - x1, y2 - y1
    return {
        "image_id": image_id, "category_id": int(label) + 1,
        "bbox": [x1, y1, width, height], "area": width * height / image_area, "iscrowd": 0,
    }


class BoxClassMetrics:
    def __init__(self, class_names, *, pixel_size_metrics=False):
        self.categories = [{"id": index + 1, "name": name} for index, name in enumerate(class_names)]
        self.images = []
        self.annotations = []
        self.detections = []
        self.input_area_scales = {} if pixel_size_metrics else None

    def update(self, detections, batch):
        for rows, target, geometry in zip(detections, batch["targets"], batch["geometry"], strict=True):
            if not target.get("annotated", True):
                continue
            height, width = geometry.original_size
            area = height * width
            image_id = len(self.images) + 1
            self.images.append({"id": image_id, "width": width, "height": height})
            if self.input_area_scales is not None:
                self.input_area_scales[image_id] = math.prod(geometry.scale)
            boxes = target.get("original_boxes")
            if boxes is None:
                boxes = geometry.to_original(target["boxes"].detach().cpu())
            for box, label in zip(boxes.tolist(), target["labels"].tolist(), strict=True):
                annotation = _annotation(image_id, label, box, area)
                if annotation["area"] > 0:
                    self.annotations.append(dict(annotation, id=len(self.annotations) + 1))
            for x1, y1, x2, y2, score, label in original_detections(rows, geometry).tolist():
                annotation = _annotation(image_id, label, (x1, y1, x2, y2), area)
                self.detections.append(dict(annotation, id=len(self.detections) + 1, score=score))

    def compute(self):
        result = {f"bbox/{name}": None for name, _, _ in AREA_BUCKETS}
        if self.annotations:
            evaluator = self._evaluate(AREA_BUCKETS, self.annotations, self.detections)
            for index, (name, _, _) in enumerate(AREA_BUCKETS):
                result[f"bbox/{name}"] = self._average(evaluator.eval["precision"][0, :, :, index, 0])
        if self.input_area_scales is not None:
            result.update(self._pixel_metrics("source_px"))
            result.update(self._pixel_metrics("input_px", self.input_area_scales))
        return result

    @staticmethod
    def _average(values):
        valid = values[values >= 0]
        return float(valid.mean()) if valid.size else None

    def _pixel_metrics(self, units, input_scales=None):
        def pixel_area(item):
            width, height = item["bbox"][2:]
            scale = input_scales[item["image_id"]] if input_scales is not None else 1.0
            return dict(item, area=width * height * scale)

        annotations = [pixel_area(item) for item in self.annotations]
        areas = np.array([item["area"] for item in annotations])
        evaluator = (
            self._evaluate(PIXEL_BUCKETS, annotations, [pixel_area(item) for item in self.detections])
            if annotations else None
        )
        result = {}
        for index, (name, lower, upper) in enumerate(PIXEL_BUCKETS):
            suffix = f"{units}_{name}"
            count = (areas >= lower) & (areas < (upper if upper is not None else math.inf))
            result[f"bbox/gt_count_{suffix}"] = int(count.sum())
            result[f"bbox/AP50_{suffix}"] = None
            result[f"bbox/recall50_{suffix}"] = None
            if evaluator is not None and count.any():
                result[f"bbox/AP50_{suffix}"] = self._average(evaluator.eval["precision"][0, :, :, index, 0])
                result[f"bbox/recall50_{suffix}"] = self._average(evaluator.eval["recall"][0, :, index, 0])
        return result

    def _evaluate(self, buckets, annotations, detections):
        truth, predicted = COCO(), COCO()
        shared = {"images": self.images, "categories": self.categories}
        # Preserve supplied areas for eligibility tests on unmatched detections.
        truth.dataset = dict(shared, annotations=annotations)
        predicted.dataset = dict(shared, annotations=detections)
        with redirect_stdout(io.StringIO()):
            truth.createIndex()
            predicted.createIndex()
            evaluator = COCOeval(truth, predicted, "bbox")
            evaluator.params.iouThrs = np.array([0.5])
            evaluator.params.maxDets = [100]
            evaluator.params.areaRng = [
                [lower, float(np.nextafter(upper, -np.inf)) if upper is not None else float("inf")]
                for _, lower, upper in buckets
            ]
            evaluator.params.areaRngLbl = [name for name, _, _ in buckets]
            evaluator.evaluate()
            evaluator.accumulate()
        return evaluator
