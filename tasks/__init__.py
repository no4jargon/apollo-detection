"""Run-configured loss and metric aggregation for Apollo's task outputs."""

import math

from tasks.bounding_box_class import BoxClassLoss, BoxClassMetrics, pack_targets
from tasks.heatmaps import HeatmapLoss, HeatmapMetrics
from tasks.yolox import YOLOXLoss


class Tasks:
    def __init__(self, config, model):
        settings = config.get("tasks", {})
        boxes = settings.get("bounding_box_class", {})
        heatmaps = settings.get("heatmaps", {})
        self.box_weight = float(boxes.get("weight", 1.0))
        self.heatmap_weight = float(heatmaps.get("weight", 0.5))
        if any(not math.isfinite(weight) or weight < 0 for weight in (self.box_weight, self.heatmap_weight)):
            raise ValueError("Task weights must be finite and nonnegative")
        if self.box_weight == self.heatmap_weight == 0:
            raise ValueError("Enable at least one task loss")
        self.pixel_size_metrics = config.get("model", {}).get("architecture") == "convnext_yolox"
        if self.pixel_size_metrics:
            self.box_loss = YOLOXLoss(model)
        else:
            self.box_loss = BoxClassLoss(model.detector, boxes, config["training"]["epochs"])
        self.heatmap_loss = HeatmapLoss(heatmaps)
        self.class_names = model.class_names

    def loss(self, outputs, batch):
        packed, mask = pack_targets(batch)
        supervision = {}
        if self.pixel_size_metrics:
            supervision["target_counts"] = [len(target["boxes"]) if target.get("annotated", True) else 0
                                             for target in batch["targets"]]
        box_loss, box_terms = self.box_loss(outputs["bounding_box_class"], packed, mask, **supervision)
        heatmap_loss = self.heatmap_loss(outputs["heatmaps"], packed, mask, batch["images"].shape[-2:])
        combined = box_loss * self.box_weight + heatmap_loss * self.heatmap_weight
        metrics = {f"bbox/{name}": loss for name, loss in box_terms.items()}
        metrics.update({"bbox/loss": box_loss.detach(), "heatmaps/loss": heatmap_loss.detach()})
        return combined, metrics

    def advance_epoch(self):
        self.box_loss.advance_epoch()

    def state_dict(self):
        return {"bounding_box_class": self.box_loss.state_dict()}

    def load_state_dict(self, state):
        self.box_loss.load_state_dict(state["bounding_box_class"])

    def metrics(self):
        return build_metrics(self.class_names, self.heatmap_loss.diameter_scale, pixel_size_metrics=self.pixel_size_metrics)


class TaskMetrics:
    def __init__(self, class_names, diameter_scale, *, pixel_size_metrics=False):
        self.boxes = BoxClassMetrics(class_names, pixel_size_metrics=pixel_size_metrics)
        self.heatmaps = HeatmapMetrics(diameter_scale)

    def update(self, predictions, batch):
        self.boxes.update(predictions["bounding_box_class"], batch)
        packed, mask = pack_targets(batch)
        self.heatmaps.update(predictions["heatmaps"], packed, mask, batch["images"].shape[-2:])

    def compute(self):
        return {**self.boxes.compute(), **self.heatmaps.compute()}


def build_tasks(config, model):
    return Tasks(config, model)


def build_metrics(class_names, diameter_scale=3.0, *, pixel_size_metrics=False):
    return TaskMetrics(class_names, diameter_scale, pixel_size_metrics=pixel_size_metrics)
