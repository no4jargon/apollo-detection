import unittest

import torch
from torch import nn

from utils.temporal_feedback import (
    GRAY3_HEATMAP, TemporalFeedback, ground_truth_batch_inputs, heatmap_history_weights, input_mode,
    replay_temporal_inputs, temporal_batch_inputs,
)


THREE_PRIOR_WEIGHTS = (0.50, 0.25, 0.25)


class FeedbackModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.normalization = nn.BatchNorm2d(1)
        self.calls = []

    def forward(self, inputs, mode):
        self.calls.append((mode, self.training, self.normalization.training, len(inputs)))
        return {"heatmaps": inputs[:, 2:3] + 0.1 * inputs[:, 3:4]}


class TemporalFeedbackTests(unittest.TestCase):
    def test_blend_and_reset(self):
        optical = torch.zeros(1, 3, 8, 12)
        feedback = TemporalFeedback()
        self.assertEqual(float(feedback.compose(optical)[:, 3].max()), 0)

        feedback.update(torch.full((1, 1, 2, 3), 0.2, requires_grad=True))
        torch.testing.assert_close(feedback.compose(optical)[:, 3], torch.full((1, 8, 12), 0.15))
        feedback.update(torch.full((1, 1, 2, 3), 0.8, requires_grad=True))
        combined = feedback.compose(optical)
        torch.testing.assert_close(combined[:, 3], torch.full((1, 8, 12), 0.65))
        self.assertFalse(combined.requires_grad)
        feedback.reset()
        self.assertEqual(float(feedback.compose(optical)[:, 3].max()), 0)

    def test_inference_replay_uses_predictions_and_restores_module_modes(self):
        frames = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5]).reshape(1, 5, 1, 1).expand(3, 5, 2, 2)
        valid = torch.tensor([[True, True], [False, True], [False, False]])
        model = FeedbackModel().eval()
        model.normalization.train()  # BatchNorm calibration mode.
        inputs = temporal_batch_inputs(model, {
            "temporal_frames": frames, "history_valid": valid, "history_targets": "unused at inference",
        })
        torch.testing.assert_close(inputs[:, :3], frames[:, 2:])
        # In the first clip, the t-1 prediction also saw the valid t-2 heatmap.
        expected = torch.tensor([0.391875, 0.3, 0.0])[:, None, None].expand(3, 2, 2)
        torch.testing.assert_close(inputs[:, 3], expected)
        self.assertEqual(model.calls, [("predict", False, False, 1), ("predict", False, False, 2)])
        self.assertFalse(model.training)
        self.assertTrue(model.normalization.training)

        final = nn.Conv2d(4, 1, 1)
        final(inputs).sum().backward()
        self.assertGreater(float(final.weight.grad[:, 3].abs().sum()), 0)

    def test_single_prior_replay_uses_previous_prediction_and_three_optical_planes(self):
        frames = torch.tensor([0.1, 0.2, 0.3, 0.4]).view(1, 4, 1, 1).expand(2, 4, 2, 2)
        valid = torch.tensor([[True], [False]])
        calls = []

        def predict_heatmap(inputs):
            calls.append(inputs)
            return inputs[:, 2:3]

        result = replay_temporal_inputs(frames, valid, predict_heatmap, weights=(1.0,))
        self.assertEqual(len(calls), 1)
        torch.testing.assert_close(calls[0][:, :3], frames[:1, :3])
        torch.testing.assert_close(calls[0][:, 3], torch.zeros(1, 2, 2))
        torch.testing.assert_close(result[:, :3], frames[:, -3:])
        torch.testing.assert_close(result[0, 3], frames[0, -2])
        torch.testing.assert_close(result[1, 3], torch.zeros(2, 2))

    def test_single_prior_stream_keeps_latest_heatmap_only(self):
        optical = torch.zeros(1, 3, 2, 2)
        feedback = TemporalFeedback(weights=(1.0,))
        feedback.update(torch.full((1, 1, 2, 2), 0.8))
        feedback.update(torch.full((1, 1, 2, 2), 0.2))
        torch.testing.assert_close(feedback.compose(optical)[:, 3], torch.full((1, 2, 2), 0.2))
        feedback.update(None)
        torch.testing.assert_close(feedback.compose(optical)[:, 3], torch.zeros(1, 2, 2))

    def test_three_prior_replay_uses_only_earlier_predictions(self):
        frames = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]).reshape(1, 6, 1, 1).expand(4, 6, 2, 2)
        valid = torch.tensor([[True, True, True], [False, True, True], [False, False, True], [False, False, False]])
        model = FeedbackModel()
        inputs = temporal_batch_inputs(model, {"temporal_frames": frames, "history_valid": valid},
                                       weights=THREE_PRIOR_WEIGHTS)
        torch.testing.assert_close(inputs[:, :3], frames[:, 3:])
        # With full history, the three earlier predictions are 0.3, 0.415, and 0.52825.
        expected = torch.tensor([0.442875, 0.36, 0.25, 0.0])[:, None, None].expand(4, 2, 2)
        torch.testing.assert_close(inputs[:, 3], expected)
        self.assertEqual(model.calls, [("predict", False, False, 1), ("predict", False, False, 2),
                                       ("predict", False, False, 3)])

    def test_ground_truth_prior_uses_previous_nonbird_boxes_and_keeps_missing_weight_zero(self):
        def target(center, *, bird=False, annotated=True):
            return {
                "boxes": torch.tensor([[center - 1, center - 1, center + 1, center + 1]]),
                "labels": torch.zeros(1, dtype=torch.long),
                "is_bird": torch.tensor([bird]),
                "annotated": annotated,
            }

        optical = torch.zeros(3, 3, 32, 32)
        older = [target(5.5), target(5.5, bird=True), target(5.5, annotated=False)]
        latest = [target(13.5), target(13.5), target(13.5, annotated=False)]
        batch = {
            "images": optical, "targets": [target(22.5)] * len(optical), "history_targets": [older, latest],
        }
        inputs = ground_truth_batch_inputs(batch, heatmap_stride=1, diameter_scale=0.1)
        torch.testing.assert_close(inputs[:, :3], optical)
        torch.testing.assert_close(inputs[:, 3, 5, 5], torch.tensor([0.25, 0.0, 0.0]))
        torch.testing.assert_close(inputs[:, 3, 13, 13], torch.tensor([0.75, 0.75, 0.0]))
        torch.testing.assert_close(inputs[:, 3, 22, 22], torch.zeros(3))

        oldest = [target(30.5), target(30.5, annotated=False), target(30.5, annotated=False)]
        batch["history_targets"] = [oldest, older, latest]
        inputs = ground_truth_batch_inputs(batch, heatmap_stride=1, diameter_scale=0.1,
                                           weights=THREE_PRIOR_WEIGHTS)
        torch.testing.assert_close(inputs[:, :3], optical)
        torch.testing.assert_close(inputs[:, 3, 30, 30], torch.tensor([0.25, 0.0, 0.0]))
        torch.testing.assert_close(inputs[:, 3, 5, 5], torch.tensor([0.25, 0.0, 0.0]))
        torch.testing.assert_close(inputs[:, 3, 13, 13], torch.tensor([0.5, 0.5, 0.0]))
        torch.testing.assert_close(inputs[:, 3, 22, 22], torch.zeros(3))

        batch["history_targets"] = [latest]
        inputs = ground_truth_batch_inputs(batch, heatmap_stride=1, diameter_scale=0.1, weights=(1.0,))
        torch.testing.assert_close(inputs[:, :3], optical)
        torch.testing.assert_close(inputs[:, 3, 5, 5], torch.zeros(3))
        torch.testing.assert_close(inputs[:, 3, 13, 13], torch.tensor([1.0, 1.0, 0.0]))
        torch.testing.assert_close(inputs[:, 3, 22, 22], torch.zeros(3))
        torch.testing.assert_close(inputs[2, 3], torch.zeros(32, 32))

    def test_heatmap_history_weight_config(self):
        self.assertEqual(heatmap_history_weights({}), (0.75, 0.25))
        self.assertEqual(heatmap_history_weights({"heatmap_history_weights": [1.0]}), (1.0,))
        self.assertEqual(heatmap_history_weights({"heatmap_history_weights": [0.5, 0.25, 0.25]}), THREE_PRIOR_WEIGHTS)
        for invalid in ([], [0.5], [0.5, 0.25], [0.5, 0.25, float("nan")], [True, False], [1, 0, 0, 0], None):
            with self.subTest(weights=invalid), self.assertRaisesRegex(ValueError, "model.heatmap_history_weights"):
                heatmap_history_weights({"heatmap_history_weights": invalid})

    def test_temporal_mode_requires_four_channels(self):
        self.assertEqual(input_mode({"input_channels": 4}), "rgb")
        self.assertEqual(input_mode({"input_mode": GRAY3_HEATMAP, "input_channels": 4}), GRAY3_HEATMAP)
        with self.assertRaises(ValueError):
            input_mode({"input_mode": GRAY3_HEATMAP, "input_channels": 3})


if __name__ == "__main__":
    unittest.main()
