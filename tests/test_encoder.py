"""Exercise encoder feature routing, task losses, and offline checkpoint loading."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from safetensors.torch import save_file
import timm
import torch
from torch import nn
from ultralytics.nn.modules import Concat
import yaml

from models import build_model
from run import load_experiment
from tasks import build_tasks


CONVNEXT_TINY = "convnext_tiny.dinov3_lvd1689m"
HEIGHT, WIDTH = 64, 96


def recipe(encoder):
    return {
        "model": {
            "architecture": "avid_yolo26_p2",
            "model_scale": "n",
            "image_size": [HEIGHT, WIDTH],
            "input_channels": 4,
            "input_mode": "gray3_heatmap",
            "class_names": ["bird", "nonbird"],
            "encoder": encoder,
        },
        "training": {"epochs": 2},
    }


class EncoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    def test_neck_consumes_native_feature_widths_for_two_encoders(self):
        encoders = {
            CONVNEXT_TINY: (96, 192, 384, 768),
            "resnet18": (64, 128, 256, 512),
        }
        for name, channels in encoders.items():
            with self.subTest(encoder=name):
                model = build_model(recipe(name)).eval()
                self.assertEqual(tuple(model.detector.stride.tolist()), (4, 8, 16, 32))
                encoder = model.detector.model[0]
                self.assertEqual(encoder.channels, channels)
                expected_indices = (0, 1, 2, 3) if name == CONVNEXT_TINY else (1, 2, 3, 4)
                self.assertEqual(encoder.feature_indices, expected_indices)

                concat_widths = []

                def record_widths(_module, args):
                    concat_widths.append(tuple(feature.shape[1] for feature in args[0]))

                for layer in model.detector.model:
                    if isinstance(layer, Concat):
                        layer.register_forward_pre_hook(record_widths)
                with torch.inference_mode():
                    output = model(torch.rand(1, 4, HEIGHT, WIDTH))
                p2, p3, p4, p5 = channels
                self.assertEqual(concat_widths[0], (p5, p4))
                self.assertEqual([widths[1] for widths in concat_widths[:3]], [p4, p3, p2])
                self.assertEqual(concat_widths[-1][1], p5)
                self.assertEqual(output["bounding_box_class"].shape, (1, 300, 6))
                self.assertEqual(output["heatmaps"].shape, (1, 1, HEIGHT // 4, WIDTH // 4))

    def test_training_input_starts_with_normalized_current_frame_and_history_learns(self):
        config = recipe(CONVNEXT_TINY)
        model = build_model(config).train()
        encoder = model.detector.model[0]
        received = []
        handle = encoder.features.register_forward_pre_hook(lambda _module, args: received.append(args[0]))
        images = torch.rand(2, 4, HEIGHT, WIDTH)
        batch = {
            "images": images,
            "targets": [
                {"boxes": torch.tensor([[10., 10., 26., 25.]]), "labels": torch.tensor([1]), "annotated": True}
                for _ in images
            ],
        }
        try:
            predictions = model(images, mode="train")
        finally:
            handle.remove()
        self.assertEqual(len(received), 1)
        torch.testing.assert_close(received[0], (images[:, 2:3] - encoder.mean) / encoder.std)
        loss, losses = build_tasks(config, model).loss(predictions, batch)
        self.assertTrue(torch.isfinite(loss))
        self.assertIn("bbox/loss", losses)
        self.assertIn("heatmaps/loss", losses)
        loss.backward()
        history_gradient = encoder.input_adapter.weight.grad[:, [0, 1, 3]]
        self.assertGreater(history_gradient.abs().sum().item(), 0)

    def test_missing_p2_is_rejected(self):
        encoder = nn.Identity()
        encoder.feature_info = SimpleNamespace(
            info=[{"reduction": stride, "num_chs": 8} for stride in (8, 16, 32)],
            out_indices=(0, 1, 2),
        )
        with patch("timm.create_model", return_value=encoder), self.assertRaisesRegex(ValueError, r"\b4\b"):
            build_model(recipe("resnet18"))

    def test_yolox_rgb_warm_start_preserves_weights_and_grayscale_predictions(self):
        rgb_settings = {
            "architecture": "convnext_yolox", "encoder": CONVNEXT_TINY, "image_size": [HEIGHT, WIDTH],
            "input_mode": "rgb", "input_channels": 3, "class_names": ["bird", "nonbird"],
        }
        temporal_settings = {**rgb_settings, "input_mode": "gray3_heatmap", "input_channels": 4}
        rgb = build_model({"model": rgb_settings}).eval()
        temporal = build_model({"model": temporal_settings}).eval()
        source = rgb.state_dict()
        temporal.load_apollo_weights(source, source_settings=rgb_settings)

        transferred = temporal.state_dict()
        self.assertEqual(transferred.keys() - source.keys(), {"encoder.input_adapter.weight"})
        for name, value in source.items():
            torch.testing.assert_close(transferred[name], value, rtol=0, atol=0, msg=name)
        images = torch.rand(1, 4, HEIGHT, WIDTH)
        with torch.inference_mode():
            expected = rgb.raw_outputs(images[:, 2:3].repeat(1, 3, 1, 1))
            torch.testing.assert_close(temporal.raw_outputs(images), expected)

        # Preserve learned history coefficients on temporal-to-temporal reload.
        learned = torch.rand_like(transferred["encoder.input_adapter.weight"])
        temporal.load_apollo_weights({**transferred, "encoder.input_adapter.weight": learned},
                                     source_settings=temporal_settings)
        torch.testing.assert_close(temporal.encoder.input_adapter.weight, learned)
        with self.assertRaisesRegex(ValueError, "input mode"):
            rgb.load_apollo_weights(temporal.state_dict(), source_settings=temporal_settings)

    def test_yolox_single_grayscale_matches_the_temporal_adapter_bypass(self):
        temporal_settings = {
            "architecture": "convnext_yolox", "encoder": CONVNEXT_TINY, "image_size": [HEIGHT, WIDTH],
            "input_mode": "gray3_heatmap", "input_channels": 4, "class_names": ["bird", "nonbird"],
        }
        grayscale_settings = {**temporal_settings, "input_mode": "grayscale", "input_channels": 1}
        temporal = build_model({"model": temporal_settings}).eval()
        grayscale = build_model({"model": grayscale_settings}).eval()
        temporal_weights = temporal.state_dict()
        grayscale.load_apollo_weights(temporal_weights, source_settings=temporal_settings)
        converted = grayscale.state_dict()
        self.assertEqual(temporal_weights.keys() - converted.keys(), {"encoder.input_adapter.weight"})
        self.assertFalse(converted.keys() - temporal_weights.keys())
        for name, parameter in converted.items():
            torch.testing.assert_close(parameter, temporal_weights[name], rtol=0, atol=0, msg=name)

        temporal.encoder.input_adapter = nn.Identity()
        current = torch.rand(2, 1, HEIGHT, WIDTH)
        with torch.inference_mode():
            expected = temporal(current.repeat(1, 3, 1, 1))
            torch.testing.assert_close(grayscale(current), expected, rtol=0, atol=0)
            with self.assertRaisesRegex(ValueError, "expects an N×1×H×W input"):
                grayscale(current.repeat(1, 3, 1, 1))

    def test_local_encoder_weights_and_experiment_reload_stay_offline(self):
        name = "mobilenetv3_small_050"
        config = recipe(name)
        source = timm.create_model(name, pretrained=False)
        with torch.no_grad():
            source.conv_stem.weight.fill_(0.013)
        images = torch.rand(1, 4, HEIGHT, WIDTH)
        with TemporaryDirectory() as directory:
            experiment = Path(directory)
            local_weights = experiment / "encoder.safetensors"
            save_file(source.state_dict(), local_weights)
            model = build_model(config).eval()
            with patch("timm.models._builder.load_state_dict_from_hf",
                       side_effect=AssertionError("encoder initialization requested remote weights")):
                model.load_pretrained(local_weights)
            torch.testing.assert_close(model.detector.model[0].features.conv_stem.weight, source.conv_stem.weight)

            (experiment / "config.yml").write_text(yaml.safe_dump(config))
            torch.save({"config": config, "model": model.state_dict()}, experiment / "best_checkpoint.pt")
            with patch("timm.models._builder.load_pretrained",
                       side_effect=AssertionError("checkpoint reload requested pretrained weights")):
                _, restored = load_experiment(experiment)
            with torch.inference_mode():
                torch.testing.assert_close(restored(images), model(images))


if __name__ == "__main__":
    unittest.main()
