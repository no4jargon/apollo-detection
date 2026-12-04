# Apollo Detection

Train and inspect civilian airborne-object localization models. The first architecture ports AVID's YOLO26-P2 box/class head and Gaussian foreground heatmap.

## Start with a short run

Run from the checkout with Python 3.12 and uv. The repo reads the published optical dataset directly.

```sh
uv sync --locked
uv run --locked python train.py --config configs/avid-smoke.yml \
  --experiment experiments/avid-smoke --datasets avid --device cpu
uv run --locked python dataloader.py --view \
  --config experiments/avid-smoke/config.yml \
  --save experiments/avid-smoke/input-preview.png
uv run --locked tensorboard --logdir experiments/avid-smoke/tensorboard
```

Omit `--save` to open a window. Pass `--split train` to inspect augmented input. Space or N shows the next batch and Esc closes the view. The viewer and trainer iterate the same loader. Validation is the default view and uses the same spatial preparation as prediction. After fetching a JarvisLabs experiment, pass `--data-root` to point the viewer or predictor at the local dataset.

The smoke recipe trains the small YOLO26-P2 variant at native AVID resolution. The standard recipe uses the large variant. Both can start from random initialization, take an Apollo checkpoint with `--init-from`, or transfer matching detector weights from a trusted, local Ultralytics checkpoint with `--pretrained`. Set `model.image_size` to `[height, width]` in multiples of 32 for another run. The port reads one RGB frame and letterboxes it only when its size differs from the configured resolution.

Use `--datasets avid ARD-MAV` or edit `data.datasets` to choose sources. Provide a class map in the recipe for added classes. The example maps the available source classes to one `airborne` class. Visit [JarvisLabs](JARVIS.md) for the Mac and SSH run workflows.

## Splits and experiments

`train.py` invokes the split utility for each new run. Adjust `split.seed` to change train/validation assignment. The held-out test split uses the source's official test group where supported (AVID uses the official validation release), otherwise `split.test_seed` controls a stable recording-level reservation. Source provenance is read from the existing metadata where available. Smoke limits apply after grouping. The generator keeps confirmed-negative JSONs and excludes missing annotations.

Set `split.exclude_tiny_box_sequences: true` to exclude an exported sequence from all three splits when **more than half** of its annotated images each have **more than half** of their boxes narrower than **1% of the original image width**. Confirmed negatives count as annotated images with no tiny boxes. Missing labels are outside the denominator. Filtering uses the full sequence before smoke sampling. It is off by default. The split utility accepts the same rule with `--exclude-tiny-box-sequences`.

You can generate or review the lists before training and pass their directory back with `--splits`.

```sh
uv run --locked python -m utils.make_splits --help
uv run --locked python train.py --config configs/avid.yml \
  --splits /path/to/split-lists --experiment experiments/avid-01
```

The experiment snapshots `config.yml`, `train.txt`, `val.txt`, and `test.txt`. The lists contain one path under the dataset root per line. The same lists work wherever that root is mounted. `run.json` records the stable run ID, dataset version, code revision, device configuration, and completed progress. TensorBoard, `train.log`, and `metrics.jsonl` show what happened during training.

Training uses Schedule-Free AdamW. Model checkpoints contain the evaluation weights, with BatchNorm calibrated on training images. `last_checkpoint.pt` also contains optimizer, criterion, RNG, progress, original training BatchNorm state, and AMP scaler state. A restart resumes after the last completed epoch and may replay the unfinished epoch. Use the same code, device type, GPU count, and inputs.

```sh
uv run --locked python train.py --resume experiments/avid-01
```

`best_checkpoint.pt` defaults to the highest validation AP50 across object sizes. Validation also reports AP50 by bounding-box area as a percentage of the original image area: **under 1%**, **1–5%**, **5–10%**, **10–25%**, and **25% or larger**. Buckets with no ground truth have no AP value. Select a particular metric through `training.selection_metric`. Report the held-out test metrics separately after selection.

## Predict and export

```sh
uv run --locked python run.py --experiment experiments/avid-smoke \
  --source /path/to/image-or-folder-or-video --overlay
uv run --locked python run.py --experiment experiments/avid-smoke \
  --image-list /path/to/images.txt
uv run --locked python run.py --experiment experiments/avid-smoke --split test
uv run --locked python -m utils.export_onnx --experiment experiments/avid-smoke
```

Prediction files carry source image coordinates. For labeled splits, the predictor also scores the box and heatmap tasks. The ONNX script checks both `detections` and `heatmap` against PyTorch at the configured input size.

The previous baseline source and artifacts are archived under `.legacy/`. Published images and labels remain in the original data folders.
