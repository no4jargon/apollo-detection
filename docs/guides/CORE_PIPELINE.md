# Core Pipeline Guide (Runs 1–8 · YOLO26-P2 & ConvNeXt-YOLOX)

Detailed usage reference for the root training, dataloader, label review, inference, ONNX export, and multi-backbone Jetson benchmark tools powering Runs 1–8 (`train.py`, `dataloader.py`, `run.py`, `configs/`, `models/`, `tasks/`, `utils/`).

---

## Start with a short run

Run from the checkout with Python 3.12 and `uv`. The repo reads the published optical dataset directly.

```sh
uv sync --locked
uv run --locked python dataloader.py
uv run --locked python train.py --config configs/avid-smoke.yml \
  --experiment experiments/avid-smoke --datasets avid --device cpu
uv run --locked python dataloader.py --view \
  --config experiments/avid-smoke/config.yml \
  --save experiments/avid-smoke/input-preview.png
uv run --locked tensorboard --logdir experiments/avid-smoke/tensorboard
```

Running `dataloader.py` by itself checks a synthetic batch. Pass `--config` without `--view` to check the first batch of an experiment split. With `--view`, the window shows one sample at a time. Press `O` to hide or show the boxes, class labels, and target heatmap on the current sample. The setting carries over when you advance with `Space` or `N`. `Esc` closes the view. Use `--save` to save the first sample and exit. Validation is the default split. Pass `--split train` to inspect training inputs. Training, validation, the viewer, and prediction all use the same spatial preprocessing.

The dataloader uses `data.root` from the config and falls back to `data031226/`. Pass `--data-root` to override that path, for example when opening a JarvisLabs experiment locally. By default, it reads an existing list beside the config. Pass `--generate-splits` to write or replace `train.txt` and `val.txt` before loading. Add `--split-list FILE` to choose a custom list. On the split layout, `--split test` defaults to the fixed `test.txt` at the dataset root. Flat snapshots use `test.txt` beside the config.

The smoke recipe trains the small YOLO26-P2 variant at native AVID resolution. The standard recipe uses the large variant. Both can start from random initialization, take an Apollo checkpoint with `--init-from`, or transfer matching detector weights from a trusted, local Ultralytics checkpoint with `--pretrained`. Set `model.image_size` to `[height, width]` in multiples of 32 for another run.

The default model input is one letterboxed RGB frame. Start a new run with `--input-channels 4` or set `model.input_channels` to `4` in the recipe to append a signed grayscale difference in `[-1, 1]`. For recorded sequences, the loader estimates a global translation from the previous frame and computes the difference in the current frame's coordinates. It uses adjacent numbered frames from the same sequence and split, or adjacent decoded frames for video prediction. First frames, gaps, and pairs with insufficient alignment confidence get a zero difference channel. Recorded frame spacing follows the source cadence.

New runs turn each single-frame sequence into three optimizer samples. A crop about 95% of the source width and height moves across the still. Feathered object patches move relative to the background, with overlapping patches moving together. The direction is seeded per source and epoch. Four-channel runs use the exact crop shift to remove the pan from the signed difference. Open the saved config with `dataloader.py --view --split train` to step through the first epoch's crops. Set `singleton_moving_crops: false` under `training` to use original stills.

Four-channel runs predict boxes, classes, and a heatmap for the current frame. Use `--init-from` with a compatible RGB checkpoint to copy the existing weights and initialize the added input weights to zero. The saved experiment config selects the input for prediction and ONNX export. The ONNX graph takes the preprocessed tensor.

Use `--datasets avid ARD-MAV` or edit `data.datasets` to choose sources. Provide a class map in the recipe for added classes. The example maps the available source classes to one `airborne` class. Visit [JarvisLabs guide](../../JARVIS.md) for Mac and SSH run workflows.

## Preview three grayscale frames with heatmap history

The [gray3 heatmap recipe](../../configs/gray3-heatmap-75-25.yml) uses `[gray(t-2), gray(t-1), gray(t), prior]`. Channel four weights the t-1 heatmap by 75% and the t-2 heatmap by 25%. Supervised training uses heatmaps rasterized from those frames' ground-truth nonbird boxes. Validation, prediction, BatchNorm calibration, and ONNX parity use earlier model predictions. Missing maps contribute zero, and missing optical history repeats the earliest available frame. The detector and heatmap head are supervised on the current frame.

The training-input viewer uses ground-truth history and can open the eight-frame MIDGARD example without a checkpoint. For your own preview list, use paths relative to the dataset root and pass the corresponding split.

```sh
uv run --locked python -u dataloader.py --view \
  --config configs/gray3-heatmap-75-25.yml \
  --split test --split-list configs/previews/gray3-heatmap-75-25.txt
```

`Space` or `N` advances one sample. `Esc` or `Q` closes the viewer. Use `--no-overlay` to inspect the input planes alone. To preview inference inputs, add `--prior-source predicted --checkpoint PATH` with a compatible Apollo checkpoint, and optionally pass `--device mps` or `--device cpu`. Saved-frame and split inference replay up to two prior predictions per anchor. Decoded video carries the prediction history forward at the decoded frame rate.

The [moving-stills recipe](../../configs/gray3-heatmap-768x480-convnext-tiny-yolox-moving-stills.yml) renders a three-frame clip from each eligible training still. The crop pans across the still while labeled objects move relative to the background. Each synthetic frame is a training anchor. Channel four is the t−1 nonbird heatmap at full weight. Training builds it from the previous frame's GT boxes, while validation and inference use the previous prediction. Missing grayscale history repeats the first frame, and a missing previous heatmap fills channel four with zeros. View the model channels on an effective training list with:

```sh
uv run --locked python dataloader.py --view --split train --epoch 1 \
  --config configs/gray3-heatmap-768x480-convnext-tiny-yolox-moving-stills.yml \
  --split-list experiments/rgb-768x480-convnext-tiny-yolox/effective-splits/train.txt
```

## Choose a pretrained encoder

Set `model.encoder` to a `timm` model ID in a new experiment recipe. Apollo reads the encoder's feature-map strides and channel widths to build the neck. The YOLO26 recipes use P2–P5 at strides 4, 8, 16, and 32. The ConvNeXt-YOLOX recipe selects P2–P4 with `model.feature_strides`. The encoder must expose the recipe's selected strides and accept its input resolution. The training log lists the discovered stride and width pairs.

The [ConvNeXt-Tiny recipe](../../configs/convnext-tiny-gray3-heatmap.yml) uses DINOv3 ConvNeXt-Tiny with three grayscale frames plus heatmap history. A trainable input adapter starts by repeating the current grayscale frame across the encoder's three inputs. Weights for the older frames and heatmap start at zero.

For pretrained initialization, download the encoder's `model.safetensors` from the [timm model card](https://huggingface.co/timm/convnext_tiny.dinov3_lvd1689m) and pass the local file with `--pretrained`. The neck and heads start from fresh initialization. The saved Apollo checkpoint contains the complete model for prediction and resume.

```sh
uv run --locked python train.py --config configs/convnext-tiny-gray3-heatmap.yml \
  --experiment experiments/convnext-tiny-gray3-heatmap \
  --pretrained /path/to/model.safetensors
```

## Preview Run 6 native RGB crops

The [Run 6 recipe](../../configs/rgb-768x480-convnext-tiny-yolox.yml) uses one 768×480 RGB frame, DINOv3 ConvNeXt-Tiny at strides 4, 8, and 16, and a 64-channel pyramid for YOLOX boxes and the nonbird heatmap.

`training.native_random_crop_probability: 0.2` samples the crop augmentation with 20% probability per training frame each epoch. The crop preserves native pixels on larger frames and zooms undersized frames just enough to cover the input. For a labeled positive, it keeps one complete target and clips other visible boxes. The other 80% use the full frame with the same resize and letterbox as validation and prediction. The viewer labels the selected path.

```sh
uv run --locked python dataloader.py --view --split train --epoch 1 \
  --config configs/rgb-768x480-convnext-tiny-yolox.yml \
  --split-list experiments/rgb-768x480-convnext-tiny-yolox/splits/train.txt
```

Use `Space` or `N` to advance, `Esc` or `Q` to close, and `--save PATH` to save the displayed crop and adjusted labels. Training uses the same path, seed, and epoch to select the crop. See [JarvisLabs launch notes](../../JARVIS.md#run-6-on-two-h100s) for the frozen v2 lists and `native_crop_audit.json`.

## Review test labels in the browser

```sh
python3 -m utils.review_labels --data-root data031226
```

The reviewer opens in your browser. Pass `--no-open` to print the local URL without opening it. Navigate by dataset, sequence, or frame, and zoom in to inspect small boxes. **Save** writes edits directly to `test/bounding_box_classes/` and marks the frame reviewed. Use **Mark reviewed** when the label needs no edits. The reviewer stores original label backups and review progress in the sibling metadata directory. To write an empty label, choose **Confirm no objects** and save. An unreviewed frame may still lack its original annotation.

Press `?` for the keyboard guide. Use `[`, `]`, or `U` to navigate frames and `J` or `K` to select a box. Press `B` to draw with the arrow keys and `Enter`, `V` to move a selected box, or `R` to resize it. Press `C` to choose a class. Press `S` to mark the frame reviewed and save any pending edits.

## Splits and experiments

The dataset root contains `train/` and `test/`, each with `images/`, `bounding_box_classes/`, and `heatmap/`. The fixed Dec 5 test set contains 1,017 images across 23 sequences. Seed `20261205` chooses the first or last 50 frames from longer sequences, with matching choices for paired camera views. Shorter sequences enter whole. Train and test can share recordings in that snapshot, so interpret scores as evaluation on held-out frames.

The migration journal records the original layout. Run `python3 -m utils.migrate_test_split --verify` to check the initial migration, or `python3 -m utils.migrate_test_split --rollback` to restore the original layout.

For a new run, `train.py` generates train and validation lists from `train/images/` unless you supply them with `--splits`. Adjust `split.seed` to change the train and validation assignment. The splitter uses source recordings in the sibling metadata directory to keep related train and validation sequences together. Use `--metadata-root` if the metadata is stored elsewhere. Smoke limits apply after grouping. The generator keeps confirmed-negative JSONs and excludes missing annotations.

Resumed runs use their saved lists. The migration manifest preserves original frame identities for older lists. If a saved train or validation list references a frame moved to test, use the original dataset snapshot to resume or start a fresh run with newly generated lists.

AVID's official validation release is reserved by default. Set `split.include_avid_holdout` to `true` to assign those sequences alongside the rest of AVID. The split utility accepts the same setting as `--include-avid-holdout` when generating or validating lists.

Set `split.exclude_tiny_box_sequences` to a width percentage from 0 to 100. A value of `1.5` excludes a sequence when **more than half** of its annotated images each have **more than half** of their boxes narrower than **1.5% of the original image width**. This applies to both splits and uses the full sequence before smoke sampling. Confirmed negatives count toward the annotated-image total. Missing labels are outside that total. The default is `0`, which disables the filter. Older configs using `true` and `false` still mean 1% and off, respectively. The split utility accepts the same threshold with `--exclude-tiny-box-sequences 1.5`.

You can generate or review `train.txt` and `val.txt` before training and pass their directory with `--splits`.

```sh
uv run --locked python -m utils.make_splits --help
uv run --locked python train.py --config configs/avid.yml \
  --splits /path/to/split-lists --experiment experiments/avid-01
```

The experiment snapshots `config.yml`, `train.txt`, and `val.txt`. The lists contain one path under the dataset root per line. The same lists work wherever that root is mounted. `run.json` records the stable run ID, dataset version, code revision, device configuration, and completed progress. TensorBoard, `train.log`, and `metrics.jsonl` show what happened during training.

Training uses Schedule-Free AdamW. Model checkpoints contain the evaluation weights, with BatchNorm calibrated on training images. `last_checkpoint.pt` also contains optimizer, criterion, RNG, progress, original training BatchNorm state, and AMP scaler state. A restart resumes after the last completed epoch and may replay the unfinished epoch. Use the same code, device type, GPU count, and inputs.

```sh
uv run --locked python train.py --resume experiments/avid-01
```

`best_checkpoint.pt` saves the weights from the epoch with the highest overall validation AP50. Validation also reports AP50 by bounding-box area as a percentage of the original image area: **under 1%**, **1–5%**, **5–10%**, **10–25%**, and **25% or larger**. Buckets with no ground truth have no AP value.

## Predict and export

```sh
uv run --locked python run.py --experiment experiments/avid-smoke \
  --source /path/to/image-folder --overlay --confidence 0.50
uv run --locked python run.py --experiment experiments/avid-smoke \
  --image-list /path/to/images.txt
uv run --locked python run.py --experiment experiments/avid-smoke --split val
uv run --locked python run.py --experiment experiments/avid-smoke --split test --no-view
uv run --locked python -m utils.export_onnx --experiment experiments/avid-smoke
```

Images and image lists open an image-by-image viewer. `Space` or `N` runs inference on the next image, and `Esc` or `Q` closes the window. `--overlay` shows the predicted boxes and heatmap. Add `--shuffle` to visit folder or list images in random order. Pass `--no-view` or `--output` to export automatically. Combine `--view` and `--output` to save the images you step through.

Set `--confidence` (or `--confidence-threshold`) to a score from 0 to 1. Boxes at or above the threshold appear in overlays and prediction exports. The default is `0.25`.

Prediction files carry source image coordinates. For labeled splits, the predictor also scores the box and heatmap tasks. The ONNX script checks both `detections` and `heatmap` against PyTorch at the configured input size.

For Run 6, the fixed batch-one ONNX export names its outputs `candidates` (`1×50×6`) and `heatmap` (`1×1×120×192`). Candidate rows are `x1, y1, x2, y2, score, class_id` in letterboxed input pixels. Apply `models.convnext_yolox.postprocess_candidates` after inference for class-aware NMS at IoU 0.65, capped at 10 boxes. Run 6 uses score floor 0.5 for validation and 0.6 for the deployment comparison. Prediction exports map the boxes and heatmap back to source-frame coordinates. Size metrics bin labeled boxes by the square root of their area, in both source and input pixels.

## Jetson inference benchmark (multi-backbone sweep)

The four 5:4 input sizes are **1920×1536, 1280×1024, 640×512, and 320×256** (width × height). The seven encoder candidates share the trained Apollo YOLO26l-P2 neck, the two-class detector, and the stride-4 heatmap head. They use pretrained ConvNeXt Tiny, Small, and Base or pretrained YOLO26 s, m, l, and x backbones. The benchmark inserts untrained 1×1 projections where channel counts differ. These encoder swaps are speed prototypes. The completed RGB checkpoint and the four-channel grayscale/heatmap smoke checkpoint are reference rows.

Export one width at a time from the repository root. Place the official Ultralytics `yolo26{s,m,l,x}.pt` checkpoints under `weights/jetson/`. Torchvision loads its default ImageNet-1K ConvNeXt weights from its cache or downloads them on first use.

```sh
uv run --locked python -m utils.export_jetson_benchmark --width 320 \
  --output-dir runs/jetson/onnx/320
```

Copy the ONNX directory and `utils/benchmark_jetson.py` to the Jetson so it can build engines on the target board. The runner records the board model, Jetson Linux release, power mode, clocks, and `tegrastats` readings when available.

```sh
python3 benchmark_jetson.py /path/to/onnx/320 --output-dir /path/to/results/320
```

The runner enables FP16 tactics on TensorRT 8 and 10. TensorRT 11 requires an explicitly typed mixed-precision ONNX graph. [NVIDIA's TensorRT migration guide](https://docs.nvidia.com/deeplearning/tensorrt/latest/api/migration/tensorrt-10x-to-11x-trtexec.html)

The benchmark measures single-stream TensorRT inference at batch size 1, including both graph outputs. `results.csv` records throughput in FPS and GPU median and p95 latency, with the raw logs in the same directory. Camera decode, resizing, temporal heatmap feedback, host transfers, and drawing are outside the timed graph. See [MODEL_TRAINING.md](../../MODEL_TRAINING.md) for the historical training ledger across Runs 1–9.
