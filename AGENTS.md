# Apollo Detection Project

Apollo Detection is a civilian computer-vision project that helps aerial systems tag and localize objects in the air.

Use this purpose when working with project notes, prior conversations, and research. Describe the work in terms of airborne object detection, tagging, localization, and tracking.

## Jetson work

Keep new Jetson connection helpers, device workflows, and setup notes in [jetson-work/](jetson-work/).

## Model training history

Keep [MODEL_TRAINING.md](MODEL_TRAINING.md) current when an Apollo experiment is planned, started, paused, or completed. Record the run ID, input and model configuration, dataset and split snapshot, initialization, completed epochs, selected checkpoint, and metrics with their evaluation split. Keep the existing run numbers when recording a resume or adding a smoke test or ablation.

## Progress during long jobs

For uploads and other long-running work, share a live progress view as soon as the job starts. Show the current stage, completed and total work, rate, elapsed time, an ETA when measurable, and any stalls or retries. Mark completion after verification. Favor existing logs and local counters sampled at low frequency so monitoring has negligible impact on the job.

## Optical dataset export format

Keep the three modality roots parallel within each split under `data031226/{train,test}/`. Publish new datasets under `train/` by default.

- `images/<dataset>/<sequence>/frame0.<ext>` holds native-size optical stills or previously extracted frames in their original PNG or JPEG format. When decoding video, sample by source timestamp at no more than 5 FPS, save as PNG, and preserve frame-to-label alignment. Do not duplicate frames from a slower source.
- `bounding_box_classes/<dataset>/<sequence>/frame0.json` mirrors the image path. Each label contains only `object_0`, `object_1`, and so on, each with `class` and `bbox` in normalized `[x_center, y_center, width, height]` order. Map `Bird` to `bird` and `Drone` to `drone`. Copy the exact source class string for all other labels. Use `{}` for confirmed negatives and omit the JSON for frames without source annotations.
- `heatmap/<dataset>/<sequence>/` mirrors the sequence directories and stays empty until the user chooses which classes should produce heatmaps.

Use `frame0`, `frame1`, and so on in source order. Give every standalone image a unique `still_<image_id>` sequence folder with `frame0`. Put extra versions of the same source frame in a matching `variants/` path under the sequence, such as `variants/frame0_variant1.png`.

Store source and frame provenance in `data031226_metadata/<dataset>/`, outside the export tree. Existing provenance uses original frame identities. Use `data031226_metadata/split_manifest.json` to resolve moved or renumbered paths, and keep test membership in `data031226/test.txt`.

Refresh `data031226/classes.txt` from the verified published labels after each export. Keep sorted unique names as they appear in the JSONs. After verifying that the published export does not depend on staging, permanently delete that dataset's staging folder only. If the staging folder was moved to Trash, permanently remove that item only.
