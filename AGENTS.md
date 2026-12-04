# Apollo Detection Project

Apollo Detection is a civilian computer-vision project that helps aerial systems tag and localize objects in the air.

Use this purpose when working with project notes, prior conversations, and research. Describe the work in terms of airborne object detection, tagging, localization, and tracking.

## Optical dataset export format

Keep the three modality roots parallel under `data031226/`:

- `images/<dataset>/<sequence>/frame0.<ext>` holds native-size optical stills or previously extracted frames in their original PNG or JPEG format. When decoding video, sample by source timestamp at no more than 5 FPS, save as PNG, and preserve frame-to-label alignment. Do not duplicate frames from a slower source.
- `bounding_box_class/<dataset>/<sequence>/frame0.json` mirrors the image path. Each label contains only `object_0`, `object_1`, and so on, each with `class` and `bbox` in normalized `[x_center, y_center, width, height]` order. Map `Bird` to `bird` and `Drone` to `drone`. Copy the exact source class string for all other labels. Use `{}` for confirmed negatives and omit the JSON for frames without source annotations.
- `heatmaps/<dataset>/<sequence>/` mirrors the sequence directories and stays empty until the user chooses which classes should produce heatmaps.

Use `frame0`, `frame1`, and so on in source order. Give every standalone image a unique `still_<image_id>` sequence folder with `frame0`. Put extra versions of the same source frame in a matching `variants/` path under the sequence, such as `variants/frame0_variant1.png`.

Store source, frame, and split metadata in `data031226_metadata/<dataset>/`, outside the export tree. In existing metadata, strip an initial modality folder where present and resolve the remainder under `data031226/<modality>/<dataset>/`.

Refresh `data031226/classes.txt` from the verified published labels after each export. Keep sorted unique names as they appear in the JSONs. After verifying that the published export does not depend on staging, permanently delete that dataset's staging folder only. If the staging folder was moved to Trash, permanently remove that item only.
