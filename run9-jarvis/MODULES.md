# Run 9 pipeline modules

This file is the single source of truth for the parallel work packages. Each module is
implemented by a separate agent inside this directory (`run9-jarvis/`). Read this file,
the Apollo project conventions, and your module section before writing code.

## Parallel-work rules (binding for every agent)

1. **File ownership is exclusive.** Each module owns exactly its declared files.
   A: `prep/audit.py`, `prep/repair.py`, and `prep/io.py` (shared helpers A defines).
   B: `prep/triplets.py`. C: `prep/labels.py`. D: `prep/splits.py`. E: `train/**`.
   Never create or edit files owned by another module, and never edit this file,
   `AGENTS.md`, or anything outside `run9-jarvis/`. If a shared helper is missing,
   define it inside your own module files rather than touching another module's.
2. **Self-test artifacts are private.** Each agent writes its test data under
   `run9-jarvis/tests/<agent-id>/` only (agent-a, agent-b, agent-c, agent-d, agent-e).
   The `outputs/` directory is reserved for production runs (executed later on the
   Jarvis VM by the coordinator); self-tests must pass `--out`/paths into their own
   `tests/<agent-id>/` folder. Keep GCS sample downloads there too.
3. **No cloud access.** Agents never run `jl`, never SSH to the Jarvis VM, and never
   create/destroy cloud resources. Only the coordinator touches JarvisLabs. Agents work
   on the Mac and may only read small samples from GCS (see the GCS section).
4. **No process interference.** Do not start long-running background processes, do not
   touch the VM's `/mnt/disk-12942` (not visible locally), and do not modify shared
   caches. Short local runs are fine.

## Project and conventions

- Project root: `<repo-root>`
- Read `AGENTS.md` there for dataset export formats and project rules (box JSON shape,
  class mapping, sequence/variant naming).
- The Run 9 workspace is `run9-jarvis/`. All new code goes here. Do not modify other
  directories of the project except writing into `run9-jarvis/`.
- Python 3.12+ on the Mac (system python at `/opt/homebrew/opt/python@3.13/libexec/bin/python3`
  works; venvs via `uv` are fine). No GPU is available locally; modules must also run
  headless on Linux.

## The data release (pinned)

- GCS bucket: `apollobirdnonbirdproject`, project `apollobird`.
- Manifest: `apollo-aot/trainable/manifests/train.jsonl`, generation `1796949855219473`,
  local copy at `run9-jarvis/data/train.jsonl` (48.6 MB, 101,115 rows).
- One row per image, JSON keys:
  `ok, dataset, sequence, frame, image, bbox, heatmap, source, split, original_size, boxes, classes`
  - `image` / `bbox` / `heatmap` are paths relative to `apollo-aot/trainable/`, e.g.
    `images/AOD-4/date_20190925_101846_1_1/<frame>.jpg`
    `bounding_box_classes/<ds>/<seq>/<frame>.json`
    `heatmap/<ds>/<seq>/<frame>.npy`
  - `source` is the original path inside the source archive, e.g. `train/img/00001.jpg`.
  - `original_size` = `[width, height]` of the SOURCE image.
  - `split` is the PUBLISHED split — **ignored** for Run 9. Do not use it.
  - `boxes` = number of objects; `classes` = `{"bird": n, "non-bird": n}`.
- The published `split` column and any historical Apollo split manifest are NOT to be
  used. Run 9 derives fresh splits from recordings (see M2d).
- 101,115 rows; 2,166 rows have `boxes == 0`. 20,286 sequences contain exactly one frame
  (singletons). Counts may drift slightly upward; treat the manifest as authoritative.

## GCS access from the Mac (for samples and tests only)

```sh
export GOOGLE_APPLICATION_CREDENTIALS=/path/to/gcloud-adc.json
cd <repo-root>/run9-jarvis
uv run --with google-cloud-storage python <script.py>
```

Keep downloads for tests to a handful of files (a few MB). The bulk copy already runs on
a JarvisLabs CPU VM; nothing here should bulk-download on the Mac.

## Execution environment (Jarvis, for reference only)

- CPU VM machine id `606299`, IN2. Data disk mounted at `/mnt/disk-12942` with
  `/mnt/disk-12942/run9/{trainable,raw,staging,checkpoints,code,manifests}`.
- The GCS copy is running on that VM. Module scripts will be uploaded there and executed
  in the order: M2a audit+repair -> M2c labels -> M2d splits/pairs ->
  M3 training. M2b (synthetic triplets) is dropped: singletons stay single-frame.
  **Modules here only need to build and self-test on the Mac**; execution on
  the VM is coordinated separately.

## Shared on-disk contracts (exact)

All outputs go under `run9-jarvis/outputs/` locally for tests, and the same paths under
`/mnt/disk-12942/run9/` on the VM. Keep the two layouts identical so upload is a copy.

- `staging/geometry-audit.json` (M2a writes):
  `{"images": [{"dataset","sequence","frame","path","stored_size":[w,h],
  "expected_size":[w,h],"affected":bool,"padded":bool,"pad_check":{...},"source":str}], ...}`
  `path` is relative to the `trainable/` root. **Run 9 uses the fixed 1920x1216
  letterbox canvas** (user decision, Dec 11): `expected_size` is always `[1920,1216]`;
  content is fitted with `scale = min(1920/w, 1216/h)`, aspect preserved, centered,
  upscaling allowed. The release already used this transform, so `affected` is true only
  when a stored file is not the canvas or the measured pad placement disagrees with the
  computed fit. `padded` = constant-color borders detected by the audit. Also
  `{"summary": {...counts by dataset...}}`.
- `staging/repair-receipt.jsonl` (M2a writes): one JSON per rebuilt file:
  `{"path","before_md5","after_md5","new_size":[w,h],"source_member":str}`.
- `staging/label-check-report.json` (M2c writes):
  `{"zero_box_rows":[{...trace to source annotation...}], "heatmap_box_consistency":{...},
   "negative_supervision":["<rel image path>", ...], "unknown_excluded":[...],
   "eligible_counts": {"train": n, "val": n, "test": n}}` — eligible counts are finalized
  by M2d and merged; M2c provides the per-frame status.
- `manifests/run9-split.json` (M2d writes): `{"frames": [{"dataset","sequence","frame",
  "split":"train|val|test"}], "seed": int, "recordings": {ds: {"train":[...],"val":[...],
  "test":[...]}}}`.
- `manifests/run9-pairs.jsonl` (M2d writes): one JSON per training pair:
  `{"dataset","sequence","prev","curr","identity":bool,"split","synthetic":bool,
  "prev_status","curr_status"}`. `synthetic` is always `false` in Run 9 (M2b dropped);
  every recording contributes one identity self-pair plus consecutive pairs, and
  singletons contribute ONLY their identity self-pair. `prev`/`curr` are frame stems
  (paths relative to their modality roots).
- Training checkpoints/metrics (M3): `checkpoints/{w32,w48}/{latest,best}.pt`,
  `metrics-{w32,w48}.jsonl`, `logs/`.

## Box JSON format (REAL release schema — verified against GCS objects)

`bounding_box_classes/<ds>/<seq>/<frame>.json` is
```json
{"dataset": "...", "sequence": "...", "frame": "...",
 "image_width": 1920, "image_height": 1216,
 "original_width": 550, "original_height": 412,
 "boxes": [{"x_center": 0.5236, "y_center": 0.4853,
            "x_width": 0.1921, "y_width": 0.2184, "class": "non-bird"}, ...]}
```
- `boxes` coordinates are normalized to `image_width`/`image_height` (the STORED
  image). Classes observed: `bird`, `non-bird`. Confirmed empties have `boxes: []`.
- This is NOT the `object_0` format from AGENTS.md — the release uses the schema above.
  All Run 9 modules read and write THIS schema.

## Heatmap format (REAL release — verified)

`heatmap/<ds>/<seq>/<frame>.npy` — **float16**, shape `(1, H/4, W/4)` of the STORED
image, single-channel gaussian peaks at object centers, values in [0,1] (min observed
~0.012 due to float16 rounding). Regenerated maps should be float32 (training-safe);
readers must accept both.

## Geometry decision — fixed 1920x1216 letterbox canvas (user, Dec 11)

The release conversion used `scale = min(1920/w, 1216/h)` WITHOUT the `min(1, ·)` cap,
then center-letterboxed every image to 1920×1216. Probes across all eight datasets
show every stored image is 1920×1216 and box JSONs are normalized to that canvas, so
under the Run 9 rule this geometry is **correct and kept**: models train on the fixed
canvas, upscaled content and black bars included. Training masks the constant bars
(`train/targets.py` `border_mask`, `combined_content_mask`) so they never count as
content, and CamFlow estimates motion on the content rectangle only
(`train/camflow_align.py` `content_bounds`). `prep/audit.py` therefore verifies the
canvas (with a sampled pixel probe of pad placement) and `prep/repair.py` only rebuilds
rows that deviate from it, using the same fit transform and regenerated boxes/heatmaps.
The DUT PASCAL-VOC XML path (`UAV`→`non-bird`) remains available for those rows.
The eight archives are all on the Jarvis disk under `raw/` in case a rebuild is needed.

## Existing code to reuse (read-only, do not modify)

- `<external-reference-root>/airtrack-reproduction/airtrack/` —
  `models.py` (HRNet W32/W48 detectors via timm, heads), `full_train.py` (trainer with
  resumable state), `score.py` (metrics), `check_alignment.py`.
- `<external-reference-root>/frame-alignment/` —
  `stage2-hrnet/upstream/` (AOT checkpoint loading: hrnet.py, config.py,
  `120_hrnet32_all_2220.pth`), `camflow-source/` (official CamFlow repo),
  `camflow-weights/` (`ckpt.pth`, `basis_24.pt`), `camflow_pair.py` (how to run CamFlow
  on a grayscale pair), `airtrack-heatmap-native/` (W32/W48 inference pipeline).
- `$HOME/.cache/apollo-airtrack/130_hrnet48_all_2220.pth` (SHA-256
  `afa06563c18eb457355139406e5fdd6e1f6e7ea8979773915c002ad28fa736e0`).
- `120_hrnet32_all_2220.pth` SHA-256 `ae526607c067ba9f8d4d8f97a5b60ca603716a3f0f185625bf6914d26ca77243`.

---

# Module M2a — geometry audit and repair

Owner: agent A. Output files: `run9-jarvis/prep/audit.py`, `run9-jarvis/prep/repair.py`,
`run9-jarvis/prep/__init__.py` (shared io in `run9-jarvis/prep/io.py` if you create it —
coordinate the file names below so other modules can import them).

Context: the release conversion resized sources with `scale = min(1920/w, 1216/h)`
(upscaling small frames) and center-letterboxed them to 1920x1216. Run 9 keeps this
fixed canvas on purpose; the audit verifies it and repair only fixes deviating rows.
Boxes and heatmaps stay normalized to the canvas, with the pad offsets included.
Known deviation to catch if present: DUT `train/img/00001.jpg` (550x412 -> 1623x1216
padded) is *correct* under the fixed canvas, but any row whose stored size is not
1920x1216 or whose measured pad placement disagrees with the fit is repaired.

Tasks:
1. `audit.py --manifest train.jsonl --trainable-root <dir> --out staging/geometry-audit.json`:
   for every manifest row, open the stored image (PIL), record `stored_size`, set
   `expected_size` to the fixed canvas `[1920,1216]`, set `affected` when the stored size
   or sampled pad placement deviates, and detect `padded` (constant border rows/cols of
   >= 8 px). Efficient: PIL open without full decode; pad probe on a deterministic sample
   (`--pad-sample`, default 2000) plus every affected row.
2. `repair.py --audit staging/geometry-audit.json --archive-root <raw dir> --trainable-root <dir> --out staging/repair-receipt.jsonl`:
   for each affected image, locate the original in the source archive (DUT-Anti-UAV.tar
   first; the audit summary says which datasets are affected and which tars are needed),
   extract the member, resize with the correct scale, save over the stored image. Then
   REGENERATE the box JSON and heatmap npy for the rebuilt image from the source
   annotations: for DUT the annotations are XML (DETRAC-style XML next to images; inspect
   `apollo-aot/source-inventory/DUT-Anti-UAV.tar/.../annotation-and-split-audit.json`
   from GCS for the layout). Boxes stay normalized to the new stored size; verify object
   counts against the manifest `boxes` value. Heatmap stride-4 from box centers with the
   same gaussian as `tasks/heatmaps.py`.
3. Self-test on the Mac with 2-4 real DUT samples downloaded from GCS (rows with
   `original_size` [550,412], [511,317], [1000,667] and one unaffected [1920,1080]) —
   assert audit flags the small ones and repair reproduces expected sizes and box counts.
   Also build a tiny synthetic tar fixture to test member extraction.
4. Run `audit.py` against a SMALL subset (--limit 200) locally to prove it runs; full
   audit runs later on the VM.

Acceptance: audit flags exactly the wrongly-sized/padded images; repair produces images
at `expected_size`, boxes normalized to the new size with the same object count, and a
valid stride-4 heatmap; receipt jsonl written; no changes to unaffected files.

# Module M2b — synthetic triplets for singletons — DROPPED (user decision, Dec 11)

The synthetic-triplet conversion (agent B, `prep/triplets.py`) is **dropped for Run 9**.
The naive pan/patch/inpaint synthesis was called off mid-run; singleton recordings stay
single-image sequences. `prep/splits.py` therefore emits exactly one identity self-pair
per singleton (`synthetic: false`) instead of three synthetic pairs, and the pipeline no
longer runs a triplet stage. `prep/triplets.py` remains in the tree as historical code
and may be revisited with a better approach later; it is not part of the Run 9 flow.

Counts affected: 20,734 singleton sequences (of 20,734 recordings) now contribute one
pair each instead of four; total pairs drop from 141,687 to ~80.8k.

# Module M2c — label and supervision checks

Owner: agent C. Output files: `run9-jarvis/prep/labels.py`.

Context: 2,166 rows have `boxes == 0` (AOD-4 596, DroneDetectionData-training 412,
LRDD_v1 1,148, ARD-MAV 6, DUT 3, MIDGARD 1). The plan: trace them to source annotations,
use CONFIRMED empty frames for negative supervision, exclude unknowns. Also verify for a
sample (then all on the VM) that each saved stride-4 heatmap peak is within one stride-4
cell of its labeled center, across all eight sources, both classes and the fixed canvas
sizes (no synthetic triplets exist — M2b dropped).

Tasks:
1. Zero-box trace: for each zero-box row, join to source-archive annotation evidence.
   Use the per-archive audits on GCS under `apollo-aot/source-inventory/<archive>.{tar,zip}/<gen>/annotation-and-split-audit.json`
   (local copies of four can be staged in `<local-temp>/audits/`;
   download the rest). Decide per row: `confirmed_empty` (source has an explicit empty
   label file or the audit documents explicit negatives), `unknown` (no annotation
   joined), or `limited` (class coverage caveat). Note MIDGARD zero-byte PNG and
   DroneDetectionData `container` sequence caveats (see
   `RUN_9_READINESS_PLAN.md` in the project root).
2. Heatmap-vs-box check: given a manifest row sample (later all rows on the VM), load the
   npy, find its peak(s), compare with the labeled centers of the JSON. Implement for the
   stride-4 maps. For rows with 0 boxes, expect an empty/near-zero map.
3. Write `staging/label-check-report.json` per the shared contract (negative_supervision
   = rel image paths of confirmed-empty frames; unknown_excluded = the rest).

Self-test: 10 real rows from GCS (mix: bird, non-bird, zero-box, each from 2-3 sources),
assert classifications match expectations and the peak check passes on the release maps.

Acceptance: per-row status for all 2,166 zero-box rows (computed lazily on the VM;
locally prove the join logic on a sample), peak-check implementation verified on real
maps, report schema matches the contract.

# Module M2d — fresh splits and pair index

Owner: agent D. Output files: `run9-jarvis/prep/splits.py`.

Context: the published split column is IGNORED. Derive fresh whole-recording splits.
Group frames by dataset+sequence (= recording). Group synchronized views/duplicates
where evidence exists (see `RUN_9_READINESS_PLAN.md` §3 and the historical notes in
`data031226_metadata/<ds>/README.md` when present). Assignment: for each dataset, hold
out whole recordings for test (publisher test info is ignored; use a seeded random
assignment), ~10% of recordings to val (seeded, stratified by recording count if
sensible), rest train. One seed (e.g. 20261211) recorded in the output; deterministic.
Never split a recording across splits. Singleton sequences are treated as their own
"recordings". Also build the pair index:
- For an N-frame sequence: N pairs — (f0,f0) identity, then consecutive (f(i),f(i+1)).
- For a singleton: the training sequence is its 3 synthetic frames (see M2b): pairs
  (syn1,syn1) identity, (syn1,syn2), (syn2,syn3). Original excluded.
- Record `synthetic: true` for singleton-derived pairs.
- Pairs get the recording's split. Also flag pairs whose prev/curr rows are
  confirmed-empty vs annotated vs unknown (from M2c) — the trainer needs this
  eligibility signal; add `prev_status`/`curr_status` fields with values
  `annotated|confirmed_empty|unknown` (default `annotated` if M2c report absent at
  build time — the build consumes the report when present).

Outputs: `manifests/run9-split.json` + `manifests/run9-pairs.jsonl` per contract, plus
`staging/split-report.md` with per-dataset counts by split (frames, recordings, pairs).

Self-test: run on the full manifest on the Mac (pure data, no images): assert every
recording appears in exactly one split, deterministic across reruns, pair counts match
expectations (N frames -> N pairs; singleton -> 3 pairs), and every pair's frames exist
in the manifest or in the expected synthetic name list.

Acceptance: deterministic split + pair index with counts by split; split-report.md.

# Module M3 — training and evaluation code

Owner: agent E. Output files: `run9-jarvis/train/` package.

Context: two concurrent models on 4 GPUs (torchrun DDP: either 3 GPUs for W32 + 1 for
W48, or 2+2 — decided at the pilot). Inputs on the VM: the corrected `trainable/` tree,
`manifests/run9-split.json`, `manifests/run9-pairs.jsonl`, and the two pretrained
checkpoints on the Mac (paths above).

- W32 ("proposal"): HRNet-W32 from `120_hrnet32_all_2220.pth` (load via the upstream
  loader in `stage2-hrnet/upstream/`; reuse `airtrack/models.py` head ideas). Input:
  full-resolution grayscale pair (aligned previous via frozen CamFlow + current), 2
  channels. CamFlow: frozen torch model from `camflow-source` + `camflow-weights/ckpt.pth`
  + `basis_24.pt`, run on the bottom 60% and central 90% of the frame, fit an affine,
  warp the whole previous frame (see `camflow_pair.py` and `airtrack-heatmap-native`
  for the working recipe). Target: focal loss on a stride-8 center heatmap for BOTH
  classes (bird, non-bird); at 1920x1216 the map is 240x152. Build targets from the
  corrected box JSONs. Mask padding during alignment, peak selection, scoring.
- W48 ("crop"): HRNet-W48 from `130_hrnet48_all_2220.pth` plus a fresh trainable
  bird/non-bird classifier head. Input: identical 512x512 windows from aligned previous
  and current frames, stacked 2 channels. Heads: objectness, center offset, box size,
  class (bird/non-bird). Mixture 50% object-centered jittered (<=128 px), 25% W32
  proposals (incl. false positives), 25% random crops from fully annotated frames;
  before proposals exist, fill with random crops. 8 paired crops per microbatch, 2
  accumulation steps.
- Trainer: resumable (model+optimizer+scheduler+step) — reuse the resume patterns in
  `airtrack/full_train.py`; SGD momentum 0.9, wd 1e-4, lr 0.012 with cosine schedule
  (see `airtrack-reproduction/README.md` "Reconstructed settings"); FP16 AMP.
- Sampler lengths: 100,000 pairs per W32 epoch, 100,000 crops per W48 epoch (config,
  not hard-coded).
- Evaluation (`train/eval.py`): W32 top-3 peaks separated >=128 px, whole-box coverage
  of top-3 windows on validation recordings; end-to-end AP50, recall, false positives
  per scoreable frame, bird/non-bird confusion counts; break out synthetic stills from
  real sequences; translate W48 boxes to full-frame coords, merge duplicates.
- A tiny CPU smoke test (`train/smoke.py`): one forward/backward pass at reduced size
  for both models loading the real checkpoints, proving state-dict loading and loss
  shapes; must run on the Mac CPU in minutes.

Self-test: run the smoke on the Mac; unit-test heatmap target builder against
`tasks/heatmaps.py` outputs; verify checkpoint loading is exact (all tensors transfer).

Acceptance: both trainers run a CPU smoke, resume test passes locally (save/resume at
step k reproduces step k+1 update), eval entry point exists with the required metrics.

---

## Module notes for the coordinator

- Transfer progress is polled by the coordinator (not by modules).
- All modules are uploaded to the VM and run in order M2a -> M2b -> M2c -> M2d -> M3
  after the copy verifies.
- Every module must leave a small local `outputs/` artifact proving its self-test.
