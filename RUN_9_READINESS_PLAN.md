# Apollo Run 9 data and evaluation plan

This plan assumes a separately prepared `data/` release with images, normalized object annotations, and saved heatmaps. The research question is how well the proposed bird/non-bird system generalizes to recordings it has never seen. W32 proposes regions of interest. W48 assigns a class and box to objects in the proposed crops. A failure in either stage can affect the final result.

At 03:20 IST on December 11, GCS listed zero objects under each of the six requested `dataset/{train,test}/{images,bounding_box_classes,heatmap}/` prefixes in `apollobirdnonbirdproject`. A release stored elsewhere can be assessed directly using the same checks. All eight raw archive objects, source inventories and annotation/split audits have been independently checked in the bucket. [Source and processing receipts](https://console.cloud.google.com/storage/browser/apollobirdnonbirdproject/apollo-aot/source-inventory/receipts/ce816cbec9ecd15fc8abbb0e5d8c45a666baef0729d41e3771400471b92f8ecc?project=apollobird)

The subsequent check located 89,034 prepared triplets under `apollo-aot/trainable/` in that bucket, manifest generation `1796939658834303`. Use the [Run 9 JarvisLabs training plan](RUN_9_TRAINING_PLAN.md) for the release corrections, current compute provider, transfer estimate and runtime forecast.

## 1. Identify the exact dataset release

Use the following layout as the input contract. Keep validation membership in the split manifest if validation files physically live under `train/`.

```text
data/
  train/
    images/<dataset>/<sequence>/frame0.<ext>
    bounding_box_classes/<dataset>/<sequence>/frame0.json
    heatmap/<dataset>/<sequence>/frame0.npy
  test/
    images/<dataset>/<sequence>/frame0.<ext>
    bounding_box_classes/<dataset>/<sequence>/frame0.json
    heatmap/<dataset>/<sequence>/frame0.npy
```

Record the release identifier, the eight contributing source versions, and the GCS object generations or checksums that identify the release. Keep a row for each frame with its original source identity, recording, camera, frame number or timestamp, split, actual image dimensions, and annotation status. Include the original identity of a predecessor wherever the release claims a temporal pair. A sequential export name alone cannot establish capture order or elapsed time.

Produce a count table by dataset and split. Give separate counts for recordings, cameras, distinct current frames, temporal pairs, stills, and annotated objects. Report the actual number of distinct labeled current frames against the requested target of roughly 100,000. A context frame, second file format, or augmented copy of a frame does not add a new observation.

## 2. Accept the prepared files on their own evidence

Join all three modality trees on dataset, sequence, and frame stem. Report duplicate keys, missing images, unreadable images, invalid JSON, and unexpected or absent arrays. Treat an absent label according to its source provenance. Never fill a missing annotation merely to make the three file counts match.

Anuj's reporting taxonomy has two classes. A source label that identifies a bird maps to `bird`. Every other **identified, annotated object** maps to `non-bird`. Keep an unresolved source class or missing annotation unknown. Record any spelling aliases explicitly so `nonbird` and `non-bird` do not accidentally become separate evaluation classes.

| Annotation status | Interpretation in the audit |
|---|---|
| Annotated object present | The publisher supplied an object annotation for that particular frame. Keep its original class name in provenance. |
| Confirmed empty | The source explicitly establishes an empty annotation for the applicable class set. The specified export has an empty JSON and zero heatmap. |
| Unavailable or unmatched | No reliable source annotation can be joined to that image. Keep the frame identifiable and exclude it from supervised scoring. |
| Limited class coverage | The source describes only some classes. An omitted class cannot be scored as absent without additional evidence. |

Validate the actual files, including readable image pixels and finite numeric arrays. Check that the four box values represent normalized horizontal center, vertical center, width, and height. The class is categorical. Verify the stored geometry against the exported image, including the content area and any right or bottom padding. Inspect examples at image edges, images resized to the 1920-pixel width cap, unresized small images, confirmed empties, and frames with multiple annotations. For the supplied maps, check that their dimensions and orientation agree with the documented stride and that their positions agree with the associated annotations. Preserve the distinction between a storage-integrity pass and this semantic check.

Two examples illustrate why this matters. The original MIDGARD inventory contains a zero-byte PNG at `MIDGARD/countryside-natural/south-fisheye/images/image_00336.png`. An archive checksum can match for a zero-byte file. DroneDetectionData's `container` sequence has source images whose filenames cannot be joined to its supplied annotations. Record how the prepared release handles both cases.

## 3. Establish independent evaluation recordings

Start with the existing protected test manifest and the publishers' split information. Reconcile identities using original recordings and cameras. Group synchronized camera views and variants of the same source frame before assigning split membership. If a protected recording already contributes frames to test, keep the recording out of training. Exclude publisher test material from training. A directory called `train` is insufficient evidence when the original publisher split is unknown.

Choose validation recordings from the remaining eligible training recordings, using a recorded, repeatable assignment. Keep test sealed during training and model selection. Check overlap by original recording ID, source frame ID, exact duplicate content, and synchronized camera group. Review unresolved near-duplicate views separately. Check context frames as well as current images. A temporal pair cannot borrow its predecessor from a held-out recording or another camera.

The historical Apollo manifest includes 11 sequences across the eight sources with portions in both train and test. This is a specific item to reconcile against the new release. It does not establish that the new release has the same overlap. For UB-SOD, the local source notes document matching airport views across publisher splits and unavailable clip identifiers. Disclose any grouping uncertainty that remains. [Historical manifest](data031226_metadata/split_manifest.json) · [UB-SOD source notes](data031226_metadata/UB-SOD/README.md)

## 4. Define what the results will mean

Write the scoring definitions and checkpoint-selection rule before looking at test results. Use the same held-out recordings, annotation scope, and operating settings for the original baseline and a candidate model. Keep a complete list of included recordings, the number of scoreable frames, and the number excluded for unknown or partial annotations.

The proposed baseline identities in the Run 9 record are `120_hrnet32_all_2220.pth` for W32 and `130_hrnet48_all_2220.pth` for W48. Confirm the exact artifacts by digest. The proposed jobs are concurrent, so record each model's elapsed time as well as total wall time. Summing model-hours would overstate the time spent waiting for results.

Report three distinct outcomes from the previously specified evaluation. First, report whether the proposal windows covered the annotated objects, distinguishing center coverage from whole-box coverage. Second, report the class outcomes for objects reaching the crop stage. Third, report end-to-end box AP50, recall, and false positives per scoreable frame, including objects missed by the proposal stage. Include the bird/non-bird confusion counts and the number of examples contributing to each result. A class metric with zero eligible examples should be marked unavailable.

Show the overall result alongside per-source, per-recording, class, and object-size breakdowns where sample counts support them. A long video can dominate a frame-weighted average. Report the number of independent recordings underlying that average. Record thresholds chosen on validation, and evaluate the selected candidate on test after those decisions are fixed.

## 5. Decide whether the run fits the approved window

Before reserving billable compute, verify JarvisLabs IN2 four-GPU availability, the account balance and the all-in estimate in the [Run 9 training plan](RUN_9_TRAINING_PLAN.md). Include GCS transfer and operations, CPU preparation, persistent and root disks, pilot, training and export in the $250 cap.

The requested GPU window begins after data preparation and runs for 8–10 hours. Reserving 45 minutes at the beginning and 45 minutes at the end leaves **6.5–8.5 hours** for the main workload before additional overhead. Use measured pilot throughput and the actual release counts to estimate what fits. Keep pilot throughput, peak memory, and latency separate from evaluation metrics. Record the prices and assumptions behind any estimated cost.

Make the launch decision with a written estimate for both workloads and the remaining budget. If meaningful work will exceed the cap, report spend to date, work affordable under $250, added dollars and GPU-hours requested, and any effect on the deadline. An increase requires Anuj's approval. Preserve resumable state and release compute at the existing limit otherwise.

## 6. Keep an auditable run record

Use the existing Run 9 identity in `MODEL_TRAINING.md`. Record the dataset and split identifiers, initialization checkpoint identities, code revision, environment, run configuration, and start and stop times. Record actual epochs, best-checkpoint selection on validation, held-out results with denominators, and separately measured throughput. Keep empty fields marked pending until observed.

For long jobs, show the current stage, progress against its total, recent rate, elapsed time, ETA when meaningful, and any failure or retry. Reuse existing counters and logs. Keep transfer verification, archive inspection, dataset conversion, and training in separate status fields.

At handoff, verify the selected checkpoint and any export by reloading them independently. Record their checksums and GCS generations, and compare the export against its originating checkpoint on the same fixed inputs. Record compute time, temporary resources released, and whether each cost figure comes from billing or an estimate.

**Readiness decision.** A prepared release is ready for an experiment decision when frame identities and annotation scope are accounted for, splits are defensible, evaluation definitions are fixed, and budget and recovery limits are documented. The original-archive upload and inventory jobs do not by themselves establish that the prepared `data/` tree exists or passes these checks.
