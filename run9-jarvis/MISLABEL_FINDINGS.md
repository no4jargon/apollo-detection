# Run 9 `AOD-4` Zero-Box Mislabel Audit & Multi-Split Removal

Updated December 13, 2026 (IST) during Run 9 W32 v2 data preparation using [clean_aod4_empties.py](prep/clean_aod4_empties.py).

## Why These Zero-Box Frames Were Audited & Excluded

GPU spike forensics on Run 9 W32 v1 showed that extreme training loss spikes (`loss > 100`) concentrated on `"confirmed_empty"` frames from **`AOD-4`**, which actually contain unannotated helicopters, aircraft, and birds while being supervised against an all-zero heatmap target (`n_pos = 0`).

A follow-up visual/model audit of the `val` (`71`) and `test` (`47`) `AOD-4` zero-box frames confirmed the exact same systemic mislabeling pattern in those splits. Per Anuj's instruction, **all `596` `AOD-4` zero-box frames across `train` (`478`), `val` (`71`), and `test` (`47`)** were removed uniformly using the same model-independent source-trust rule (`curr_status = "unknown"` / `supervision_status = "unknown"`), avoiding any detector-cherry-picking bias.

## 1. Action Applied Across `train`, `val`, and `test`

| Metric | Verified Result |
|---|---|
| Total `AOD-4` zero-box frames marked `unknown` | **`596`** (`478` `train` + `71` `val` + `47` `test`) |
| Breakdown by sequence prefix (`596` total) | `yt`: `558`, `single`: `36`, `date`: `2` |
| Adjacent pairs whose `prev` was removed empty -> converted to self-identity (`prev = curr`) | **`39`** total (`33` `train` + `3` `val` + `3` `test`) |
| Stale CamFlow warps dropped from `outputs/warp-cache.jsonl` | **`39`** (`79,702` warps remaining; `0` missing warps) |
| Remaining `AOD-4` `confirmed_empty` pairs (`train` / `val` / `test`) | **`0` / `0` / `0`** |
| v2 eligible pairs by split (incl. `20,000` COCO `backgrounds/` on `train`) | **`99,505`** `train` · **`9,519`** `val` · **`11,337`** `test` |

Other zero-box frames (`limited_negative`, supervising `non-bird` only with masked `bird` channel) were kept intact across splits: `1,144` `train` (`899` `LRDD_v1`, `236` `DroneDetectionData-training`, `6` `ARD-MAV`, `3` `DUT-Anti-UAV`), `90` `val` (`64` `LRDD_v1`, `26` `DroneDetectionData-training`), and `181` `test` (`LRDD_v1`). `train/eval.py` skips `curr_status == "unknown"` in `stratified_select`, `evaluate_proposals_split`, and `evaluate_split`, so all `118` excluded `val`/`test` frames are cleanly omitted from v2 evaluation.

## 2. Pre-Removal Detector & Visual Audit of the `71` `val` + `47` `test` Frames

Before removing them, running Run 9 `w32/best.pt` + `w48/best.pt` over all `118` holdout `AOD-4` zero-box frames flagged:

| Holdout Split | Total `AOD-4` Zero-Box Frames | Flagged `W48 >= 0.35` | Flagged `W48 >= 0.50` | v2 Status |
|---|---|---|---|---|
| `val` | `71` | **`18`** (`25.4%`) | `9` (`12.7%`) | **Excluded (`curr_status = "unknown"`)** |
| `test` | `47` | **`9`** (`19.1%`) | `5` (`10.6%`) | **Excluded (`curr_status = "unknown"`)** |

Visual inspection of the top 6 highest-scoring flagged frames in [aod4_val_test_empty_mislabel_audit.png](../docs/reports/run9-w32-v2/aod4_val_test_empty_mislabel_audit.png) (full detections in `experiments/run9-checkpoints/w32/v2-prep-review/aod4-mislabel-audit.json`):

1. **`VAL` | `date_20190925_143900_1_5` (`..._199_jpg`) — Confirmed mislabel (`non-bird 0.95`):** Small airborne drone clearly centered inside the tracking reticle, labeled empty.
2. **`VAL` | `yt_FA7tylomWQg` (`...0020_jpg`) — Confirmed mislabel (`bird 0.91`):** Large soaring eagle in center-right sky, labeled empty.
3. **`VAL` | `yt_uklsxwTnrAo` (`...0024_jpg`) — Confirmed mislabel (`bird 0.88`):** Bird flying cleanly above tall grass, labeled empty.
4. **`TEST` | `single_af08c398dc11` (`yt-WqLL0-xBF8g-0606_jpg`) — Model false positive (`non-bird 0.83`):** Visual inspection shows boats/harbor structure; no clearly visible aircraft in the flagged crop (all `47` `test` `AOD-4` empties were still excluded uniformly via source trust rather than selectively keeping model-unflagged frames).
5. **`TEST` | `yt_XHnupCDM2A` (`...0016_jpg`) — Confirmed mislabel (`non-bird 0.81`, `bird 0.52`):** Large helicopter cockpit/fuselage filling the frame (plus secondary bird detection), labeled empty.
6. **`VAL` | `yt_OTeDHPTeDIc` (`...0031_jpg`) — Confirmed mislabel (`non-bird 0.80`, `bird 0.62`):** Airborne targets against dusk sky/clouds, labeled empty.

## 3. v1 vs. v2 Evaluation Comparability Note

- **v1 holdouts (historical baseline):** `9,590` `val` pairs / `11,384` `test` pairs (archived untouched in remote `/home/run9-jarvis/manifests/run9-pairs.v1.jsonl` and v1 reports).
- **v2 holdouts (active cleaned manifests):** **`9,519` `val` pairs / `11,337` `test` pairs** (`manifests/run9-pairs.jsonl`) (exact delta of `-71` `val` and `-47` `test` mislabeled `AOD-4` zero-box frames, plus `3` `val` and `3` `test` adjacent annotated pairs converted to self-identity where `prev` was removed, and offline `__shotNNN` sequence splitting across shot cuts). Future v1-vs-v2 comparisons should explicitly note this `71`-frame `val` and `47`-frame `test` exclusion.
