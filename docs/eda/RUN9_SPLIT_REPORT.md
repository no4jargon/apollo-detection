# Run 9 split report (module M2d)

- Manifest: `data/train.jsonl` — 101115 rows
- Recordings: 20734 (singleton sequences are their own recordings)
- Seed: `20261211` · test fraction 0.1 · val fraction 0.1 · per dataset, per size stratum
- Published `split` column **ignored entirely** (including publisher test membership). Fresh whole-recording assignment; a recording is never split.
- Stratification by recording size: `singleton` (1 frame), `small` (2–63), `large` (>= 64). Holdouts are chosen by a SHA-256-seeded shuffle of each (dataset, stratum) unit list.
- Pair formulas: N-frame recording -> N pairs (identity + consecutive); singleton -> 1 identity self-pair, `synthetic: false` (no synthetic triplets — singletons remain single-image sequences, decision Dec 11).
- Frame order inside a recording: natural (frame-index) sort. This equals manifest row order for 20457/20734 recordings; 277 recordings (AOD-4 `date_*`) have non-temporal manifest row order, e.g. AOD-4/V_AIRPLANE_0011, AOD-4/V_AIRPLANE_0022, AOD-4/V_AIRPLANE_0033, AOD-4/V_AIRPLANE_0088, AOD-4/V_AIRPLANE_01010, AOD-4/V_AIRPLANE_01111.

## Grouping (synchronized camera views / near-duplicates)

- **No groups applied**; every sequence is treated independently.
- UB-SOD: the source notes document matching airport views across the publisher's train/test splits, but clip identifiers are unavailable and the provenance shows no exact-duplicate content hashes, so no explicit view grouping could be established. Residual risk disclosed: visually similar but non-identical UB-SOD stills may land in different splits. If a group mapping is produced later, pass it via `--groups` and rerun (assignment is fully deterministic).
- Historical note: the old Apollo manifest's 11 sequences spanning train+test do not constrain Run 9 — whole-recording assignment keeps every recording in exactly one split.

## Supervision status merge (M2c)

- `outputs/label-check-report.json` applied: 596 frames `confirmed_empty`, 1415 frames `limited_negative` (non-bird-only sources; bird channel masked at training), 155 frames `unknown`, rest `annotated`.
- No synthetic frames exist (M2b dropped); statuses apply to manifest frames only.

## Counts by dataset and split

| dataset | split | frames | recordings | pairs | identity pairs |
|---|---|---|---|---|---|
| AOD-4 | train | 18,060 | 2,744 | 18,060 | 2,744 |
| AOD-4 | val | 1,975 | 342 | 1,975 | 342 |
| AOD-4 | test | 2,481 | 342 | 2,481 | 342 |
| ARD-MAV | train | 14,400 | 48 | 14,400 | 48 |
| ARD-MAV | val | 1,800 | 6 | 1,800 | 6 |
| ARD-MAV | test | 1,800 | 6 | 1,800 | 6 |
| DUT-Anti-UAV | train | 8,000 | 8,000 | 8,000 | 8,000 |
| DUT-Anti-UAV | val | 1,000 | 1,000 | 1,000 | 1,000 |
| DUT-Anti-UAV | test | 1,000 | 1,000 | 1,000 | 1,000 |
| DroneDetectionData-training | train | 1,550 | 7 | 1,550 | 7 |
| DroneDetectionData-training | val | 400 | 1 | 400 | 1 |
| DroneDetectionData-training | test | 800 | 1 | 800 | 1 |
| LRDD_v1 | train | 15,399 | 73 | 15,399 | 73 |
| LRDD_v1 | val | 2,283 | 10 | 2,283 | 10 |
| LRDD_v1 | test | 2,193 | 10 | 2,193 | 10 |
| MIDGARD | train | 7,233 | 12 | 7,233 | 12 |
| MIDGARD | val | 780 | 1 | 780 | 1 |
| MIDGARD | test | 762 | 1 | 762 | 1 |
| MMFW-UAV | train | 9,805 | 10 | 9,805 | 10 |
| MMFW-UAV | val | 640 | 1 | 640 | 1 |
| MMFW-UAV | test | 1,636 | 1 | 1,636 | 1 |
| UB-SOD | train | 5,694 | 5,694 | 5,694 | 5,694 |
| UB-SOD | val | 712 | 712 | 712 | 712 |
| UB-SOD | test | 712 | 712 | 712 | 712 |
| **total** | | **101,115** | **20,734** | **101,115** | **20,734** |

## Holdout detail (units per dataset x stratum)

| dataset | stratum | units | test | val | train |
|---|---|---|---|---|---|
| AOD-4 | singleton | 3,142 | 314 | 314 | 2,514 |
| AOD-4 | small | 225 | 22 | 22 | 181 |
| AOD-4 | large | 61 | 6 | 6 | 49 |
| ARD-MAV | large | 60 | 6 | 6 | 48 |
| DUT-Anti-UAV | singleton | 10,000 | 1,000 | 1,000 | 8,000 |
| DroneDetectionData-training | large | 9 | 1 | 1 | 7 |
| LRDD_v1 | singleton | 26 | 3 | 3 | 20 |
| LRDD_v1 | small | 36 | 4 | 4 | 28 |
| LRDD_v1 | large | 31 | 3 | 3 | 25 |
| MIDGARD | large | 14 | 1 | 1 | 12 |
| MMFW-UAV | large | 12 | 1 | 1 | 10 |
| UB-SOD | singleton | 7,118 | 712 | 712 | 5,694 |

Note: `run9-split.json` `frames` covers manifest rows only; no synthetic frames exist in Run 9 (singletons stay single-frame).
