#!/usr/bin/env python3
"""Fresh whole-recording splits and training pair index for Run 9 (module M2d).

Owned by: agent D.  Task brief: run9-jarvis/agents/D-splits.md.

Behaviour
---------
* Reads the trainable manifest (JSONL: ok, dataset, sequence, frame, ...).
  The published `split` column is IGNORED entirely, including publisher test
  membership.  Runs are pure data work: no images are opened.
* Groups manifest rows into recordings by (dataset, sequence).  A recording is
  never split across train/val/test.  Singleton sequences are one-recording
  units.
* For each of the eight datasets independently, holds out ~10% of recordings
  for test and ~10% for val (rest train), with a seeded shuffle stratified by
  recording size: singleton (1 frame), small (2-63), large (>=64).  Optional
  synchronized-view groups (--groups) are assigned as whole units so every
  member of a group lands in the same split.
* Pair index: an N-frame recording (N>=2) yields N pairs - the (f0,f0)
  identity pair plus consecutive (f(i),f(i+1)).  A singleton recording stays a
  single-image sequence and yields exactly one identity self-pair (f0,f0) with
  `synthetic: false`.  Synthetic triplets (module M2b) are DROPPED per user
  decision Dec 11: singletons are not converted into multi-frame sequences.
* Frames inside a recording are ordered by natural (frame-index) sort.  This
  equals the manifest row order for 20,457 of 20,734 recordings and corrects
  the 277 AOD-4 `date_*` recordings whose manifest rows are not temporal.
* prev_status / curr_status are filled from M2c's
  outputs/label-check-report.json when present (negative_supervision ->
  confirmed_empty, limited_negative -> limited_negative, unknown_excluded ->
  unknown; default annotated).  Training excludes `unknown` pairs and masks the
  bird channel on `limited_negative` current frames.

Determinism
-----------
Outputs depend only on (seed, manifest content, groups file, label report).
Recordings are processed in sorted order and the per-(dataset, stratum) shuffle
is seeded with a SHA-256-derived integer, so reruns are byte-identical and
manifest row order does not matter.

Outputs (defaults per the brief; every path is configurable)
------------------------------------------------------------
* outputs/run9-split.json
* outputs/run9-pairs.jsonl
* outputs/split-report.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys

ALLOWED_STATUSES = ("annotated", "confirmed_empty", "limited_negative", "unknown")
SPLITS = ("train", "val", "test")
DEFAULT_SEED = 20261211
# SYN_COUNT removed: synthetic triplets dropped (user decision, Dec 11);
# singletons yield exactly one identity self-pair instead.


# ------------------------------------------------------------------ ordering --

def natural_key(s: str):
    """Ordering key that sorts digit runs numerically (frame-index order).

    Returns a tuple of (0, int) for digit runs and (1, str) for text so that
    any two keys compare without type errors.
    """
    return tuple(
        (0, int(t)) if t.isdigit() else (1, t)
        for t in re.split(r"(\d+)", s)
    )


# -------------------------------------------------------------------- loading --

REQUIRED_KEYS = ("dataset", "sequence", "frame")


def load_manifest(path: str):
    """Read the manifest JSONL. Returns (rows, skipped_ok, stats).

    stats: {"manifest_order_mismatch": n, "examples": [sequence ids]}
    where `manifest_order_mismatch` counts recordings whose manifest row order
    differs from natural (temporal) order - pairs use natural order.
    """
    rows = []
    seen = set()
    skipped_ok = 0
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not row.get("ok", True):
                skipped_ok += 1
                continue
            for key in REQUIRED_KEYS:
                if key not in row:
                    raise ValueError(f"{path}:{lineno}: missing key {key!r}")
            key = (row["dataset"], row["sequence"], row["frame"])
            if key in seen:
                raise ValueError(f"{path}:{lineno}: duplicate row {key!r}")
            seen.add(key)
            rows.append(row)
    return rows, skipped_ok


def build_recordings(rows):
    """Group rows into recordings; frames within a recording in temporal order.

    Returns (recordings, order_stats) where recordings maps
    (dataset, sequence) -> [frame stem, ...] sorted by natural key.
    """
    recordings = {}
    for row in rows:
        recordings.setdefault((row["dataset"], row["sequence"]), []).append(row["frame"])
    mismatch = []
    for key in recordings:
        ordered = sorted(recordings[key], key=natural_key)
        if ordered != recordings[key]:
            mismatch.append(key)
        recordings[key] = ordered
    return recordings, {
        "manifest_order_mismatch": len(mismatch),
        "examples": [f"{d}/{s}" for (d, s) in sorted(mismatch)[:6]],
    }


# ------------------------------------------------------------------- grouping --

def load_groups(path, recordings):
    """Load optional synchronized-view groups: {"groups": [{"dataset": ...,
    "sequences": [...]}, ...]}.  Members must exist and be disjoint."""
    if not path:
        return []
    with open(path, "r", encoding="utf-8") as f:
        doc = json.load(f)
    groups = []
    seen = {}
    for i, g in enumerate(doc.get("groups", []) or []):
        ds = g.get("dataset")
        members = sorted(g.get("sequences") or [])
        if not ds or not members:
            raise ValueError(f"groups[{i}]: need dataset and sequences")
        if len(members) < 2:
            raise ValueError(f"groups[{i}]: a group needs >= 2 sequences")
        for seq in members:
            if (ds, seq) not in recordings:
                raise ValueError(f"groups[{i}]: unknown recording {ds}/{seq}")
            if (ds, seq) in seen:
                raise ValueError(
                    f"recording {ds}/{seq} appears in groups {seen[(ds, seq)]} and {i}"
                )
            seen[(ds, seq)] = i
        groups.append({
            "dataset": ds,
            "sequences": members,
            "n_frames": sum(len(recordings[(ds, s)]) for s in members),
        })
    return groups


# ------------------------------------------------------------------- splits ---

def stratum_of(n_frames: int) -> str:
    if n_frames == 1:
        return "singleton"
    if n_frames < 64:
        return "small"       # 2..63 frames
    return "large"           # >= 64 frames


def rng_for(seed: int, *parts) -> random.Random:
    """Deterministic per-(dataset, stratum) RNG derived from the seed."""
    payload = json.dumps([seed, *parts], sort_keys=True).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def assign_splits(recordings, groups, seed, test_frac, val_frac):
    """Whole-recording assignment -> {(dataset, sequence): "train"|"val"|"test"}.

    Units are single recordings, or whole groups when --groups is given.
    Within each (dataset, stratum) the sorted unit list is shuffled with a
    seeded RNG; the first ~test_frac units go to test, the next ~val_frac to
    val, the rest to train (at least one unit left for train).
    """
    grouped = set()
    units = []
    for g in groups:
        members = [(g["dataset"], s) for s in g["sequences"]]
        grouped.update(members)
        units.append({
            "members": members,
            "n_frames": g["n_frames"],
            "key": (g["dataset"], min(g["sequences"])),
        })
    for (ds, seq), frames in recordings.items():
        if (ds, seq) in grouped:
            continue
        units.append({
            "members": [(ds, seq)],
            "n_frames": len(frames),
            "key": (ds, seq),
        })
    units.sort(key=lambda u: u["key"])

    seq_split = {}
    datasets = sorted({ds for (ds, _) in recordings})
    for ds in datasets:
        ds_units = [u for u in units if u["members"][0][0] == ds]
        by_stratum = {}
        for u in ds_units:
            by_stratum.setdefault(stratum_of(u["n_frames"]), []).append(u)
        for stratum in sorted(by_stratum):
            stratum_units = by_stratum[stratum]
            order = list(stratum_units)
            rng_for(seed, ds, stratum).shuffle(order)
            n = len(order)
            n_test = n_val = 0
            if n >= 3:
                n_test = max(1, int(round(test_frac * n)))
                n_val = max(1, int(round(val_frac * n)))
                while n_test + n_val > n - 1:  # always leave >= 1 unit to train
                    if n_val > n_test:
                        n_val -= 1
                    else:
                        n_test -= 1
            for i, unit in enumerate(order):
                if i < n_test:
                    split = "test"
                elif i < n_test + n_val:
                    split = "val"
                else:
                    split = "train"
                for (d, s) in unit["members"]:
                    seq_split[(d, s)] = split
    return seq_split


# --------------------------------------------------------------- label check --

def load_label_report(path, recordings):
    """Merge M2c's label-check report -> {(ds, seq, stem): status} + stats.

    Returns (status_map, stats) or (None, None) when the report is absent.
    Entries are relative image paths like images/<ds>/<seq>/<frame>.jpg; the
    parser also accepts other modality prefixes and bare stems.  Unmatched
    entries are counted, not fatal.  confirmed_empty overrides unknown.
    """
    if not path or not os.path.exists(path):
        return None, None
    with open(path, "r", encoding="utf-8") as f:
        doc = json.load(f)
    stem_index = set()
    for (ds, seq), frames in recordings.items():
        for fr in frames:
            stem_index.add((ds, seq, fr))

    status_map = {}
    unmatched = []

    def resolve(entry):
        e = (entry or "").strip().replace("\\", "/")
        if not e:
            return None
        parts = [p for p in e.split("/") if p]
        stem = os.path.splitext(parts[-1])[0]
        if len(parts) >= 3 and (parts[-3], parts[-2], stem) in stem_index:
            return (parts[-3], parts[-2], stem)
        hits = [k for k in stem_index if k[2] == stem]
        if len(hits) == 1:
            return hits[0]
        return None

    for entry in doc.get("unknown_excluded", []) or []:
        key = resolve(entry)
        if key is None:
            unmatched.append(("unknown", entry))
        else:
            status_map[key] = "unknown"
    for entry in doc.get("limited_negative", []) or []:
        key = resolve(entry)
        if key is None:
            unmatched.append(("limited_negative", entry))
        else:
            status_map[key] = "limited_negative"
    for entry in doc.get("negative_supervision", []) or []:
        key = resolve(entry)
        if key is None:
            unmatched.append(("confirmed_empty", entry))
        else:
            status_map[key] = "confirmed_empty"  # stronger claim wins
    stats = {
        "present": True,
        "confirmed_empty": sum(1 for v in status_map.values() if v == "confirmed_empty"),
        "limited_negative": sum(1 for v in status_map.values() if v == "limited_negative"),
        "unknown": sum(1 for v in status_map.values() if v == "unknown"),
        "unmatched": unmatched,
    }
    return status_map, stats


# --------------------------------------------------------------------- pairs --

def make_pair(dataset, sequence, prev, curr, identity, split, synthetic,
              prev_status, curr_status):
    return {
        "dataset": dataset,
        "sequence": sequence,
        "prev": prev,
        "curr": curr,
        "identity": identity,
        "split": split,
        "synthetic": synthetic,
        "prev_status": prev_status,
        "curr_status": curr_status,
    }


def build_pairs(recordings, seq_split, status_map):
    """Training pair index, one dict per pair, in deterministic order."""
    pairs = []
    for (ds, seq), frames in sorted(recordings.items()):
        split = seq_split[(ds, seq)]

        def status_of(stem):
            if status_map is None:
                return "annotated"
            return status_map.get((ds, seq, stem), "annotated")

        if len(frames) == 1:
            # Singletons remain single-image sequences (no synthetic triplets;
            # user decision, Dec 11). They contribute exactly one identity
            # self-pair, like the first frame of any recording.
            original = frames[0]
            st = status_of(original)
            pairs.append(make_pair(ds, seq, original, original, True, split,
                                   False, st, st))
        else:
            pairs.append(make_pair(ds, seq, frames[0], frames[0], True, split, False,
                                   status_of(frames[0]), status_of(frames[0])))
            for i in range(len(frames) - 1):
                prev, curr = frames[i], frames[i + 1]
                pairs.append(make_pair(ds, seq, prev, curr, False, split, False,
                                       status_of(prev), status_of(curr)))
    return pairs


# ------------------------------------------------------------------- outputs --

def build_split_doc(recordings, seq_split, seed):
    frames = []
    for (ds, seq), stems in sorted(recordings.items()):
        split = seq_split[(ds, seq)]
        for fr in stems:  # already in natural order
            frames.append({"dataset": ds, "sequence": seq, "frame": fr, "split": split})
    recordings_doc = {}
    for ds in sorted({ds for (ds, _) in recordings}):
        buckets = {s: [] for s in SPLITS}
        for (d, seq) in sorted(recordings):
            if d == ds:
                buckets[seq_split[(d, seq)]].append(seq)
        recordings_doc[ds] = buckets
    return {"frames": frames, "seed": seed, "recordings": recordings_doc}


def write_split_doc(doc, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
        f.write("\n")


def write_pairs(pairs, path):
    with open(path, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, separators=(",", ":")) + "\n")


def count_summary(recordings, seq_split, pairs):
    """Per (dataset, split): frames, recordings, pairs (+ identity pairs)."""
    summary = {}
    for (ds, seq), frames in recordings.items():
        split = seq_split[(ds, seq)]
        entry = summary.setdefault((ds, split), {"frames": 0, "recordings": 0,
                                                 "pairs": 0, "identity": 0})
        entry["frames"] += len(frames)
        entry["recordings"] += 1
        entry["pairs"] += len(frames) if len(frames) > 1 else 1
        entry["identity"] += 1  # every recording yields one identity pair
    return summary


def write_report(path, args, rows, skipped_ok, recordings, order_stats, groups,
                 status_stats, seq_split, pairs, summary):
    total_frames = len(rows)
    total_recordings = len(recordings)
    total_pairs = len(pairs)
    lines = []
    add = lines.append
    add("# Run 9 split report (module M2d)")
    add("")
    add(f"- Manifest: `{args.manifest}` — {total_frames} rows"
        + (f", {skipped_ok} non-ok rows skipped" if skipped_ok else ""))
    add(f"- Recordings: {total_recordings} (singleton sequences are their own recordings)")
    add(f"- Seed: `{args.seed}` · test fraction {args.test_frac:g} · val fraction "
        f"{args.val_frac:g} · per dataset, per size stratum")
    add("- Published `split` column **ignored entirely** (including publisher test "
        "membership). Fresh whole-recording assignment; a recording is never split.")
    add("- Stratification by recording size: `singleton` (1 frame), `small` (2–63), "
        "`large` (>= 64). Holdouts are chosen by a SHA-256-seeded shuffle of each "
        "(dataset, stratum) unit list.")
    add("- Pair formulas: N-frame recording -> N pairs (identity + consecutive); "
        "singleton -> 1 identity self-pair, `synthetic: false` (no synthetic "
        "triplets — singletons remain single-image sequences, decision Dec 11).")
    add("- Frame order inside a recording: natural (frame-index) sort. This equals "
        f"manifest row order for {total_recordings - order_stats['manifest_order_mismatch']}"
        f"/{total_recordings} recordings; {order_stats['manifest_order_mismatch']} "
        "recordings (AOD-4 `date_*`) have non-temporal manifest row order, e.g. "
        + ", ".join(order_stats["examples"] or ["-"]) + ".")
    add("")
    add("## Grouping (synchronized camera views / near-duplicates)")
    add("")
    if groups:
        add(f"- Applied {len(groups)} group(s) from `{args.groups}`; every member of a "
            "group shares one split.")
        for g in groups:
            add(f"  - {g['dataset']}: {', '.join(g['sequences'])}")
    else:
        add("- **No groups applied**; every sequence is treated independently.")
    add("- UB-SOD: the source notes document matching airport views across the "
        "publisher's train/test splits, but clip identifiers are unavailable and "
        "the provenance shows no exact-duplicate content hashes, so no explicit "
        "view grouping could be established. Residual risk disclosed: visually "
        "similar but non-identical UB-SOD stills may land in different splits. "
        "If a group mapping is produced later, pass it via `--groups` and rerun "
        "(assignment is fully deterministic).")
    add("- Historical note: the old Apollo manifest's 11 sequences spanning "
        "train+test do not constrain Run 9 — whole-recording assignment keeps "
        "every recording in exactly one split.")
    add("")
    add("## Supervision status merge (M2c)")
    add("")
    if status_stats is None or not status_stats.get("present"):
        add("- `outputs/label-check-report.json` not present at build time -> every "
            "frame defaults to `annotated`. The merge logic itself is exercised by "
            "the module self-test with a fixture report.")
    else:
        add(f"- `{args.label_check}` applied: "
            f"{status_stats['confirmed_empty']} frames `confirmed_empty`, "
            f"{status_stats['limited_negative']} frames `limited_negative` "
            "(non-bird-only sources; bird channel masked at training), "
            f"{status_stats['unknown']} frames `unknown`, rest `annotated`.")
        if status_stats["unmatched"]:
            add(f"- {len(status_stats['unmatched'])} report entries did not match any "
                "manifest frame and were ignored.")
        add("- No synthetic frames exist (M2b dropped); statuses apply to manifest "
            "frames only.")
    add("")
    add("## Counts by dataset and split")
    add("")
    add("| dataset | split | frames | recordings | pairs | identity pairs |")
    add("|---|---|---|---|---|---|")
    for ds in sorted({d for (d, _) in summary}):
        for split in SPLITS:
            e = summary.get((ds, split))
            if e:
                add(f"| {ds} | {split} | {e['frames']:,} | {e['recordings']:,} | "
                    f"{e['pairs']:,} | {e['identity']:,} |")
    def tot(field):
        return sum(e[field] for e in summary.values())
    add(f"| **total** | | **{tot('frames'):,}** | **{tot('recordings'):,}** | "
        f"**{tot('pairs'):,}** | **{tot('identity'):,}** |")
    add("")
    add("## Holdout detail (units per dataset x stratum)")
    add("")
    add("| dataset | stratum | units | test | val | train |")
    add("|---|---|---|---|---|---|")
    datasets = sorted({ds for (ds, _) in recordings})
    for ds in datasets:
        strata = {}
        for (d, seq), frames in recordings.items():
            if d != ds:
                continue
            st = stratum_of(len(frames))
            b = strata.setdefault(st, {"units": 0, "test": 0, "val": 0, "train": 0})
            b["units"] += 1
            b[seq_split[(d, seq)]] += 1
        for st in ("singleton", "small", "large"):
            if st in strata:
                b = strata[st]
                add(f"| {ds} | {st} | {b['units']:,} | {b['test']:,} | {b['val']:,} | "
                    f"{b['train']:,} |")
    add("")
    add("Note: `run9-split.json` `frames` covers manifest rows only; no "
        "synthetic frames exist in Run 9 (singletons stay single-frame).")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------- main --

def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Run 9 fresh splits + pair index (module M2d, agent D)")
    ap.add_argument("--manifest", default="data/train.jsonl")
    ap.add_argument("--out-split", default="outputs/run9-split.json")
    ap.add_argument("--out-pairs", default="outputs/run9-pairs.jsonl")
    ap.add_argument("--out-report", default="outputs/split-report.md")
    ap.add_argument("--label-check", default="outputs/label-check-report.json")
    ap.add_argument("--groups", default=None,
                    help="optional synchronized-view groups JSON "
                         '{"groups":[{"dataset","sequences":[...]}]}')
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--test-frac", type=float, default=0.10)
    ap.add_argument("--val-frac", type=float, default=0.10)
    args = ap.parse_args(argv)

    rows, skipped_ok = load_manifest(args.manifest)
    recordings, order_stats = build_recordings(rows)
    groups = load_groups(args.groups, recordings)
    status_map, status_stats = load_label_report(args.label_check, recordings)
    seq_split = assign_splits(recordings, groups, args.seed,
                              args.test_frac, args.val_frac)
    pairs = build_pairs(recordings, seq_split, status_map)

    split_doc = build_split_doc(recordings, seq_split, args.seed)
    for out in (args.out_split, args.out_pairs, args.out_report):
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    write_split_doc(split_doc, args.out_split)
    write_pairs(pairs, args.out_pairs)
    summary = count_summary(recordings, seq_split, pairs)
    write_report(args.out_report, args, rows, skipped_ok, recordings, order_stats,
                 groups, status_stats, seq_split, pairs, summary)

    n_identity = sum(1 for p in pairs if p["identity"])
    print(f"splits: {len(recordings)} recordings -> "
          f"{sum(1 for v in seq_split.values() if v == 'train')} train, "
          f"{sum(1 for v in seq_split.values() if v == 'val')} val, "
          f"{sum(1 for v in seq_split.values() if v == 'test')} test")
    print(f"pairs: {len(pairs)} ({n_identity} identity, 0 synthetic — "
          f"singletons stay single-frame)")
    print(f"wrote {args.out_split}, {args.out_pairs}, {args.out_report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
