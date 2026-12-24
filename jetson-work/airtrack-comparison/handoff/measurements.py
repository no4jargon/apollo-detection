"""Validate native timings, device output geometry and CPU FP32 replay references."""
import math


def require(ok, why):
    if not ok:
        raise ValueError(why)


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def iou(a, b):
    area = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - area
    return area / union if union > 0 else 0.0


def affine_distance(a, b):
    return max(math.hypot(*[(ar[0]-br[0])*x + (ar[1]-br[1])*y + (ar[2]-br[2])
                            for ar, br in zip(a, b)]) for x, y in ((0,0),(1919,0),(0,1215),(1919,1215)))


def check_geometry(obs, direct):
    proposals = obs["proposals"]
    require((not proposals if direct else len(proposals) <= 3), "Incorrect proposal count")
    seen = set()
    for p in proposals:
        x, y = p["peak_xy"]
        l, t, r, b = p["crop_xyxy"]
        require(0 <= l <= x < r <= 1920 and 0 <= t <= y < b <= 1216 and r-l == b-t == 512,
                f"Invalid native crop coordinates: {p}")
        require(0 <= p["score"] <= 1, "Invalid proposal score")
        seen.add((l, t, r, b))
    require(len(seen) == len(proposals), "Duplicate native crops")
    affine = obs["current_to_previous_affine"]
    require(len(affine) == 2 and all(len(row) == 3 and all(map(finite, row)) for row in affine),
            "Invalid affine")
    for d in obs["detections"]:
        l, t, r, b = d["bbox_xyxy"]
        rank = d.get("crop_rank")
        require(0 <= l < r <= 1920 and 0 <= t < b <= 1216 and 0 <= d["score"] <= 1,
                f"Invalid detection: {d}")
        require(rank in (None, 0) if direct else isinstance(rank, int) and 1 <= rank <= len(proposals),
                "Invalid detection source")


def percentile(values, fraction):
    ordered = sorted(values)
    pos = fraction * (len(ordered)-1)
    n = int(pos)
    return ordered[n] + (ordered[min(n+1,len(ordered)-1)]-ordered[n])*(pos-n)


def validate(raw, scenario, pairs, slots, warmup, repeat):
    require(raw["scenario"] == scenario, "Unexpected compiled scenario")
    require(raw["input_wh"] == [1920,1216] and raw["roi_xyxy"] == [96,486,1824,1216], "Unexpected frame geometry")
    expected_size = [960,608] if scenario == "w32-half-w48" else [1920,1216]
    require(raw["primary_input_wh"] == expected_size, "Unexpected native primary detector input dimensions")
    require(abs(raw["threshold"]-.35) < 1e-6, "Unexpected confidence threshold")
    require(raw["slots"] == slots and raw["warmup_pairs"] == warmup and raw["measured_pairs"] == len(pairs)*repeat,
            "Incorrect workload")
    require(len(raw["pairs"]) == len(pairs), "Incomplete observations")
    for obs, pair in zip(raw["pairs"], pairs):
        require([obs["previous"],obs["current"]] == list(map(str,pair)), "Unexpected logical pair order")
        check_geometry(obs, scenario == "w32-alone")
    expected = {"upload","alignment_and_warp","decode_nms","download","device_elapsed","host_submit_to_result"}
    if scenario == "w32-alone":
        expected.add("full_frame_detector")
    else:
        expected.update(["gernet_heatmap" if scenario == "gernet-w48" else "w32_heatmap",
                         "dla_batch" if scenario == "w32-dla" else "w48_batch","peaks_and_crops"])
        if scenario == "w32-half-w48":
            expected.add("area_resize")
    require(set(raw["timing_ms"]) == expected, f"Unexpected timing stage names: {list(raw['timing_ms'])}")
    rate, wall = raw["completed_pairs_per_second"], raw["measured_wall_ms"]
    require(finite(rate) and rate > 0 and finite(wall) and wall > 0, "Invalid wall clock or throughput")
    rate_error = abs(rate - 1000*raw["measured_pairs"]/wall)
    require(rate_error <= max(1e-7,rate*1e-7), "Measured throughput differs from pair count / wall time")
    raw_samples = raw.get("samples_ms")
    if raw_samples is not None:
        require(set(raw_samples) == expected, "Missing raw stage samples")
    for key, qs in raw["timing_ms"].items():
        require(all(finite(qs[q]) and qs[q] >= 0 for q in ("p50","p95","p99")) and
                qs["p50"] <= qs["p95"] <= qs["p99"], f"Invalid latency percentiles: {key}")
        if raw_samples is not None:
            values = raw_samples[key]
            require(len(values) == raw["measured_pairs"] and all(finite(v) and v >= 0 for v in values),
                    f"Invalid raw sample series: {key}")
            for q in (50,95,99):
                require(math.isclose(qs[f"p{q}"], percentile(values,q/100), rel_tol=1e-6, abs_tol=1e-5),
                        f"Incorrect p{q} in {key}")
    return rate_error


def compare(first, second, label, cpu=False):
    failures = []
    err = affine_distance(first["current_to_previous_affine"], second["current_to_previous_affine"])
    if err > (5 if cpu else 3):
        failures.append(f"{label}: maximum affine corner difference {err:.2f}px")
    for left,right in ((first,second),(second,first)):
        for p in left["proposals"]:
            if p["score"] < .4:
                continue
            if not any(math.dist(p["peak_xy"],q["peak_xy"]) <= 32 and abs(p["score"]-q["score"]) <= .15
                       for q in right["proposals"]):
                failures.append(f"{label}: no matching proposal near {p['peak_xy']} at score {p['score']:.3f}")
        for d in left["detections"]:
            if d["score"] < .50:
                continue
            if not any(iou(d["bbox_xyxy"],other["bbox_xyxy"]) >= .60 and abs(d["score"]-other["score"]) <= .15
                       for other in right["detections"]):
                failures.append(f"{label}: no matching box for {d['bbox_xyxy']} at score {d['score']:.3f}")
    return failures


def smoke_check(serial, parallel, reference, gt):
    seqs = (serial["pairs"],parallel["pairs"])
    checks = []
    exact = True
    for ix, name in enumerate(("forward","reverse","reverse","forward")):
        for obs, title in ((seqs[0][ix],"one slot"),(seqs[1][ix],"two slots")):
            checks.extend(compare(reference[name],obs,f"CPU {name} vs {title}",cpu=True))
        a,b = seqs[0][ix],seqs[1][ix]
        checks.extend(compare(a,b,f"slots 1 vs 2, pair {ix}"))
        exact = exact and all(a[k] == b[k] for k in ("proposals","detections","current_to_previous_affine"))
    for seq in seqs:
        if affine_distance(seq[0]["current_to_previous_affine"], seq[1]["current_to_previous_affine"]) <= 2:
            checks.append("Forward/reverse input order did not change fitted motion")
        checks.extend(compare(seq[0],seq[3],"repeated forward"))
        checks.extend(compare(seq[1],seq[2],"repeated reverse"))
    fwd,rev = seqs[0][:2]
    cpu = reference["forward"]
    def closest(candidates, box):
        return max(candidates, key=lambda d:iou(d["bbox_xyxy"],box), default=None)
    obj = closest(fwd["detections"],gt)
    ref = closest(cpu["detections"],gt)
    if ref and obj:
        parity = iou(ref["bbox_xyxy"],obj["bbox_xyxy"])
        delta = max(abs(a-b) for a,b in zip(ref["bbox_xyxy"],obj["bbox_xyxy"]))
    else:
        parity,delta = None,None
    return {"pass":not checks,"issues":list(dict.fromkeys(checks)),"slots_exact":exact,
            "device_box":obj,"gt_xyxy":gt,"ref_box":ref,"iou_gt":iou(obj["bbox_xyxy"],gt) if obj else None,
            "cpu_iou_gt":iou(ref["bbox_xyxy"],gt) if ref else None,"cpu_iou":parity,"cpu_max_delta":delta,
            "forward_affine":fwd["current_to_previous_affine"],"reverse_affine":rev["current_to_previous_affine"],
            "forward_proposals":fwd["proposals"],"forward_count":len(fwd["detections"])}
