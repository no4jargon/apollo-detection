"""Validate frame outputs and timings, compare slot parity, score held-out labels."""
import math
from pathlib import Path

STAGES = ("upload", "resize_gray", "heatmap", "peaks", "crop_batch", "box_inference", "map_nms", "download")
TIMING = (*STAGES, "device_elapsed", "host_submit_to_result")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def iou(a, b):
    shared = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - shared
    return shared / union if union > 0 else 0.0


def valid_rect(box):
    return len(box) == 4 and all(map(finite, box)) and 0 <= box[0] < box[2] <= 1920 and 0 <= box[1] < box[3] <= 1216


def geometry(frame):
    props = frame["proposals"]
    require(len(props) <= 3, "More than three heatmap proposals")
    for p in props:
        x, y = p["peak_xy"]
        l, t, r, b = p["crop_xyxy"]
        require(valid_rect((l,t,r,b)) and r-l == 324 and b-t == 324 and l <= x < r and t <= y < b, f"Invalid native crop or peak: {p}")
        require(finite(p["score"]) and 0 <= p["score"] <= 1, "Invalid heatmap score")
    for d in frame["detections"]:
        require(valid_rect(d["bbox_xyxy"]), "Invalid original-frame box")
        require(finite(d["score"]) and 0 <= d["score"] <= 1 and d["class_id"] in (0,1),
                "Invalid box score or class")


def percentile(values, q):
    ordered=sorted(values)
    pos=(len(ordered)-1)*q/100
    i=int(pos)
    return ordered[i]+(ordered[min(i+1,len(ordered)-1)]-ordered[i])*(pos-i)


def validate(raw, images, slots, warmup, repeat, scenario):
    n=len(images)*repeat
    require(raw["input_wh"] == [1920,1216] and raw["primary_input_wh"] == [768,480], "Unexpected input dimensions")
    require(raw["crop_mode"] == scenario["crop_mode"] and raw["crop_input_wh"] == scenario["crop_input_wh"],
            "Unexpected crop mode or engine dimensions")
    require(raw["slots"] == slots and raw["measured_frames"] == n and raw["warmup_frames"] == warmup,
            "Incorrect benchmark workload")
    require(len(raw["frames"]) == len(images), "Missing native observations")
    for frame, image in zip(raw["frames"], images):
        require(Path(frame["image"]).resolve() == Path(image).resolve(), "Unexpected frame order")
        geometry(frame)
    wall=raw["measured_wall_ms"]
    rate=raw["completed_frames_per_second"]
    require(finite(wall) and finite(rate) and wall>0 and rate>0, "Invalid throughput timing")
    delta=abs(rate - n*1000/wall)
    require(delta <= max(1e-7,rate*1e-7), "Frame count or throughput conservation failure")
    samples=raw["samples_ms"]
    require(set(samples)==set(raw["timing_ms"])==set(TIMING), "Incomplete stage timings")
    for k,values in samples.items():
        require(len(values)==n and all(finite(v) and v>=0 for v in values), f"Invalid raw timing for {k}")
        for q in (50,95,99):
            require(math.isclose(percentile(values,q),raw["timing_ms"][k][f"p{q}"],rel_tol=1e-6,abs_tol=1e-5),
                    f"Percentile mismatch in {k} p{q}")
    return delta


def same_observation(a,b):
    return all(a[k] == b[k] for k in ("proposals","detections"))


def compare(ref, device, threshold):
    """FP16 can reorder almost-tied low-score peaks or boxes around the decision threshold."""
    issues=[]
    diagnostics=[]
    for first, second in ((ref,device),(device,ref)):
        for p in first["proposals"]:
            nearby=[q for q in second["proposals"] if math.dist(p["peak_xy"],q["peak_xy"]) <= 32]
            if not any(abs(p["score"]-q["score"])<=.15 for q in nearby):
                diagnostics.append(f"peak {p['peak_xy']} score {p['score']:.3f}")
                if p["score"]>=.4:
                    issues.append("Strong heatmap peak differs: "+diagnostics[-1])
        for d in first["detections"]:
            other=[q for q in second["detections"] if q["class_id"]==d["class_id"] and
                   iou(d["bbox_xyxy"],q["bbox_xyxy"])>=.6 and abs(d["score"]-q["score"])<=.15]
            if not other:
                diagnostics.append(f"box {d['bbox_xyxy']} score {d['score']:.3f}")
                if d["score"]>=threshold+.05:
                    issues.append("Confident box differs: "+diagnostics[-1])
    return issues,diagnostics


def smoke_check(serial, parallel, refs, threshold):
    issues=[]; details=[]
    for i,(one,two,ref) in enumerate(zip(serial["frames"],parallel["frames"],refs)):
        geometry(ref)
        for actual, slot in ((one,1),(two,2)):
            if len(actual["proposals"]) != len(ref["proposals"]):
                issues.append(f"Frame {i}, slot {slot}: changed proposal count")
            errors,info=compare(ref,actual,threshold)
            issues.extend(f"Frame {i}, slot {slot}: {s}" for s in errors)
            details.extend(f"Frame {i}, slot {slot}: {s}" for s in info)
        if not same_observation(one,two):
            issues.append(f"Frame {i}: device output differs between 1 and 2 slots")
    for run in (serial, parallel):
        frames=run["frames"]
        if not same_observation(frames[0],frames[3]) or not same_observation(frames[1],frames[2]):
            issues.append("A repeated input produced different boxes or peaks")
    return {"pass":not issues,"issues":issues,"cpu_fp16_differences":details,"first_reference":refs[0],
            "first_observation":serial["frames"][0]}


def score_frames(frames, entries):
    """Native-coordinate class-aware one-to-one matching at IoU 0.50."""
    total=dict(frames=0, reference_objects=0, detections=0, matched=0, false_positives=0, misses=0,
               centers_in_proposals=0)
    rows=[]
    by_class={key:dict(ground_truth=0, matched=0, false_positives=0, misses=0) for key in (0,1)}
    for obs,entry in zip(frames,entries):
        gt=entry["gt"]
        left=set(range(len(gt)))
        proposals=[p["crop_xyxy"] for p in obs["proposals"]]
        ds=sorted(obs["detections"],key=lambda d:-d["score"])
        assigned=[]
        covered=0
        for obj in gt:
            l,t,r,b=obj["bbox_xyxy"]
            cx,cy=(l+r)/2,(t+b)/2
            covered+=any(x<=cx<u and y<=cy<v for x,y,u,v in proposals)
            by_class[obj["class_id"]]["ground_truth"]+=1
        for j,d in enumerate(ds):
            candidates=[(iou(d["bbox_xyxy"],gt[i]["bbox_xyxy"]),i) for i in left if gt[i]["class_id"]==d["class_id"]]
            best,index=max(candidates,default=(0,None))
            if best >= .5:
                assigned.append(dict(box=j,ground_truth=index,iou=best))
                left.remove(index)
                by_class[d["class_id"]]["matched"]+=1
            else:
                by_class[d["class_id"]]["false_positives"]+=1
        for i in left:
            by_class[gt[i]["class_id"]]["misses"]+=1
        total["frames"]+=1; total["reference_objects"]+=len(gt); total["detections"]+=len(ds)
        total["matched"]+=len(assigned); total["false_positives"]+=len(ds)-len(assigned)
        total["misses"]+=len(left); total["centers_in_proposals"]+=covered
        rows.append(dict(image=entry["image"],ground_truth=gt,proposals=obs["proposals"],detections=ds,
                         matches=assigned,centers_in_proposals=covered))
    return dict(counts=total,by_class=by_class,frames=rows,match_iou=.5)
