"""Render the benchmark and labeled-fixture sections from archived measurements."""
import json
import re

from board_evidence import read_file, telemetry
from measurements import STAGES


def load(path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def fmt(x, digits=3):
    return "unavailable" if x is None else f"{x:.{digits}f}"


def one_line(s):
    return " / ".join(str(s or "unavailable").splitlines())


def cmd_text(device, key):
    item = device.get("commands",{}).get(key,{})
    return one_line(item.get("stdout") if item.get("rc") == 0 else None)


def build_stats(run, model):
    stem = model["stem"]
    root = run/"engine-evidence"
    log = read_file(root/(stem+".build.log")) or ""
    info = load(root/(stem+".build.json"),{})
    def memory(usage):
        m = re.findall(r"Total " + usage + r" Memory:\s*([\d.,]+)\s*(bytes|[KMG]i?B)",log,re.I)
        if not m:
            return None
        number,unit=m[-1]
        return float(number.replace(",",""))*{"bytes":1,"kb":1000,"kib":1024,"mb":1e6,
                "mib":2**20,"gb":1e9,"gib":2**30}[unit.lower()]/2**20
    deser = re.findall(r"(?:Engine deserialized in|deserialization(?: time)?\s*[:=])\s*([\d.]+)\s*(ms|s(?:ec)?)",log,re.I)
    deser_s = float(deser[-1][0])/(1000 if deser[-1][1].lower()=="ms" else 1) if deser else None
    native_log=read_file(run/"smoke-serial.log") or read_file(run/"slots-1.log") or ""
    native_deser=re.findall(r"engine "+re.escape(stem)+r" deserialization_s=([\d.eE+\-]+)",native_log)
    if native_deser:
        deser_s=float(native_deser[0])
    sizes=load(root/"plan-sizes.json",{})
    size=info.get("size_bytes") or sizes.get(stem)
    if not size:
        loaded = re.findall(r"Loaded engine size:\s*([\d.]+)\s*(MiB|MB|bytes)",log,re.I)
        if loaded:
            val,unit=loaded[-1]
            size=float(val)*{"mib":2**20,"mb":1e6,"bytes":1}[unit.lower()]
    state = info.get("status", "unavailable")
    if state in ("building", "failed"):
        size = None
    return [stem,model.get("shape","unavailable"),info.get("config",model.get("config","unavailable")),state,
            fmt(info.get("wall_seconds"),1),fmt(size/2**20 if size else None,2),fmt(memory("Activation"),2),
            fmt(memory("Weights?"),2),fmt(deser_s,3)]


def render(run, scenario):
    status=load(run/"status.json",{})
    device=load(run/"device.json",{})
    smoke=load(run/"smoke.json",{})
    audited=load(run/"audited.json",{})
    runs={}
    for slot in (1,2,3):
        rec=load(run/f"slots-{slot}.json")
        if rec and f"slots-{slot}" in audited:
            runs[slot]=rec
    fastest=max(runs,key=lambda slot:runs[slot]["completed_frames_per_second"]) if runs else None
    lines=[]
    def section(title):
        lines.extend(["","-"*90,title,"-"*90])
    board=device.get("board") or "board unavailable"
    idle=telemetry(run/"idle-tegrastats.log")["metrics"].get("GPU load (%)")
    lines.extend(["="*90,"APOLLO GRAYSCALE CASCADE TENSORRT BENCHMARK — "+scenario["title"],"="*90,
                  "Status         : "+status.get("status","unknown")+" — "+status.get("stage","unknown"),
                  "Run date       : "+status.get("started","unavailable"),
                  "Package        : "+scenario["id"]+" (native C++/CUDA runner)",
                  f"Board / host   : {board} / {device.get('host','unavailable')}",
                  f"Serial / arch  : {device.get('serial') or 'unavailable'} / {device.get('machine','unavailable')}",
                  f"OS / L4T       : {one_line(device.get('platform'))} / {one_line(device.get('l4t'))}",
                  "CUDA / TRT     : "+cmd_text(device,"versions"),
                  "CUDA compiler  : "+cmd_text(device,"cuda"),
                  f"GPU SM count   : {device.get('gpu',{}).get('multiprocessors','unavailable')}",
                  "Power mode     : "+cmd_text(device,"nvpmodel"),
                  "Clocks         : "+cmd_text(device,"clocks"),
                  "Idle GPU load  : "+fmt(idle[1] if idle else None,1)+"% (500ms samples before smoke). See idle-tegrastats.log and GPU client probe in device.json.",
                  "Input          : One predecoded 1920 x 1216 grayscale frame; 768 x 480 heatmap input.",
                  f"Crop inference : {scenario['crop_mode']} mode, 324 x 324 native windows -> {scenario['crop_input_wh']}, fixed batch of 3.",
                  f"Postprocessing : confidence {scenario['confidence']}, class-aware NMS IoU {scenario['nms_iou']}.",
                  "Workload       : 10 warmup frames + 100 measured frames per slot setting (1, 2, 3)."])
    for error in status.get("errors",[]):
        lines.append("Run issue      : "+str(error))
    section("1. END-TO-END THROUGHPUT & LATENCY (PRE-DECODED FRAMES)")
    lines.append("Slots | Frames/s | Host p50/p95/p99 (ms) | GPU p50/p95/p99 (ms) | Wall (100 frames, s)")
    for slot,r in runs.items():
        def qs(name):
            return " / ".join(fmt(r["timing_ms"][name][q],2) for q in ("p50","p95","p99"))
        lines.append(f"{slot}{'*' if slot==fastest else ' '} | {r['completed_frames_per_second']:.3f} | "
                     f"{qs('host_submit_to_result')} | {qs('device_elapsed')} | {r['measured_wall_ms']/1000:.3f}")
    if runs:
        lines.append("Startup outside measurement (ms per slot configuration): "+
                     ", ".join(f"{s} slot: decode {r['decode_images_ms']:.1f}, pipeline init {r['initialize_ms']:.1f}"
                               for s,r in runs.items()))
    else:
        lines.append("No audited speed run available.")
    section("2. PER-STAGE GPU TIMING BREAKDOWN (MILLISECONDS)")
    order=STAGES
    def quant(slot,key,q="p50"):
        return runs.get(slot,{}).get("timing_ms",{}).get(key,{}).get(q)
    active=[k for k in order if any(k in r["timing_ms"] for r in runs.values())]
    lines.append("Stage | slot 1 p50 (% GPU elapsed) | slot 1 p95 | slot 1 p99 | slot 2 p50 | slot 3 p50")
    for key in active+["device_elapsed","host_submit_to_result"]:
        v,whole=quant(1,key),quant(1,"device_elapsed")
        share=f" ({100*v/whole:.2f}%)" if key in active and v is not None and whole else ""
        lines.append(f"{key} | {fmt(v)}{share} | {fmt(quant(1,key,'p95'))} | {fmt(quant(1,key,'p99'))} | "
                     f"{fmt(quant(2,key))} | {fmt(quant(3,key))}")
    if runs:
        lines.append("Sum of stage medians (ms): "+", ".join(f"{s} slot = {sum(quant(s,k) for k in active):.3f}" for s in runs))
    lines.append("GPU stage intervals include their CUDA work. Stage medians need not add to the end-to-end median.")
    section("3. TENSORRT ENGINE BUILD SUMMARY (FP16 ENABLED)")
    lines.append("Model | Shape (input -> output) | build settings | build status | build s | plan MiB | activation MiB | weights MiB | deserialize s")
    for model in scenario.get("models",[]):
        lines.append(" | ".join(map(str,build_stats(run,model))))
    lines.append("Engine commands, build/cache evidence and TensorRT warnings are archived in engine-evidence/ and build.log. Build seconds refer to original plan creation on a cache hit. Native deserialization is timed separately during serial smoke. ")
    section("4. HARDWARE TELEMETRY AND KERNEL COUNTERS")
    tlm=telemetry(run/"tegrastats.log")
    lines.append(f"tegrastats: 500 ms interval; {tlm['samples']} parsed samples across all three sweeps, including startup and warmup.")
    lines.append("Metric | min | median | mean | max | samples")
    for key,(lo,med,avg,hi,n) in tlm["metrics"].items():
        lines.append(f"{key} | {lo:.2f} | {med:.2f} | {avg:.2f} | {hi:.2f} | {n}")
    if not tlm["samples"]:
        lines.append("Hardware telemetry unavailable. See tegrastats.log.")
    before,after=(load(run/f"counters-{n}.json",{}) for n in ("before","after"))
    sameboot=bool(before.get("boot_id")) and before.get("boot_id")==after.get("boot_id")
    lines.append(f"Kernel counters (before -> after speed sweeps); boot ID consistency: {'same boot' if sameboot else 'different or unavailable'}.")
    for key in ("GPU faults","CPU watchdog","reset"):
        def matches(snap):
            return str(len(snap["kernel_matches"][key])) if snap.get("kernel_log_readable") else "unavailable"
        lines.append(f"{key} kernel log matches: {matches(before)} -> {matches(after)}")
    paths=sorted(set(before.get("oc_counters",{})) | set(after.get("oc_counters",{})))
    for path in paths:
        lines.append(f"{path}: {before.get('oc_counters',{}).get(path,'unavailable')} -> {after.get('oc_counters',{}).get(path,'unavailable')}")
    if not paths:
        lines.append("OC sysfs counters unavailable.")
    section("5. CORRECTNESS AND RAW-LOG CONSERVATION CHECK")
    kernel_check=load(run/"geometry.json",{})
    result="PASS" if kernel_check.get("pass") else ("FAIL" if "pass" in kernel_check else "unavailable")
    lines.append(f"On-device CUDA geometry test: {result}. Diagnostic output in geometry.log.")
    lines.append("Smoke test: "+("PASS" if smoke["pass"] else "FAIL") if "pass" in smoke else "Smoke test: incomplete")
    if smoke:
        cpu=smoke["first_reference"]
        board_out=smoke["first_observation"]
        lines.append("Two distinct frames in A, B, B, A order through one-slot and two-slot runs.")
        lines.append(f"First frame CPU / device proposal count = {len(cpu['proposals'])} / {len(board_out['proposals'])}.")
        lines.append(f"First frame CPU / device surviving box count = {len(cpu['detections'])} / {len(board_out['detections'])}.")
        lines.append("Full native-coordinate peaks, crops and boxes are in smoke.json, smoke-serial.json and smoke-overlap.json.")
        lines.append(f"CPU/FP16 parity observations = {len(smoke['cpu_fp16_differences'])}. See smoke.json for borderline differences.")
        lines.extend(smoke["issues"])
    lines.append("FPS conservation: absolute difference from 100 / measured wall seconds per slot: "+
                 ", ".join(f"{s} = {audited[f'slots-{s}']:.3g}" for s in runs) if runs else "FPS conservation: unavailable")
    if runs:
        audited_raw=all(r.get("samples_ms") for r in runs.values())
        lines.append("Raw samples available and displayed stage percentiles recomputed: "+str(audited_raw))
    section("6. TAKEAWAY FOR LIVE VIDEO STREAMING")
    if fastest:
        if not smoke.get("pass"):
            lines.append("Timing is diagnostic because correctness checks failed or are incomplete.")
        winner=runs[fastest]
        lines.append(f"Highest observed completed-frame rate: {winner['completed_frames_per_second']:.2f}/s at {fastest} slot(s), "
                     f"host p50 {quant(fastest,'host_submit_to_result'):.2f} ms and p95 {quant(fastest,'host_submit_to_result','p95'):.2f} ms.")
        costly=sorted(active,key=lambda k:quant(1 if 1 in runs else fastest,k),reverse=True)
        lines.append("Longest median stages: "+", ".join(f"{k} ({quant(1 if 1 in runs else fastest,k):.2f} ms)" for k in costly[:2])+".")
        lines.append("Reference 30 FPS compute budget = 33.33 ms/frame; camera capture and decode are outside this sweep. One decoded frame is repeated for throughput. Section 7 uses distinct held-out frames.")
    else:
        lines.append("No validated throughput result available.")
    section("7. HELD-OUT FRAME DETECTIONS AT THE FIXED THRESHOLD")
    quality=load(run/"quality.json",{})
    if "counts" in quality:
        counts=quality["counts"]
        for key,value in counts.items():
            lines.append(f"{key}: {value}")
        if counts["reference_objects"]:
            lines.append("Recall: "+fmt(counts["matched"]/counts["reference_objects"],4))
        if counts["detections"]:
            lines.append("Precision: "+fmt(counts["matched"]/counts["detections"],4))
        lines.append("Class | Ground truth | Matches | False positives | Missed")
        for index,name in (("0","bird"),("1","nonbird")):
            c=quality["by_class"][index]
            lines.append(f"{name} | {c['ground_truth']} | {c['matched']} | {c['false_positives']} | {c['misses']}")
        lines.append("Each label can match one same-class prediction at IoU >= 0.50. Proposal coverage counts GT centers within at least one native crop.")
        lines.append("fixtures.json and quality.json contain fixture identities, native labels, proposals, scores, boxes and match assignments.")
    else:
        lines.append("Held-out check unavailable or incomplete. See status.json.")
    lines.append("Return the sibling .tar.gz for the raw output, report and board evidence.")
    lines.append("="*90)
    path=run/"gray_run7_benchmark.txt"
    tmp=path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines)+"\n")
    tmp.replace(path)
    return path
