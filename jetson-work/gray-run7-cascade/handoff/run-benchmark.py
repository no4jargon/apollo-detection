#!/usr/bin/env python3
"""Build and benchmark the standalone grayscale Run 7 cascade on the connected Jetson."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time

from board_evidence import device_info, snapshot, Tegrastats
from crop_mode import scenario_for_mode
from format_report import render
from measurements import smoke_check, score_frames, validate

ROOT = Path(__file__).resolve().parent


def now():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def dump(path, value):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def execute(cmd, log_file, env):
    """Retain complete process output; print only progress, build boundaries and periodic heartbeats."""
    started = last_report = last_line = time.monotonic()
    with log_file.open("w", buffering=1) as log:
        log.write(shlex.join(map(str,cmd))+"\n")
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            with log_file.open(errors="replace") as reader:
                pending = ""
                while True:
                    rc = proc.poll()
                    new = reader.read()
                    if new:
                        last_line = time.monotonic()
                        chunks = (pending+new).split("\n")
                        pending = chunks.pop()
                        for line in chunks:
                            if line.lower().startswith(("warmup ", "measured ", "progress ", "building ", "reusing ", "[build]", "engine ")):
                                print(line, flush=True)
                    if rc is not None:
                        break
                    if time.monotonic()-last_report >= 15:
                        print(f"{log_file.stem}: elapsed {time.monotonic()-started:.0f}s; "
                              f"last output {time.monotonic()-last_line:.0f}s ago; {log_file}",flush=True)
                        last_report = time.monotonic()
                    time.sleep(.25)
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=4)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    if proc.poll() is None:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
    if rc:
        tail="\n".join(log_file.read_text(errors="replace").splitlines()[-6:])
        raise RuntimeError(f"{log_file.name} exited {rc}. Last lines:\n{tail}")


def engine_evidence(out, engines, models):
    dest=out/"engine-evidence"
    dest.mkdir(exist_ok=True)
    sizes={}
    for m in models:
        stem=m["stem"]
        plan=engines/(stem+".engine")
        if plan.is_file():
            sizes[stem]=plan.stat().st_size
        for suffix in (".build.log",".build.json",".key"):
            p=engines/(stem+suffix)
            if p.is_file():
                shutil.copyfile(p,dest/p.name)
    dump(dest/"plan-sizes.json",sizes)
    for filename in ("build-environment.txt","build-summary.json"):
        p=engines/filename
        if p.is_file():
            shutil.copyfile(p,dest/p.name)


def bundle(out):
    dest=out.with_name(out.name+".tar.gz")
    temp=dest.with_name(dest.name+".tmp")
    with tarfile.open(temp,"w:gz",compresslevel=4) as tar:
        tar.add(out,arcname=out.name)
    temp.replace(dest)
    print(f"Report: {out/'gray_run7_benchmark.txt'}\nReturn archive: {dest}", flush=True)


def mark(out,status,stage):
    status["stage"]=stage
    status["updated"]=now()
    dump(out/"status.json",status)
    print(f"[{status['updated']}] {stage}",flush=True)


def run(args, scenario, out):
    status={"started":now(),"status":"in progress","errors":[],"stage":"startup"}
    env=dict(os.environ,ENGINE_DIR=str(args.engines))
    audited={}
    meter=None
    def phase(name):
        mark(out,status,name)
        render(out,scenario)
    def native(name, images, slots, warmup, repeat):
        cmd=[args.runner, images[0]]
        for image in images[1:]:
            cmd.extend(["--image", image])
        cmd.extend(["--engines",args.engines,"--slots",str(slots),"--warmup",str(warmup),
                    "--repeat",str(repeat),"--threshold",str(scenario["confidence"]),
                    "--nms",str(scenario["nms_iou"]),"--out",out/(name+".json")])
        execute(cmd,out/(name+".log"),env)
        raw=json.loads((out/(name+".json")).read_text())
        audited[name]=validate(raw,images,slots,warmup,repeat,scenario)
        dump(out/"audited.json",audited)
        return raw
    try:
        dump(out/"scenario.json",scenario)
        phase("Capturing device state and checking package integrity")
        dump(out/"device.json",device_info())
        dump(out/"counters-prebuild.json",snapshot())
        # The agent may call this report directly; enforce the full package checksum if provided.
        integrity=ROOT/"SHA256SUMS"
        if integrity.is_file():
            execute(["sha256sum","--check","--quiet",integrity],out/"integrity.log",env)
        manifest_path=ROOT/"fixtures/manifest.json"
        shutil.copyfile(manifest_path,out/"fixtures.json")
        manifest=json.loads(manifest_path.read_text())
        entries=manifest["frames"]
        images=[(manifest_path.parent/f["image"]).resolve(strict=True) for f in entries]
        if len(set(images)) < 2:
            raise ValueError("The two-frame slot check needs at least two distinct fixture images")
        smoke_index=manifest.get("smoke_index",0)
        other=next(i for i,image in enumerate(images) if image!=images[smoke_index])
        phase("Building native runner and target TensorRT engines")
        try:
            execute([ROOT/"build.sh"],out/"build.log",env)
        finally:
            engine_evidence(out,args.engines,scenario["models"])
        phase("Checking on-device peak, crop geometry and class-aware suppression")
        try:
            execute([args.runner.with_name("gray_geometry_test")],out/"geometry.log",env)
        except (OSError,RuntimeError) as exc:
            dump(out/"geometry.json",{"pass":False,"error":str(exc)})
            raise
        dump(out/"geometry.json",{"pass":True})
        idle=Tegrastats(out/"idle-tegrastats.log")
        idle.start()
        try:
            time.sleep(1.25)
        finally:
            idle.stop()
        mix=[smoke_index,other,other,smoke_index]
        phase("Checking slot reuse and matching CPU reference outputs")
        serial=native("smoke-serial",[images[i] for i in mix],1,4,2)
        overlap=native("smoke-overlap",[images[i] for i in mix],2,4,2)
        reference_field="reference" if scenario["crop_mode"]=="fit" else "reference_small"
        smoke=smoke_check(serial,overlap,[entries[i][reference_field] for i in mix],
                          threshold=scenario["confidence"])
        dump(out/"smoke.json",smoke)
        if not smoke["pass"]:
            status["errors"].append("Smoke parity failed; see smoke.json. Timing is diagnostic.")
        dump(out/"counters-before.json",snapshot())
        meter=Tegrastats(out/"tegrastats.log")
        meter.start()
        try:
            for slots in (1,2,3):
                phase(f"Measuring {slots} slot(s); 10 warmup + 100 measured frames")
                try:
                    native(f"slots-{slots}",[images[smoke_index]],slots,10,100)
                except (OSError,KeyError,ValueError,TypeError,RuntimeError) as exc:
                    status["errors"].append(str(exc))
                    print(exc, file=sys.stderr, flush=True)
        finally:
            meter.stop()
            meter=None
            dump(out/"counters-after.json",snapshot())
        phase("Evaluating labeled fixture frames outside the latency sweep")
        selected=[i for i,entry in enumerate(entries) if entry.get("split")=="test"]
        if not selected:
            raise ValueError("No held-out test frames in fixture manifest")
        quality=native("quality-native",[images[i] for i in selected],1,0,1)
        results=score_frames(quality["frames"],[entries[i] for i in selected])
        dump(out/"quality.json",results)
        status["status"]="incomplete" if status["errors"] else "complete"
    except KeyboardInterrupt:
        status["errors"].append("Interrupted by operator or termination signal; retained partial evidence.")
        status["status"]="interrupted"
    except Exception as exc:
        status["errors"].append(f"{type(exc).__name__}: {exc}")
        status["status"]="incomplete"
    finally:
        if meter is not None:
            meter.stop()
        if status["status"]=="complete":
            mark(out,status,"Finished and verified")
        else:
            mark(out,status,status["stage"]+" — incomplete")
        render(out,scenario)
        bundle(out)
    return 0 if status["status"]=="complete" else 1


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results",type=Path,default=ROOT/"results",help="parent directory for unique run directories")
    cli.add_argument("--recover",type=Path,help="archive partial evidence after an interruption or board reset")
    cli.add_argument("--runner",type=Path,default=ROOT/"build/gray_frame")
    cli.add_argument("--engines",type=Path,default=Path(os.environ.get("ENGINE_DIR",ROOT/"engines")))
    args=cli.parse_args()
    scenario=scenario_for_mode(ROOT)
    if args.recover:
        out=args.recover.resolve(strict=True)
        status=json.loads((out/"status.json").read_text())
        saved=json.loads((out/"scenario.json").read_text()) if (out/"scenario.json").is_file() else None
        if saved and saved["id"] != scenario["id"]:
            cli.error("Recovery directory belongs to a different package")
        scenario=saved or scenario
        if status.get("status")=="in progress":
            status["status"]="interrupted"
            status["errors"].append("Recovered incomplete run from persistent disk.")
            mark(out,status,status["stage"]+" — recovered")
            if status["stage"].startswith("Building native"):
                engine_evidence(out,args.engines.resolve(),scenario["models"])
        render(out,scenario)
        bundle(out)
        return 0 if status["status"]=="complete" else 1
    args.runner=args.runner.resolve()
    args.engines=args.engines.resolve()
    args.results.mkdir(parents=True,exist_ok=True)
    out=Path(tempfile.mkdtemp(prefix=scenario["id"]+"-"+scenario["crop_mode"]+"-"+datetime.now().strftime("%Y%m%d-%H%M%S-"),
                              dir=args.results.resolve()))
    def interrupted(signum,frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupted)
    print(f"Live results: {out}",flush=True)
    return run(args,scenario,out)


if __name__=="__main__":
    raise SystemExit(main())
