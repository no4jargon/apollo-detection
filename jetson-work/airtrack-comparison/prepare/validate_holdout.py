"""Validate all five FP32 ONNX paths on the same small independent image fixture."""
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import ctypes
import cv2
from scenarios import ALIGN, ASSETS, HALF, CASES
from reference import align_images,evaluate_pair,load,iou

def main():
    folder=ASSETS/'holdout'
    manifest=(folder/'manifest.json').read_bytes()
    data=json.loads(manifest)
    motion=load(ALIGN)
    pairs=[]
    with tempfile.TemporaryDirectory() as d:
        so=Path(d)/'motion.so'
        subprocess.run(['c++','-std=c++17','-O2','-fPIC','-shared',str(Path(__file__).with_name('reference_motion.cpp')),'-o',str(so)],check=True)
        lib=ctypes.CDLL(str(so))
        for row in data['pairs']:
            frames=[cv2.imread(str(folder/row[key]),0) for key in ('previous','current')]
            pairs.append(align_images(lib,*frames,motion))
    del motion
    gc.collect()
    for name,(_,ps,cs) in CASES.items():
        primary=load(ps)
        crop=load(cs) if cs else None
        stats=dict(pairs=len(pairs),reference_objects=0,matched=0,misses=0,false_positives=0)
        observations=[]
        for row,(pair,affine) in zip(data['pairs'],pairs,strict=True):
            result=evaluate_pair(pair,affine,primary,crop,ps==HALF)
            truth=[ob['bbox_xyxy'] for ob in row['objects']]
            remaining=set(range(len(truth)))
            predictions=result['detections']
            for det in sorted(predictions,key=lambda x:-x['score']):
                if not remaining: break
                overlap,idx=max((iou(truth[j],det['bbox_xyxy']),j) for j in remaining)
                if overlap>=.5:
                    remaining.remove(idx)
            matched=len(truth)-len(remaining)
            stats['reference_objects']+=len(truth)
            stats['matched']+=matched
            stats['misses']+=len(remaining)
            stats['false_positives']+=len(predictions)-matched
            observations.append(dict(pair=row['id'],**result))
        details=dict(runtime='Local FP32 ONNX Runtime; speed measured only on target',sha256_manifest=hashlib.sha256(manifest).hexdigest(),scenario=name,counts=stats,observations=observations)
        (ASSETS/(name+'-cpu-heldout.json')).write_text(json.dumps(details,allow_nan=False,indent=2)+'\n')
        print(name,stats,flush=True)
        del primary,crop
        gc.collect()

if __name__=='__main__':
    main()
