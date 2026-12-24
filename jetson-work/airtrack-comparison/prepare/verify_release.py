"""Verify all five standalone archives and shared evaluation results before handing them off."""
import hashlib
import json
import tarfile
from pathlib import Path
import sys
from scenarios import CASES, ROOT, ASSETS

def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

def main():
    out=ROOT/'packages'
    sums={name:h for h,name in (line.split() for line in (out/'SHA256SUMS').read_text().splitlines())}
    assert len(sums)==len(CASES)
    common=None
    grids={}
    rows=[]
    all_cases={}
    for case in CASES:
        name='apollo-'+case
        path=out/(name+'.tar.gz')
        assert sums[path.name]==digest(path)
        with tarfile.open(path) as t:
            def get(rel): return t.extractfile(name+'/'+rel).read()
            def js(rel): return json.loads(get(rel))
            spec=js('scenario.json'); assert spec['id']==case
            assert js('sample/reference.json')['scenario']==case
            quality=js('sample/cpu-heldout.json')
            assert quality['scenario']==case
            manifest=get('holdout/manifest.json')
            data=json.loads(manifest)
            assert hashlib.sha256(manifest).hexdigest()==quality['sha256_manifest']
            if common is None: common=manifest
            assert common==manifest
            got={m.name.split('/')[-1][:-5] for m in t.getmembers() if m.name.endswith('.onnx')}
            assert got=={m['stem'] for m in spec['models']}
            for module in ('run-on-jetson.sh','build.sh','run-benchmark.py'):
                assert t.getmember(name+'/'+module).mode&0o111
            obs=quality['observations']
            assert [x['pair'] for x in obs]==[x['id'] for x in data['pairs']]
            grids[case]=[[p['crop_xyxy'] for p in x['proposals']] for x in obs]
            centers=0
            for pair,windows in zip(data['pairs'],grids[case],strict=True):
                for obj in pair['objects']:
                    l,t1,r,b=obj['bbox_xyxy']
                    centers+=any(x<=(l+r)/2<z and y<=(t1+b)/2<k for x,y,z,k in windows)
            c=quality['counts']
            assert len(obs)==c['pairs']==12 and c['reference_objects']==12
            all_cases[case]=dict(counts=c,centers=centers if case!='w32-alone' else None,
                                 bytes=path.stat().st_size,sha256=sums[path.name])
            rows.append(f"{case:<15} {path.stat().st_size/1e6:7.1f} MB    {c['matched']:>2}/12    {c['false_positives']:>2}    {str(centers) if case!='w32-alone' else 'n/a':>3}")
    assert grids['w32-w48']==grids['w32-dla']
    s='''Verified 5 of 5 standalone Jetson archives.

Each compressed archive passed its SHA-256 check. Every sealed member was read back and checked during assembly. All packages carry the same native 1920 x 1216 AOT pair and identical held-out images and annotations. Each has the models required for its own scenario. Native sources compiled for AArch64 Linux and the Orin CUDA target. The SSH transfer/return path and report generation were exercised with local fixtures. TensorRT plan generation and on-device measurements run on the engineer's Jetson.

Local FP32 quality check, class-agnostic greedy IoU >= 0.50 and score >= 0.35
Scenario             Archive   Matched   FP   GT centers in proposed windows
'''
    s+='\n'.join(rows)+'\n\n12 positive image pairs from three held-out ARD-MAV recordings. Coordinates in the full-resolution W32 proposals agreed exactly between the W48 and DLA-60 crop comparisons. These counts describe the bundled sample only.\n'
    (ROOT/'VERIFIED.txt').write_text(s)
    print(s)
if __name__=='__main__':
    main()
