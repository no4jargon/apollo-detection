"""Assemble and verify self-contained archives. No Jetson plans or development-machine caches ship."""
import argparse
import gzip
import hashlib
import io
import json
import os
import tarfile
from pathlib import Path
from scenarios import ASSETS, BASE, CASES, ROOT, graph_path, specification

def encoded(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n').encode()

def digest(data):
    if isinstance(data,bytes):
        return hashlib.sha256(data).hexdigest()
    hasher=hashlib.sha256()
    with data.open('rb') as src:
        for chunk in iter(lambda:src.read(1024*1024),b''): hasher.update(chunk)
    return hasher.hexdigest()

def inventory(case):
    spec=specification(case)
    files={'scenario.json':encoded(spec)}
    def collect(folder, prefix):
        for path in sorted(folder.rglob('*')):
            if path.is_file() and not any(x.startswith('.') or x=='__pycache__' for x in path.relative_to(folder).parts):
                files[prefix+str(path.relative_to(folder))]=path
    collect(BASE/'src','src/')
    collect(BASE/'third_party','third_party/')
    collect(BASE/'licenses','licenses/')
    collect(ROOT/'runtime','')
    collect(ROOT/'handoff','')
    collect(ASSETS/'holdout','holdout/')
    for key in ['frame0.png','frame1.png']:
        files['sample/'+key]=BASE/'sample'/key
    gt=json.loads((BASE/'sample/sample-evaluation.json').read_text())
    gt.pop('cpu_reference_for_native_decoder',None)
    files['sample/sample-evaluation.json']=encoded(gt)
    files['sample/reference.json']=ASSETS/(case+'-reference.json')
    files['sample/cpu-heldout.json']=ASSETS/(case+'-cpu-heldout.json')
    graphs={}
    for m in spec['models']:
        p=graph_path(m['stem'])
        graphs[p.name]=p
        files['models/'+p.name]=p
        if p.with_suffix('.json').is_file():
            meta=json.loads(p.with_suffix('.json').read_text())
            if meta.get('sha256') and digest(p)!=meta['sha256']: raise RuntimeError(f'Stale {p.name}')
            files['models/'+m['stem']+'.json']=encoded(meta)
    files['models/SHA256SUMS']=''.join(digest(p)+'  '+name+'\n' for name,p in sorted(graphs.items())).encode()
    if len(graphs)!=(2 if case=='w32-alone' else 3): raise RuntimeError('Incorrect engine set')
    expected={k:digest(v) for k,v in files.items()}
    files['SHA256SUMS']=''.join(f'{expected[k]}  {k}\n' for k in sorted(expected)).encode()
    return files,expected

def write_archive(dest,case):
    prefix='apollo-'+case
    files,expected=inventory(case)
    out=dest/(prefix+'.tar.gz')
    temp=dest/(out.name+'.partial')
    with temp.open('wb') as f, gzip.GzipFile(filename='',fileobj=f,mode='wb',compresslevel=2,mtime=0) as gz, tarfile.open(fileobj=gz,mode='w|') as tar:
        for name,value in sorted(files.items()):
            info=tarfile.TarInfo(prefix+'/'+name)
            info.size=len(value) if isinstance(value,bytes) else value.stat().st_size
            info.mode=0o755 if name.endswith('.sh') or name=='run-benchmark.py' else 0o644
            with (io.BytesIO(value) if isinstance(value,bytes) else value.open('rb')) as stream:
                tar.addfile(info,stream)
    # Verify the bytes actually compressed, including names and executable modes.
    seen=set()
    with tarfile.open(temp,mode='r|gz') as tar:
        for info in tar:
            name=info.name.removeprefix(prefix+'/')
            if name==info.name or not info.isfile() or name in seen or name not in files:
                raise ValueError('Unexpected archive member '+info.name)
            h=hashlib.sha256()
            member=tar.extractfile(info)
            for chunk in iter(lambda:member.read(1024*1024),b''): h.update(chunk)
            correct=expected[name] if name in expected else digest(files[name])
            if h.hexdigest()!=correct or (name.endswith('.sh') and not info.mode&0o100):
                raise ValueError('Failed member '+name)
            seen.add(name)
    if seen!=set(files): raise ValueError('Missing members')
    temp.replace(out)
    print('Verified',out.name,out.stat().st_size,'bytes',len(seen),'files',flush=True)
    return out.name,digest(out)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'packages')
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    hashes={}
    for case in CASES: 
        name,h=write_archive(args.out,case)
        hashes[name]=h
    (args.out/'SHA256SUMS').write_text(''.join(f'{v}  {k}\n' for k,v in hashes.items()))
if __name__=='__main__':
    main()
