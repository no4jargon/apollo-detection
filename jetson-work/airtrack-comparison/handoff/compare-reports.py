#!/usr/bin/env python3
"""Read returned evidence archives or run directories and print the five-scenario comparison."""
import argparse
import json
from pathlib import Path, PurePosixPath
import tarfile

CASES = ('w32-alone','w32-w48','gernet-w48','w32-dla','w32-half-w48')
FILES = ['scenario.json','status.json','device.json','heldout.json','smoke.json'] + [f'slots-{s}.json' for s in (1,2,3)]

def read(run):
    if run.is_dir():
        return {key:json.loads((run/key).read_text()) for key in FILES if (run/key).is_file()}
    result={}
    with tarfile.open(run,'r:*') as tar:
        for member in tar:
            path=PurePosixPath(member.name)
            if len(path.parts)==2 and path.name in FILES and member.isfile():
                if path.name in result: raise ValueError(f'Duplicate {path.name} in {run}')
                result[path.name]=json.load(tar.extractfile(member))
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs',nargs='+',type=Path)
    args=p.parse_args()
    results={}
    for run in args.runs:
        r=read(run)
        case=r['scenario.json']['id']
        if case in results: p.error(f'Duplicate scenario {case}. Select one run per scenario.')
        results[case]=r
    print('Scenario         Slots   Pairs/s   Host p50   Host p95   Matches   FP   Centers in crops')
    conditions=set()
    for case in CASES:
        r=results.get(case)
        if r is None:
            print(f'{case:16} missing')
            continue
        if r['status.json']['status']!='complete' or not r.get('smoke.json',{}).get('pass'):
            print(f'{case:16} incomplete or smoke failure; see original report')
            continue
        best=max((r[f'slots-{s}.json'] for s in (1,2,3)),key=lambda x:x['completed_pairs_per_second'])
        timing=best['timing_ms']['host_submit_to_result']
        d=r['device.json']; commands=d.get('commands',{})
        conditions.add((d.get('host'),d.get('board'),d.get('l4t'),
            commands.get('nvpmodel',{}).get('stdout'),r['heldout.json']['data_digest']))
        c=r['heldout.json']['counts']
        matches=f"{c['matched']}/{c['reference_objects']}"
        print(f"{case:16} {best['slots']:5} {best['completed_pairs_per_second']:9.2f} {timing['p50']:8.2f}ms {timing['p95']:8.2f}ms {matches:>8} {c['false_positives']:4}   {c['centers_in_proposals'] if c.get('centers_in_proposals') is not None else 'n/a'}")
    if len(conditions)>1:
        print('Board, software, power-mode output or evaluation data differ across runs. Inspect the individual reports.')
    full=[results.get(case,{}).get('heldout.json',{}) for case in ('w32-w48','w32-dla')]
    if all(q.get('proposals_digest') for q in full):
        same=all(full[0][key]==full[1][key] for key in ('data_digest','proposals_digest'))
        print('W32→W48 and W32→DLA held-out frames and ranked crop windows:', 'identical' if same else 'different; inspect heldout.json')
if __name__=='__main__':
    main()
