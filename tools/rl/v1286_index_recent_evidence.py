"""Index completed critical evidence in explicit recent experiment directories."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[2]

def digest(path):
    h=hashlib.sha256()
    with path.open('rb')as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def main(args):
    index=ROOT/'ASSET_SYNC.sha256';entries={}
    for line in index.read_text(encoding='utf-8').splitlines():
        if len(line)>66 and all(c in'0123456789abcdef'for c in line[:64]):entries[line[64:].strip().lstrip('*').replace('\\','/')]=line[:64]
    folders=[p for p in ROOT.iterdir()if p.name.startswith('.tmp_v')and p.name[6:10].isdigit()
        and args.minimum<=int(p.name[6:10])<=args.maximum and p.is_dir()]
    now=time.time();added=checked=0;bad=[]
    for folder in folders:
        for base,dirs,files in os.walk(folder):
            dirs[:]=[d for d in dirs if d not in('game','backup','__pycache__','.pytest_cache','queries','query_labels')and not d.startswith('fork-private-')]
            for name in files:
                if not name.endswith(('.json','.py','.ts','.pt','.npz','.npy','.txt','.gz','.hpp')):continue
                if any(w in name for w in('progress','partial','journal','budget'))or name in('state.json','attempts.json'):continue
                p=Path(base)/name
                if now-p.stat().st_mtime<30:continue
                if name=='trajectory.npz'and not p.with_name('episode.json').exists():continue
                if name in('gate.npz','baseline.npz','macros.npz','behavior.npz','anchors.npz','teacher_actions.npz','retention.npz','counterfactuals.npz')and not p.with_name('manifest.json').exists():continue
                if name=='features.npz'and not p.with_name('verification.json').exists():continue
                key=p.relative_to(ROOT).as_posix()
                if key in entries:
                    if name in('episode.json','verification.json','manifest.json'):
                        checked+=1
                        if digest(p)!=entries[key]:bad.append(key)
                    continue
                entries[key]=digest(p);added+=1
    code=[ROOT/'ASSET_SYNC.md',ROOT/'Document/Update/Alpha/v9.0.0/NORMAL_STABILITY_2026_11_30.md',ROOT/'tools/rl/v1010_native_acceptance.py',ROOT/'touhou_rl/training_arena/campaign_logic.py']
    for pattern in ('v12*.py','v13*.py'):
        code+=list((ROOT/'tools/rl').glob(pattern))
    for pattern in('continuation_*.json','keepalive_*.json'):
        code+=list((ROOT/'.tmp_v1073_continuation_20261130').glob(pattern))
    for p in code:
        if p.is_file():entries[p.relative_to(ROOT).as_posix()]=digest(p)
    assert not bad,bad
    stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S');report=ROOT/'.tmp_v1073_continuation_20261130'/f'critical_asset_incremental_{stamp}.json'
    report.write_text(json.dumps({'new_completed_keys':added,'existing_immutable_records_checked':checked,'mismatches':bad,
        'explicit_roots':[p.name for p in folders],'source_docs_updated':len(code),
        'method':'recent explicit roots; retain every old entry; new per-query/private/live logs excluded, actual trajectories/checkpoints/full-input proofs/aggregatequeries/source are indexed; no claim of a hash for every temporary branch file',
        'goal_complete':False},indent=2),encoding='utf-8')
    entries[report.relative_to(ROOT).as_posix()]=digest(report)
    index.write_text(''.join(h+'  '+name+'\n'for name,h in sorted(entries.items())),encoding='utf-8')
    print(json.dumps({'report':str(report),'new_keys':added,'checked':checked,'index_keys':len(entries),'mismatches':bad}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--minimum',type=int,default=1258);p.add_argument('--maximum',type=int,default=1286)
    main(p.parse_args())
