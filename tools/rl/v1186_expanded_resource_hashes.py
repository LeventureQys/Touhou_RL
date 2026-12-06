"""Independently replay every successful new natural resource teacher in all3 builds."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl import v1119_mpc_full_hashes as audit
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

OUT=Path('.tmp_v1186_expanded_resource_hashes_20261130')
SOURCE=Path('.tmp_v1185_resource_failure_expansion_20261130')

def run(item):
    source=Path(item['folder']);assert sha256(source/'episode.json')==item['record_sha256']
    folder=OUT/f"seed-{item['seed']}";audit.main(argparse.Namespace(source=source,out=folder))
    proof=json.loads((folder/'verification.json').read_text());assert proof['all_per_frame_hashes_equal'] and proof['per_frame_mismatches']==0
    return {'seed':item['seed'],'source':str(source),'verification':str(folder/'verification.json'),
            'verification_sha256':sha256(folder/'verification.json'),'frames':proof['frames']}

def main():
    OUT.mkdir(exist_ok=False);shutil.copy2(__file__,OUT/'runner_source.py');deadline=time.monotonic()+5400
    while not (SOURCE/'manifest.json').exists():
        if time.monotonic()>deadline:raise TimeoutError('complete source manifest missing')
        time.sleep(5)
    collection=json.loads((SOURCE/'manifest.json').read_text());assert collection['planned']==34;assert collection['campaigns']+len(collection['execution_failures'])==34
    complete=[r for r in collection['sources'] if r['normal_cleared']];rows=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        pending=[pool.submit(run,row) for row in complete]
        for future in as_completed(pending):
            rows.append(future.result());save_json(OUT/'progress.json',{'verified':rows})
    save_json(OUT/'manifest.json',{'source_manifest_sha256':sha256(SOURCE/'manifest.json'),'verified_sources':rows,
              'full_game_frames':sum(r['frames'] for r in rows),'successful_teacher_sources':len(rows),
              'uncleared_sources':[r for r in collection['sources'] if not r['normal_cleared']],
              'execution_failures':collection['execution_failures'],'scope':'actual natural successful teacher input traces; all3 builds, all25 state-field hashes; not student performance or universal retail equivalence'})

if __name__=='__main__':main()
