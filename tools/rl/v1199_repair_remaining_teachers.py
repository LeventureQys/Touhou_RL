"""Repair the remaining resource-teacher failures with reactive full-game search."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from pathlib import Path
import shutil
import sys
import traceback

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl import v1194_reactive_full_teacher as teacher
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

OUT=Path('.tmp_v1199_repair_remaining_teachers_20261130')

def run(seed):
    folder=OUT/f'seed-{seed}'
    teacher.main(argparse.Namespace(seed=seed,out=folder,horizon=48,forced_steps=16,max_queries=100000))
    row=json.loads((folder/'episode.json').read_text())
    return {'seed':seed,'folder':str(folder),'record_sha256':sha256(folder/'episode.json'),'normal_cleared':row['normal_cleared'],
            'frames':row['frames'],'deaths':row['deaths'],'corrections':row['corrections']}

def main():
    OUT.mkdir(exist_ok=False);shutil.copy2(__file__,OUT/'runner_source.py');shutil.copy2(teacher.__file__,OUT/'teacher_source.py')
    collection=Path('.tmp_v1185_resource_failure_expansion_20261130/manifest.json');m=json.loads(collection.read_text())
    assert m['campaigns']==34 and not m['execution_failures']
    prototype=Path('.tmp_v1194_reactive_full_teacher_36549_20261130');proof=Path('.tmp_v1198_reactive_full_teacher_hashes_20261130/verification.json')
    p=json.loads(proof.read_text());assert p['all_per_frame_hashes_equal'] and p['per_frame_mismatches']==0
    assert json.loads((prototype/'episode.json').read_text())['normal_cleared']
    seeds=sorted(r['seed'] for r in m['sources'] if not r['normal_cleared'] and r['seed']!=36549)
    assert seeds==[36547,36559,36560]
    save_json(OUT/'plan.json',{'training_roots':seeds,'workers':2,'prototype':str(prototype),'prototype_proof_sha256':sha256(proof),
              'source_manifest_sha256':sha256(collection),'scope':'natural complete teacher,32-frame fatal trigger,96-frame candidate ranking; include6B, no state/resource edits; not student evaluation'})
    rows=[];failures=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        pending={pool.submit(run,seed):seed for seed in seeds}
        for future in as_completed(pending):
            seed=pending[future]
            try:rows.append(future.result())
            except Exception as error:failures.append({'seed':seed,'error':repr(error),'traceback':traceback.format_exc()})
            save_json(OUT/'progress.json',{'completed':rows,'execution_failures':failures})
    save_json(OUT/'manifest.json',{'sources':rows,'execution_failures':failures,'campaigns':len(rows),
              'native_clears':sum(r['normal_cleared'] for r in rows),'prototype_source':str(prototype),
              'scope':'actual natural teacher outcomes, independent full traces required before data admission; no student or final success claim'})

if __name__=='__main__':main()
