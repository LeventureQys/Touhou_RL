"""Expand natural4B/5-only teachers;6B is the frozen neural reference."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl import v1154_resource_teacher as teacher
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

OUT=Path('.tmp_v1161_resource_teacher_collection_20261130')

def run(seed):
    folder=OUT/f'seed-{seed}'
    teacher.main(argparse.Namespace(seed=seed,out=folder,horizon=16,forced_steps=16,max_queries=100000))
    row=json.loads((folder/'episode.json').read_text())
    assert row['visited_stages']==[0,1,2,4,5,7] and row['final_native_status']['practice']==row['final_native_status']['retries']==0
    return {'folder':str(folder),'seed':seed,'normal_cleared':row['normal_cleared'],'deaths':row['deaths'],
            'frames':row['frames'],'corrections':row['corrections'],'record_sha256':sha256(folder/'episode.json')}

def main():
    OUT.mkdir(exist_ok=False);shutil.copy2(__file__,OUT/'runner_source.py');shutil.copy2(teacher.__file__,OUT/'teacher_source.py')
    seeds=[36540,36564,36602,36512,36505,36516,36503]
    save_json(OUT/'plan.json',{'training_roots':seeds,'workers':2,'reference_sha256':sha256(teacher.REFERENCE),
              'scope':'natural complete teacher only, future32 used only4B/5; no6B intervention; no resource writes; no student claim'})
    rows=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        pending=[pool.submit(run,seed) for seed in seeds]
        for future in as_completed(pending):
            row=future.result();rows.append(row);save_json(OUT/'progress.json',{'completed':rows})
    save_json(OUT/'manifest.json',{'sources':rows,'native_clears':sum(r['normal_cleared'] for r in rows),'campaigns':len(rows),
              'scope':'real natural teacher outcomes; frozen NN6B; independent full-input hash checks still required'})

if __name__=='__main__':main()
