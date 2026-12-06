"""Collect remaining failed training roots using the verified natural resource teacher."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from pathlib import Path
import shutil
import sys
import traceback

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl import v1154_resource_teacher as teacher
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

OUT=Path('.tmp_v1185_resource_failure_expansion_20261130')

def run(seed):
    folder=OUT/f'seed-{seed}'
    teacher.main(argparse.Namespace(seed=seed,out=folder,horizon=16,forced_steps=16,max_queries=100000))
    row=json.loads((folder/'episode.json').read_text())
    assert row['visited_stages']==[0,1,2,4,5,7] and row['final_native_status']['practice']==row['final_native_status']['retries']==0
    return {'folder':str(folder),'seed':seed,'normal_cleared':row['normal_cleared'],'deaths':row['deaths'],
            'frames':row['frames'],'corrections':row['corrections'],'record_sha256':sha256(folder/'episode.json')}

def main():
    OUT.mkdir(exist_ok=False);shutil.copy2(__file__,OUT/'runner_source.py');shutil.copy2(teacher.__file__,OUT/'teacher_source.py')
    manifest=Path('.tmp_v1089_diverse_training_reference_20261130/manifest.json');m=json.loads(manifest.read_text());assert m['usable']
    existing=json.loads(Path('.tmp_v1161_resource_teacher_collection_20261130/manifest.json').read_text())['sources']
    covered={36570}|{r['seed'] for r in existing};seeds=sorted(r['seed'] for r in m['reference_episodes'] if not r['normal_cleared'] and r['seed'] not in covered)
    assert len(seeds)==34 and max(seeds)<38000
    save_json(OUT/'plan.json',{'training_roots':seeds,'workers':4,'reference_manifest_sha256':sha256(manifest),
              'reference_sha256':sha256(teacher.REFERENCE),'scope':'34 remaining failed exposed training roots; true natural4B/5-only teacher; frozen NN6B; no final roots or student claim'})
    rows=[];failures=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        pending={pool.submit(run,seed):seed for seed in seeds}
        for future in as_completed(pending):
            seed=pending[future]
            try:rows.append(future.result())
            except Exception as error:
                failures.append({'seed':seed,'error':repr(error),'traceback':traceback.format_exc()})
            save_json(OUT/'progress.json',{'completed':rows,'execution_failures':failures,'planned':len(seeds)})
            print('expanded resource teachers',len(rows),'native clears',sum(r['normal_cleared'] for r in rows),'execution failures',len(failures),flush=True)
    save_json(OUT/'manifest.json',{'sources':rows,'execution_failures':failures,'planned':len(seeds),'campaigns':len(rows),
              'native_clears':sum(r['normal_cleared'] for r in rows),'scope':'actual natural teacher endings; future used only4B/5, frozen NN6B; failures preserved; independent trace audits still required'})

if __name__=='__main__':main()
