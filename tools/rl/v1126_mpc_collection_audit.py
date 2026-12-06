"""Verify completed diverse MPC teachers and retain failed attempts separately."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1119_mpc_full_hashes import main as check_full_inputs
from touhou_rl.training_arena.logic import sha256


def check(job):
    source,out,phase=job
    check_full_inputs(argparse.Namespace(source=source,out=out))
    row=json.loads((source/'episode.json').read_text());proof=out/'verification.json'
    return {'folder':str(source),'seed':row['seed'],'original_failure_phase':phase,
            'record_sha256':sha256(source/'episode.json'),'trajectory_sha256':row['trajectory_sha256'],
            'proof':str(proof),'proof_sha256':sha256(proof),'frames':row['frames'],
            'deaths':row['deaths'],'corrections':row['corrections'],'normal_cleared':True}


def main(args):
    args.out.mkdir(exist_ok=False);(args.out/'checks').mkdir();deadline=time.monotonic()+3600
    while not (args.source/'results.json').exists():
        if time.monotonic()>deadline:raise TimeoutError('actual diverse teacher collection did not finish')
        time.sleep(10)
    collection=json.loads((args.source/'results.json').read_text());plan=json.loads((args.source/'plan.json').read_text())
    attempts=[];jobs=[];unusable=[]
    for item in collection['records']:
        seed=item['seed'];source=Path(item['folder']);attempts.append(item)
        if seed==36570 and not item['completed']:
            source=Path('.tmp_v1125_mpc_36570_recovery_20261130')
            while not (source/'episode.json').exists():
                if time.monotonic()>deadline:raise TimeoutError('real36570 recovery episode missing')
                time.sleep(5)
            row=json.loads((source/'episode.json').read_text())
            attempts.append({'seed':seed,'folder':str(source),'end':row['end'],'normal_cleared':row['normal_cleared'],'recovery':True})
        if not (source/'episode.json').exists():
            unusable.append({'seed':seed,'reason':'engine/control failure without complete native episode','original':item});continue
        row=json.loads((source/'episode.json').read_text())
        if not row['normal_cleared']:
            unusable.append({'seed':seed,'reason':row['end'],'source':str(source)});continue
        phase=next(r['original_failure_phase'] for r in plan['selected'] if r['seed']==seed)
        jobs.append((source,args.out/'checks'/f'seed-{seed}',phase))
    verified=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending=[pool.submit(check,job) for job in jobs]
        for future in as_completed(pending):
            verified.append(future.result());save_json(args.out/'progress.json',{'verified_successful_teachers':len(verified),'unusable':unusable})
    save_json(args.out/'manifest.json',{'collection':str(args.source),'collection_results_sha256':sha256(args.source/'results.json'),
              'planned_unique_training_roots':len(plan['selected']),'attempts':attempts,'sources':verified,'unusable':unusable,
              'verified_teacher_clears':len(verified),'usable_for_training':bool(verified),
              'scope':'full native teacher endings and all25 frame hashes on3 builds; failures retained; no student or final acceptance'})
    print('verified diverse MPC teachers',len(verified),'unusable',len(unusable),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=Path('.tmp_v1121_mpc_collection_20261130'))
    parser.add_argument('--out',type=Path,default=Path('.tmp_v1126_mpc_collection_audit_20261130'))
    main(parser.parse_args())
