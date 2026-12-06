"""Join already executed prefix and suffix inputs, then audit the unforced full policy."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from tools.rl.v431_audio_cfg_audit import decode
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1349_temporal_option_audit import audit
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1660_repeat_audio_registry_audit import FIELDS
from tools.rl.v1652_repeated_early_option_cold_audit import roll
from tools.rl.v1674_late_teacher_screen import check
from touhou_rl.training_arena.logic import sha256


def assemble(record,baseline,branched,model,out,assembly_cache):
    seed=record['seed']; index,option=record['first_proposal']
    source=Path(baseline['source'])
    actual=next(r for r in record['arms'] if r['option']==option)
    suffix=Path(actual['source'])
    before=read(source/'episode.json'); after=read(suffix/'episode.json')
    assert sha256(source/'episode.json')==record['source_record_sha256']==baseline['record_sha256']
    assert sha256(suffix/'episode.json')==actual['episode_sha256'] and after['forced_option']==option
    path=branched/f'seed-{seed}'/f'audit-{option:02d}'/'verification.json'
    proof=read(path)
    assert sha256(path)==actual['audit_sha256'] and proof['all_replayed576_equal'] and proof['native_final_equal']
    assert sha256(source/'trajectory.npz')==before['trajectory_sha256']==record['source_trajectory_sha256']
    assert sha256(suffix/'trajectory.npz')==after['trajectory_sha256'] and sha256(model)==after['checkpoint_sha256']
    assert before['reset_state']==after['reset_state'] and before['reset_hash']==after['reset_hash']
    assert after['warm_prefix']['source_decisions']==index and after['warm_prefix']['frames']==record['frame']
    assembly={'prefix_source_record':baseline['record_sha256'],'native_suffix_record':actual['episode_sha256'],
              'independently_replay_full_unforced_policy':True,'prefix_controls':index}
    folder=(assembly_cache or out)/'student'/f'campaign-{seed}'
    target=folder/'trajectory.npz'
    if assembly_cache is None:
        with np.load(source/'trajectory.npz',allow_pickle=False) as x, np.load(suffix/'trajectory.npz',allow_pickle=False) as y:
            assert set(x.files)==set(y.files) and np.array_equal(x['features'][index],y['features'][0])
            assert x['frame'][index-1]==record['frame'] and y['option'][0]==option and y['stage'][0]==7
            assert not x['option'][:index].any()
            arrays={key:np.concatenate((x[key][:index],y[key])) for key in x.files}
        folder.mkdir(parents=True,exist_ok=False)
        np.savez_compressed(target,**arrays)
        episode={**after,'mode':'student','warm_prefix':None,'natural_start':True,'start_stage':0,
            'decisions':len(arrays['frame']),'trajectory_sha256':sha256(target),'audio':before['audio']+after['audio'],
            'assembly':assembly}
        episode.pop('forced_option'); episode.pop('full_ending_teacher')
        save_json(folder/'episode.json',episode)
    else:
        episode=read(folder/'episode.json')
        assert episode['assembly']==assembly and sha256(target)==episode['trajectory_sha256']
        assert all(episode[k]==after[k] for k in ('frames','normal_cleared','reset_hash','final_state','final_native_status','checkpoint_sha256'))
    review=out/'audit'/f'student-{seed}'
    verified=audit(folder,model,review,replay=True)
    assert verified['all_replayed576_equal'] and verified['native_final_equal'] and verified['all_actual72_inputs_equal']
    audio=decode(review/'engine'/'game'/'th08.cfg'); assert all(audio.get(k)==0 for k in FIELDS)
    assert verified['normal_cleared']==actual['normal_cleared']
    return {'seed':seed,'source':str(folder),'source_record_sha256':sha256(folder/'episode.json'),
        'trajectory_sha256':episode['trajectory_sha256'],'audit_sha256':sha256(review/'verification.json'),
        'first_proposal_index':index,'native_clear':verified['normal_cleared'],'Phi_cleared':before['normal_cleared'],
        'actual_controls':verified['decisions'],'exact_unforced_natural_replay':True}


def audit_natural(record,baseline,cache,model,out):
    seed=record['seed']; index,option=record['first_proposal']
    old=next(r for r in record['arms'] if r['option']==option)
    source=out/'student'/f'campaign-{seed}'
    result=check(out,'student',seed,model,True,Path(baseline['source']))
    episode=read(source/'episode.json')
    earlier=cache/'student'/f'campaign-{seed}'
    merged=read(earlier/'episode.json')
    assert merged['assembly']['native_suffix_record']==old['episode_sha256']
    assert merged['assembly']['prefix_source_record']==baseline['record_sha256']
    field=source/'trajectory.npz'; old_field=earlier/'trajectory.npz'
    assert sha256(field)==episode['trajectory_sha256'] and sha256(old_field)==merged['trajectory_sha256']
    with np.load(field,allow_pickle=False) as a, np.load(old_field,allow_pickle=False) as b:
        changes=np.flatnonzero(a['option_decision'].astype(bool)&(a['option']>0))
        assert len(changes) and changes[0]==index and int(a['option'][index])==option
        same={key:bool(np.array_equal(a[key],b[key])) for key in ('features','action','mask','frame','stage','option','option_decision')}
    delta={k:[merged['final_state'][k],v] for k,v in episode['final_state'].items() if merged['final_state'][k]!=v}
    status_delta={k:[merged['final_native_status'][k],v] for k,v in episode['final_native_status'].items()
                  if merged['final_native_status'][k]!=v}
    files=(source/'game'/'th08.cfg',out/'audit'/f'student-{seed}'/'engine'/'game'/'th08.cfg')
    for file in files:
        audio=decode(file)
        assert all(audio.get(k)==0 for k in FIELDS)
    return {'seed':seed,'source':str(source),'source_record_sha256':sha256(source/'episode.json'),
        'trajectory_sha256':episode['trajectory_sha256'],'audit_sha256':result['audit_sha256'],
        'first_proposal_index':index,'native_clear':result['native_clear'],'Phi_cleared':baseline['normal_cleared'],
        'actual_controls':result['controls'],'exact_unforced_natural_replay':True,
        'comparison_assembled_controls_and_observations':same,'comparison_assembled_final_state_differences':delta,
        'comparison_assembled_final_status_differences':status_delta}


def main(args):
    identity()
    source=read(args.cohort/'verification.json'); pairs=read(args.pairs/'verification.json')
    fit_plan=read(args.fit/'plan.json')
    model=args.fit/'local_risk.ts'; checkpoint=sha256(model)
    assert checkpoint==read(args.pairs/'plan.json')['checkpoint_sha256']
    assert source['training_only'] and pairs['training_only'] and pairs['actual_pairs']==16 and pairs['full_native_replays']==32
    rows={row['seed']:row for row in source['rows']}; seeds={r['seed'] for r in pairs['rows']}
    assert len(seeds)==16 and seeds==set(rows) and seeds.isdisjoint(fit_plan['protected_never_gradient'])
    args.out.mkdir(exist_ok=False)
    (args.out/'audit').mkdir()
    shutil.copy2(__file__,args.out/Path(__file__).name)
    save_json(args.out/'plan.json',{'training_only':True,'seeds':sorted(seeds),'checkpoint_sha256':checkpoint,
        'Phi_sha256':sha256(REFERENCE),'ordinary_sha256':sha256(BINARY),'SDL_AUDIODRIVER':'dummy',
        'source_sha256':sha256(__file__),'source_artifact_proofs':{str(x):sha256(x/'verification.json') for x in (args.cohort,args.pairs)},
        'assembly_cache':str(args.assembly_cache) if args.assembly_cache else None,'natural_run':args.run_natural,
        'scope':'direct natural collection and independent unforced audit' if args.run_natural else 'assembled traces independently replayed with unforced policy control audit'})
    records=[]
    ctx=multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=4,mp_context=ctx) as pool:
        if args.run_natural:
            assert args.assembly_cache is not None
            all_rows=pairs['rows']
            with ProcessPoolExecutor(max_workers=2,mp_context=ctx) as runners:
                for start in (0,8):
                    batch=all_rows[start:start+8]
                    actual=[runners.submit(roll,args.out/'student',[r['seed'] for r in batch[i:i+4]],model) for i in (0,4)]
                    assert {row['seed'] for job in actual for row in job.result()}=={r['seed'] for r in batch}
                    jobs=[pool.submit(audit_natural,r,rows[r['seed']],args.assembly_cache,model,args.out) for r in batch]
                    records.extend(job.result() for job in as_completed(jobs))
                    save_json(args.out/'progress.json',{'full_unforced_audits':len(records)})
        else:
            jobs=[pool.submit(assemble,r,rows[r['seed']],args.pairs,model,args.out,args.assembly_cache) for r in pairs['rows']]
            for job in as_completed(jobs):
                records.append(job.result())
                save_json(args.out/'progress.json',{'full_unforced_audits':len(records)})
    result={'training_only':True,'actual_roots':len(records),'native_full_replays':len(records),
        'actual_controls':sum(r['actual_controls'] for r in records),'student_clears':sum(r['native_clear'] for r in records),
        'Phi_clears':sum(r['Phi_cleared'] for r in records),'private_audio_configs_muted':len(records)*(2 if args.run_natural else 1),'gradient_updates':0}
    save_json(args.out/'verification.json',{**result,'rows':sorted(records,key=lambda r:r['seed'])})
    print('whole unforced student replays',result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('cohort','pairs','fit','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--assembly-cache',type=Path)
    parser.add_argument('--run-natural',action='store_true')
    args=parser.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json',{'error':repr(error)})
        raise
