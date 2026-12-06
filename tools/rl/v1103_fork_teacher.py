"""Collect full-ending teacher labels using validated private native forks."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from tools.rl.v985_fast_campaign import KEYS, batch_campaigns
from tools.rl.v1058_terminal_branch_teacher import RECIPE, REFERENCE, CONTROLLER
from tools.rl.v1095_private_fork_probe import restore
from tools.rl.v906_logic_rescue import AttachedBranches
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv
from touhou_rl.training_arena.fork_logic import ForkPhaseEnv

BINARY = Path('/root/v1099_private_fork_stdout_20261130/build/th08-sim')
GAME = Path('/root/v400-data/game')


def make_slot(parent, template, folder, row, arrays, index, previous, cooldown, action, steps):
    env = ForkPhaseEnv(parent, template, folder)
    try:
        state, vector, _ = env.observe(previous, cooldown, RECIPE)
        assert np.array_equal(vector, arrays['features'][index])
        events = [e for e in row['events'] if e['frame'] <= env.frames]
        visited = [0]+[e['state']['stage'] for e in events if e['event']=='stage_enter']
        assert visited == [0,1,2,4,5,7]
        n = (180000-env.frames+1)//2
        storage = {key:np.empty((n,522) if key=='features' else n,
                    dtype=np.float32 if key in ('features','log_prob','value','reward','native_deaths_delta','native_bombs_spent') else np.int64) for key in KEYS}
        return dict(env=env, folder=folder, seed=row['seed'], state=state, vector=vector,
                    status=env.status(), reset=row['reset_state'], reset_hash=row['reset_hash'],
                    cooldown=cooldown, visited=visited, count=0, arrays=storage, events=events,
                    warm_prefix={'source_decisions':row.get('_source_decision_offset',0)+index,'frames':env.frames,'kind':'actual_native_fork'},
                    start_stage=7, generator=torch.Generator().manual_seed(91200+row['seed']),
                    rng_seed=91200+row['seed'], started=time.perf_counter(), sample_from_stage=7,
                    forced_first_action=action, forced_action_steps=steps if action is not None else 0,
                    teacher_fork={**env.origin,'source':row['_source'],
                                  'source_record_sha256':row['_source_record_sha256'],
                                  'source_trajectory_sha256':row['trajectory_sha256'],
                                  'intervention_history':row.get('_intervention_history'),
                                  'source_row':index,'parent_backend_sha256':sha256(BINARY)})
    except BaseException:
        env.close()
        raise


def collect_source(source, out, lead, forced_steps, batch, choices, history=None):
    row = json.loads((source/'episode.json').read_text())
    assert not row['normal_cleared'] and row['end']!='frame_cap' and row['seed']<38000
    assert row['checkpoint_sha256']==sha256(CONTROLLER if history else REFERENCE)
    if history:
        assert row['mode']=='branch_probe' and row['teacher_fork'] and row['forced_action_steps']>0
        assert sha256(Path(history['prefix']))==history['prefix_sha256']
        row['_source_decision_offset']=history['source_decisions']
        row['_intervention_history']=history
    assert sha256(source/'trajectory.npz')==row['trajectory_sha256']
    row.update(_source=str(source),_source_record_sha256=sha256(source/'episode.json'))
    with np.load(source/'trajectory.npz',allow_pickle=False) as data:
        arrays={key:data[key].copy() for key in KEYS}
    x = arrays['features']
    deaths = np.flatnonzero((arrays['native_deaths_delta']>0)&(arrays['stage']==7))
    assert len(deaths)>0
    # Find the actual final hit, including INVULNERABLE3 -> DYING2 between
    # two-frame observations, rather than looking only for ALIVE0 -> DYING2.
    next_dying = np.r_[x[1:,10]>.5,row['final_state']['player_state']==2]
    hits = np.flatnonzero(((x[:,8]>.5)|(x[:,11]>.5)) & next_dying &
                          (arrays['stage']==7)&(np.arange(len(x))<=deaths[-1]))
    assert len(hits)>0
    hit = int(hits[-1])
    minimum=row['forced_action_steps']+2 if history else 2
    candidates = np.flatnonzero((np.arange(len(x))<=hit-lead)&(np.arange(len(x))>=minimum)&
                    ((x[:,8]>.5)|(x[:,11]>.5))&(arrays['stage']==7))
    assert len(candidates)>0
    index = int(candidates[-1])
    out.mkdir(exist_ok=False)
    started=time.perf_counter()
    with PhaseLogicEnv(BINARY,GAME,out/'parent') as parent:
        if history:
            past=np.load(history['prefix'],allow_pickle=False)
            suffix=np.repeat(arrays['mask'][:index],np.diff(np.r_[len(past),arrays['frame'][:index]])).astype(np.uint16)
            inputs=np.r_[past,suffix].astype(np.uint16)
            assert len(inputs)==arrays['frame'][index-1]
            reset=parent.reset(row['seed'])
            assert reset==row['reset_state'] and parent.reset_reply['hash']==row['reset_hash']
            parent.sequence(inputs[:-2])
            old_cooldown=round(float(arrays['features'][index-1,393])*32)
            parent.observe(int(arrays['action'][index-2]),old_cooldown,RECIPE)
            state,vector,cooldown,_,_=parent.fast_step(int(arrays['action'][index-1]),int(arrays['mask'][index-1]),old_cooldown,RECIPE,2)
            previous=int(arrays['action'][index-1])
            assert cooldown==round(float(arrays['features'][index,393])*32)
            assert np.array_equal(vector,arrays['features'][index])
        else:
            state, vector, previous, cooldown=restore(parent,row,arrays,index)
            inputs=np.repeat(arrays['mask'][:index],np.diff(np.r_[0,arrays['frame'][:index]])).astype(np.uint16)
        assert state['player_state'] in (0,3)
        engine=AttachedBranches(parent)
        frozen_hash=engine.hash();frozen_state=parent.state()
        template=engine.park()
        metadata={'seed':row['seed'],'source':str(source),'source_record_sha256':row['_source_record_sha256'],
                  'trajectory_sha256':row['trajectory_sha256'],'source_row':index,'last_hit_row':hit,
                  'last_native_miss_row':int(deaths[-1]),'frames':parent.frames,'state':state,
                  'previous':previous,'cooldown':cooldown,'backend_sha256':sha256(BINARY),
                  'reference_sha256':sha256(REFERENCE),'controller_sha256':sha256(CONTROLLER),
                  'forced_steps':forced_steps,'choices':choices,'mode':'training_teacher_only'}
        np.save(out/'prefix.npy',inputs)
        metadata.update(prefix_sha256=sha256(out/'prefix.npy'),source_decisions=row.get('_source_decision_offset',0)+index,
                        intervention_history=history)
        np.save(out/'observation.npy',vector)
        save_json(out/'state.json',metadata)
        baseline=make_slot(parent,template,out/'baseline'/f"campaign-{row['seed']}",row,arrays,index,previous,cooldown,None,0)
        baseline_rows=batch_campaigns(BINARY,GAME,out/'baseline',[row['seed']],CONTROLLER,RECIPE,
                    mode='branch_probe',env_class=PhaseLogicEnv,prepared_teacher_slots=[baseline],sample_from_stage=7)
        actual_row=baseline_rows[0]
        baseline_keys=('features','action','mask','frame','stage','native_deaths_delta','native_bombs_spent','native_stage_change','reward')
        with np.load(baseline['folder']/'trajectory.npz',allow_pickle=False) as data:
            equal={key:np.array_equal(data[key],arrays[key][index:]) for key in baseline_keys}
        assert all(equal.values()),equal
        assert actual_row['final_native_status']==row['final_native_status']
        differences={key:[row['final_state'][key],value] for key,value in actual_row['final_state'].items() if value!=row['final_state'][key]}
        assert set(differences).issubset({'stage_generation'})
        assert not actual_row['normal_cleared'] and engine.hash()==frozen_hash and parent.state()==frozen_state
        save_json(out/'baseline_verified.json',{'equal':equal,'observer_origin_differences':differences,
                    'decisions':actual_row['decisions'],'scope':'full actual original continuation before interventions'})
        shoot=int(arrays['action'][index]//2%2)
        records=[];fork_seconds=0.
        for start in range(0,len(choices),batch):
            slots=[]
            try:
                for choice in choices[start:start+batch]:
                    action=(choice//2)*4+shoot*2+choice%2
                    begin=time.perf_counter()
                    slot=make_slot(parent,template,out/f'choice-{choice}'/f"campaign-{row['seed']}",row,arrays,index,previous,cooldown,action,forced_steps)
                    fork_seconds+=time.perf_counter()-begin
                    slots.append(slot)
                results=batch_campaigns(BINARY,GAME,out,[row['seed']]*len(slots),CONTROLLER,RECIPE,
                      mode='branch_probe',env_class=PhaseLogicEnv,prepared_teacher_slots=slots,sample_from_stage=7)
                by_action={r['forced_first_action']:r for r in results}
                assert len(by_action)==len(slots)
                for choice in choices[start:start+batch]:
                    action=(choice//2)*4+shoot*2+choice%2
                    result=by_action[action]
                    assert result['end']!='frame_cap'
                    assert result['final_native_status']['practice']==result['final_native_status']['retries']==0
                    records.append({'choice':choice,'episode':result,'folder':str(out/f'choice-{choice}'/f"campaign-{row['seed']}")})
                assert engine.hash()==frozen_hash and parent.state()==frozen_state
                save_json(out/'progress.json',{'completed':len(records),'successes':sum(r['episode']['normal_cleared'] for r in records)})
                print('fork teacher',row['seed'],len(records),'/',len(choices),'successes',sum(r['episode']['normal_cleared'] for r in records),flush=True)
            finally:
                for slot in slots:
                    if slot['env'].client is not None:slot['env'].close()
        result={'state':metadata,'records':records,'teacher_trials':len(records),
                'teacher_successes':sum(r['episode']['normal_cleared'] for r in records),
                'fork_and_first_observation_seconds':fork_seconds,'seconds':time.perf_counter()-started,
                'parent_unchanged':True,'scope':'full native ending teacher outcomes; not student or acceptance'}
        save_json(out/'results.json',result)
        return result


def main(args):
    torch.set_num_threads(1)
    assert 1<=args.batch<=18 and 1<=args.forced_steps<=16 and args.lead>=0 and 1<=args.workers<=2
    assert len(set(args.choices))==len(args.choices) and all(0<=c<36 for c in args.choices)
    assert sha256(BINARY)=='d4442316daa99e8fb67e5eb530d906ca864300bc092849100a55512b6d87c14f'
    for root in ('.tmp_v1100_private_fork_stdout_probe_20261130/verification.json',
                 '.tmp_v1101_private_fork_exercise_20261130/results.json',
                 '.tmp_v1102_private_fork_verify_20261130/results.json'):
        proof=json.loads(Path(root).read_text())
        assert proof.get('all_comparisons_passed',True)
    args.out.mkdir(exist_ok=False)
    for relative in ('tools/rl/v1103_fork_teacher.py','tools/rl/v985_fast_campaign.py',
                     'touhou_rl/training_arena/fork_logic.py','tools/rl/v1095_private_fork_probe.py'):
        target=args.out/'sources'/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/relative,target)
    manifest=json.loads((args.reference/'manifest.json').read_text());assert manifest['usable']
    sources=[]
    for seed in manifest['plan']['training_roots']:
        path=args.reference/'reference'/f'campaign-{seed}'
        row=json.loads((path/'episode.json').read_text())
        if not row['normal_cleared']:sources.append(path)
    sources=sources[args.offset:args.offset+args.count]
    assert len(sources)==args.count
    save_json(args.out/'plan.json',{'sources':[str(x) for x in sources],'lead':args.lead,
              'forced_steps':args.forced_steps,'batch':args.batch,'choices':args.choices,
              'backend_sha256':sha256(BINARY),'scope':'training teachers from real native process forks; no final seeds'})
    results=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending=[]
        for source in sources:
            seed=json.loads((source/'episode.json').read_text())['seed']
            pending.append(pool.submit(collect_source,source,args.out/f'seed-{seed}',args.lead,args.forced_steps,args.batch,args.choices))
        for future in as_completed(pending):
            results.append(future.result())
            save_json(args.out/'progress.json',{'completed_states':len(results),'trials':sum(r['teacher_trials'] for r in results),
                      'successes':sum(r['teacher_successes'] for r in results)})
    save_json(args.out/'results.json',{'states':results,'teacher_trials':sum(r['teacher_trials'] for r in results),
              'teacher_successes':sum(r['teacher_successes'] for r in results),'goal_complete':False})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,default=Path('.tmp_v1089_diverse_training_reference_20261130'))
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--count',type=int,default=4)
    parser.add_argument('--offset',type=int,default=0)
    parser.add_argument('--lead',type=int,default=32)
    parser.add_argument('--forced-steps',type=int,default=16)
    parser.add_argument('--batch',type=int,default=12)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--choices',type=int,nargs='+',default=list(range(36)))
    main(parser.parse_args())
