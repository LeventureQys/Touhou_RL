"""Label current-state actions by complete real Normal continuation outcomes."""

from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl.v904_logic_learning import Recipe,save_json
from tools.rl.v912_normal_campaign import cleared,summary
from tools.rl.v985_fast_campaign import batch_campaigns
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv

OUT=Path('.tmp_v1058_terminal_branch_teacher_20261130')
REFERENCE=Path('.tmp_v1008_phase_feature_training_20261130/masked/policy.ts')
CONTROLLER=Path('.tmp_v1038_terminal_group_update_20261130/initial.ts')
BINARY=Path('/root/v1004_native_phase_20261130/build/th08-sim')
RECIPE=Recipe(horizon=16,margin=4.,aim=.04,target_y=368.,bomb_margin=-2.)


def build_state(item):
    source=Path(item['source']);row=json.loads((source/'episode.json').read_text());index=item['index']
    assert sha256(source/'trajectory.npz')==row['trajectory_sha256'] and row['checkpoint_sha256']==sha256(REFERENCE)
    with np.load(source/'trajectory.npz',allow_pickle=False) as data:
        part={key:data[key].copy() for key in ('features','action','mask','frame','stage')}
    prefix=np.repeat(part['mask'][:index],np.diff(np.r_[0,part['frame'][:index]])).astype(np.uint16)
    assert len(prefix)>2 and np.all(prefix[-2:]==part['mask'][index-1])
    prime={'previous':int(part['action'][index-2]),'cooldown':round(float(part['features'][index-1,393])*32),
           'action':int(part['action'][index-1]),'mask':int(part['mask'][index-1])}
    previous=int(part['action'][index-1]);cooldown=round(float(part['features'][index,393])*32)
    target=OUT/'states'/f"seed-{row['seed']}"
    with PhaseLogicEnv(BINARY,'/root/v400-data/game',target) as env:
        reset=env.reset(row['seed']);assert reset==row['reset_state'] and env.reset_reply['hash']==row['reset_hash']
        _,info=env.sequence(prefix[:-2]);assert not info['terminated']
        env.observe(prime['previous'],prime['cooldown'],RECIPE)
        state,vector,actual_cooldown,tail,native=env.fast_step(prime['action'],prime['mask'],prime['cooldown'],RECIPE,2)
        assert not tail['terminated'] and env.frames==len(prefix) and actual_cooldown==cooldown
        comparison={'max_observation_error':float(np.max(np.abs(vector-part['features'][index]))),
                    'different_indices':np.flatnonzero(vector!=part['features'][index]).tolist(),'state':state,'native':native}
        save_json(target/'comparison.json',comparison)
        assert np.array_equal(vector,part['features'][index]),comparison
        assert state['stage']==7 and state['player_state'] in item.get('allowed_states',[0]) and native['practice']==native['retries']==0
        np.save(target/'prefix.npy',prefix);np.save(target/'expected_observation.npy',vector)
    record={'seed':row['seed'],'source':str(source),'source_record_sha256':sha256(source/'episode.json'),
            'trajectory_sha256':row['trajectory_sha256'],'checkpoint_sha256':sha256(REFERENCE),'binary_sha256':sha256(BINARY),
            'frames':len(prefix),'source_decisions':index,'previous':previous,'cooldown':cooldown,'state':state,'native':native,
            'reset_state':reset,'reset_hash':row['reset_hash'],'recipe':row['recipe'],'audio':env.audio,
            'prefix_sha256':sha256(target/'prefix.npy'),'observation_sha256':sha256(target/'expected_observation.npy'),
            'sequence_seconds':info['seconds'],'prime_tail':prime,'shoot':item['shoot'],'folder':str(target),
            'scope':'actual past input replay, final2frames observed to restore ray motion history; no game-state writes; training teacher only'}
    save_json(target/'metadata.json',record)
    print('critical state reproduced',row['seed'],index,'observation522 exact',flush=True)
    return record


def collect(job):
    label,states,choice=job
    seeds=[r['seed'] for r in states]
    prefixes={r['seed']:(Path(r['folder']),REFERENCE) for r in states}
    actions={r['seed']:(choice//2)*4+r['shoot']*2+choice%2 for r in states} if choice is not None else None
    rows=batch_campaigns(BINARY,'/root/v400-data/game',OUT/label,seeds,CONTROLLER,RECIPE,
                         mode='branch_probe' if choice is not None else 'student',env_class=PhaseLogicEnv,
                         warm_prefixes=prefixes,first_actions=actions)
    for row in rows:
        assert row['end']!='frame_cap' and row['normal_cleared']==cleared(row['final_native_status'],row['visited_stages'])
        assert row['final_native_status']['retries']==row['final_native_status']['practice']==0
        if actions is not None:
            assert row['mode']=='branch_probe' and row['forced_first_action']==actions[row['seed']]
    record={'choice':choice,'episodes':rows,'summary':summary(rows),'purpose':'teacher continuation labels, not deployed-policy or held-out success'}
    save_json(OUT/f'{label}.json',record);return choice,record


def main():
    OUT.mkdir(exist_ok=False);torch.set_num_threads(1)
    for relative in ('tools/rl/v1058_terminal_branch_teacher.py','tools/rl/v985_fast_campaign.py',
                     'touhou_rl/training_arena/logic.py','touhou_rl/training_arena/phase_logic.py'):
        target=OUT/'sources'/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/relative,target)
    started=time.monotonic();chosen=[]
    while len(chosen)<8:
        chosen=[]
        for path in sorted(Path('.tmp_v1057_diverse_prefix_collection_20261130/reference').glob('campaign-*/episode.json')):
            row=json.loads(path.read_text())
            if row['normal_cleared'] or row['end']=='frame_cap' or 7 not in row['visited_stages']:continue
            with np.load(path.with_name('trajectory.npz'),allow_pickle=False) as data:
                x=data['features'].copy();dead=data['native_deaths_delta'].copy();stages=data['stage'].copy();actions=data['action'].copy()
            hit=(x[:,8]>.5)&np.r_[x[1:,10]>.5,row['final_state']['player_state']==2]
            events=np.flatnonzero((dead>0)&(stages==7))
            if not len(events):continue
            hits=np.flatnonzero(hit&(stages==7)&(np.arange(len(x))<=events[-1]))
            if not len(hits):continue
            onset=int(hits[-1]);candidates=np.flatnonzero((np.arange(len(x))>=max(2,onset-4))&(np.arange(len(x))<=onset)&(x[:,8]>.5)&(stages==7))
            if not len(candidates):continue
            index=int(candidates[0]);chosen.append({'seed':row['seed'],'source':str(path.parent),'index':index,'shoot':int(actions[index]//2%2),
                                                  'hit_onset_index':onset,'last_native_death_index':int(events[-1]),'source_normal_cleared':False})
            if len(chosen)==8:break
        if len(chosen)<8:
            if time.monotonic()-started>1800:raise TimeoutError('not enough completed real failure trajectories for teacher pilot')
            print('waiting for8 completed real failure states',len(chosen),flush=True);time.sleep(30)
    assert len({r['seed'] for r in chosen})==8 and all(r['seed']<38000 for r in chosen)
    save_json(OUT/'plan.json',{'states':chosen,'reference_sha256':sha256(REFERENCE),'controller_sha256':sha256(CONTROLLER),
              'binary_sha256':sha256(BINARY),'action_choices':36,'forced_duration_frames':2,
              'choices':'18 native movement/focus choices x Bomb on/off; recorded baseline shoot bit retained for forced2frames',
              'objective':'raw complete natural Normal clear1/failure0 after remaining frozen controller; no short survival proxy',
              'scope':'teacher future branching only during training; not student performance, not final64; no resource writes'})
    with ProcessPoolExecutor(max_workers=2) as pool:states=list(pool.map(build_state,chosen))
    save_json(OUT/'states.json',{'states':states})
    _,baseline=collect(('baseline',states,None));parity=[]
    for row,state in zip(baseline['episodes'],states):
        source=Path(state['source']);target=OUT/'baseline'/f"campaign-{row['seed']}"
        with np.load(source/'trajectory.npz',allow_pickle=False) as data:original={key:data[key].copy() for key in ('features','action','mask','frame','stage','native_deaths_delta','native_bombs_spent','native_stage_change','reward')}
        with np.load(target/'trajectory.npz',allow_pickle=False) as data:actual={key:data[key].copy() for key in original}
        index=state['source_decisions'];equal={key:np.array_equal(original[key][index:],actual[key]) for key in original}
        assert all(equal.values()),(row['seed'],equal)
        original_record=json.loads((source/'episode.json').read_text())
        assert row['final_native_status']==original_record['final_native_status'] and row['normal_cleared']==original_record['normal_cleared']
        differences={key:[original_record['final_state'][key],value] for key,value in row['final_state'].items() if value!=original_record['final_state'][key]}
        assert set(differences).issubset({'stage_generation'}),differences
        parity.append({'seed':row['seed'],'equal':equal,'remaining_decisions':row['decisions'],'observer_origin_differences':differences})
    save_json(OUT/'baseline_verified.json',{'cases':parity,'scope':'all8 original suffix trajectories exactly reproduced before interventions'})
    outcomes={}
    with ProcessPoolExecutor(max_workers=2) as pool:
        pending=[pool.submit(collect,(f'choice-{choice}',states,choice)) for choice in range(36)]
        for future in as_completed(pending):
            choice,record=future.result();outcomes[str(choice)]=record
            save_json(OUT/'progress.json',{'completed_choices':len(outcomes),'teacher_successes':sum(r['summary']['normal_clears'] for r in outcomes.values())})
            print('full-ending teacher choice',choice,record['summary']['normal_clears'],'/8',flush=True)
    labels=[]
    for state in states:
        scores=[int(next(row for row in outcomes[str(choice)]['episodes'] if row['seed']==state['seed'])['normal_cleared']) for choice in range(36)]
        labels.append({'seed':state['seed'],'observation_sha256':state['observation_sha256'],'source_decisions':state['source_decisions'],
                       'scores':scores,'mixed':0<sum(scores)<36,'winning_choices':[i for i,v in enumerate(scores) if v]})
    save_json(OUT/'results.json',{'states':states,'baseline_parity':parity,'labels':labels,'teacher_trials':288,
              'teacher_successes':sum(sum(r['scores']) for r in labels),'mixed_states':sum(r['mixed'] for r in labels),
              'scope':'full native ending labels for training, selected failure states; no deployed or independent success claim','goal_complete':False})
    print('terminal-action teacher complete',sum(sum(r['scores']) for r in labels),'/288','mixed states',sum(r['mixed'] for r in labels),flush=True)


if __name__=='__main__':main()
