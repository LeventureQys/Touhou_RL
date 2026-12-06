"""Collect real32-frame alternative actions before4B/5 reference misses."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl.v904_logic_learning import save_json,action_mask
from tools.rl.v1058_terminal_branch_teacher import RECIPE,REFERENCE
from tools.rl.v1103_fork_teacher import BINARY,GAME
from tools.rl.v906_logic_rescue import AttachedBranches
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv
from touhou_rl.training_arena.fork_logic import ForkPhaseEnv
from touhou_rl.training_arena.logic import sha256

OUT=Path('.tmp_v1157_early_collision_panels_20261130')


def collect(item):
    source=Path(item['source']);row=json.loads((source/'episode.json').read_text());i=item['index']
    assert row['checkpoint_sha256']==sha256(REFERENCE) and sha256(source/'trajectory.npz')==row['trajectory_sha256']
    with np.load(source/'trajectory.npz',allow_pickle=False) as data:
        x=data['features'].copy();actions=data['action'].copy();masks=data['mask'].copy();frames=data['frame'].copy()
    prefix=np.repeat(masks[:i],np.diff(np.r_[0,frames[:i]])).astype(np.uint16)
    folder=OUT/f"seed-{row['seed']}-row-{i}";folder.mkdir()
    with PhaseLogicEnv(BINARY,GAME,folder/'parent') as parent:
        reset=parent.reset(row['seed']);assert reset==row['reset_state'] and parent.reset_reply['hash']==row['reset_hash']
        parent.sequence(prefix[:-2]);cd=round(float(x[i-1,393])*32)
        parent.observe(int(actions[i-2]),cd,RECIPE)
        state,short,cd,_,_=parent.fast_step(int(actions[i-1]),int(masks[i-1]),cd,RECIPE,2)
        assert np.array_equal(short,x[i]) and state['stage'] in (4,5) and state['player_state'] in (0,3)
        previous=int(actions[i-1]);other,long,reply=parent.observe(previous,cd,replace(RECIPE,horizon=32))
        assert state==other and int(reply['advanced'])==0
        vector=np.r_[short,long[339:393]];assert np.isfinite(vector).all()
        np.save(folder/'observation.npy',vector)
        engine=AttachedBranches(parent);digest=engine.hash();original=parent.state();template=engine.park()
        shoot=int(actions[i]//2%2);cases=[]
        for group in range(0,36,12):
            with ExitStack() as stack:
                slots=[]
                for choice in range(group,group+12):
                    env=stack.enter_context(ForkPhaseEnv(parent,template,folder/f'choice-{choice}'))
                    initial,actual,_=env.observe(previous,cd,RECIPE);assert initial==state and np.array_equal(actual,short)
                    slots.append({'env':env,'choice':choice,'action':(choice//2)*4+shoot*2+choice%2,
                                  'state':initial,'cd':cd,'first':None,'done':False,'native':env.status()})
                for step in range(16):
                    active=[s for s in slots if not s['done']]
                    tickets=[s['env'].submit_fast_step(s['action'],action_mask(s['action']),s['cd'],RECIPE,2) for s in active]
                    for slot,ticket in zip(active,tickets):
                        before=slot['state'];after,_,cooldown,info,native=slot['env'].receive_fast_step(ticket)
                        fatal=(before['player_state'] in (0,3) and after['player_state']==2 and after['bombs_remaining']<=0) or after['deaths']>state['deaths']
                        if fatal and slot['first'] is None:slot['first']=step
                        slot.update(state=after,cd=cooldown,native=native,done=info['terminated'] or native['supervisor']==9 or bool(native['retry_menu']))
                for slot in slots:
                    cases.append({'action':slot['action'],'choice':slot['choice'],'unsafe32':slot['first'] is not None,
                                  'first_native_hit_or_death_step':slot['first'],'final_state':slot['state'],'final_native':slot['native']})
            assert engine.hash()==digest and parent.state()==original
        result={'selection':item,'source_record_sha256':sha256(source/'episode.json'),'trajectory_sha256':row['trajectory_sha256'],
                'origin_state':state,'observation_sha256':sha256(folder/'observation.npy'),'cases':cases,
                'parent_unchanged':True,'scope':'real native32-frame outcomes only; not full-ending labels or student performance'}
        save_json(folder/'outcomes.json',result)
    print('early real collision panel',row['seed'],i,state['stage'],sum(r['unsafe32'] for r in cases),'/36 unsafe',flush=True)
    return str(folder)


def main():
    OUT.mkdir(exist_ok=False);shutil.copy2(__file__,OUT/'runner_source.py');selected=[]
    for seed in (36570,36540,36564,36602,36512,36505,36516,36503):
        source=Path('.tmp_v1089_diverse_training_reference_20261130/reference')/f'campaign-{seed}'
        row=json.loads((source/'episode.json').read_text())
        with np.load(source/'trajectory.npz',allow_pickle=False) as data:
            x=data['features'].copy();dead=data['native_deaths_delta'].copy();stages=data['stage'].copy()
        hits=np.flatnonzero(((x[:,8]>.5)|(x[:,11]>.5))&np.r_[x[1:,10]>.5,row['final_state']['player_state']==2])
        for miss in np.flatnonzero((dead>0)&np.isin(stages,[4,5])):
            candidates=hits[(hits<=miss)&(hits>=miss-64)&(stages[hits]==stages[miss])]
            onset=int(candidates[-1]) if len(candidates) else int(miss)
            eligible=np.flatnonzero((np.arange(len(x))>=max(2,onset-48))&(np.arange(len(x))<=onset-12)&
                                   np.isin(stages,[4,5])&((x[:,8]>.5)|(x[:,11]>.5)))
            if not len(eligible):continue
            index=int(eligible[-1])
            if any(r['seed']==seed and r['index']==index for r in selected):continue
            selected.append({'seed':seed,'source':str(source),'index':index,'stage':int(stages[index]),
                             'native_miss_row':int(miss),'observed_hit_row':onset})
    assert len(selected)>=12 and all(r['seed']<38000 for r in selected)
    save_json(OUT/'plan.json',{'states':selected,'binary_sha256':sha256(BINARY),'reference_sha256':sha256(REFERENCE),
              'forced_frames':32,'choices':36,'workers':2,'purpose':'resource preservation via actual4B/5 collision labels; all exposed training roots'})
    folders=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        pending=[pool.submit(collect,item) for item in selected]
        for future in as_completed(pending):
            folders.append(future.result());save_json(OUT/'progress.json',{'completed_states':len(folders),'planned_states':len(selected)})
    vectors=[];labels=[];records=[]
    for folder_name in folders:
        folder=Path(folder_name);row=json.loads((folder/'outcomes.json').read_text())
        assert sha256(folder/'observation.npy')==row['observation_sha256']
        vector=np.load(folder/'observation.npy',allow_pickle=False);target=np.full(72,-1.,np.float32)
        for case in row['cases']:target[case['action']]=float(case['unsafe32'])
        assert (target>=0).sum()==36;vectors.append(vector);labels.append(target)
        records.append({'folder':str(folder),'outcomes_sha256':sha256(folder/'outcomes.json'),'stage':row['origin_state']['stage']})
    np.savez_compressed(OUT/'macros.npz',features=np.stack(vectors),unsafe32=np.stack(labels))
    save_json(OUT/'manifest.json',{'panels':len(folders),'native_trials':len(folders)*36,'sources':records,
              'macros_sha256':sha256(OUT/'macros.npz'),'observation_features':576,
              'scope':'true early-stage macro32 data, no fake state/physics/resource writes, no full-ending claim'})


if __name__=='__main__':main()
