"""Full-ending labels for up-to8frame legal action probes at verified states."""

from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl.v904_logic_learning import Recipe,save_json
from tools.rl.v912_normal_campaign import cleared,summary
from tools.rl.v985_fast_campaign import batch_campaigns
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv

OUT=Path('.tmp_v1060_macro_branch_teacher_20261130')
REFERENCE=Path('.tmp_v1008_phase_feature_training_20261130/masked/policy.ts')
CONTROLLER=Path('.tmp_v1038_terminal_group_update_20261130/initial.ts')
BINARY=Path('/root/v1004_native_phase_20261130/build/th08-sim')
RECIPE=Recipe(horizon=16,margin=4.,aim=.04,target_y=368.,bomb_margin=-2.)


def collect(job):
    choice,states=job;seeds=[s['seed'] for s in states]
    prefixes={s['seed']:(Path(s['folder']),REFERENCE) for s in states}
    actions={s['seed']:(choice//2)*4+s['shoot']*2+choice%2 for s in states}
    rows=batch_campaigns(BINARY,'/root/v400-data/game',OUT/f'choice-{choice}',seeds,CONTROLLER,RECIPE,
                         mode='branch_probe',env_class=PhaseLogicEnv,warm_prefixes=prefixes,first_actions=actions,forced_steps=4)
    for row in rows:
        assert row['end']!='frame_cap' and row['normal_cleared']==cleared(row['final_native_status'],row['visited_stages'])
        assert row['mode']=='branch_probe' and row['forced_first_action']==actions[row['seed']] and row['forced_action_steps']==4
        folder=OUT/f'choice-{choice}'/f"campaign-{row['seed']}"
        with np.load(folder/'trajectory.npz',allow_pickle=False) as data:
            assert np.all(data['action'][:min(4,row['decisions'])]==actions[row['seed']])
    result={'choice':choice,'episodes':rows,'summary':summary(rows),'scope':'macro teacher labels only; not student or held-out success'}
    save_json(OUT/f'choice-{choice}.json',result);return choice,result


def main():
    OUT.mkdir(exist_ok=False);torch.set_num_threads(1)
    for relative in ('tools/rl/v1060_macro_branch_teacher.py','tools/rl/v985_fast_campaign.py','touhou_rl/training_arena/phase_logic.py','touhou_rl/training_arena/logic.py'):
        target=OUT/'sources'/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/relative,target)
    source=Path('.tmp_v1058_terminal_branch_teacher_20261130')
    states=json.loads((source/'states.json').read_text())['states']
    proof=json.loads((source/'baseline_verified.json').read_text())
    assert len(states)==len(proof['cases'])==8 and all(all(c['equal'].values()) for c in proof['cases'])
    for state in states:
        assert state['checkpoint_sha256']==sha256(REFERENCE) and state['binary_sha256']==sha256(BINARY)
        folder=Path(state['folder'])
        assert sha256(folder/'prefix.npy')==state['prefix_sha256'] and sha256(folder/'expected_observation.npy')==state['observation_sha256']
    save_json(OUT/'plan.json',{'reference_sha256':sha256(REFERENCE),'controller_sha256':sha256(CONTROLLER),'binary_sha256':sha256(BINARY),
              'states_sha256':sha256(source/'states.json'),'baseline_verification_sha256':sha256(source/'baseline_verified.json'),
              'states':states,'choices':36,'maximum_forced_decisions':4,'decision_frames':2,'maximum_forced_frames':8,
              'semantics':'18movement/focus x Bomb on/off, source shoot bit retained; observe every2frames to preserve ray history; frozen actor continues afterward',
              'objective':'raw complete Normal ending1/failure0; no local survival proxy','scope':'training teacher at selected failures; no student or final64 claim'})
    results={}
    with ProcessPoolExecutor(max_workers=2) as pool:
        pending=[pool.submit(collect,(choice,states)) for choice in range(36)]
        for future in as_completed(pending):
            choice,row=future.result();results[str(choice)]=row
            save_json(OUT/'progress.json',{'completed_choices':len(results),'teacher_successes':sum(r['summary']['normal_clears'] for r in results.values())})
            print('macro ending teacher',choice,row['summary']['normal_clears'],'/8',flush=True)
    labels=[]
    for state in states:
        scores=[int(next(r for r in results[str(choice)]['episodes'] if r['seed']==state['seed'])['normal_cleared']) for choice in range(36)]
        labels.append({'seed':state['seed'],'scores':scores,'mixed':0<sum(scores)<36,'winning_choices':[i for i,v in enumerate(scores) if v]})
    save_json(OUT/'results.json',{'labels':labels,'teacher_trials':288,'teacher_successes':sum(sum(r['scores']) for r in labels),
              'mixed_states':sum(r['mixed'] for r in labels),'scope':'actual full-ending macro teacher labels on selected training failures; not independent or student performance','goal_complete':False})
    print('macro teacher complete',sum(sum(r['scores']) for r in labels),'/288',flush=True)


if __name__=='__main__':main()
