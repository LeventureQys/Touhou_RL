"""Select proactive6B Bomb thresholds using paired full native Normal outcomes."""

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
from tools.rl.v912_normal_campaign import summary,cleared
from tools.rl.v985_fast_campaign import batch_campaigns
from tools.rl.v1005_phase_policy import export_phase
from tools.rl.v1045_proactive_bomb_policy import ProactiveBombPolicy
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv

OUT=Path('.tmp_v1046_proactive_bomb_search_20261130')
REFERENCE=Path('.tmp_v1008_phase_feature_training_20261130/masked/policy.ts')
BINARY=Path('/root/v1004_native_phase_20261130/build/th08-sim')
SEEDS=list(range(36000,36016))
RECIPE=Recipe(horizon=16,margin=4.,aim=.04,target_y=368.,bomb_margin=-2.)


def evaluate(job):
    label,checkpoint=job;rows=[]
    prefixes={seed:(Path(f'.tmp_v1037_terminal_prefix_verified_20261130/seed-{seed}'),REFERENCE) for seed in SEEDS}
    for start in (0,8):
        rows.extend(batch_campaigns(BINARY,'/root/v400-data/game',OUT/label/'episodes',SEEDS[start:start+8],checkpoint,
                                  RECIPE,env_class=PhaseLogicEnv,warm_prefixes=prefixes))
    for row in rows:assert row['normal_cleared']==cleared(row['final_native_status'],row['visited_stages']) and row['end']!='frame_cap'
    result={'checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),'episodes':rows,'training':summary(rows)}
    save_json(OUT/label/'results.json',result);return label,result


def main():
    OUT.mkdir(exist_ok=False);torch.set_num_threads(1);torch.manual_seed(1046)
    for relative in ('tools/rl/v1045_proactive_bomb_policy.py','tools/rl/v1046_proactive_bomb_search.py','tools/rl/v985_fast_campaign.py'):
        target=OUT/'sources'/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/relative,target)
    parity=Path('.tmp_v1042_terminal_prefix_parity_20261130/verification.json')
    proof=json.loads(parity.read_text());assert len(proof['cases'])==2 and all(all(c['equal'].values()) for c in proof['cases'])
    baseline_path=Path('.tmp_v1043_terminal_parameter_search_20261130/baseline/results.json')
    baseline=json.loads(baseline_path.read_text());assert len(baseline['episodes'])==16
    identity=sha256(REFERENCE)
    disabled=ProactiveBombPolicy(REFERENCE,identity);current=OUT/'disabled.ts';export_phase(disabled,current)
    model=torch.jit.load(str(current)).eval();old=torch.jit.load(baseline['checkpoint']).eval();equal_rows=0
    for row in baseline['episodes']:
        path=baseline_path.parent/'episodes'/f"campaign-{row['seed']}"/'trajectory.npz'
        assert sha256(path)==row['trajectory_sha256']
        with np.load(path,allow_pickle=False) as data:x=torch.from_numpy(data['features'].copy()).float()
        with torch.inference_mode():
            for chunk in x.split(512):
                assert torch.equal(model(chunk)[0],old(chunk)[0]);equal_rows+=len(chunk)
    save_json(OUT/'baseline_actor_equivalence.json',{'disabled_checkpoint_sha256':sha256(current),
              'original_checkpoint_sha256':baseline['checkpoint_sha256'],'all_actual_suffix_rows_exact':equal_rows,
              'source_baseline_sha256':sha256(baseline_path),'scope':'existing training baseline reused after actor-function equality; original records unchanged; no extra independent games'})
    candidates=[]
    for index,margin in enumerate((-6.,-2.,0.,2.,4.,8.,12.)):
        label=f'margin-{index}';checkpoint=OUT/f'{label}.ts'
        actor=ProactiveBombPolicy(REFERENCE,identity,margin,True);export_phase(actor,checkpoint)
        assert all(torch.equal(value,actor.base.state_dict()[key]) for key,value in disabled.base.state_dict().items())
        candidates.append({'label':label,'margin':margin,'checkpoint':str(checkpoint),'sha256':sha256(checkpoint)})
    plan={'reference_sha256':identity,'binary_sha256':sha256(BINARY),'training_roots':SEEDS,'candidates':candidates,
          'baseline_actual_actor_equivalence_sha256':sha256(OUT/'baseline_actor_equivalence.json'),'parity_sha256':sha256(parity),
          'scope':'deterministic paired whole-Normal objective; learning a current-risk proactive Bomb threshold; 6B only, previous stages frozen',
          'trigger':'ALIVE6B, Bombstock>0, cooldown0; max18 forecast clearances after4px safety margin below learned margin',
          'fitness':'complete native Normal clear count on same16 training seeds; strict improvements only; no stage-progress reward',
          'source_semantics':'no game-state writes; engine decides acceptance, stock cost and invulnerability; original deathbomb decisions retained outside proactive trigger',
          'development':'same exposed32 roots after selecting only on training; final61/64 remains separate fully online new seeds'}
    save_json(OUT/'plan.json',plan)
    records={}
    with ProcessPoolExecutor(max_workers=2) as pool:
        pending=[pool.submit(evaluate,(item['label'],Path(item['checkpoint']))) for item in candidates]
        for future in as_completed(pending):
            label,row=future.result();records[label]=row
            save_json(OUT/'progress.json',{'completed':{key:value['training'] for key,value in records.items()}})
            print('proactive Bomb training',label,row['training'],flush=True)
    best=current;wins=baseline['summary']['normal_clears'];selected_margin=None
    for item in candidates:
        if records[item['label']]['training']['normal_clears']>wins:
            wins=records[item['label']]['training']['normal_clears'];best=Path(item['checkpoint']);selected_margin=item['margin']
    protocol=json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text());rows=[]
    for start in range(0,32,8):
        rows.extend(batch_campaigns(BINARY,'/root/v400-data/game',OUT/'development',protocol['development_roots'][start:start+8],best,RECIPE,env_class=PhaseLogicEnv))
        save_json(OUT/'development-progress.json',{'summary':summary(rows)})
    save_json(OUT/'results.json',{'plan':plan,'training_results':records,'selected':str(best),'selected_sha256':sha256(best),
              'selected_margin':selected_margin,'training_wins':wins,'episodes':rows,'development':summary(rows),'goal_complete':False})
    print('proactive Bomb development',summary(rows),'selected margin',selected_margin,flush=True)


if __name__=='__main__':main()
