"""Select a saved gate on training labels, prove known-win actions, then evaluate."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import multiprocessing
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.rl.v1263_expert_aware_policy import ExpertAwareCampaignPolicy
from tools.rl.v1261_campaign_update_audit import main as audit_update
from tools.rl.v1254_campaign_fast_rollouts import batch_campaigns
from tools.rl.v990_fast_rollout_audit import audit
from tools.rl.v1058_terminal_branch_teacher import BINARY,RECIPE
from tools.rl.v904_logic_learning import save_json
from tools.rl.v912_normal_campaign import summary
from touhou_rl.training_arena.campaign_logic import CampaignLogicEnv
from touhou_rl.training_arena.logic import sha256

SOURCE=Path('.tmp_v1298_campaign_preservation_gate_20261201')
DATA=Path('.tmp_v1298_campaign_preservation_data_20261201')
WIN=Path('.tmp_v1297_winning_campaign_disagreements_20261201')
BODY=Path('.tmp_v1290_incremental_body_training_20261201/raw_policy.ts')


def one(job):
    source,checkpoint=job
    return audit(Path(source),Path(checkpoint),0)


def main(args):
    args.out.mkdir(exist_ok=False);torch.set_num_threads(1)
    shutil.copy2(__file__,args.out/Path(__file__).name)
    meta=json.loads((DATA/'manifest.json').read_text());old=json.loads((SOURCE/'update.json').read_text())
    available=[r for r in old['metrics']if(SOURCE/f'checkpoint-step-{r["step"]}.pt').is_file()]
    def rank(r):
        return(meta['positive']-r['positive_above_point95']+r['effective_negative_above_point95'],
               r['effective_negative_above_point95'],-r['minimum_positive_logit'],r['step'])
    selected=min(available,key=rank)
    assert rank(selected)[0]==0,'No saved snapshot satisfies all0.95 training labels; refine instead of claiming coverage'
    origin=SOURCE/f'checkpoint-step-{selected["step"]}.pt'
    saved=torch.load(origin,map_location='cpu',weights_only=False)
    assert saved['steps']==selected['step']
    actor=ExpertAwareCampaignPolicy(BODY,sha256(BODY)).eval();actor.load_state_dict(saved['model'])
    assert {int(v['step'])for v in saved['optimizer']['state'].values()}=={selected['step']}
    shutil.copy2(SOURCE/'initial.ts',args.out/'initial.ts')
    save_json(args.out/'plan.json',{'optimizer_steps':selected['step'],'additional_optimizer_steps':0,
        'body_sha256':sha256(BODY),'data_manifest_sha256':sha256(DATA/'manifest.json'),
        'source_checkpoint':str(origin),'source_checkpoint_sha256':sha256(origin),'selected_training_metric':selected,
        'selection_rule':'among saved1000step snapshots, minimize0.95 positiveFN+negativeFP, thennegativeFP, maximize minimumpositive margin; no dev selection',
        'scope':'saved optimizer identity, no additionalSGD; verify all known-winning potential changes before natural native evaluation'})
    torch.save({**saved,'plan_sha256':sha256(args.out/'plan.json')},args.out/'optimizer.pt')
    torch.jit.script(actor).save(str(args.out/'raw_policy.ts'))
    save_json(args.out/'update.json',{'optimizer_steps':selected['step'],'additional_optimizer_steps':0,
        'checkpoint_sha256':sha256(args.out/'raw_policy.ts'),'selected_metric':selected})
    audit_update(SimpleNamespace(source=args.out,data=DATA,out=args.out/'update-audit',kind='campaign_gate',body=BODY))
    actor.threshold=.95;checkpoint=args.out/'policy.ts';model=torch.jit.script(actor);model.save(str(checkpoint))
    winning=json.loads((WIN/'manifest.json').read_text());checked=mismatches=0
    with torch.no_grad():
        for record in winning['sources']:
            path=Path(record['filtered_path']);assert sha256(path)==record['filtered_sha256']
            with np.load(path,allow_pickle=False)as d:x=d['features'].copy();expected=d['reference_action'].copy()
            actual=[]
            for values in torch.from_numpy(x).split(256):
                logits=model(values)[0];top=logits.topk(2,dim=-1).values
                for i in torch.nonzero(top[:,0]-top[:,1]<1e-4).flatten().tolist():logits[i]=model(values[i])[0]
                actual.append(logits.argmax(-1).numpy())
            if actual:mismatches+=int((np.concatenate(actual)!=expected).sum())
            checked+=len(x)
    assert checked==winning['rows']and mismatches==0,(checked,mismatches)
    save_json(args.out/'winning_behavior_verification.json',{'checkpoint_sha256':sha256(checkpoint),
        'actual_potential_change_inputs_checked':checked,'recorded_winning_action_mismatches':mismatches,
        'all_original_active_states_preexamined':winning['all_winning_active_states_examined'],
        'scope':'all current-body potential changes on123known complete training wins; offline action coverage, not123 new native wins'})
    print('saved winning-preservation gate selected',selected['step'],'known action mismatches',mismatches,checked,flush=True)
    reference=json.loads(Path('.tmp_v1089_diverse_training_reference_20261130/manifest.json').read_text())
    roots=reference['training_roots'];rows=[]
    for start in range(0,128,8):
        rows.extend(batch_campaigns(BINARY,'/root/v400-data/game',args.out/'training',roots[start:start+8],checkpoint,RECIPE,
            env_class=CampaignLogicEnv,inference_threads=2))
        save_json(args.out/'training-progress.json',{'summary':summary(rows)})
        if start==8 and summary(rows)['normal_clears']<12:
            save_json(args.out/'results.json',{'first16_gate_passed':False,'training_summary':summary(rows),'goal_complete':False})
            return
    save_json(args.out/'training-results.json',{'episodes':rows,'summary':summary(rows)})
    development=None
    if summary(rows)['normal_clears']>=86:
        seeds=json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())['development_roots'];dev=[]
        for start in range(0,32,8):
            dev.extend(batch_campaigns(BINARY,'/root/v400-data/game',args.out/'development',seeds[start:start+8],checkpoint,RECIPE,
                env_class=CampaignLogicEnv,inference_threads=2))
            save_json(args.out/'development-progress.json',{'summary':summary(dev)})
        development={'episodes':dev,'summary':summary(dev)};save_json(args.out/'development-results.json',development)
        jobs=[(str(args.out/'development'/f'campaign-{s}'),str(checkpoint))for s in seeds]
        with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn'))as pool:checks=list(pool.map(one,jobs))
        (args.out/'development-audit').mkdir()
        save_json(args.out/'development-audit/verification.json',{'checkpoint_sha256':sha256(checkpoint),'episodes':checks,
            'decisions':sum(r['decisions']for r in checks),'rng_draws':0})
    save_json(args.out/'results.json',{'checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),
        'training_summary':summary(rows),'development':development,'final_allocated':False,'goal_complete':False})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    main(p.parse_args())
