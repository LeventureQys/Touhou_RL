"""Evaluate a training-derived confidence gate on the same saved6000-step student."""
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl.v1183_confident_resource_policy import ConfidentResourcePolicy
from tools.rl.v1058_terminal_branch_teacher import BINARY,RECIPE
from tools.rl.v904_logic_learning import save_json
from tools.rl.v985_fast_campaign import batch_campaigns
from tools.rl.v912_normal_campaign import summary
from touhou_rl.training_arena.resource_logic import ResourceLogicEnv
from touhou_rl.training_arena.logic import sha256


def main():
    torch.set_num_threads(1);out=Path('.tmp_v1184_confident_resource_evaluation_20261130');out.mkdir(exist_ok=False)
    for rel in ('tools/rl/v1184_confident_resource_evaluation.py','tools/rl/v1183_confident_resource_policy.py'):
        shutil.copy2(ROOT/rel,out/Path(rel).name)
    source=Path('.tmp_v1180_dense_resource_training_20261130/raw_policy.ts')
    actor=ConfidentResourcePolicy(source,sha256(source),1.);checkpoint=out/'policy.ts';jit=torch.jit.script(actor.eval());jit.save(str(checkpoint))
    with np.load('.tmp_v1178_resource_behavior_data_20261130/behavior.npz',allow_pickle=False) as d:
        x=torch.from_numpy(d['features'].copy());flags=d['changed'].copy();y=torch.from_numpy(d['action'].copy())
    with torch.inference_mode():assert torch.equal(jit(x[flags])[0].argmax(-1),y[flags])
    save_json(out/'plan.json',{'source_checkpoint':str(source),'source_sha256':sha256(source),'checkpoint_sha256':sha256(checkpoint),
              'new_optimizer_steps':0,'existing_optimizer_steps':6000,'minimum_advantage':1.,'all208_teacher_actions_preserved':True,
              'scope':'training-derived confidence gate; no future queries; cold full natural games only; first16 >=same reference before full128'})
    manifest=json.loads(Path('.tmp_v1089_diverse_training_reference_20261130/manifest.json').read_text());seeds=manifest['training_roots']
    assert manifest['usable'];reference_first16=sum(r['normal_cleared'] for r in manifest['reference_episodes'] if r['seed'] in seeds[:16]);rows=[]
    for start in range(0,16,8):
        rows.extend(batch_campaigns(BINARY,'/root/v400-data/game',out/'training',seeds[start:start+8],checkpoint,RECIPE,env_class=ResourceLogicEnv))
        save_json(out/'progress.json',{'summary':summary(rows)})
    if summary(rows)['normal_clears']<reference_first16:
        save_json(out/'results.json',{'early_training_gate_passed':False,'first16_reference':reference_first16,'training_summary':summary(rows),'goal_complete':False});return
    for start in range(16,128,8):
        rows.extend(batch_campaigns(BINARY,'/root/v400-data/game',out/'training',seeds[start:start+8],checkpoint,RECIPE,env_class=ResourceLogicEnv))
        save_json(out/'progress.json',{'summary':summary(rows)})
    training={'episodes':rows,'summary':summary(rows)};save_json(out/'training-results.json',training);development=None
    if training['summary']['normal_clears']>=manifest['reference_training_summary']['normal_clears']:
        roots=json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())['development_roots'];rows=[]
        for start in range(0,32,8):
            rows.extend(batch_campaigns(BINARY,'/root/v400-data/game',out/'development',roots[start:start+8],checkpoint,RECIPE,env_class=ResourceLogicEnv))
            save_json(out/'development-progress.json',{'summary':summary(rows)})
        development={'episodes':rows,'summary':summary(rows)}
    save_json(out/'results.json',{'training_summary':training['summary'],'development':development,'goal_complete':False})

if __name__=='__main__':main()
