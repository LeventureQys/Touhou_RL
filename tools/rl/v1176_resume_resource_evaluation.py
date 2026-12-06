"""Resume saved resource students with equivalent inactive auxiliary padding and cold games."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl.v1165_resource_collision_policy import ResourceCollisionPolicy
from tools.rl.v1058_terminal_branch_teacher import REFERENCE,BINARY,RECIPE
from tools.rl.v904_logic_learning import save_json
from tools.rl.v985_fast_campaign import batch_campaigns
from tools.rl.v912_normal_campaign import summary
from touhou_rl.training_arena.resource_logic import ResourceLogicEnv
from touhou_rl.training_arena.logic import sha256


def main(args):
    torch.set_num_threads(1);args.out.mkdir(exist_ok=False)
    proof=Path('.tmp_v1175_resource_observation_parity_20261130/verification.json');verified=json.loads(proof.read_text())
    assert verified['all_original522_equal'] and verified['all_active576_equal'] and verified['all_neural_actions_equal']
    assert verified['decisions']==68768 and verified['inactive_forecast_reads_skipped']==45816
    for rel in ('tools/rl/v1176_resume_resource_evaluation.py','tools/rl/v1165_resource_collision_policy.py',
                'tools/rl/v1149_dual_collision_policy.py','touhou_rl/training_arena/resource_logic.py',
                'touhou_rl/training_arena/dual_horizon.py','tools/rl/v985_fast_campaign.py'):
        p=args.out/'sources'/rel;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,p)
    plan=json.loads((args.source/'plan.json').read_text());saved=torch.load(args.source/'optimizer.pt',map_location='cpu',weights_only=False)
    assert saved['steps']==plan['optimizer_steps']==6000 and saved['plan_sha256']==sha256(args.source/'plan.json')
    assert plan['allowed_stages']==[4,5] and plan['allowed_player_states']==[0]
    reference=torch.jit.load(str(REFERENCE),map_location='cpu').eval()
    assert all(torch.equal(v,saved['model']['base.'+k]) for k,v in reference.state_dict().items())
    manifest=json.loads(Path('.tmp_v1089_diverse_training_reference_20261130/manifest.json').read_text());seeds=manifest['training_roots']
    assert manifest['usable'] and len(seeds)==128 and max(seeds)<38000
    reused=[];records=[]
    save_json(args.out/'plan.json',{'source':str(args.source),'source_plan_sha256':sha256(args.source/'plan.json'),
              'optimizer_sha256':sha256(args.source/'optimizer.pt'),'existing_optimizer_steps':6000,'new_optimizer_steps':0,
              'observation_parity_sha256':sha256(proof),'backend':ResourceLogicEnv.encoder_label,
              'scope':'same saved neural students and thresholds; reuse only completed cold games; all subsequent games cold from natural stage0, auxiliary54 is inactive padding outside4B/5 PS0; no old6B cache'})

    def evaluate(folder,checkpoint,roots,old_folder=None):
        rows=[];missing=[];identity=sha256(checkpoint)
        for seed in roots:
            old=old_folder/f'campaign-{seed}'/'episode.json' if old_folder else None
            if old is not None and old.exists():
                row=json.loads(old.read_text());assert row['seed']==seed and row['checkpoint_sha256']==identity
                assert row['warm_prefix'] is None and row['start_stage']==0 and row['mode']=='student' and row['stochastic_decisions']==0
                assert sha256(old.with_name('trajectory.npz'))==row['trajectory_sha256']
                rows.append(row);reused.append({'source':str(old),'record_sha256':sha256(old)})
            else:missing.append(seed)
        for start in range(0,len(missing),8):
            rows.extend(batch_campaigns(BINARY,'/root/v400-data/game',folder,missing[start:start+8],checkpoint,RECIPE,env_class=ResourceLogicEnv))
            save_json(folder.parent/'progress.json',{'summary':summary(rows),'reused_completed_cold_rows':len(reused)})
        assert {r['seed'] for r in rows}==set(roots) and len(rows)==len(roots)
        return rows

    for i,trigger in enumerate((.8,.95)):
        folder=args.out/f'candidate-{i}';folder.mkdir();old=args.source/f'candidate-{i}'
        checkpoint=old/'policy.ts'
        if checkpoint.exists():
            actor=torch.jit.load(str(checkpoint),map_location='cpu').eval()
            assert float(actor.trigger)==trigger and float(actor.safe)==.3 and actor.residual_stage==3
            assert actor.state_dict().keys()==saved['model'].keys()
            assert all(torch.equal(v,saved['model'][k]) for k,v in actor.state_dict().items())
        else:
            actor=ResourceCollisionPolicy(REFERENCE,sha256(REFERENCE),plan['allowed_phases'],trigger,.3);actor.load_state_dict(saved['model'])
            checkpoint=folder/'policy.ts';torch.jit.script(actor.eval()).save(str(checkpoint))
        rows=evaluate(folder/'training',checkpoint,seeds[:16],old/'training')
        row={'checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),'trigger':trigger,'safe':.3,'episodes':rows,'summary':summary(rows)}
        records.append(row);save_json(folder/'first16.json',row)
    selected=max(records,key=lambda r:(r['summary']['normal_clears'],-r['summary']['deaths']))
    save_json(args.out/'selection.json',{'selected':selected['checkpoint'],'candidates':records,'uses_training_only':True,'reused_episodes':reused})
    choice=records.index(selected);folder=args.out/f'candidate-{choice}';checkpoint=Path(selected['checkpoint'])
    rows=list(selected['episodes'])+evaluate(folder/'training',checkpoint,seeds[16:],args.source/f'candidate-{choice}'/'training')
    train={'episodes':rows,'summary':summary(rows)};save_json(folder/'results.json',train);development=None
    if train['summary']['normal_clears']>=manifest['reference_training_summary']['normal_clears']:
        roots=json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())['development_roots']
        rows=evaluate(args.out/'development',checkpoint,roots)
        development={'episodes':rows,'summary':summary(rows)}
    save_json(args.out/'results.json',{'selected':str(checkpoint),'selected_sha256':sha256(checkpoint),
              'training_summary':train['summary'],'development':development,'reused_episodes':reused,'goal_complete':False,
              'scope':'complete native natural cold evaluation of saved6000-step resource policy; no extra training or final acceptance claim'})

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    main(parser.parse_args())
