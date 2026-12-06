"""Native full-game ablation of unsupervised invulnerable-state risk actions."""
import json
from pathlib import Path
import shutil
import sys
import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl.v1171_ordinary_state_forecast import OrdinaryStateForecast
from tools.rl.v1058_terminal_branch_teacher import REFERENCE,BINARY,RECIPE
from tools.rl.v904_logic_learning import save_json
from tools.rl.v985_fast_campaign import batch_campaigns
from tools.rl.v912_normal_campaign import summary
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv
from touhou_rl.training_arena.logic import sha256


def main():
    torch.set_num_threads(1);out=Path('.tmp_v1172_ordinary_state_evaluation_20261130');out.mkdir(exist_ok=False)
    for source in (__file__,str(ROOT/'tools/rl/v1171_ordinary_state_forecast.py')):shutil.copy2(source,out/Path(source).name)
    source=Path('.tmp_v1142_collision_training_20261130/candidate-0/policy.ts')
    model=OrdinaryStateForecast(source,sha256(source));checkpoint=out/'policy.ts';torch.jit.script(model.eval()).save(str(checkpoint))
    save_json(out/'plan.json',{'source_checkpoint':str(source),'source_sha256':sha256(source),'checkpoint_sha256':sha256(checkpoint),
              'scope':'no new gradient steps; controlled ablation using frozen learned head onlyPS0; all128 training roots before cold dev; macro605 source states allPS0'})
    manifest=json.loads(Path('.tmp_v1089_diverse_training_reference_20261130/manifest.json').read_text());assert manifest['usable']
    prefixes={r['seed']:(Path(r['folder']),REFERENCE) for r in manifest['prefixes']};seeds=manifest['training_roots'];rows=[]
    for start in range(0,128,8):
        rows.extend(batch_campaigns(BINARY,'/root/v400-data/game',out/'training',seeds[start:start+8],checkpoint,RECIPE,
                     env_class=PhaseLogicEnv,warm_prefixes=prefixes))
        save_json(out/'progress.json',{'summary':summary(rows)})
    training={'episodes':rows,'summary':summary(rows)};save_json(out/'training-results.json',training);development=None
    if training['summary']['normal_clears']>=manifest['reference_training_summary']['normal_clears']:
        seeds=json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())['development_roots'];rows=[]
        for start in range(0,32,8):
            rows.extend(batch_campaigns(BINARY,'/root/v400-data/game',out/'development',seeds[start:start+8],checkpoint,RECIPE,env_class=PhaseLogicEnv))
            save_json(out/'development-progress.json',{'summary':summary(rows)})
        development={'episodes':rows,'summary':summary(rows)}
    save_json(out/'results.json',{'training_summary':training['summary'],'development':development,'goal_complete':False})

if __name__=='__main__':main()
