"""Measure the exact learned diverse weights without support restrictions."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl.v904_logic_learning import save_json
from tools.rl.v912_normal_campaign import summary
from tools.rl.v985_fast_campaign import batch_campaigns
from tools.rl.v1058_terminal_branch_teacher import REFERENCE,BINARY,RECIPE
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv
from touhou_rl.training_arena.logic import sha256


def main():
    out=Path('.tmp_v1113_diverse_raw_control_20261130');out.mkdir(exist_ok=False)
    checkpoint=Path('.tmp_v1107_diverse_teacher_training_20261130/raw_policy.ts')
    update=json.loads(checkpoint.with_name('update.json').read_text())
    assert sha256(checkpoint)==update['checkpoint_sha256'] and update['optimizer_steps']==6000
    manifest=json.loads(Path('.tmp_v1089_diverse_training_reference_20261130/manifest.json').read_text());assert manifest['usable']
    prefixes={m['seed']:(Path(m['folder']),REFERENCE) for m in manifest['prefixes']}
    save_json(out/'plan.json',{'checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),'training_roots':manifest['training_roots'],
              'purpose':'raw exact same6000step weights; training only then complete development if nonregression; no final seeds'})
    rows=[]
    for start in range(0,128,8):
        rows.extend(batch_campaigns(BINARY,'/root/v400-data/game',out/'training',manifest['training_roots'][start:start+8],checkpoint,
                     RECIPE,env_class=PhaseLogicEnv,warm_prefixes=prefixes))
        save_json(out/'progress.json',{'summary':summary(rows)})
    training={'episodes':rows,'summary':summary(rows)};save_json(out/'training.json',training)
    development=None
    if training['summary']['normal_clears']>=manifest['reference_training_summary']['normal_clears']:
        roots=json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())['development_roots'];rows=[]
        for start in range(0,32,8):
            rows.extend(batch_campaigns(BINARY,'/root/v400-data/game',out/'development',roots[start:start+8],checkpoint,RECIPE,env_class=PhaseLogicEnv))
            save_json(out/'development-progress.json',{'summary':summary(rows)})
        development={'episodes':rows,'summary':summary(rows)}
    save_json(out/'results.json',{'checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),
              'training':training,'development':development,'goal_complete':False})


if __name__=='__main__':main()
