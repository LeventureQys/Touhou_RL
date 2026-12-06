"""Measure the geometry forecast's value separately from learned classifiers."""
import json
from pathlib import Path
import sys

import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl.v1155_geometry_filter import GeometryFilterPolicy
from tools.rl.v1058_terminal_branch_teacher import REFERENCE,BINARY,RECIPE
from tools.rl.v904_logic_learning import save_json
from tools.rl.v985_fast_campaign import batch_campaigns
from tools.rl.v912_normal_campaign import summary
from touhou_rl.training_arena.dual_horizon import DualHorizonEnv
from touhou_rl.training_arena.logic import sha256


def main():
    torch.set_num_threads(1)
    out=Path('.tmp_v1156_geometry_filter_control_20261130');out.mkdir(exist_ok=False)
    manifest=json.loads(Path('.tmp_v1089_diverse_training_reference_20261130/manifest.json').read_text());assert manifest['usable']
    prefixes={r['seed']:(Path(r['folder']),REFERENCE) for r in manifest['prefixes']};seeds=manifest['training_roots']
    save_json(out/'plan.json',{'reference_sha256':sha256(REFERENCE),'thresholds_pixels':[-4.,0.,2.,4.,8.,12.],
              'purpose':'diagnostic hybrid control; learn no new neural weights; select scalar safety threshold using training outcomes only; no future engine query',
              'scope':'first16 training roots per threshold then selected full128; cannot claim a pure neural-learning improvement'})
    records=[]
    for i,threshold in enumerate((-4.,0.,2.,4.,8.,12.)):
        folder=out/f'candidate-{i}';folder.mkdir();model=GeometryFilterPolicy(REFERENCE,sha256(REFERENCE),threshold)
        checkpoint=folder/'policy.ts';script=torch.jit.script(model.eval());script.save(str(checkpoint))
        rows=[]
        for start in range(0,16,8):
            rows.extend(batch_campaigns(BINARY,'/root/v400-data/game',folder/'training',seeds[start:start+8],checkpoint,RECIPE,
                         env_class=DualHorizonEnv,warm_prefixes=prefixes))
        assert all('geometry safety filter' in r['action_source'] for r in rows)
        record={'checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),'threshold_pixels':threshold,'episodes':rows,'summary':summary(rows)}
        records.append(record);save_json(folder/'first16.json',record)
        print('hybrid geometry control',threshold,summary(rows)['normal_clears'],'/16',flush=True)
    selected=max(records,key=lambda r:(r['summary']['normal_clears'],-r['summary']['deaths']))
    save_json(out/'selection.json',{'selected':selected['checkpoint'],'candidates':records,'training_only':True})
    folder=Path(selected['checkpoint']).parent;rows=list(selected['episodes'])
    for start in range(16,128,8):
        rows.extend(batch_campaigns(BINARY,'/root/v400-data/game',folder/'training',seeds[start:start+8],selected['checkpoint'],RECIPE,
                         env_class=DualHorizonEnv,warm_prefixes=prefixes))
        save_json(folder/'progress.json',{'summary':summary(rows)})
    save_json(out/'results.json',{'selected':selected['checkpoint'],'selected_sha256':selected['checkpoint_sha256'],
              'training':{'episodes':rows,'summary':summary(rows)},'goal_complete':False,
              'scope':'explicit geometry-filter hybrid diagnostic, no future rollout at inference; not a pure neural student or fresh acceptance'})


if __name__=='__main__':main()
