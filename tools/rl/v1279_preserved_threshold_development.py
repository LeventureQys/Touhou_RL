"""Measure the already frozen0.95 counterpart; never borrow its sibling's score."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import shutil
import sys
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.rl.v1254_campaign_fast_rollouts import batch_campaigns
from tools.rl.v990_fast_rollout_audit import audit
from tools.rl.v1058_terminal_branch_teacher import BINARY,RECIPE,REFERENCE
from tools.rl.v904_logic_learning import save_json
from tools.rl.v912_normal_campaign import summary
from touhou_rl.training_arena.campaign_logic import CampaignLogicEnv
from touhou_rl.training_arena.logic import sha256

OUT=Path('.tmp_v1279_preserved_threshold_development_20261130')
SOURCE=Path('.tmp_v1260_paired_preserved_terminal_gate_20261130')
CHECKPOINT=SOURCE/'candidate-1/policy.ts'

def one(source):return audit(Path(source),CHECKPOINT,0)

def main():
    OUT.mkdir(exist_ok=False);shutil.copy2(__file__,OUT/'runner_source.py');torch.set_num_threads(1)
    model=torch.jit.load(str(CHECKPOINT)).eval();sibling=torch.jit.load(str(SOURCE/'candidate-0/policy.ts')).eval()
    assert model.threshold==.95 and sibling.threshold==.5
    assert model.state_dict().keys()==sibling.state_dict().keys()and all(torch.equal(v,sibling.state_dict()[k])for k,v in model.state_dict().items())
    seeds=json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())['development_roots']
    save_json(OUT/'plan.json',{'checkpoint':str(CHECKPOINT),'checkpoint_sha256':sha256(CHECKPOINT),'threshold':.95,
        'all_weights_equal_to_point5_sibling':True,'additional_optimizer_steps':0,'development_roots':seeds,
        'evaluation_order':'cold32 threshold diagnostic and independent audit; only if>=30 perform its own128 training-root evaluation before primary final selection',
        'source_policy_training_score_not_reused':True,'scope':'frozen hyperparameter calibration on existing exposed dev32; no final roots allocated or training on dev'})
    rows=[]
    for start in range(0,32,8):
        rows.extend(batch_campaigns(BINARY,'/root/v400-data/game',OUT/'development',seeds[start:start+8],CHECKPOINT,RECIPE,
            env_class=CampaignLogicEnv,inference_threads=2))
        save_json(OUT/'development-progress.json',{'summary':summary(rows)})
    development={'episodes':rows,'summary':summary(rows)};save_json(OUT/'development-results.json',development)
    with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn'))as pool:checks=list(pool.map(one,[str(OUT/'development'/f'campaign-{s}')for s in seeds]))
    folder=OUT/'development-audit';folder.mkdir();save_json(folder/'verification.json',{'checkpoint_sha256':sha256(CHECKPOINT),
        'episodes':checks,'decisions':sum(r['decisions']for r in checks),'rng_draws':0,'scope':'all32 actual natural cold threshold0.95 actions/rewards/nativeflags independently recomputed; no final64 allocation'})
    training=None
    if development['summary']['normal_clears']>=30:
        reference=json.loads(Path('.tmp_v1089_diverse_training_reference_20261130/manifest.json').read_text());roots=reference['training_roots']
        prefixes={r['seed']:(Path(r['folder']),REFERENCE)for r in reference['prefixes']}
        demos=json.loads((SOURCE/'candidate-1/selection-panel.json').read_text());assert demos['checkpoint_sha256']==sha256(CHECKPOINT)
        actual=list(demos['episodes']);remaining=[s for s in roots if s not in {r['seed']for r in actual}]
        for start in range(0,len(remaining),32):
            actual.extend(batch_campaigns(BINARY,'/root/v400-data/game',OUT/'training',remaining[start:start+32],CHECKPOINT,RECIPE,
                env_class=CampaignLogicEnv,warm_prefixes=prefixes,inference_threads=2))
            save_json(OUT/'progress.json',{'training_summary':summary(actual)})
        assert len(actual)==len({r['seed']for r in actual})==128;training={'episodes':actual,'summary':summary(actual)}
        save_json(OUT/'training-results.json',training)
    save_json(OUT/'results.json',{'checkpoint':str(CHECKPOINT),'checkpoint_sha256':sha256(CHECKPOINT),'development':development,
        'training':training,'qualification_ready':development['summary']['normal_clears']>=30 and training is not None and training['summary']['normal_clears']>=86,
        'final_allocated':False,'goal_complete':False})
    print('frozen0.95 diagnostic colddev',development['summary']['normal_clears'],'/32',flush=True)

if __name__=='__main__':main()
