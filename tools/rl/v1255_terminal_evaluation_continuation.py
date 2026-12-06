"""Resume the same frozen terminal actor with verified selective observations."""
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time
import numpy as np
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

OUT=Path('.tmp_v1255_terminal_evaluation_continuation_20261130')
OLD=Path('.tmp_v1243_wide_gate_refinement_20261130')
CHECKPOINT=OLD/'candidate-0/policy.ts'
IDENTITY='74e3f19202b1bb1454d160fac0f6bba2f151b95979934a98626e6b1264f3dfcd'
OWNER=426652

def audit_one(source):
    return audit(Path(source),CHECKPOINT,0)

def stop_own_evaluation():
    assert not (OLD/'results.json').exists(), 'already completed; preserve and use existing full results instead of restarting'
    update=json.loads((OLD/'update.json').read_text());assert update['optimizer_steps']==23000
    selection=json.loads((OLD/'selection.json').read_text());assert Path(selection['selected'])==CHECKPOINT
    artifacts=[OLD/'optimizer.pt',OLD/'raw_policy.ts',CHECKPOINT]
    before={str(p):sha256(p)for p in artifacts}
    proc=Path('/proc')/str(OWNER)
    assert proc.exists(),'owned evaluation process has finished; inspect existing results'
    command=(proc/'cmdline').read_bytes().split(b'\0')
    assert b'tools/rl/v1243_wide_gate_refinement.py' in command and (proc/'cwd').resolve()==ROOT.resolve()
    identity=(proc/'stat').read_text().split()[21]
    os.kill(OWNER,signal.SIGINT)
    deadline=time.monotonic()+40
    while proc.exists() and time.monotonic()<deadline:
        current=(proc/'stat').read_text().split()
        if current[2]=='Z':break
        assert current[21]==identity,'PID identity changed; stop touching it'
        time.sleep(.2)
    assert not proc.exists() or (proc/'stat').read_text().split()[2]=='Z','owned evaluation did not settle afterSIGINT'
    after={str(p):sha256(p)for p in artifacts};assert before==after
    save_json(OUT/'evaluation_switch.json',{'old_evaluation_pid':OWNER,'old_process_start_ticks':identity,
        'signal':'SIGINT','old_phase':'evaluation after actual23000 saved optimizer steps',
        'all_saved_optimizer_and_checkpoints_unchanged':True,'artifact_sha256':before,
        'scope':'stop only exact owned eval to adopt already verified observation optimization; all completed/partial files retained, no SGD restart'})

def main():
    OUT.mkdir(exist_ok=False);torch.set_num_threads(1)
    assert sha256(CHECKPOINT)==IDENTITY
    for name in ('.tmp_v1246_campaign_observation_parity_20261130','.tmp_v1253_terminal_observation_parity_20261130'):
        proof=json.loads((Path(name)/'verification.json').read_text())
        assert proof['all_original522_equal'] and proof['all_active576_equal'] and proof['all_neural_actions_equal']
        if '1253' in name:assert proof['checkpoint_sha256']==IDENTITY
    measured=json.loads(Path('.tmp_v1252_native_input_inference_benchmark_20261130/verification.json').read_text())
    assert any(r['checkpoint_sha256']==IDENTITY and r['threads']==2 and r['batch_size']==32 and r['recorded_action_mismatches']==0 for r in measured['records'])
    for source in (Path(__file__),ROOT/'tools/rl/v1254_campaign_fast_rollouts.py',ROOT/'touhou_rl/training_arena/campaign_logic.py'):
        shutil.copy2(source,OUT/source.name)
    save_json(OUT/'plan.json',{'checkpoint':str(CHECKPOINT),'checkpoint_sha256':IDENTITY,'additional_optimizer_steps':0,
        'previous_evaluation':str(OLD),'new_encoder':CampaignLogicEnv.encoder_label,'warm_training_batch':32,'cold_development_batch':16,
        'inference_threads':2,'development_inference_audit_threads':1,'training_gate_minimum':86,
        'qualification_gate':'32independently audited natural cold dev>=30 before final64 allocation',
        'scope':'same NN/checkpoint/recipe, reuse complete actual old evals with original encoder labels; all new dev uniformly natural cold CampaignEnv; no final roots'})
    stop_own_evaluation()
    manifest=json.loads(Path('.tmp_v1089_diverse_training_reference_20261130/manifest.json').read_text());roots=manifest['training_roots']
    prefixes={r['seed']:(Path(r['folder']),REFERENCE)for r in manifest['prefixes']}
    records=[];sources={}
    for seed in roots:
        folder=CHECKPOINT.parent/'training'/f'campaign-{seed}'
        if not (folder/'episode.json').exists():continue
        row=json.loads((folder/'episode.json').read_text());assert row['seed']==seed and row['checkpoint_sha256']==IDENTITY
        assert row['mode']=='student' and row['warm_prefix'] is not None and row['start_stage']==7
        assert row['observation_encoder']=='native522-v1+horizon32-risk54-v1' and row['observation_features']==576
        assert sha256(folder/'trajectory.npz')==row['trajectory_sha256']
        assert row['final_native_status']['practice']==row['final_native_status']['retries']==0
        records.append(row);sources[str(seed)]=str(folder)
    reused=len(records);assert reused>=47 and len({r['seed']for r in records})==reused
    save_json(OUT/'reused_episodes.json',{'checkpoint_sha256':IDENTITY,'source_episodes':sources,'summary':summary(records),
        'scope':'original complete actually evaluated episodes, labels and files untouched; not remeasured as new seeds'})
    remaining=[s for s in roots if str(s)not in sources]
    for start in range(0,len(remaining),32):
        selected=remaining[start:start+32]
        new=batch_campaigns(BINARY,'/root/v400-data/game',OUT/'training',selected,CHECKPOINT,RECIPE,
            env_class=CampaignLogicEnv,warm_prefixes=prefixes,inference_threads=2)
        records.extend(new)
        for seed in selected:sources[str(seed)]=str(OUT/'training'/f'campaign-{seed}')
        save_json(OUT/'progress.json',{'training_summary':summary(records),'reused_complete_episodes':reused,'source_episodes':sources})
    assert len(records)==len({r['seed']for r in records})==128
    training={'episodes':records,'summary':summary(records),'source_episodes':sources,'reused_complete_episodes':reused}
    save_json(OUT/'training-results.json',training);development=None
    if training['summary']['normal_clears']>=86:
        seeds=json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())['development_roots'];rows=[]
        assert len(seeds)==32 and not set(seeds)&set(roots)
        for start in range(0,32,16):
            rows.extend(batch_campaigns(BINARY,'/root/v400-data/game',OUT/'development',seeds[start:start+16],CHECKPOINT,RECIPE,
                env_class=CampaignLogicEnv,inference_threads=2))
            save_json(OUT/'development-progress.json',{'summary':summary(rows)})
        assert len(rows)==32 and all(r['warm_prefix']is None and r['start_stage']==0 and r['observation_encoder']==CampaignLogicEnv.encoder_label for r in rows)
        development={'episodes':rows,'summary':summary(rows)}
        save_json(OUT/'development-results.json',development)
        paths=[str(OUT/'development'/f'campaign-{s}')for s in seeds]
        with ProcessPoolExecutor(max_workers=3)as pool:checks=list(pool.map(audit_one,paths))
        folder=OUT/'development-audit';folder.mkdir()
        save_json(folder/'verification.json',{'checkpoint_sha256':IDENTITY,'episodes':checks,
            'decisions':sum(r['decisions']for r in checks),'rng_draws':0,
            'scope':'all32 actual natural cold dev NN actions, rewards and native flags independently recomputed with1thread; new CampaignEnv explicit, not final64 acceptance'})
    save_json(OUT/'results.json',{'checkpoint':str(CHECKPOINT),'checkpoint_sha256':IDENTITY,'training_summary':training['summary'],
        'development':development,'additional_optimizer_steps':0,'goal_complete':False})
    print('same frozen terminal continuation completed',training['summary']['normal_clears'],'dev',None if development is None else development['summary']['normal_clears'],flush=True)

if __name__=='__main__':main()
