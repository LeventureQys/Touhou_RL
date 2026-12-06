"""Frozen native-observation Normal acceptance with independent output audit."""

import argparse
import json
from pathlib import Path
import shutil
import sys
import traceback
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

from tools.rl.v904_logic_learning import Recipe,load_policy,save_json
from tools.rl.v938_full_campaign_hashes import main as verify_full_hashes
from tools.rl.v985_fast_campaign import batch_campaigns
from tools.rl.v990_fast_rollout_audit import audit
from touhou_rl.training_arena.fast_logic import FastLogicEnv
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv
from touhou_rl.training_arena.dual_horizon import DualHorizonEnv
from touhou_rl.training_arena.resource_logic import ResourceLogicEnv
from touhou_rl.training_arena.campaign_logic import CampaignLogicEnv
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.stability import reserve_panel


def required_sources(backend):
    paths=['tools/rl/v1010_native_acceptance.py','tools/rl/v985_fast_campaign.py','tools/rl/v990_fast_rollout_audit.py',
           'tools/rl/v938_full_campaign_hashes.py','tools/rl/v904_logic_learning.py','tools/rl/v912_normal_campaign.py',
           'touhou_rl/training_arena/fast_logic.py','touhou_rl/training_arena/logic.py','touhou_rl/v400/gym/protocol.py',
           'touhou_rl/v400/gym/actions.py','touhou_rl/v400/labels/state.py','touhou_rl/spec.py',
           'tools/rl/v400_make_cfg.py','tools/rl/v431_audio_cfg_audit.py','touhou_rl/training_arena/stability.py',
           'configs/normal/stability_protocol.json','configs/normal/stability_expanded_protocol.json']
    if backend not in ('native394-v1','native522-phase-v1','native576-dual-v1','native576-resource-v1','native576-campaign-v1'):
        raise ValueError('unrecognized frozen observation backend')
    if backend in ('native522-phase-v1','native576-dual-v1','native576-resource-v1','native576-campaign-v1'):
        paths.append('touhou_rl/training_arena/phase_logic.py')
    if backend in ('native576-dual-v1','native576-resource-v1','native576-campaign-v1'):
        paths.append('touhou_rl/training_arena/dual_horizon.py')
    if backend=='native576-resource-v1':paths.append('touhou_rl/training_arena/resource_logic.py')
    if backend=='native576-campaign-v1':paths.append('touhou_rl/training_arena/campaign_logic.py')
    return paths


def natural_start(row):
    expected={'stage':0,'lives_remaining':2.,'bombs_remaining':3.,'deaths':0.,'player_power':0.,'difficulty':1,'character':0,'shot_type':0}
    assert all(row['reset_state'][key]==value for key,value in expected.items()),row['reset_state']
    assert row['start_stage']==0 and row['warm_prefix'] is None and row['mode']=='student' and row['stochastic_decisions']==0
    assert row['final_native_status']['retries']==row['final_native_status']['practice']==0


def main(args):
    config=json.loads(args.config.read_text());checkpoint=Path(config['checkpoint']);binary=Path(config['binary'])
    assert sha256(checkpoint)==config['checkpoint_sha256'] and sha256(binary)==config['binary_sha256']
    assert sha256(args.reference)==config['draw_reference_sha256']
    assert {'th08.dat','thbgm.dat'}.issubset(config['game_assets'])
    assert set(config['game_assets']).issubset({'th08.dat','thbgm.dat','score.dat','modern-files.txt'})
    assert all(sha256(args.game/name)==expected for name,expected in config['game_assets'].items())
    env_class={'native394-v1':FastLogicEnv,'native522-phase-v1':PhaseLogicEnv,
               'native576-dual-v1':DualHorizonEnv,'native576-resource-v1':ResourceLogicEnv,
               'native576-campaign-v1':CampaignLogicEnv}[config['backend']]
    model=load_policy(checkpoint);assert int(model.input_features)==env_class.observation_size
    assert set(config['source_sha256'])==set(required_sources(config['backend']))
    for relative,expected in config['source_sha256'].items():assert sha256(ROOT/relative)==expected,relative
    qualification=json.loads((args.development_audit/'verification.json').read_text())
    assert qualification['checkpoint_sha256']==config['checkpoint_sha256']
    protocol=json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())
    rows=qualification['episodes'];assert len(rows)==32 and {r['seed'] for r in rows}==set(protocol['development_roots'])
    assert all(r['stochastic_probabilities_checked']==0 and r['native_flags_valid'] and r['reward_recomputed'] for r in rows)
    for item in rows:
        path=Path(item['source'])/'episode.json';assert sha256(path)==item['record_sha256']
        record=json.loads(path.read_text());natural_start(record)
        assert record['observation_encoder']==env_class.encoder_label
        assert record['observation_features']==env_class.observation_size
    successes=sum(r['normal_cleared'] for r in rows)
    if successes<30:
        print('native acceptance not allocated: audited development',successes,'/32 below 30/32 qualification',flush=True)
        return 2
    # No final root is allocated or exposed before qualification succeeds.
    args.out.mkdir(parents=True,exist_ok=False);shutil.copy2(__file__,args.out/'runner_source.py');shutil.copy2(args.config,args.out/'frozen_config.json')
    for relative in config['source_sha256']:
        target=args.out/'sources'/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/relative,target)
    allocation=reserve_panel(args.registry,checkpoint,sha256(checkpoint),sha256(binary));seeds=allocation['seeds']
    assert len(seeds)==len(set(seeds))==64 and not set(seeds).intersection(protocol['development_roots'])
    plan={'allocation':allocation,'config':config,'config_sha256':sha256(args.config),'qualification_sha256':sha256(args.development_audit/'verification.json'),
          'goal':'same frozen native-observation policy; >=61/64 and each panel >=30/32; full natural no-continue Normal endings',
          'early_stop':'stop scheduling after any completed batch makes the criterion impossible; all allocated roots remain exposed'}
    save_json(args.out/'plan.json',plan);episodes=[];batches=[0,0];losses=[0,0]
    recipe=Recipe(**config['recipe'])
    try:
        for start in range(0,64,args.batch):
            end=min(start+args.batch,32 if start<32 else 64)
            panel=start//32
            current=batch_campaigns(binary,args.game,args.out/'episodes',seeds[start:end],checkpoint,recipe,cap=config['cap'],env_class=env_class)
            for row in current:natural_start(row)
            episodes.extend(current)
            batches[panel]+=sum(row['normal_cleared'] for row in current);losses[panel]+=sum(not row['normal_cleared'] for row in current)
            save_json(args.out/'progress.json',{'episodes':episodes,'batch_clears':batches,'losses':losses,'observed':len(episodes)})
            print('native final panel',len(episodes),'observed',batches,'clears',losses,'losses',flush=True)
            if sum(losses)>3 or max(losses)>2:break
    except BaseException:
        save_json(args.out/'results.json',{'plan':plan,'episodes':episodes,'status':'technical_failure','passed':False,'goal_complete':False,
                  'error':traceback.format_exc(),'all_allocated_roots_retired':seeds})
        raise
    frozen=sha256(checkpoint)==config['checkpoint_sha256'] and sha256(binary)==config['binary_sha256']
    frozen=frozen and all(sha256(ROOT/relative)==expected for relative,expected in config['source_sha256'].items())
    frozen=frozen and all(sha256(args.game/name)==expected for name,expected in config['game_assets'].items())
    assert frozen,'frozen inference source identity changed during final evaluation'
    passed=len(episodes)==64 and sum(batches)>=61 and min(batches)>=30
    result={'plan':plan,'episodes':episodes,'batch_clears':batches,'observed':len(episodes),'passed':False,'criterion_passed':passed,
            'unrun_but_retired_roots':seeds[len(episodes):],'goal_complete':False,'status':'awaiting_independent_audit' if passed else 'failed'}
    save_json(args.out/'results.json',result)
    if not passed:return 0
    # Same frozen checkpoint recomputed against every actual final observation.
    audited=[audit(args.out/'episodes'/f"campaign-{row['seed']}",checkpoint,0) for row in episodes]
    save_json(args.out/'independent_actions.json',{'episodes':audited,'checkpoint_sha256':sha256(checkpoint),
              'decisions':sum(row['decisions'] for row in audited),'all_native_flags_valid':True})
    successful=[args.out/'episodes'/f"campaign-{row['seed']}" for row in episodes if row['normal_cleared']]
    verify_full_hashes(SimpleNamespace(binary=binary,reference=args.reference,game=args.game,out=args.out/'full_hashes',sources=successful[:2]))
    assert sha256(checkpoint)==config['checkpoint_sha256'] and sha256(binary)==config['binary_sha256']
    assert all(sha256(ROOT/path)==expected for path,expected in config['source_sha256'].items())
    assert all(sha256(args.game/name)==expected for name,expected in config['game_assets'].items())
    result.update(passed=True,status='passed_independently_verified',action_audit_sha256=sha256(args.out/'independent_actions.json'),
                  full_hash_audit_sha256=sha256(args.out/'full_hashes/verification.json'))
    save_json(args.out/'results.json',result)
    print('native stability acceptance independently verified',batches,'/64',flush=True)
    return 0


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('config','game','reference','development-audit','out'):parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--registry',type=Path,default=Path('.tmp_v955_acceptance_registry_20261130'))
    parser.add_argument('--batch',type=int,choices=(1,2,4,8),default=8)
    sys.exit(main(parser.parse_args()))
