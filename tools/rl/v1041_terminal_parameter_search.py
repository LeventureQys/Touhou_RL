"""Paired deterministic full-Normal outcome search for a frozen-prefix actor."""

import argparse
import json
from pathlib import Path
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl.v904_logic_learning import Recipe,save_json
from tools.rl.v912_normal_campaign import summary,cleared
from tools.rl.v985_fast_campaign import batch_campaigns
from tools.rl.v1005_phase_policy import export_phase
from tools.rl.v1038_terminal_linear_policy import TerminalLinearPolicy
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv

OUT=Path('.tmp_v1041_terminal_parameter_search_20261130')
REFERENCE=Path('.tmp_v1008_phase_feature_training_20261130/masked/policy.ts')
BINARY=Path('/root/v1004_native_phase_20261130/build/th08-sim')
TRAIN=list(range(36000,36016))
RECIPE=Recipe(horizon=16,margin=4.,aim=.04,target_y=368.,bomb_margin=-2.)


def evaluate(job):
    label,checkpoint,threshold=job
    folder=OUT/label
    folder.mkdir(exist_ok=False)
    rows=[]
    prefixes={seed:(Path(f'.tmp_v1037_terminal_prefix_verified_20261130/seed-{seed}'),REFERENCE) for seed in TRAIN}
    for start in (0,8):
        rows.extend(batch_campaigns(BINARY,'/root/v400-data/game',folder/'episodes',TRAIN[start:start+8],
                                  checkpoint,RECIPE,env_class=PhaseLogicEnv,warm_prefixes=prefixes))
        save_json(folder/'progress.json',{'summary':summary(rows)})
        wins=sum(r['normal_cleared'] for r in rows)
        if wins+len(TRAIN)-len(rows)<threshold:
            record={'checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),'episodes':rows,
                    'summary':summary(rows),'early_rejected':True,'maximum_possible_wins':wins+len(TRAIN)-len(rows),
                    'incumbent_complete_wins':threshold,'purpose':'paired training objective; no held-out score'}
            save_json(folder/'results.json',record)
            return label,record
    for row in rows:
        assert row['end']!='frame_cap' and row['normal_cleared']==cleared(row['final_native_status'],row['visited_stages'])
        assert row['warm_prefix'] is not None and row['start_stage']==7
    record={'checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),'episodes':rows,
            'summary':summary(rows),'early_rejected':False,'purpose':'paired training objective; no held-out score'}
    save_json(folder/'results.json',record)
    return label,record


def main(args):
    global OUT
    OUT=args.out
    OUT.mkdir(exist_ok=False)
    sources={}
    for relative in ('tools/rl/v1041_terminal_parameter_search.py','tools/rl/v985_fast_campaign.py',
                     'tools/rl/v1038_terminal_linear_policy.py','tools/rl/v1005_phase_policy.py',
                     'touhou_rl/training_arena/phase_logic.py','touhou_rl/training_arena/fast_logic.py','touhou_rl/training_arena/logic.py'):
        target=OUT/'sources'/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/relative,target)
        sources[relative]=sha256(ROOT/relative)
    if args.phase_id is not None:
        relative='tools/rl/v1051_phase_linear_policy.py';target=OUT/'sources'/relative
        shutil.copy2(ROOT/relative,target);sources[relative]=sha256(ROOT/relative)
    if args.temporal_timescale is not None:
        assert args.phase_id is not None and args.temporal_timescale>0
        relative='tools/rl/v1054_temporal_phase_policy.py';target=OUT/'sources'/relative
        shutil.copy2(ROOT/relative,target);sources[relative]=sha256(ROOT/relative)
    started=time.monotonic()
    proof=args.parity
    while not proof.exists():
        if time.monotonic()-started>1800:raise TimeoutError('actual cached/online parity not verified')
        print('parameter search waiting for actual cached/online parity',flush=True)
        time.sleep(30)
    parity=json.loads(proof.read_text())
    assert len(parity['cases'])==2 and all(all(case['equal'].values()) and case['native_final_equal'] for case in parity['cases'])
    manifest=Path('.tmp_v1037_terminal_prefix_verified_20261130/manifest.json')
    cache=json.loads(manifest.read_text())
    assert cache['training_roots']==TRAIN
    protocol=json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())
    assert not set(TRAIN).intersection(protocol['development_roots']) and max(TRAIN)<38000
    torch.set_num_threads(1);torch.manual_seed(1041)
    def make_actor():
        if args.phase_id is None:return TerminalLinearPolicy(REFERENCE,sha256(REFERENCE))
        if args.temporal_timescale is not None:
            from tools.rl.v1054_temporal_phase_policy import TemporalPhasePolicy
            return TemporalPhasePolicy(REFERENCE,sha256(REFERENCE),args.phase_id,args.temporal_timescale)
        from tools.rl.v1051_phase_linear_policy import PhaseLinearPolicy
        return PhaseLinearPolicy(REFERENCE,sha256(REFERENCE),args.phase_id)
    initial=Path('.tmp_v1038_terminal_group_update_20261130/initial.ts')
    initial_state=torch.jit.load(str(initial)).state_dict()
    assert torch.all(initial_state['weights']==0)
    if args.actor_scales is not None:
        initial_state['scales']=torch.tensor(args.actor_scales,dtype=torch.float32)
    plan={'reference':str(REFERENCE),'reference_sha256':sha256(REFERENCE),'binary_sha256':sha256(BINARY),
          'initial_sha256':sha256(initial),'training_roots':TRAIN,'development_roots':protocol['development_roots'],
          'source_sha256':sources,'prefix_manifest_sha256':sha256(manifest),'parity_sha256':sha256(proof),
          'algorithm':'elitist antithetic multiscale parameter search; frozen deterministic greedy state policies',
          'generations':args.generations,'directions_per_generation':len(args.sigmas),'raw_scales':args.sigmas,'raw_bound':args.bound,'parameter_rng_seed':1041,
          'actor_scales':initial_state['scales'].tolist(),'active_dimensions':args.active_dimensions,
          'current_owned_main_context_id':args.phase_id,
          'temporal_timescale_frames':args.temporal_timescale,
          'temporal_semantics':'last2 coefficients become lateral sin/cos gains using current Boss timer; no Bomb/shoot residual' if args.temporal_timescale is not None else None,
          'fitness':'number of complete native Normal clears on identical16 training seeds; strict win-count improvements only; ties retain incumbent',
          'early_rejection':'stop only if all remaining paired training seeds cannot match incumbent wins',
          'sampling':'no action sampling; immutable candidate throughout every game; native resources and prefix inputs preserved',
          'scope':'training root reuse is optimization data; development/final separate; final remains fully online and needs61/64'}
    save_json(OUT/'plan.json',plan)
    current=OUT/'initial.ts'
    if args.actor_scales is None and args.phase_id is None:shutil.copy2(initial,current)
    else:
        actor=make_actor();actor.load_state_dict(initial_state);export_phase(actor,current)
    _,baseline=evaluate(('baseline',current,0))
    best=current;best_wins=baseline['summary']['normal_clears'];center=np.zeros(9,np.float32)
    print('parameter search baseline',baseline['summary'],flush=True)
    rng=np.random.default_rng(1041);history=[]
    for generation in range(1,args.generations+1):
        if best_wins==16:break
        candidates=[]
        for index,sigma in enumerate(args.sigmas):
            direction=rng.normal(size=9)
            direction[[i for i in range(9) if i not in args.active_dimensions]]=0
            direction/=np.sqrt(np.mean(direction*direction))
            for sign in (-1,1):
                raw=np.clip(center+sign*sigma*direction,-args.bound,args.bound).astype(np.float32)
                label=f'generation-{generation}-direction-{index}-sign-{sign}'
                checkpoint=OUT/f'{label}.ts'
                model=make_actor();model.load_state_dict(initial_state)
                with torch.no_grad():model.weights.copy_(torch.from_numpy(raw))
                export_phase(model,checkpoint)
                assert all(torch.equal(value,model.state_dict()[key]) for key,value in initial_state.items() if key!='weights')
                candidates.append({'label':label,'checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),
                                   'raw_weights':raw.tolist(),'direction':index,'sign':sign,'sigma':sigma})
        save_json(OUT/f'generation-{generation}-plan.json',{'generation':generation,'incumbent':str(best),'incumbent_wins':best_wins,'candidates':candidates})
        records={}
        with ProcessPoolExecutor(max_workers=2) as pool:
            futures=[pool.submit(evaluate,(item['label'],Path(item['checkpoint']),best_wins)) for item in candidates]
            for future in as_completed(futures):
                label,result=future.result();records[label]=result
                print('deterministic candidate',label,result['summary'],'early_rejected',result['early_rejected'],flush=True)
        for item in candidates:
            row=records[item['label']]
            if not row['early_rejected'] and row['summary']['normal_clears']>best_wins:
                best=Path(item['checkpoint']);best_wins=row['summary']['normal_clears'];center=np.asarray(item['raw_weights'],np.float32)
        record={'generation':generation,'candidates':candidates,'results':records,'selected':str(best),'training_wins':best_wins,'raw_weights':center.tolist()}
        history.append(record);save_json(OUT/f'generation-{generation}.json',record)
        save_json(OUT/'progress.json',{'selected':str(best),'training_wins':best_wins,'history':history,'goal_complete':False})
        print('parameter search generation',generation,'retained',best_wins,'/16',str(best),flush=True)
    rows=[]
    for start in range(0,32,8):
        rows.extend(batch_campaigns(BINARY,'/root/v400-data/game',OUT/'development',protocol['development_roots'][start:start+8],
                                   best,RECIPE,env_class=PhaseLogicEnv))
        save_json(OUT/'development-progress.json',{'summary':summary(rows)})
    save_json(OUT/'results.json',{'plan':plan,'baseline':baseline,'history':history,'selected':str(best),'selected_sha256':sha256(best),
              'training_wins':best_wins,'episodes':rows,'development':summary(rows),'goal_complete':False})
    print('deterministic parameter search development',summary(rows),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--parity',type=Path,required=True)
    parser.add_argument('--actor-scales',type=float,nargs=9)
    parser.add_argument('--sigmas',type=float,nargs='+',default=[.001,.003,.01,.03])
    parser.add_argument('--bound',type=float,default=.05)
    parser.add_argument('--generations',type=int,default=4)
    parser.add_argument('--active-dimensions',type=int,nargs='+',choices=range(9),default=list(range(9)))
    parser.add_argument('--phase-id',type=int)
    parser.add_argument('--temporal-timescale',type=float)
    main(parser.parse_args())
