"""Collect natural training campaigns and verify their frozen early inputs."""

from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl.v904_logic_learning import Recipe,save_json
from tools.rl.v912_normal_campaign import summary,cleared
from tools.rl.v985_fast_campaign import batch_campaigns
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv

OUT=Path('.tmp_v1057_diverse_prefix_collection_20261130')
SEED_START=36400
SEED_COUNT=64
REFERENCE=Path('.tmp_v1008_phase_feature_training_20261130/masked/policy.ts')
BINARY=Path('/root/v1004_native_phase_20261130/build/th08-sim')
RECIPE=Recipe(horizon=16,margin=4.,aim=.04,target_y=368.,bomb_margin=-2.)


def collect_and_verify(seeds):
    torch.set_num_threads(1)
    rows=batch_campaigns(BINARY,'/root/v400-data/game',OUT/'reference',seeds,REFERENCE,RECIPE,env_class=PhaseLogicEnv)
    model=torch.jit.load(str(REFERENCE)).eval();prefixes=[];unavailable=[]
    for row in rows:
        source=OUT/'reference'/f"campaign-{row['seed']}"
        assert row['checkpoint_sha256']==sha256(REFERENCE)
        assert row['normal_cleared']==cleared(row['final_native_status'],row['visited_stages'])
        assert row['final_native_status']['practice']==row['final_native_status']['retries']==0
        assert row['warm_prefix'] is None and row['start_stage']==0
        assert sha256(source/'trajectory.npz')==row['trajectory_sha256']
        if row['end']=='frame_cap':
            unavailable.append({'seed':row['seed'],'kind':'incomplete','source':str(source),
                                'record_sha256':sha256(source/'episode.json'),
                                'reason':'native campaign did not end within declared cap; not a completed gameplay failure'})
            continue
        with np.load(source/'trajectory.npz',allow_pickle=False) as data:
            part={key:data[key].copy() for key in ('features','action','mask','frame','stage','stochastic')}
        if not (part['stage']==7).any():
            # Do not silently discard an early failure or turn a cap into a loss.
            kind='native_early_failure' if row['final_native_status']['retry_menu'] or row['final_native_status']['supervisor']==9 else 'incomplete'
            unavailable.append({'seed':row['seed'],'kind':kind,'source':str(source),'record_sha256':sha256(source/'episode.json'),
                                'final_state':row['final_state'],'final_native_status':row['final_native_status']})
            continue
        index=int(np.flatnonzero(part['stage']==7)[0]);assert not part['stochastic'][:index].any()
        with torch.inference_mode():
            for start in range(0,index,512):
                x=torch.from_numpy(part['features'][start:min(start+512,index)]).float();logits,_=model(x)
                top=logits.topk(2,dim=-1).values
                for i in torch.nonzero(top[:,0]-top[:,1]<.0001).flatten().tolist():logits[i]=model(x[i])[0]
                assert np.array_equal(logits.argmax(-1).numpy(),part['action'][start:start+len(x)])
        prefix=np.repeat(part['mask'][:index],np.diff(np.r_[0,part['frame'][:index]])).astype(np.uint16)
        previous=int(part['action'][index-1]);cooldown=round(float(part['features'][index,393])*32)
        event=next(e for e in row['events'] if e['event']=='stage_enter' and e['frame']==len(prefix) and e['state']['stage']==7)
        target=OUT/'cache'/f"seed-{row['seed']}"
        with PhaseLogicEnv(BINARY,'/root/v400-data/game',target) as env:
            reset=env.reset(row['seed']);assert reset==row['reset_state'] and env.reset_reply['hash']==row['reset_hash']
            state,info=env.sequence(prefix);assert not info['terminated'] and env.frames==len(prefix)
            state,vector,_=env.observe(previous,cooldown,RECIPE);native=env.status()
            differences={key:[event['state'][key],value] for key,value in state.items() if event['state'][key]!=value}
            assert set(differences).issubset({'stage_generation'}),differences
            assert native==event['native'] and np.array_equal(vector,part['features'][index])
            np.save(target/'prefix.npy',prefix);np.save(target/'expected_observation.npy',vector);np.save(target/'native_hashes.npy',info['hashes'])
        meta={'seed':row['seed'],'source':str(source),'source_record_sha256':sha256(source/'episode.json'),
              'trajectory_sha256':row['trajectory_sha256'],'checkpoint_sha256':sha256(REFERENCE),'binary_sha256':sha256(BINARY),
              'frames':len(prefix),'source_decisions':index,'previous':previous,'cooldown':cooldown,'state':state,'native':native,
              'reset_state':reset,'reset_hash':row['reset_hash'],'recipe':row['recipe'],'audio':env.audio,
              'prefix_sha256':sha256(target/'prefix.npy'),'observation_sha256':sha256(target/'expected_observation.npy'),
              'native_hashes_sha256':sha256(target/'native_hashes.npy'),'sequence_seconds':info['seconds'],
              'observer_origin_differences':differences,'folder':str(target),
              'scope':'actual complete training reference and verified frozen early inputs; no state/resource writes; not final acceptance'}
        save_json(target/'metadata.json',meta);prefixes.append(meta)
        print('new training prefix verified',row['seed'],len(prefix),'frames',flush=True)
    return {'episodes':rows,'prefixes':prefixes,'unavailable':unavailable}


def main():
    OUT.mkdir(exist_ok=False);torch.set_num_threads(1)
    sources={}
    for relative in ('tools/rl/v1057_diverse_prefix_collection.py','tools/rl/v985_fast_campaign.py',
                     'touhou_rl/training_arena/logic.py','touhou_rl/training_arena/phase_logic.py','touhou_rl/training_arena/fast_logic.py'):
        target=OUT/'sources'/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/relative,target);sources[relative]=sha256(ROOT/relative)
    seeds=list(range(SEED_START,SEED_START+SEED_COUNT));protocol=json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())
    assert not set(seeds).intersection(protocol['development_roots']) and max(seeds)<38000
    plan={'reference_sha256':sha256(REFERENCE),'binary_sha256':sha256(BINARY),'training_roots':seeds,'purpose':'training diversity; never final acceptance',
          'source_sha256':sources,'collection':'same frozen actor, full natural Normal starts and resources, no continues or prefixes',
          'verification':'all early neural actions independently recomputed; actual input replay must match522 observations and physical/resources/native flags',
          'unavailable_policy':'retain every early native failure; incomplete/capped records block use of the full manifest; no cherry-picking only successful prefixes'}
    save_json(OUT/'plan.json',plan);all_rows=[];prefixes=[];unavailable=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        pending=[pool.submit(collect_and_verify,seeds[start:start+8]) for start in range(0,len(seeds),8)]
        for future in as_completed(pending):
            part=future.result();all_rows.extend(part['episodes']);prefixes.extend(part['prefixes']);unavailable.extend(part['unavailable'])
            save_json(OUT/'progress.json',{'completed':len(all_rows),'verified_prefixes':len(prefixes),'unavailable':unavailable,'summary':summary(all_rows)})
            print('diverse training references',len(all_rows),'/',len(seeds),'verified prefixes',len(prefixes),'unavailable',len(unavailable),flush=True)
    all_rows.sort(key=lambda r:r['seed']);prefixes.sort(key=lambda r:r['seed'])
    assert {r['seed'] for r in all_rows}==set(seeds)
    manifest={'plan':plan,'training_roots':seeds,'prefixes':prefixes,'unavailable':unavailable,'reference_episodes':all_rows,
              'reference_training_summary':summary(all_rows),'usable':not any(r['kind']=='incomplete' for r in unavailable),
              'scope':'training dataset; reference score does not satisfy fresh final64; early failures remain represented'}
    save_json(OUT/'manifest.json',manifest)
    print('diverse references complete',summary(all_rows),'verified',len(prefixes),'unavailable',unavailable,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--start',type=int,default=SEED_START)
    parser.add_argument('--count',type=int,default=SEED_COUNT)
    args=parser.parse_args()
    if not 1<=args.count<=1024 or not 0<=args.start<args.start+args.count<=38000:
        parser.error('training seeds must fit below reserved final range38000, count1..1024')
    OUT=args.out;SEED_START=args.start;SEED_COUNT=args.count
    main()
