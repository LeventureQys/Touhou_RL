"""Audit actual cached-prefix training trajectories without calling them final runs."""

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl.v904_logic_learning import action_mask,save_json
from tools.rl.v912_normal_campaign import cleared
from touhou_rl.training_arena.logic import sha256


def main(args):
    args.out.mkdir(exist_ok=False);shutil.copy2(__file__,args.out/'runner_source.py')
    result=json.loads((args.source/'results.json').read_text());checkpoint=Path(result['checkpoint'])
    assert sha256(checkpoint)==result['checkpoint_sha256']
    torch.set_num_threads(1);model=torch.jit.load(str(checkpoint)).eval()
    reference=Path('.tmp_v1008_phase_feature_training_20261130/masked/policy.ts')
    base=torch.jit.load(str(reference)).state_dict()
    assert model.residual_stage==7 and model.prefix_policy_sha256==sha256(reference)
    assert base.keys()==model.base.state_dict().keys()
    assert all(torch.equal(value,model.base.state_dict()[key]) for key,value in base.items())
    rows=[]
    for row in result['episodes']:
        folder=args.source/args.episode_subdir/f"campaign-{row['seed']}"
        assert sha256(folder/'trajectory.npz')==row['trajectory_sha256']
        assert json.loads((folder/'episode.json').read_text())==row
        assert row['checkpoint_sha256']==sha256(checkpoint)
        prefix=row['warm_prefix'];assert prefix is not None and row['start_stage']==7 and row['mode']=='student'
        meta_path=Path(prefix['folder'])/'metadata.json'
        assert sha256(meta_path)==prefix['metadata_sha256']
        meta=json.loads(meta_path.read_text());assert meta['seed']==row['seed'] and meta['checkpoint_sha256']==sha256(reference)
        assert sha256(meta_path.parent/'prefix.npy')==meta['prefix_sha256']
        assert sha256(meta_path.parent/'expected_observation.npy')==meta['observation_sha256']
        assert row['reset_state']==meta['reset_state'] and row['reset_hash']==meta['reset_hash']
        assert all(row['reset_state'][key]==value for key,value in {'stage':0,'lives_remaining':2.,'bombs_remaining':3.,'deaths':0.,'player_power':0.,'difficulty':1,'character':0,'shot_type':0}.items())
        assert row['normal_cleared']==cleared(row['final_native_status'],row['visited_stages'])
        assert row['final_native_status']['practice']==row['final_native_status']['retries']==0
        assert all(all(a[key]==0 for key in ('musicMode','playSounds','musicVolume','sfxVolume')) for a in row['audio'])
        with np.load(folder/'trajectory.npz',allow_pickle=False) as data:part={key:data[key].copy() for key in data.files}
        x=part['features'];n=len(x);assert n==row['decisions'] and not part['stochastic'].any()
        assert np.all(part['stage']==7)
        assert np.array_equal(part['mask'],np.asarray([action_mask(int(a)) for a in part['action']]))
        after=row['final_state']
        died=np.maximum(0,np.r_[x[1:,5]*4,after['deaths']]-x[:,5]*4)
        spent=np.maximum(0,x[:,3]*8-np.r_[x[1:,3]*8,after['bombs_remaining']])
        changed=np.r_[part['stage'][1:],after['stage']]!=part['stage']
        assert np.allclose(part['native_deaths_delta'],died,atol=1e-6,rtol=0)
        assert np.allclose(part['native_bombs_spent'],spent,atol=1e-6,rtol=0)
        assert np.array_equal(part['native_stage_change'],changed)
        advanced=np.diff(np.r_[prefix['frames'],part['frame']])
        reward=.00001*advanced-3*died-.03*spent+10*changed
        reward[-1]+=100 if row['normal_cleared'] else 0 if row['end']=='frame_cap' else -8
        assert np.allclose(part['reward'],reward,atol=2e-5,rtol=0)
        assert np.isclose(part['reward'].sum(),row['return'],atol=1e-5)
        with torch.inference_mode():
            for start in range(0,n,512):
                chunk=torch.from_numpy(x[start:start+512]).float();logits,_=model(chunk)
                top=logits.topk(2,dim=-1).values
                for i in torch.nonzero(top[:,0]-top[:,1]<.0001).flatten().tolist():logits[i]=model(chunk[i])[0]
                assert np.array_equal(logits.argmax(-1).numpy(),part['action'][start:start+len(chunk)]),(row['seed'],start)
        rows.append({'seed':row['seed'],'decisions':n,'normal_cleared':row['normal_cleared'],'raw_terminal_valid':True,
                     'prefix_metadata_sha256':prefix['metadata_sha256'],'source_record_sha256':sha256(folder/'episode.json')})
        print('cached training audited',row['seed'],n,row['normal_cleared'],flush=True)
    save_json(args.out/'verification.json',{'checkpoint_sha256':sha256(checkpoint),'episodes':rows,
              'decisions':sum(r['decisions'] for r in rows),'training_successes':sum(r['normal_cleared'] for r in rows),
              'frozen_full_base_equal':True,'scope':'cached training only; all suffix neural actions, native events, rewards, reset/prefix identity/audio verified; final qualification requires separate full-online32 audit'})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--episode-subdir',choices=('episodes','training'),default='episodes')
    main(parser.parse_args())
