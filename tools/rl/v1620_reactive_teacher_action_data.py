"""Export independently replayed training teacher decisions and counterfactuals."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl import v1148_dual_collision_features as replay
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from touhou_rl.training_arena.logic import sha256


def read(path):
    return json.loads(path.read_text())


def gather(job, allowed_seeds=range(37400,37432), retain_geometry_with_bombs=False):
    source, out, record = job
    episode = read(source/'episode.json')
    seed = record['seed']
    assert seed == episode['seed'] and seed in allowed_seeds
    assert sha256(source/'episode.json') == record['episode_sha256']
    assert sha256(source/'independent-audit'/'verification.json') == record['independent_replay_sha256']
    assert sha256(source/'trajectory.npz') == episode['trajectory_sha256']
    assert episode['checkpoint_sha256'] == sha256(REFERENCE) and episode['warm_prefix']['frames'] == 0
    with np.load(source/'trajectory.npz', allow_pickle=False) as trace:
        x, stages, actions, frames, corrected = (trace[k] for k in ('features','stage','action','frame','teacher_corrected'))
    arrivals = np.r_[0,frames[:-1]]
    logs = read(source/'queries.json')['queries']
    queried = {r['origin_frame']:r for r in logs if r['candidates']==37}
    items = []
    for path in (source/'query_labels').glob('q-*/outcomes.json'):
        panel = read(path)
        i = int(np.searchsorted(arrivals,panel['origin_frame']))
        assert arrivals[i]==panel['origin_frame'] and stages[i] in (4,5,7)
        obs = path.with_name('observation.npy')
        assert sha256(obs)==panel['observation_sha256']
        assert np.array_equal(x[i],np.load(obs,allow_pickle=False))
        assert panel['query_horizon_frames']==96 and panel['repair_trigger_frames']==32
        choices = panel['cases']
        assert len(choices)==37 and choices[0]['forced_action'] is None
        physical = [r['forced_action'] for r in choices[1:]]
        assert len(set(physical))==36 and all(0<=a<72 for a in physical)
        first_fatal = np.array([-r['score'][3] for r in choices],dtype=np.int16)
        assert ((0<=first_fatal)&(first_fatal<=49)).all() and first_fatal[0]<16
        assert all(c['decisions']<=48 for c in choices)
        selection = queried[panel['origin_frame']]
        selected = panel['selected_forced_action']
        assert selected==selection['selected_forced_action']
        if selected is not None:
            stop = i+selection['committed_decisions']
            assert 1<=stop-i<=4 and (actions[i:stop]==selected).all() and corrected[i:stop].all()
        else:
            assert not corrected[i]
        items.append((i,first_fatal,[-1]+physical,-1 if selected is None else selected))
    items.sort(key=lambda r:r[0])
    idx = np.array([r[0] for r in items],dtype=np.int32)
    assert len(idx)==len(set(idx))==len(queried)>0
    replay.OUT=out
    _, features_path = replay.attach((f'teacher-{seed}',source,idx,x[idx]), extra_training_seeds=allowed_seeds)
    with np.load(features_path,allow_pickle=False) as data:
        values=data['features'].copy()
        assert np.array_equal(data['source_indices'],idx) and np.array_equal(values[:,:522],x[idx])
    mobile = (values[:,8]>.5) | ((stages[idx]==7)&(values[:,11]>.5))
    active = mobile if retain_geometry_with_bombs else mobile & (values[:,3]==0)
    values[~active,522:]=0
    return {'seed':np.full(len(idx),seed,np.int32),'source_index':idx,'features':values,
        'stage':stages[idx],'native_first_fatal_step':np.stack([r[1] for r in items]),
        'physical_action':np.asarray([r[2] for r in items],dtype=np.int16),
        'teacher_selected_action':np.array([r[3] for r in items],dtype=np.int16)}


def main(teacher, out):
    identity()
    proof = read(teacher/'verification.json')
    assert proof['actual_roots']==2 and proof['training_only'] and proof['gradient_updates']==0
    rows = proof['rows']
    assert [r['seed'] for r in rows]==[37408,37409]
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/Path(__file__).name)
    save_json(out/'plan.json',{'teacher_proof_sha256':sha256(teacher/'verification.json'),
        'binary_sha256':sha256(BINARY),'Phi_sha256':sha256(REFERENCE),'training_only':True,
        'geometry_replay_source_sha256':sha256(replay.__file__),'SDL_AUDIODRIVER':'dummy',
        'query_protocol':'96 real future frames; physical arm held up to 32; selected physical action committed for up to 8',
        'label_scope':'local fatal step, separate from eventual teacher outcome; 49 marks no fatal within horizon'})
    jobs = [(teacher/f"seed-{r['seed']}",out,r) for r in rows]
    with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
        shards = list(pool.map(gather,jobs))
    data = {k:np.concatenate([s[k] for s in shards]) for k in shards[0]}
    file = out/'local_actions.npz'
    np.savez_compressed(file,**data)
    verification = {'training_only':True,'seeds':[r['seed'] for r in rows],'gradient_updates':0,
        'actual_origins':len(data['seed']),'actual_short_native_queries':data['physical_action'].size,
        'changed_origins':int(np.sum(data['teacher_selected_action']>=0)),
        'actual_origins_by_stage':{str(s):int(np.sum(data['stage']==s)) for s in np.unique(data['stage'])},
        'teacher_campaign_clears':proof['teacher_clears'],'data_sha256':sha256(file),
        'observation_replay_proofs':{str(r['seed']):sha256(out/'shards'/f"teacher-{r['seed']}"/'verification.json') for r in rows}}
    save_json(out/'verification.json',verification)
    print('actual training teacher choices exported',verification,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--teacher', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args=p.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not args.out.exists()
    try:
        main(args.teacher,args.out)
    except Exception as e:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json',{'error':repr(e)})
        raise
