"""Independently replay selected32-frame counterfactual outcome labels."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'.tmp_v1129_frozen_python_runtime_20261130'))
from tools.rl.v904_logic_learning import save_json,action_mask
from tools.rl.v1058_terminal_branch_teacher import RECIPE,BINARY
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv
from touhou_rl.training_arena.logic import sha256

OUT=Path('.tmp_v1143_collision_label_checks_20261130')


def verify(item):
    root=Path(item['source']);panel=json.loads(Path(item['panel']).read_text());action=item['action']
    row=json.loads((root/'episode.json').read_text());assert sha256(root/'trajectory.npz')==row['trajectory_sha256']
    with np.load(root/'trajectory.npz',allow_pickle=False) as data:
        x=data['features'].copy();a=data['action'].copy();masks=data['mask'].copy();frames=data['frame'].copy()
    before=np.r_[row['warm_prefix']['frames'],frames[:-1]]
    index=int(np.flatnonzero(before==panel['origin_frame'])[0]);assert index>=2
    meta=row['warm_prefix'];prefix_path=Path(meta['folder'])/'prefix.npy'
    assert sha256(prefix_path)==meta['prefix_sha256']
    prefix=np.r_[np.load(prefix_path,allow_pickle=False),np.repeat(masks[:index],np.diff(np.r_[meta['frames'],frames[:index]]))].astype(np.uint16)
    assert len(prefix)==panel['origin_frame']
    folder=OUT/f"seed-{row['seed']}-frame-{panel['origin_frame']}-action-{action}"
    with PhaseLogicEnv(BINARY,'/root/v400-data/game',folder) as env:
        reset=env.reset(row['seed']);assert reset==row['reset_state'] and env.reset_reply['hash']==row['reset_hash']
        env.sequence(prefix[:-2]);cd=round(float(x[index-1,393])*32)
        env.observe(int(a[index-2]),cd,RECIPE)
        state,vector,cd,_,_=env.fast_step(int(a[index-1]),int(masks[index-1]),cd,RECIPE,2)
        assert np.array_equal(vector,x[index])
        assert np.array_equal(vector,np.load(Path(item['panel']).with_name('observation.npy'),allow_pickle=False))
        initial=state['deaths'];first=None
        for step in range(16):
            previous=state
            state,vector,cd,info,native=env.fast_step(action,action_mask(action),cd,RECIPE,2)
            fatal=(previous['player_state'] in (0,3) and state['player_state']==2 and state['bombs_remaining']<=0) or state['deaths']>initial
            if fatal and first is None:first=step
            if info['terminated'] or native['supervisor']==9 or native['retry_menu']:break
        actual=first is not None
        expected_case=next(r for r in panel['cases'] if r['forced_action']==action)
        expected_first=-expected_case['score'][3];expected=expected_first<16
        assert actual==expected,(item,expected,actual)
        if expected:assert first==expected_first,(first,expected_first)
        result={'seed':row['seed'],'origin_frame':panel['origin_frame'],'action':action,
                'expected_unsafe32':expected,'actual_unsafe32':actual,'first_native_hit_or_death_step':first,
                'observation522_equal':True,'source_panel_sha256':sha256(Path(item['panel'])),'audio':env.audio}
    save_json(folder/'verification.json',result);return result


def main():
    OUT.mkdir(exist_ok=False)
    roots=[Path('.tmp_v1117_receding_horizon_teacher_36505_20261130'),Path('.tmp_v1118_receding_horizon_teacher_36516_20261130')]
    chosen={}
    for root in roots:
        plan=json.loads((root/'plan.json').read_text());assert plan['horizon_frames']==96 and plan['forced_frames']==32
        for panel_path in sorted((root/'query_labels').glob('q-*/outcomes.json')):
            vector=np.load(panel_path.with_name('observation.npy'),allow_pickle=False)
            contexts=vector[394:490].reshape(4,24);slots=np.flatnonzero((contexts[:,0]>.5)&(contexts[:,1]>.5))
            if not len(slots) or vector[8]<.5:continue
            phase=int(round(float(contexts[slots[0],8])*512))
            if phase not in (61,67,71) or phase in chosen:continue
            panel=json.loads(panel_path.read_text());cases=[r for r in panel['cases'] if r['forced_action'] is not None]
            safe=[r for r in cases if -r['score'][3]>=16];unsafe=[r for r in cases if -r['score'][3]<16]
            if not safe or not unsafe:continue
            chosen[phase]=[{'phase':phase,'source':str(root),'panel':str(panel_path),'action':r['forced_action']} for r in (safe[0],unsafe[0])]
    assert set(chosen)=={61,67,71}
    jobs=[r for values in chosen.values() for r in values]
    save_json(OUT/'plan.json',{'cases':jobs,'binary_sha256':sha256(BINARY),
              'scope':'independent old-engine true prefix replay then constant32 frames; selected safe/unsafe labels; not student performance'})
    with ProcessPoolExecutor(max_workers=3) as pool:results=list(pool.map(verify,jobs))
    save_json(OUT/'verification.json',{'cases':results,'all_expected_outcomes_equal':True,'native_cases':len(results)})
    print('independent actual32-frame labels verified',len(results),flush=True)


if __name__=='__main__':main()
