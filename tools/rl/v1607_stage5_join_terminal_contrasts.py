"""Attach freshly replayed full endings to exact, already measured short actions."""

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from touhou_rl.training_arena.logic import sha256


def read(p):
    return json.loads(p.read_text())


def join(dataset, terminal, out):
    original = read(dataset/'verification.json')
    pair_plan, pair_result = (read(terminal/name) for name in ('plan.json','verification.json'))
    assert pair_plan['training_only'] and pair_result['training_only'] and pair_plan['Phi_sha256']==sha256(REFERENCE)
    assert len(pair_plan['selected'])==pair_result['actual_pairs']==len(pair_result['rows'])
    assert pair_result['actual_native_endings']==pair_result['actual_native_replays']==2*pair_result['actual_pairs']
    assert all(r['same_origin_ordinary32_frame_parity'] for r in pair_result['rows'])
    src=dataset/'action_risk.npz'
    assert sha256(src)==original['data_sha256']
    with np.load(src,allow_pickle=False) as z:
        fields={k:z[k].copy() for k in z.files}
    x, seed, origin, action, delta = [fields[k] for k in ('features','seed','origin_index','action','clear_delta')]
    lookup={(int(s),int(i),int(a)): j for j,(s,i,a) in enumerate(zip(seed,origin,action))}
    assert len(lookup)==len(seed)==original['actual_distinct_arms']
    assert set(seed.tolist()).isdisjoint(original['protected_roots'])
    pair_cases={(r['seed'],r['frame']):r for r in pair_plan['selected']}
    changed=[]
    updated=set()
    for audit in pair_result['audits']:
        assert audit['native_full576_replayed'] and audit['all_NN_actions_masks_memory_rewards_equal']
        case=pair_cases[audit['seed'],audit['origin_state']['frame']]
        arm=case['arms'][audit['arm']]
        j=lookup[(case['seed'],case['index'],arm['forced_action'])]
        assert j not in updated and np.isnan(delta[j])
        assert bool(fields['phi_clear'][j])==audit['original_clear']==case['source_Phi_clear']
        assert bool(fields['hit32'][j])==(arm['first_hit_frames'] is not None)
        short=Path(case['trace'])
        assert sha256(short)==case['trace_sha256']
        with np.load(short,allow_pickle=False) as z:
            assert np.array_equal(x[j],z['initial_observation'])
        episode_path=Path(audit['source'])/'episode.json'
        episode=read(episode_path)
        assert sha256(episode_path)==audit['episode_sha256'] and episode['forced_action']==arm['forced_action']
        assert episode['normal_cleared']==audit['normal_cleared']
        assert episode['source_index']==case['index'] and episode['source_record_sha256']==case['source_record_sha256']
        delta[j]=int(audit['normal_cleared'])-int(audit['original_clear'])
        changed.append({'row':j,'seed':int(seed[j]),'origin_index':int(origin[j]),'actual_input':int(action[j]),
            'terminal_delta':int(delta[j]),'hit32':bool(fields['hit32'][j]),'terminal_episode_sha256':audit['episode_sha256']})
        updated.add(j)
    assert len(updated)==pair_result['actual_native_endings']
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/Path(__file__).name)
    archived=out/'action_risk.npz'
    np.savez_compressed(archived,**fields)
    report={'data_sha256':sha256(archived),'before_sha256':sha256(src),'feature_rows_unchanged':len(x),
        'added_known_terminal_labels':len(updated),'terminal_labels_for_alternatives':int(np.isfinite(delta[action>=0]).sum()),
        'unknown_terminal_labels':int(np.isnan(delta).sum()),'protected_roots':original['protected_roots'],
        'paired_endings_proof_sha256':sha256(terminal/'verification.json'),
        'results':{k:pair_result[k] for k in ('no_hit_only_win','hit_only_win','same_endings')},
        'added_arms':changed,'training_only':True,'new_optimizer_updates':0}
    save_json(out/'verification.json',report)
    print('full endings attached to exact native actions',{k:v for k,v in report.items() if k not in ('added_arms','protected_roots')},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('dataset','terminal','out'):
        p.add_argument('--'+name,required=True,type=Path)
    a=p.parse_args()
    join(a.dataset,a.terminal,a.out)
