"""Compare the student's first actual fixed-current action with dynamic Phi to Ending."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v431_audio_cfg_audit import decode
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1377_fullending_option_teacher import batch_campaigns
from tools.rl.v1378_fullending_teacher_audit import audit
from tools.rl.v1541_west8_trigger_endings import BINARY, identity
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1660_repeat_audio_registry_audit import FIELDS
from touhou_rl.training_arena.logic import sha256


def pair(record, index, hold, path, out):
    seed = record['seed']
    source = Path(record['source'])
    episode = read(source/'episode.json')
    assert sha256(source/'episode.json') == record['source_record_sha256']
    assert sha256(source/'trajectory.npz') == record['trajectory_sha256']
    fields = ('features','action','mask','frame','stage','option','option_decision','native_deaths_delta')
    with np.load(source/'trajectory.npz', allow_pickle=False) as trace:
        data = {key:trace[key] for key in fields}
    arms = batch_campaigns(out, [seed,seed], path, source, episode, data, index, [0,hold])
    variants = []
    for arm in arms:
        option = arm['forced_option']
        case = out/f'option-{option:02d}'/f'campaign-{seed}'
        review = out/f'audit-{option:02d}'
        measured = audit(case,path,review,replay=True)
        assert measured['all_replayed576_equal'] and measured['native_final_equal'] and arm['end'] != 'frame_cap'
        for cfg in (case/'game/th08.cfg',review/'engine/game/th08.cfg'):
            audio = decode(cfg)
            assert all(audio.get(key) == 0 for key in FIELDS), cfg
        with np.load(case/'trajectory.npz', allow_pickle=False) as trace:
            assert np.array_equal(trace['features'][0], data['features'][index])
            if option == hold:
                for key in fields:
                    assert np.array_equal(trace[key], data[key][index:]), (seed,key)
                assert arm['normal_cleared'] == record['native_clear'] and arm['final_native_status'] == episode['final_native_status']
            start_actions = trace['action'][:4].tolist()
        variants.append({'option':option, 'first_four_controls':start_actions, 'native_clear':measured['normal_cleared'],
                         'controls':measured['decisions'], 'independent_replay_sha256':sha256(review/'verification.json')})
    variants.sort(key=lambda r:r['option'])
    result = {'seed':seed, 'source_index':index, 'frozen_current_option':hold, 'actual_source_suffix_equal':True,
              'Phi_clear':record['Phi_cleared'], 'source_student_clear':record['native_clear'], 'variants':variants}
    save_json(out/'verification.json',result)
    return result


def main(args):
    identity()
    source = read(args.source/'verification.json')
    proof = read(args.fit/'verification.json')
    plan = read(args.fit/'plan.json')
    path = args.fit/'include_current.ts'
    assert source['training_only'] and proof['training_only'] and source['actual_full_native_replays'] == 8
    assert sha256(path) == proof['models']['include_current']['checkpoint_sha256'] == read(args.source/'plan.json')['checkpoint_sha256']
    tasks = []
    for record in source['rows']:
        if args.regression_windows and (not record['Phi_cleared'] or record['native_clear']):
            continue
        seed = record['seed']
        folder = Path(record['source'])
        assert seed not in plan['protected_never_gradient'] and sha256(folder/'trajectory.npz') == record['trajectory_sha256']
        assert sha256(args.source/'audit'/f'student-{seed}'/'verification.json') == record['audit_sha256']
        with np.load(folder/'trajectory.npz',allow_pickle=False) as trace:
            boundaries=trace['option_decision'].astype(bool)
            options=trace['option']; actual_diff=trace['action']!=trace['reference_action']
            starts = boundaries & (options>0) & ~actual_diff
            observed = np.flatnonzero(starts)
            assert len(observed) == record['fixed_current_action_starts']
            selected = observed[:1]
            if args.regression_windows:
                changed=[]
                for i in observed:
                    end=i+1
                    while end<min(i+4,len(options)) and not boundaries[end] and options[end]==options[i]:
                        end+=1
                    if actual_diff[i:end].any():
                        changed.append(i)
                selected=changed
            for raw in selected:
                i=int(raw)
                assert trace['stage'][i] == 7 and options[i]%2
                folder=f'seed-{seed}-index-{i}' if args.regression_windows else f'seed-{seed}'
                tasks.append((record,i,int(options[i]),path,args.out/folder))
    assert len(tasks) == (2 if args.regression_windows else 7)
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out/Path(__file__).name)
    save_json(args.out/'plan.json', {'training_only':True,'source_proof_sha256':sha256(args.source/'verification.json'),
              'binary_sha256':sha256(BINARY),'checkpoint_sha256':sha256(path),'source_sha256':sha256(__file__),
              'origins':[(r['seed'],i,c) for r,i,c,_,_ in tasks], 'SDL_AUDIODRIVER':'dummy',
              'scope':('actual fixed-current starts that altered physical inputs in known regressed roots' if args.regression_windows
                       else 'first actual fixed-current choice'),
              'continuation':'same frozen student for both arms; no policy gradient'})
    rows = []
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
        for future in as_completed([pool.submit(pair,*task) for task in tasks]):
            rows.append(future.result())
            save_json(args.out/'progress.json',{'audited_pairs':len(rows)})
    result = {'training_only':True,'gradient_updates':0,'actual_pairs':len(rows),'actual_full_native_replays':2*len(rows),
              'actual_controls':sum(arm['controls'] for row in rows for arm in row['variants']),
              'private_audio_configs_muted':4*len(rows),
              'defer_rescues':[r['seed'] for r in rows if r['variants'][0]['native_clear'] and not r['source_student_clear']],
              'defer_rescue_origins':[[r['seed'],r['source_index']] for r in rows if r['variants'][0]['native_clear'] and not r['source_student_clear']],
              'defer_regressions':[r['seed'] for r in rows if not r['variants'][0]['native_clear'] and r['source_student_clear']]}
    save_json(args.out/'verification.json',{**result,'rows':sorted(rows,key=lambda r:(r['seed'],r['source_index']))})
    print('first actual hold full-ending pairs',result,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source','fit','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--regression-windows',action='store_true')
    args=parser.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json',{'error':repr(error)})
        raise
