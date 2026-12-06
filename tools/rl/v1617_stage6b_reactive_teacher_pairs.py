"""Check repeated native repairs on the two previously tested training failures."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl import v1119_mpc_full_hashes as draw_audit
from tools.rl import v1194_reactive_full_teacher as teacher
from tools.rl.v904_logic_learning import save_json
from tools.rl.v938_full_campaign_hashes import replay
from tools.rl.v1541_west8_trigger_endings import BINARY, GAME, REFERENCE, identity
from tools.rl.v1591_stage5_action_hit_probe import FORK_SHA
from touhou_rl.training_arena.logic import sha256


def read(path):
    return json.loads(path.read_text())


def run(out, root):
    seed = root['seed']
    folder = out/f'seed-{seed}'
    base = Path(root['source'])
    assert sha256(base/'trajectory.npz') == root['trajectory_sha256']
    assert sha256(base/'episode.json') == root['source_record_sha256']
    natural = read(base/'episode.json')
    teacher.main(argparse.Namespace(seed=seed, out=folder, horizon=48,
        forced_steps=16, max_queries=100000))
    row = read(folder/'episode.json')
    assert row['seed'] == seed and row['checkpoint_sha256'] == sha256(REFERENCE)
    assert row['warm_prefix']['frames'] == 0 and row['reset_hash'] == natural['reset_hash']
    assert sha256(folder/'trajectory.npz') == row['trajectory_sha256']
    native = row['final_native_status']
    assert row['end'] in {'normal_clear', 'native_failure'} and native['practice'] == native['retries'] == 0
    assert all(check['muted'] for check in row['audio'])
    with np.load(folder/'trajectory.npz', allow_pickle=False) as branch, np.load(base/'trajectory.npz', allow_pickle=False) as phi:
        before, original = branch['stage'] < 3, phi['stage'] < 3
        for k in ('frame', 'stage', 'mask'):
            assert np.array_equal(branch[k][before], phi[k][original]), (seed,k,'actual early input parity')
        assert not branch['teacher_corrected'][before].any()
        entry_deaths = {name: float(d['native_deaths_delta'][d['stage'] < 7].sum()) for name,d in (('teacher',branch),('Phi',phi))}
        repairs = {str(s): int(np.sum(branch['teacher_corrected'][branch['stage']==s])) for s in np.unique(branch['stage'])}
        frames = np.diff(np.r_[0,branch['frame']])
        assert ((0 <= frames) & (frames <= 2)).all()
        inputs = np.repeat(branch['mask'],frames).astype(np.uint16)
    assert len(inputs) == row['frames']
    audit = folder/'independent-audit'
    if row['normal_cleared']:
        assert row['visited_stages'] == [0,1,2,4,5,7]
        draw_audit.main(argparse.Namespace(source=folder, out=audit))
        proof = read(audit/'verification.json')
        assert proof['all_per_frame_hashes_equal'] and proof['frames'] == row['frames']
    else:
        audit.mkdir()
        np.save(audit/'actual_full_inputs.npy', inputs)
        actual = replay(BINARY, GAME, audit/'ordinary', seed, inputs)
        assert actual['frames'] == row['frames'] and actual['status'] == native
        assert all(row['final_state'][k]==v for k,v in actual['state'].items() if k!='stage_generation')
        save_json(audit/'verification.json', {'seed':seed,'frames':actual['frames'],
            'native_final_status':actual['status'],'trace_sha256':actual['trace_sha256'],
            'inputs_sha256':sha256(audit/'actual_full_inputs.npy'),'audio':actual['audio']})
    return {'seed':seed,'Phi_cleared':bool(natural['normal_cleared']),'teacher_cleared':row['normal_cleared'],
        'teacher_end':row['end'],'frames':row['frames'],'calculated_deaths_before_6B':entry_deaths,
        'corrections':row['corrections'],'corrected_controls_by_stage':repairs,'early_input_equal':True,
        'independent_replay_sha256':sha256(audit/'verification.json'),'episode_sha256':sha256(folder/'episode.json')}


def main(survey, late, early, out):
    identity()
    assert sha256(teacher.BINARY)==FORK_SHA
    inputs = [d/'verification.json' for d in (survey,late,early)]
    s, l, e = (read(p) for p in inputs)
    assert all(x['training_only'] for x in (s,l,e)) and l['actual_full_endings']==76 and e['actual_ending_labels']==20
    assert l['actual_winning_actions']==e['actual_winning_options']==0
    seeds = {r['seed'] for r in l['states']}
    assert seeds=={37408,37409}
    roots = [r for r in s['rows'] if r['seed'] in seeds]
    assert len(roots)==2
    out.mkdir(exist_ok=False)
    sources = [Path(x.__file__) for x in (teacher,draw_audit)] + [Path(__file__)]
    for p in sources:
        shutil.copy2(p,out/p.name)
    save_json(out/'plan.json',{'training_only':True,'seeds':sorted(seeds),'earlier_proofs':{str(p):sha256(p) for p in inputs},
        'source_sha256':{p.relative_to(ROOT).as_posix():sha256(p) for p in sources},'ordinary_sha256':sha256(BINARY),
        'fork_sha256':FORK_SHA,'Phi_sha256':sha256(REFERENCE),'natural_prefix':True,'SDL_AUDIODRIVER':'dummy',
        'method':'Reactive native future queries from 4B onward; successful teacher inputs independently replayed in three existing builds.'})
    rows = []
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
        for future in as_completed([pool.submit(run,out,r) for r in roots]):
            rows.append(future.result())
            save_json(out/'progress.json',{'audited_rows':rows})
    save_json(out/'verification.json',{'actual_roots':len(rows),'teacher_clears':sum(r['teacher_cleared'] for r in rows),
        'rows':sorted(rows,key=lambda r:r['seed']),'training_only':True,'gradient_updates':0})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('survey','late','early','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    args = parser.parse_args()
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    assert not args.out.exists()
    try:
        main(args.survey,args.late,args.early,args.out)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json',{'error':repr(error)})
        raise
