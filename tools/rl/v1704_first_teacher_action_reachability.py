"""Compare the trained decoder and actual rollouts at the first teacher repairs."""

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1636_early_terminal_credit_fit import read
from touhou_rl.training_arena.logic import sha256


def physical(option, policy_action):
    if option == 0:
        return policy_action
    return ((option - 1) // 2) * 4 + (policy_action // 2 % 2) * 2 + (option - 1) % 2


def first_diff(a, b):
    width = min(len(a), len(b))
    diff = np.flatnonzero(a[:width] != b[:width])
    return int(diff[0]) if len(diff) else None


def main(args):
    fit = read(args.fit / 'verification.json')
    pairing = read(args.paired / 'verification.json')
    clock = read(args.clock / 'verification.json')
    cohort = read(args.cohort / 'verification.json')
    labels = read(args.labels / 'verification.json')
    assert all(r['training_only'] for r in (fit, pairing, clock, cohort, labels))
    seeds = [r['seed'] for r in clock['rows']]
    assert seeds == labels['seeds'] and pairing['actual_full_native_replays'] == 12
    label_file = args.labels / 'local_actions.npz'
    assert sha256(label_file) == labels['data_sha256']
    model_path = args.fit / 'local_risk.ts'
    assert sha256(model_path) == fit['models']['local_risk']['checkpoint_sha256'] == read(args.paired/'plan.json')['checkpoint_sha256']
    torch.set_num_threads(1)
    model = torch.jit.load(str(model_path)).eval()
    rows = []
    with np.load(label_file, allow_pickle=False) as data:
        label_seeds, indices, observations = data['seed'], data['source_index'], data['features']
        for repair in clock['rows']:
            seed, idx = repair['seed'], repair['first_physical_difference_commit_index']
            hits = np.flatnonzero((label_seeds == seed) & (indices == idx))
            assert len(hits) == 1
            position = int(hits[0])
            teacher_action = int(data['teacher_selected_action'][position])
            sample = torch.from_numpy(observations[position])
            with torch.inference_mode():
                prior = model.reference(sample[:522])[0]
                logits, _ = model.option_logits(sample, prior)
            option = int(logits.argmax())
            phi = int(prior.argmax())
            predicted = physical(option, phi)
            criterion = data['native_first_fatal_step'][position]
            choices = data['physical_action'][position]
            assert len(criterion) == len(choices) == 37
            actual = next(r for r in cohort['rows'] if r['seed'] == seed)
            ref_file = Path(actual['source']) / 'trajectory.npz'
            assert sha256(ref_file) == actual['trajectory_sha256']
            with np.load(ref_file, allow_pickle=False) as reference:
                phi_actions = reference['action']
                assert phi_actions[idx] == phi
                assert np.array_equal(reference['features'][idx, :522], observations[position, :522])
                arrival = np.r_[0, reference['frame'][:-1]]

            case = {'seed': seed, 'commit_frame': int(arrival[idx]), 'teacher_forced_physical_action': teacher_action,
                    'first_divergence_frame': repair['first_repair_frame'], 'Phi_physical_action_at_commit': phi,
                    'teacher_holds_current_Phi_action': teacher_action == phi,
                    'frozen_model_physical_action_on_teacher_input': predicted, 'frozen_model_option': option,
                    'teacher_short_native_first_fatal_decision': int(criterion[choices == teacher_action][0]),
                    'frozen_model_short_native_first_fatal_decision': int(criterion[choices == (predicted if option else -1)][0]),
                    'observed_rollouts': {}}
            for name in ('standard','fast_defer'):
                src = args.paired / name / f'campaign-{seed}'
                proof = next(r for r in pairing['rows'] if r['seed'] == seed and r['policy'] == name)
                epi = read(src / 'episode.json')
                assert proof['full_native_replay'] and sha256(src/'trajectory.npz') == epi['trajectory_sha256']
                with np.load(src/'trajectory.npz', allow_pickle=False) as trace:
                    found = first_diff(phi_actions, trace['action'])
                    before = np.r_[0, trace['frame'][:-1]]
                    at = np.flatnonzero(before == arrival[idx])
                    available = bool(len(at))
                    same = available and np.array_equal(trace['features'][at[0], :522], observations[position, :522])
                    case['observed_rollouts'][name] = {'first_control_difference_from_Phi_frame': int(before[found]) if found is not None else None,
                            'reached_same_frame': available, 'same_teacher_observation': same,
                            'control_at_teacher_frame': int(trace['action'][at[0]]) if available else None,
                            'option_decision_at_teacher_frame': bool(trace['option_decision'][at[0]]) if available else False}
            rows.append(case)
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    save_json(args.out/'plan.json', {'training_only': True, 'checkpoint_sha256': sha256(model_path),
              'source_sha256': sha256(__file__), 'input_proofs': {str(p/'verification.json'): sha256(p/'verification.json')
              for p in (args.fit, args.paired, args.clock, args.cohort, args.labels)},
              'scope': 'offline at previously observed teacher states; native short labels preserve original forced-motion protocol'})
    save_json(args.out/'verification.json', {'training_only': True, 'actual_roots': len(rows), 'gradient_updates': 0, 'rows': rows})
    for row in rows:
        print(row, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('fit','paired','clock','cohort','labels','out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    assert not args.out.exists()
    main(args)
