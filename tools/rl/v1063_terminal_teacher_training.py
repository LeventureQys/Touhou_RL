"""Distill verified full-ending action sets, then test the frozen student."""

import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import Recipe, save_json
from tools.rl.v912_normal_campaign import summary
from tools.rl.v985_fast_campaign import batch_campaigns
from tools.rl.v1005_phase_policy import export_phase
from tools.rl.v1062_terminal_teacher_policy import TerminalTeacherPolicy
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv

OUT = Path('.tmp_v1063_terminal_teacher_training_20261130')
TEACHER = Path('.tmp_v1058_terminal_branch_teacher_20261130')
REFERENCE = Path('.tmp_v1008_phase_feature_training_20261130/masked/policy.ts')
BINARY = Path('/root/v1004_native_phase_20261130/build/th08-sim')
RECIPE = Recipe(horizon=16, margin=4., aim=.04, target_y=368., bomb_margin=-2.)


def main():
    OUT.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(1063)
    torch.backends.cuda.matmul.allow_tf32 = False
    for relative in ('tools/rl/v1063_terminal_teacher_training.py', 'tools/rl/v1062_terminal_teacher_policy.py',
                     'tools/rl/v985_fast_campaign.py', 'touhou_rl/training_arena/logic.py', 'touhou_rl/training_arena/phase_logic.py'):
        target = OUT/'sources'/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/relative, target)
    result = json.loads((TEACHER/'results.json').read_text())
    proof = json.loads((TEACHER/'baseline_verified.json').read_text())
    assert len(proof['cases']) == 8 and all(all(case['equal'].values()) for case in proof['cases'])
    model = TerminalTeacherPolicy(REFERENCE, sha256(REFERENCE))
    frozen = {key: value.clone() for key, value in model.base.state_dict().items()}
    teacher_x, teacher_mask, teacher_records = [], [], []
    for state, label in zip(result['states'], result['labels']):
        assert state['seed'] == label['seed']
        if not label['mixed']:
            continue
        folder = Path(state['folder'])
        assert sha256(folder/'expected_observation.npy') == state['observation_sha256']
        x = np.load(folder/'expected_observation.npy', allow_pickle=False)
        assert bool(model.active(torch.from_numpy(x)))
        winners = sorted({choice//2 for choice in label['winning_choices']})
        mask = np.zeros(18, np.bool_)
        mask[winners] = True
        teacher_x.append(x)
        teacher_mask.append(mask)
        teacher_records.append({'seed': state['seed'], 'winners': winners, 'observation_sha256': state['observation_sha256']})
    assert len(teacher_x) >= 2
    # Real successful trajectories anchor the previous movement policy; none are held-out acceptance seeds.
    anchors, anchor_sources = [], []
    for path in sorted(Path('.tmp_v1057_diverse_prefix_collection_20261130/reference').glob('campaign-*/episode.json')):
        row = json.loads(path.read_text())
        if not row['normal_cleared']:
            continue
        assert row['seed'] < 38000 and row['checkpoint_sha256'] == sha256(REFERENCE)
        assert sha256(path.with_name('trajectory.npz')) == row['trajectory_sha256']
        with np.load(path.with_name('trajectory.npz'), allow_pickle=False) as data:
            x = torch.from_numpy(data['features'].copy())
        selected = x[model.active(x)][::4]
        anchors.append(selected)
        anchor_sources.append({'seed': row['seed'], 'rows': len(selected), 'record_sha256': sha256(path)})
    safe = torch.cat(anchors)
    tx = torch.from_numpy(np.stack(teacher_x))
    tm = torch.from_numpy(np.stack(teacher_mask))
    with torch.inference_mode():
        base_logits = torch.cat([model.base(chunk)[0] for chunk in safe.split(512)])
        target = base_logits.argmax(-1)//4
        zero = model(safe[:512])[0]
        assert torch.equal(zero, base_logits[:512])
    save_json(OUT/'plan.json', {'reference_sha256': sha256(REFERENCE), 'binary_sha256': sha256(BINARY),
              'teacher_result_sha256': sha256(TEACHER/'results.json'), 'baseline_proof_sha256': sha256(TEACHER/'baseline_verified.json'),
              'teacher_states': teacher_records, 'anchors': anchor_sources, 'anchor_rows': len(safe),
              'objective': 'cross entropy to complete-ending winning movement sets plus successful-trajectory preservation and residual penalty',
              'scope': 'supervised distillation of real simulator continuation outcomes; no future branching at student inference; only phase71 alive6B movement logits may change',
              'optimizer_steps': 1500, 'seed': 1063, 'goal_complete': False})
    model.cuda()
    safe, target, tx, tm = safe.cuda(), target.cuda(), tx.cuda(), tm.cuda()
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=.0003, weight_decay=.001)
    metrics = []
    for step in range(1500):
        indices = torch.randint(len(safe), (512,), device='cuda')
        logits, _ = model(tx)
        movement = logits.unflatten(-1, (18, 4)).amax(-1)
        # Any movement which actually produced a complete ending is acceptable.
        teacher_loss = (movement.logsumexp(-1)-movement.masked_fill(~tm, -1e9).logsumexp(-1)).mean()
        anchor_logits, _ = model(safe[indices])
        anchor_movement = anchor_logits.unflatten(-1, (18, 4)).amax(-1)
        anchor_loss = torch.nn.functional.cross_entropy(anchor_movement, target[indices])
        penalty = model.correction(safe[indices]).square().mean()
        loss = teacher_loss*4+anchor_loss+.02*penalty
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.head.parameters(), 1.)
        optimizer.step()
        if (step+1) % 100 == 0:
            metrics.append({'step': step+1, 'teacher_loss': float(teacher_loss.detach()), 'anchor_loss': float(anchor_loss.detach()), 'penalty': float(penalty.detach())})
    state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    assert all(torch.equal(value, state['base.'+key]) for key, value in frozen.items())
    torch.save({'model': state, 'optimizer': optimizer.state_dict(), 'steps': 1500, 'plan_sha256': sha256(OUT/'plan.json')}, OUT/'optimizer.pt')
    cpu = TerminalTeacherPolicy(REFERENCE, sha256(REFERENCE))
    cpu.load_state_dict(state)
    policy = OUT/'policy.ts'
    export_phase(cpu, policy)
    with torch.inference_mode():
        predicted = cpu(tx.cpu())[0].argmax(-1)//4
        hits = tm.cpu().gather(-1, predicted.unsqueeze(-1)).squeeze(-1)
        anchor_correct = 0
        for x, expected in zip(safe.cpu().split(512), target.cpu().split(512)):
            anchor_correct += int(((cpu(x)[0].argmax(-1)//4) == expected).sum())
    save_json(OUT/'update.json', {'metrics': metrics, 'teacher_predictions': predicted.tolist(), 'teacher_winning_actions': hits.tolist(),
              'anchor_action_agreement': anchor_correct/len(safe), 'frozen_base_equal': True, 'optimizer_steps': 1500,
              'checkpoint': str(policy), 'checkpoint_sha256': sha256(policy)})
    print('full-ending teacher student trained', hits.tolist(), 'anchor agreement', anchor_correct/len(safe), flush=True)
    states = result['states']
    prefixes = {s['seed']: (Path(s['folder']), REFERENCE) for s in states}
    rows = batch_campaigns(BINARY, '/root/v400-data/game', OUT/'critical-student', [s['seed'] for s in states],
                           policy, RECIPE, env_class=PhaseLogicEnv, warm_prefixes=prefixes)
    save_json(OUT/'critical-results.json', {'episodes': rows, 'summary': summary(rows), 'scope': 'student continuation from selected training states, not natural-start or acceptance performance'})
    # Test actual greedy deployment behavior on all64 training roots, with only exact past-input replay accelerated.
    manifest = json.loads(Path('.tmp_v1057_diverse_prefix_collection_20261130/manifest.json').read_text())
    assert manifest['usable'] and len(manifest['prefixes']) == 64 and not manifest['unavailable']
    prefixes = {s['seed']: (Path(s['folder']), REFERENCE) for s in manifest['prefixes']}
    rows = []
    for start in range(0, 64, 8):
        seeds = manifest['training_roots'][start:start+8]
        rows.extend(batch_campaigns(BINARY, '/root/v400-data/game', OUT/'training', seeds, policy, RECIPE,
                                    env_class=PhaseLogicEnv, warm_prefixes=prefixes))
        save_json(OUT/'training-progress.json', {'summary': summary(rows)})
    save_json(OUT/'results.json', {'checkpoint': str(policy), 'checkpoint_sha256': sha256(policy), 'episodes': rows,
              'summary': summary(rows), 'scope': 'training roots, not held-out acceptance; online development still required', 'goal_complete': False})
    print('distilled student training roots', summary(rows), flush=True)


if __name__ == '__main__':
    main()
