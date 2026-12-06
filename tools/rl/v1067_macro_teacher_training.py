"""Distill successful8frame teacher interventions with continuation anchors."""

import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from tools.rl.v912_normal_campaign import summary
from tools.rl.v985_fast_campaign import batch_campaigns
from tools.rl.v1005_phase_policy import export_phase
from tools.rl.v1062_terminal_teacher_policy import TerminalTeacherPolicy
from tools.rl.v1063_terminal_teacher_training import REFERENCE, BINARY, RECIPE
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv

OUT = Path('.tmp_v1067_macro_teacher_training_20261130')


class MacroTeacherPolicy(TerminalTeacherPolicy):
    def active(self, features):
        contexts = features[..., 394:490].unflatten(-1, (4, 24))
        bosses = (contexts[..., 0] > .5) & (contexts[..., 1] > .5)
        slot = bosses.to(torch.long).argmax(-1)
        ids = torch.round(contexts[..., 8]*512).long()
        selected = ids.gather(-1, slot.unsqueeze(-1)).squeeze(-1)
        return (features[..., 167] > .5) & (features[..., 8] > .5) & bosses.any(-1) & ((selected == 67) | (selected == 71))


def main():
    OUT.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(1067)
    torch.backends.cuda.matmul.allow_tf32 = False
    for relative in ('tools/rl/v1067_macro_teacher_training.py', 'tools/rl/v1062_terminal_teacher_policy.py',
                     'tools/rl/v1063_terminal_teacher_training.py', 'tools/rl/v985_fast_campaign.py',
                     'touhou_rl/training_arena/logic.py', 'touhou_rl/training_arena/phase_logic.py'):
        target = OUT/'sources'/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/relative, target)
    source = Path('.tmp_v1065_macro_teacher_recovery_20261130/results.json')
    result = json.loads(source.read_text())
    states = json.loads(Path('.tmp_v1058_terminal_branch_teacher_20261130/states.json').read_text())['states']
    model = MacroTeacherPolicy(REFERENCE, sha256(REFERENCE))
    frozen = {key: value.clone() for key, value in model.base.state_dict().items()}
    examples, continuations, selected = {}, [], []
    for state, label in zip(states, result['labels']):
        assert state['seed'] == label['seed']
        if not label['mixed']:
            continue
        options = []
        for choice in label['winning_choices']:
            if choice % 2:
                continue  # Bomb duplicates when stock0 are not extra evidence.
            record = result['choice_sources'][str(choice)]
            path = Path(record['path'])
            assert sha256(path) == record['sha256']
            row = next(r for r in json.loads(path.read_text())['episodes'] if r['seed'] == state['seed'])
            assert row['normal_cleared'] and row['forced_action_steps'] == 4
            trajectory = path.with_suffix('')/f"campaign-{state['seed']}"/'trajectory.npz'
            assert sha256(trajectory) == row['trajectory_sha256']
            with np.load(trajectory, allow_pickle=False) as data:
                x = torch.from_numpy(data['features'][:36].copy())
                actions = torch.from_numpy(data['action'][:36].copy())
            with torch.inference_mode():
                logits, _ = model.base(x[:4])
                cost = float(-logits.log_softmax(-1).gather(-1, actions[:4, None]).mean())
            options.append((cost, choice, x, actions, row['trajectory_sha256']))
        for cost, choice, x, actions, identity in sorted(options, key=lambda item: item[0])[:2]:
            assert bool(model.active(x[:4]).all())
            for vector, action in zip(x[:4].numpy(), actions[:4].numpy()):
                key = vector.tobytes()
                if key not in examples:
                    examples[key] = (vector, np.zeros(18, np.bool_))
                examples[key][1][int(action)//4] = True
            continuations.append(x[4:][model.active(x[4:])])
            selected.append({'seed': state['seed'], 'choice': choice, 'trajectory_sha256': identity, 'prior_cost': cost})
    tx = torch.from_numpy(np.stack([item[0] for item in examples.values()]))
    tm = torch.from_numpy(np.stack([item[1] for item in examples.values()]))
    assert len(tx) >= 16 and len({r['seed'] for r in selected}) == 4
    anchors, provenance = [], []
    for path in sorted(Path('.tmp_v1057_diverse_prefix_collection_20261130/reference').glob('campaign-*/episode.json')):
        row = json.loads(path.read_text())
        if not row['normal_cleared']:
            continue
        assert sha256(path.with_name('trajectory.npz')) == row['trajectory_sha256'] and row['seed'] < 38000
        with np.load(path.with_name('trajectory.npz'), allow_pickle=False) as data:
            x = torch.from_numpy(data['features'].copy())
        anchors.append(x[model.active(x)][::4])
        provenance.append({'seed': row['seed'], 'record_sha256': sha256(path), 'rows': len(anchors[-1])})
    safe = torch.cat(anchors+continuations)
    with torch.inference_mode():
        prior = torch.cat([model.base(chunk)[0] for chunk in safe.split(512)])
        target = prior.argmax(-1)//4
        assert torch.equal(model(safe[:512])[0], prior[:512])
    save_json(OUT/'plan.json', {'reference_sha256': sha256(REFERENCE), 'binary_sha256': sha256(BINARY),
              'teacher_result_sha256': sha256(source), 'selected_successful_macros': selected,
              'teacher_rows': len(tx), 'anchor_rows': len(safe), 'successful_reference_sources': provenance,
              'objective': 'winning full-ending macro movement sets; successful-reference and immediate post-macro continuation anchors',
              'phase_ids': [67, 71], 'optimizer_steps': 1800, 'seed': 1067,
              'scope': 'supervised complete-ending teacher distillation; current observations only; training roots, no acceptance'})
    model.cuda()
    safe, target, tx, tm = safe.cuda(), target.cuda(), tx.cuda(), tm.cuda()
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=.0003, weight_decay=.001)
    metrics = []
    for step in range(1800):
        indices = torch.randint(len(safe), (512,), device='cuda')
        logits, _ = model(tx)
        movement = logits.unflatten(-1, (18, 4)).amax(-1)
        teacher_loss = (movement.logsumexp(-1)-movement.masked_fill(~tm, -1e9).logsumexp(-1)).mean()
        logits, _ = model(safe[indices])
        anchor_loss = torch.nn.functional.cross_entropy(logits.unflatten(-1, (18, 4)).amax(-1), target[indices])
        penalty = model.correction(safe[indices]).square().mean()
        loss = teacher_loss*4+anchor_loss*2+.04*penalty
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.head.parameters(), 1.)
        optimizer.step()
        if (step+1) % 100 == 0:
            metrics.append({'step': step+1, 'teacher_loss': float(teacher_loss.detach()), 'anchor_loss': float(anchor_loss.detach()), 'penalty': float(penalty.detach())})
    state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    assert all(torch.equal(value, state['base.'+key]) for key, value in frozen.items())
    torch.save({'model': state, 'optimizer': optimizer.state_dict(), 'steps': 1800, 'plan_sha256': sha256(OUT/'plan.json')}, OUT/'optimizer.pt')
    cpu = MacroTeacherPolicy(REFERENCE, sha256(REFERENCE))
    cpu.load_state_dict(state)
    checkpoint = OUT/'policy.ts'
    export_phase(cpu, checkpoint)
    with torch.inference_mode():
        predicted = cpu(tx.cpu())[0].argmax(-1)//4
        hits = tm.cpu().gather(-1, predicted.unsqueeze(-1)).squeeze(-1)
        correct = sum(int(((cpu(x)[0].argmax(-1)//4) == expected).sum()) for x, expected in zip(safe.cpu().split(512), target.cpu().split(512)))
    save_json(OUT/'update.json', {'metrics': metrics, 'teacher_winning_actions': hits.tolist(), 'teacher_fit_rate': float(hits.float().mean()),
              'anchor_action_agreement': correct/len(safe), 'frozen_base_equal': True, 'optimizer_steps': 1800,
              'checkpoint': str(checkpoint), 'checkpoint_sha256': sha256(checkpoint)})
    print('macro teacher student trained', int(hits.sum()), '/', len(hits), 'anchor agreement', correct/len(safe), flush=True)
    prefixes = {s['seed']: (Path(s['folder']), REFERENCE) for s in states}
    rows = batch_campaigns(BINARY, '/root/v400-data/game', OUT/'critical-student', [s['seed'] for s in states], checkpoint, RECIPE,
                           env_class=PhaseLogicEnv, warm_prefixes=prefixes)
    save_json(OUT/'critical-results.json', {'episodes': rows, 'summary': summary(rows), 'scope': 'selected training-state student continuation, not independent performance'})
    manifest = json.loads(Path('.tmp_v1057_diverse_prefix_collection_20261130/manifest.json').read_text())
    assert manifest['usable']
    prefixes = {s['seed']: (Path(s['folder']), REFERENCE) for s in manifest['prefixes']}
    rows = []
    for start in range(0, 64, 8):
        rows.extend(batch_campaigns(BINARY, '/root/v400-data/game', OUT/'training', manifest['training_roots'][start:start+8], checkpoint,
                                    RECIPE, env_class=PhaseLogicEnv, warm_prefixes=prefixes))
        save_json(OUT/'training-progress.json', {'summary': summary(rows)})
    save_json(OUT/'results.json', {'checkpoint': str(checkpoint), 'checkpoint_sha256': sha256(checkpoint), 'episodes': rows,
              'summary': summary(rows), 'scope': 'training roots only; no held-out acceptance claim', 'goal_complete': False})
    print('macro teacher student training roots', summary(rows), flush=True)


if __name__ == '__main__':
    main()
