"""Learn complete native input macros, including coupled repair-tree credit."""

import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from tools.rl.v912_normal_campaign import cleared, summary
from tools.rl.v985_fast_campaign import batch_campaigns
from tools.rl.v1005_phase_policy import export_phase
from tools.rl.v1074_long_teacher_training import MultiPhaseTeacherPolicy, assemble, REFERENCE, BINARY, RECIPE, DATA
from tools.rl.v1068_supported_teacher import descriptors
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv

OUT = Path('.tmp_v1085_full_input_teacher_training_20261130')
TREE = Path('.tmp_v1083_two_intervention_teacher_20261130')
EXTRA_SOURCES = ()


class FullInputTeacherPolicy(MultiPhaseTeacherPolicy):
    def __init__(self, checkpoint, identity, phase_ids, examples, radius, use_support):
        super().__init__(checkpoint, identity, phase_ids, examples, radius, use_support)
        self.head = nn.Sequential(nn.Linear(522, 96), nn.Tanh(), nn.Linear(96, 72))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        # An exact current Boss-clock window prevents starting a known macro
        # one decision early. Spatial/risk widths remain separately testable.
        self.radii[-1] = .4

    def correction(self, features):
        active = self.active(features)
        if not bool(active.any()):
            return torch.zeros_like(features[..., :72])
        if self.use_support:
            active = active & self.supported(features)
        x = features.clone()
        x[..., 7] *= .01
        x = x.clamp(-4, 4)
        return 16*torch.tanh(self.head(x))*active.to(x.dtype).unsqueeze(-1)*self.gain

    def forward(self, features):
        logits, value = self.base(features)
        return logits+self.correction(features), value


def examples_from_complete_teachers():
    _, _, _, selected, continuations = assemble()
    examples, provenance = {}, []

    def add(folder, count, credit):
        row = json.loads((folder/'episode.json').read_text())
        assert sha256(folder/'trajectory.npz') == row['trajectory_sha256']
        assert row['mode'] == 'branch_probe' and row['forced_action_steps'] == count
        assert row['final_native_status']['retries'] == row['final_native_status']['practice'] == 0
        with np.load(folder/'trajectory.npz', allow_pickle=False) as data:
            x = data['features'][:count].copy()
            actions = data['action'][:count].copy()
        assert np.all(actions == row['forced_first_action'])
        for vector, action in zip(x, actions):
            contexts = vector[394:490].reshape(4, 24)
            if vector[8] <= .5 or not np.any((contexts[:, 0] > .5) & (contexts[:, 1] > .5)):
                continue
            key = vector.tobytes()
            if key not in examples:
                examples[key] = (vector, np.zeros(72, np.bool_))
            examples[key][1][int(action)] = True
        provenance.append({'folder': str(folder), 'trajectory_sha256': row['trajectory_sha256'], 'forced_decisions': count,
                           'credit': credit, 'local_episode_cleared': row['normal_cleared']})

    for record in selected:
        root = Path(record['source'])
        states = json.loads((root/'states.json').read_text())['states']
        index = next(i for i, state in enumerate(states) if state['seed'] == record['seed'])
        folder = root/f"choice-{record['choice']}-group-{index//8}"/f"campaign-{record['seed']}"
        row = json.loads((folder/'episode.json').read_text())
        assert row['normal_cleared'] == cleared(row['final_native_status'], row['visited_stages']) and row['normal_cleared']
        add(folder, 16, {'kind': 'complete single-intervention native ending', 'source_result_sha256': sha256(root/'results.json')})
    tree = json.loads((TREE/'results.json').read_text())
    states = json.loads((TREE/'states.json').read_text())['states']
    for label in tree['labels']:
        winners = [choice for choice in label['second_winning_choices'] if choice % 2 == 0][:2]
        state = next(s for s in states if s['seed'] == label['seed'])
        if not winners:
            continue
        first = Path(state['teacher_intervention_history']['first_intervention_source'])
        credit = {'kind': 'coupled two-intervention full native ending; first segment alone failed',
                  'tree_result_sha256': sha256(TREE/'results.json'), 'second_choices': winners, 'seed': label['seed']}
        add(first, 16, credit)
        for choice in winners:
            second = TREE/f'choice-{choice}'/f"campaign-{label['seed']}"
            row = json.loads((second/'episode.json').read_text())
            assert row['normal_cleared'] == cleared(row['final_native_status'], row['visited_stages']) and row['normal_cleared']
            add(second, 4, credit)
            with np.load(second/'trajectory.npz', allow_pickle=False) as data:
                continuations.append(torch.from_numpy(data['features'][4:36].copy()))
    tx = torch.from_numpy(np.stack([row[0] for row in examples.values()]))
    tm = torch.from_numpy(np.stack([row[1] for row in examples.values()]))
    _, phase = descriptors(tx)
    return tx, tm, sorted(set(phase.long().tolist())), provenance, continuations


def main():
    OUT.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(1085)
    torch.backends.cuda.matmul.allow_tf32 = False
    for relative in ('tools/rl/v1085_full_input_teacher_training.py', 'tools/rl/v1074_long_teacher_training.py',
                     'tools/rl/v1062_terminal_teacher_policy.py', 'tools/rl/v1068_supported_teacher.py',
                     'tools/rl/v985_fast_campaign.py', 'touhou_rl/training_arena/logic.py', 'touhou_rl/training_arena/phase_logic.py')+EXTRA_SOURCES:
        target = OUT/'sources'/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/relative, target)
    assert all((root/'results.json').exists() for root in (*DATA, TREE))
    tx, tm, phases, provenance, continuations = examples_from_complete_teachers()
    model = FullInputTeacherPolicy(REFERENCE, sha256(REFERENCE), phases, tx, .25, False)
    anchors, sources = [], []
    for path in sorted(Path('.tmp_v1057_diverse_prefix_collection_20261130/reference').glob('campaign-*/episode.json')):
        row = json.loads(path.read_text())
        if not row['normal_cleared']:
            continue
        assert sha256(path.with_name('trajectory.npz')) == row['trajectory_sha256'] and row['seed'] < 38000
        with np.load(path.with_name('trajectory.npz'), allow_pickle=False) as data:
            x = torch.from_numpy(data['features'].copy())
        active = x[model.active(x)][::4]
        anchors.append(active)
        sources.append({'seed': row['seed'], 'rows': len(active), 'record_sha256': sha256(path)})
    anchors.extend(x[model.active(x)] for x in continuations)
    safe = torch.cat(anchors)
    frozen = {key: value.clone() for key, value in model.base.state_dict().items()}
    with torch.inference_mode():
        prior = torch.cat([model.base(chunk)[0] for chunk in safe.split(512)])
        target = prior.argmax(-1)
        chosen = prior.gather(-1, target[:, None]).squeeze(-1)
        other = prior.scatter(-1, target[:, None], -1e9).amax(-1)
        required_gap = (chosen-other).clamp(0, .05)
        assert torch.equal(model(tx)[0], model.base(tx)[0])
    np.savez_compressed(OUT/'dataset.npz', features=tx.numpy(), winning_full_inputs=tm.numpy(), phase_ids=np.asarray(phases))
    save_json(OUT/'plan.json', {'reference_sha256': sha256(REFERENCE), 'binary_sha256': sha256(BINARY),
              'teacher_sources': {str(root): sha256(root/'results.json') for root in (*DATA, TREE)}, 'segments': provenance,
              'teacher_rows': len(tx), 'anchor_rows': len(safe), 'anchor_sources': sources, 'allowed_phases': phases,
              'optimizer_steps': 3000, 'seed': 1085, 'output_actions': 72, 'bounded_residual': 16,
              'architecture': type(model).__name__, 'head_type': type(model.head).__name__,
              'support_clock_radius_frames': .4, 'support_spatial_risk_radii': [.25, .5],
              'objective': 'full native72-action winning-set margin.25; preserve full original72-action margins and probabilities on successful reference states',
              'scope': 'teacher future queries only create training labels; coupled tree credits both real intervention segments; deployed student uses current522 state only'})
    model.cuda()
    tx, tm, safe, prior, target, required_gap = [tensor.cuda() for tensor in (tx, tm, safe, prior, target, required_gap)]
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=.0002, weight_decay=.001)
    metrics = []
    for step in range(3000):
        teacher_indices = torch.randint(len(tx), (min(128, len(tx)),), device='cuda')
        indices = torch.randint(len(safe), (512,), device='cuda')
        logits, _ = model(tx[teacher_indices])
        mask = tm[teacher_indices]
        valid = logits.masked_fill(~mask, -1e9).amax(-1)
        invalid = logits.masked_fill(mask, -1e9).amax(-1)
        teacher_loss = (invalid-valid+.25).clamp_min(0).mean()
        logits, _ = model(safe[indices])
        best = logits.gather(-1, target[indices, None]).squeeze(-1)
        other = logits.scatter(-1, target[indices, None], -1e9).amax(-1)
        anchor_loss = (other-best+required_gap[indices]).clamp_min(0).mean()
        logp, old_logp = logits.log_softmax(-1), prior[indices].log_softmax(-1)
        kl = (old_logp.exp()*(old_logp-logp)).sum(-1).mean()
        penalty = model.correction(safe[indices]).square().mean()
        loss = 4*teacher_loss+2*anchor_loss+.05*kl+.04*penalty
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.head.parameters(), 1.)
        optimizer.step()
        if (step+1) % 100 == 0:
            metrics.append({'step': step+1, 'full_action_teacher_margin_loss': float(teacher_loss.detach()),
                            'full_action_anchor_margin_loss': float(anchor_loss.detach()), 'kl': float(kl.detach()), 'penalty': float(penalty.detach())})
    state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    assert all(torch.equal(value, state['base.'+key]) for key, value in frozen.items())
    torch.save({'model': state, 'optimizer': optimizer.state_dict(), 'steps': 3000, 'plan_sha256': sha256(OUT/'plan.json')}, OUT/'optimizer.pt')
    cpu = FullInputTeacherPolicy(REFERENCE, sha256(REFERENCE), phases, tx.cpu(), .25, False)
    cpu.load_state_dict(state)
    export_phase(cpu, OUT/'raw_policy.ts')
    with torch.inference_mode():
        predicted = cpu(tx.cpu())[0].argmax(-1)
        hits = tm.cpu().gather(-1, predicted[:, None]).squeeze(-1)
    save_json(OUT/'update.json', {'metrics': metrics, 'teacher_full_input_fit_rate': float(hits.float().mean()),
              'frozen_base_equal': True, 'optimizer_steps': 3000, 'raw_checkpoint_sha256': sha256(OUT/'raw_policy.ts')})
    print('full72 teacher updated3000', float(hits.float().mean()), 'rows', len(tx), 'phases', phases, flush=True)
    manifest = json.loads(Path('.tmp_v1057_diverse_prefix_collection_20261130/manifest.json').read_text())
    assert manifest['usable'] and len(manifest['prefixes']) == 64
    prefixes = {s['seed']: (Path(s['folder']), REFERENCE) for s in manifest['prefixes']}
    records = []
    for index, radius in enumerate((.25, .5)):
        folder = OUT/f'candidate-{index}'
        folder.mkdir()
        actor = FullInputTeacherPolicy(REFERENCE, sha256(REFERENCE), phases, tx.cpu(), radius, True)
        current = actor.state_dict()
        current.update({key: value for key, value in state.items() if key != 'radii'})
        actor.load_state_dict(current)
        checkpoint = folder/'policy.ts'
        export_phase(actor, checkpoint)
        rows = []
        for start in range(0, 64, 8):
            rows.extend(batch_campaigns(BINARY, '/root/v400-data/game', folder/'training', manifest['training_roots'][start:start+8], checkpoint,
                                        RECIPE, env_class=PhaseLogicEnv, warm_prefixes=prefixes))
            save_json(folder/'training-progress.json', {'summary': summary(rows)})
        record = {'checkpoint': str(checkpoint), 'checkpoint_sha256': sha256(checkpoint), 'radius': radius,
                  'episodes': rows, 'summary': summary(rows), 'scope': 'all64 exposed training roots; full72 current-state student, not teacher or final acceptance'}
        records.append(record)
        save_json(folder/'results.json', record)
        print('full72 supported training', radius, summary(rows), flush=True)
    selected = max(records, key=lambda row: row['summary']['normal_clears'])
    save_json(OUT/'selection.json', {'selected': selected['checkpoint'], 'candidates': records, 'uses_training_only': True})
    development = None
    if selected['summary']['normal_clears'] >= manifest['reference_training_summary']['normal_clears']:
        seeds = json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())['development_roots']
        rows = []
        for start in range(0, 32, 8):
            rows.extend(batch_campaigns(BINARY, '/root/v400-data/game', OUT/'development', seeds[start:start+8], selected['checkpoint'],
                                        RECIPE, env_class=PhaseLogicEnv))
            save_json(OUT/'development-progress.json', {'summary': summary(rows)})
        development = {'episodes': rows, 'summary': summary(rows)}
    save_json(OUT/'results.json', {'selected': selected['checkpoint'], 'selected_sha256': selected['checkpoint_sha256'],
              'training_summary': selected['summary'], 'development': development,
              'next_if_qualified': 'independent full online audit, new freeze, fresh64 final panel; no completion on training or development alone', 'goal_complete': False})


if __name__ == '__main__':
    main()
