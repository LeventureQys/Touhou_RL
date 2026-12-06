"""Train minimal movement corrections from complete native32frame teachers."""

import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from tools.rl.v912_normal_campaign import cleared, summary
from tools.rl.v985_fast_campaign import batch_campaigns
from tools.rl.v1005_phase_policy import export_phase
from tools.rl.v1062_terminal_teacher_policy import TerminalTeacherPolicy
from tools.rl.v1063_terminal_teacher_training import REFERENCE, BINARY, RECIPE
from tools.rl.v1068_supported_teacher import descriptors
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv

OUT = Path('.tmp_v1074_long_teacher_training_20261130')
DATA = (Path('.tmp_v1061_extended_branch_teacher_20261130'), Path('.tmp_v1072_earlier_branch_teacher_20261130'))


class MultiPhaseTeacherPolicy(TerminalTeacherPolicy):
    use_support: bool

    def __init__(self, checkpoint, identity, phase_ids, examples, radius, use_support):
        super().__init__(checkpoint, identity)
        self.use_support = bool(use_support)
        self.register_buffer('allowed_phases', torch.tensor(phase_ids, dtype=torch.long))
        centers, phases = descriptors(examples)
        self.register_buffer('centers', centers)
        self.register_buffer('center_phases', phases)
        self.register_buffer('radii', torch.tensor([8., 8.]+[6.]*18+[8.])*radius)

    def active(self, features):
        contexts = features[..., 394:490].unflatten(-1, (4, 24))
        bosses = (contexts[..., 0] > .5) & (contexts[..., 1] > .5)
        slot = bosses.to(torch.long).argmax(-1)
        ids = torch.round(contexts[..., 8]*512).long()
        selected = ids.gather(-1, slot.unsqueeze(-1)).squeeze(-1)
        allowed = (selected.unsqueeze(-1) == self.allowed_phases).any(-1)
        return (features[..., 167] > .5) & (features[..., 8] > .5) & bosses.any(-1) & allowed

    @torch.jit.export
    def supported(self, features):
        vector, phase = descriptors(features)
        distances = ((vector.unsqueeze(-2)-self.centers)/self.radii).abs().amax(-1)
        return ((distances <= 1) & (phase.unsqueeze(-1) == self.center_phases)).any(-1)

    def correction(self, features):
        active = self.active(features)
        if not bool(active.any()):
            return torch.zeros_like(features[..., 339:393].unflatten(-1, (18, 3))[..., 0])
        if self.use_support:
            active = active & self.supported(features)
        x = features.clone()
        x[..., 7] *= .01
        x = x.clamp(-4, 4)
        return 12*torch.tanh(self.head(x))*active.to(x.dtype).unsqueeze(-1)*self.gain


def assemble():
    scorer = torch.jit.load(str(REFERENCE)).eval()
    examples, selected, continuations = {}, [], []
    for source in DATA:
        result = json.loads((source/'results.json').read_text())
        states = json.loads((source/'states.json').read_text())['states']
        proof = json.loads((source/'baseline_verified.json').read_text())
        assert len(states) == len(result['labels']) == len(proof['cases']) == 27
        assert all(all(row['equal'].values()) for row in proof['cases'])
        for index, (state, label) in enumerate(zip(states, result['labels'])):
            assert state['seed'] == label['seed'] and state['seed'] < 38000
            if not label['mixed']:
                continue
            options = []
            for choice in label['winning_choices']:
                # This head changes movement only; do not teach an extra Bomb as a movement benefit.
                if choice % 2:
                    continue
                group = source/f'choice-{choice}-group-{index//8}.json'
                record = json.loads(group.read_text())
                row = next(r for r in record['episodes'] if r['seed'] == state['seed'])
                assert row['normal_cleared'] == cleared(row['final_native_status'], row['visited_stages']) and row['normal_cleared']
                assert row['forced_action_steps'] == 16 and row['mode'] == 'branch_probe'
                folder = group.with_suffix('')/f"campaign-{state['seed']}"
                assert sha256(folder/'trajectory.npz') == row['trajectory_sha256']
                with np.load(folder/'trajectory.npz', allow_pickle=False) as data:
                    x = torch.from_numpy(data['features'][:48].copy())
                    actions = torch.from_numpy(data['action'][:48].copy())
                assert len(x) >= 16 and bool((actions[:16] == row['forced_first_action']).all())
                with torch.inference_mode():
                    logits, _ = scorer(x[:16])
                    costs = -logits.log_softmax(-1).gather(-1, actions[:16, None])
                options.append((float(costs.mean()), choice, x, actions, row['trajectory_sha256'], sha256(group)))
            for cost, choice, x, actions, identity, group_identity in sorted(options, key=lambda item: item[0])[:2]:
                for vector, action in zip(x[:16].numpy(), actions[:16].numpy()):
                    contexts = vector[394:490].reshape(4, 24)
                    bosses = np.flatnonzero((contexts[:, 0] > .5) & (contexts[:, 1] > .5))
                    if vector[8] <= .5 or not len(bosses):
                        continue
                    key = vector.tobytes()
                    if key not in examples:
                        examples[key] = (vector, np.zeros(18, np.bool_))
                    examples[key][1][int(action)//4] = True
                continuations.append(x[16:])
                selected.append({'source': str(source), 'seed': state['seed'], 'choice': choice, 'trajectory_sha256': identity,
                                 'group_record_sha256': group_identity, 'prior_cost': cost})
    assert len({row['seed'] for row in selected}) >= 4 and len(examples) >= 32
    tx = torch.from_numpy(np.stack([item[0] for item in examples.values()]))
    tm = torch.from_numpy(np.stack([item[1] for item in examples.values()]))
    _, phase = descriptors(tx)
    phases = sorted(set(phase.long().tolist()))
    return tx, tm, phases, selected, continuations


def main():
    OUT.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(1074)
    torch.backends.cuda.matmul.allow_tf32 = False
    sources = {}
    for relative in ('tools/rl/v1074_long_teacher_training.py', 'tools/rl/v1062_terminal_teacher_policy.py',
                     'tools/rl/v1063_terminal_teacher_training.py', 'tools/rl/v1068_supported_teacher.py',
                     'tools/rl/v985_fast_campaign.py', 'touhou_rl/training_arena/logic.py', 'touhou_rl/training_arena/phase_logic.py'):
        target = OUT/'sources'/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/relative, target)
        sources[relative] = sha256(target)
    save_json(OUT/'waiting_plan.json', {'reference_sha256': sha256(REFERENCE), 'binary_sha256': sha256(BINARY),
              'required_teacher_roots': [str(p) for p in DATA], 'source_sha256': sources,
              'next': 'wait for complete teacher evidence, train3000 steps, test two frozen supported students on64 training roots, then full online32 development for selected training candidate',
              'scope': 'new independent run paths; no final-panel allocation or WP05 resume'})
    started = time.monotonic()
    while not all((path/'results.json').exists() for path in DATA):
        if time.monotonic()-started > 10800:
            raise TimeoutError('complete real teacher datasets not available within3hours; no partial or fabricated training')
        print('waiting for complete32frame teachers', [(str(p), (p/'results.json').exists()) for p in DATA], flush=True)
        time.sleep(30)
    tx, tm, phases, selected, continuations = assemble()
    model = MultiPhaseTeacherPolicy(REFERENCE, sha256(REFERENCE), phases, tx, .25, False)
    anchors, anchor_sources = [], []
    for path in sorted(Path('.tmp_v1057_diverse_prefix_collection_20261130/reference').glob('campaign-*/episode.json')):
        row = json.loads(path.read_text())
        if not row['normal_cleared']:
            continue
        assert sha256(path.with_name('trajectory.npz')) == row['trajectory_sha256'] and row['seed'] < 38000
        with np.load(path.with_name('trajectory.npz'), allow_pickle=False) as data:
            x = torch.from_numpy(data['features'].copy())
        active = x[model.active(x)][::4]
        anchors.append(active)
        anchor_sources.append({'seed': row['seed'], 'rows': len(active), 'record_sha256': sha256(path)})
    anchors.extend(x[model.active(x)] for x in continuations)
    safe = torch.cat(anchors)
    frozen = {key: value.clone() for key, value in model.base.state_dict().items()}
    with torch.inference_mode():
        prior = torch.cat([model.base(chunk)[0].unflatten(-1, (18, 4)).amax(-1) for chunk in safe.split(512)])
        target = prior.argmax(-1)
        chosen = prior.gather(-1, target[:, None]).squeeze(-1)
        other = prior.scatter(-1, target[:, None], -1e9).amax(-1)
        required_gap = (chosen-other).clamp(0, .05)
        assert torch.equal(model(tx)[0], model.base(tx)[0])
    np.savez_compressed(OUT/'dataset.npz', features=tx.numpy(), winning_movements=tm.numpy(), phase_ids=np.asarray(phases), anchor_source_counts=np.asarray([r['rows'] for r in anchor_sources]))
    save_json(OUT/'plan.json', {'reference_sha256': sha256(REFERENCE), 'binary_sha256': sha256(BINARY),
              'teacher_sources': {str(p): sha256(p/'results.json') for p in DATA}, 'selected_macros': selected,
              'teacher_rows': len(tx), 'anchor_rows': len(safe), 'anchor_sources': anchor_sources,
              'allowed_phases': phases, 'optimizer_steps': 3000, 'seed': 1074,
              'objective': 'minimal winning-set margin .25; preserve original greedy movement margins up to.05; KL and correction penalty on real successful trajectories',
              'limitation': 'movement-only distillation of full native input macros; actual student continuation tests remain necessary',
              'scope': 'training-only state and outcome data; no original game physics changes, future branching or seed lookup at student inference'})
    model.cuda()
    tx, tm, safe, prior, target, required_gap = [x.cuda() for x in (tx, tm, safe, prior, target, required_gap)]
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=.0002, weight_decay=.001)
    metrics = []
    for step in range(3000):
        indices = torch.randint(len(safe), (512,), device='cuda')
        teacher_indices = torch.randint(len(tx), (min(128, len(tx)),), device='cuda')
        logits, _ = model(tx[teacher_indices])
        movement = logits.unflatten(-1, (18, 4)).amax(-1)
        masks = tm[teacher_indices]
        best_valid = movement.masked_fill(~masks, -1e9).amax(-1)
        best_invalid = movement.masked_fill(masks, -1e9).amax(-1)
        teacher_loss = (best_invalid-best_valid+.25).clamp_min(0).mean()
        logits, _ = model(safe[indices])
        movement = logits.unflatten(-1, (18, 4)).amax(-1)
        best = movement.gather(-1, target[indices, None]).squeeze(-1)
        other = movement.scatter(-1, target[indices, None], -1e9).amax(-1)
        anchor_loss = (other-best+required_gap[indices]).clamp_min(0).mean()
        logp = movement.log_softmax(-1)
        original_logp = prior[indices].log_softmax(-1)
        kl = (original_logp.exp()*(original_logp-logp)).sum(-1).mean()
        penalty = model.correction(safe[indices]).square().mean()
        loss = 4*teacher_loss+2*anchor_loss+.05*kl+.04*penalty
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.head.parameters(), 1.)
        optimizer.step()
        if (step+1) % 100 == 0:
            metrics.append({'step': step+1, 'teacher_margin_loss': float(teacher_loss.detach()), 'anchor_margin_loss': float(anchor_loss.detach()),
                            'anchor_kl': float(kl.detach()), 'correction_penalty': float(penalty.detach())})
    state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    assert all(torch.equal(value, state['base.'+key]) for key, value in frozen.items())
    torch.save({'model': state, 'optimizer': optimizer.state_dict(), 'steps': 3000, 'plan_sha256': sha256(OUT/'plan.json')}, OUT/'optimizer.pt')
    cpu = MultiPhaseTeacherPolicy(REFERENCE, sha256(REFERENCE), phases, tx.cpu(), .25, False)
    cpu.load_state_dict(state)
    export_phase(cpu, OUT/'raw_policy.ts')
    with torch.inference_mode():
        prediction = cpu(tx.cpu())[0].argmax(-1)//4
        hits = tm.cpu().gather(-1, prediction[:, None]).squeeze(-1)
    save_json(OUT/'update.json', {'metrics': metrics, 'teacher_winning_action_rate': float(hits.float().mean()), 'frozen_base_equal': True,
              'optimizer_steps': 3000, 'raw_checkpoint_sha256': sha256(OUT/'raw_policy.ts')})
    manifest = json.loads(Path('.tmp_v1057_diverse_prefix_collection_20261130/manifest.json').read_text())
    assert manifest['usable'] and len(manifest['prefixes']) == 64
    prefixes = {s['seed']: (Path(s['folder']), REFERENCE) for s in manifest['prefixes']}
    records = []
    for index, radius in enumerate((.25, .5)):
        folder = OUT/f'candidate-{index}'
        folder.mkdir()
        actor = MultiPhaseTeacherPolicy(REFERENCE, sha256(REFERENCE), phases, tx.cpu(), radius, True)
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
                  'episodes': rows, 'summary': summary(rows), 'scope': 'all64 fixed training roots, no held-out acceptance claim'}
        records.append(record)
        save_json(folder/'results.json', record)
        print('long-teacher trained student', radius, summary(rows), flush=True)
    selected = max(records, key=lambda row: row['summary']['normal_clears'])
    save_json(OUT/'selection.json', {'selected': selected['checkpoint'], 'candidates': records, 'selection_uses_training_only': True})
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
              'next_if_qualified': 'independent complete online action audit, new freeze config, fresh64 final panel; no completion on this report alone',
              'goal_complete': False})


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--teacher-roots', type=Path, nargs='+', default=list(DATA))
    args = parser.parse_args()
    OUT = args.out
    DATA = tuple(args.teacher_roots)
    main()
