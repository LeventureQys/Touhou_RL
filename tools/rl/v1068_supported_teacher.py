"""Constrain a distilled correction to current states supported by its teacher."""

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
from tools.rl.v1067_macro_teacher_training import MacroTeacherPolicy, REFERENCE, BINARY, RECIPE
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv

OUT = Path('.tmp_v1068_supported_teacher_20261130')


def descriptors(features):
    contexts = features[..., 394:490].unflatten(-1, (4, 24))
    bosses = (contexts[..., 0] > .5) & (contexts[..., 1] > .5)
    slot = bosses.to(torch.long).argmax(-1)
    phase = torch.round(contexts[..., 8]*512).gather(-1, slot.unsqueeze(-1)).squeeze(-1)
    clock = torch.round(contexts[..., 5]*3600).gather(-1, slot.unsqueeze(-1))
    risk = features[..., 339:393].unflatten(-1, (18, 3))[..., 0]*16
    xy = features[..., :2]*torch.tensor([384., 448.], device=features.device)
    return torch.cat((xy, risk, clock), dim=-1), phase


class SupportTeacherPolicy(MacroTeacherPolicy):
    def __init__(self, checkpoint, identity, examples, radius):
        super().__init__(checkpoint, identity)
        centers, phases = descriptors(examples)
        self.register_buffer('centers', centers)
        self.register_buffer('center_phases', phases)
        self.register_buffer('radii', torch.tensor([8., 8.]+[6.]*18+[8.])*radius)

    @torch.jit.export
    def supported(self, features):
        vector, phase = descriptors(features)
        distances = ((vector.unsqueeze(-2)-self.centers)/self.radii).abs().amax(-1)
        same = phase.unsqueeze(-1) == self.center_phases
        return ((distances <= 1) & same).any(-1)

    def correction(self, features):
        # Inline the inherited formula so TorchScript has no super() dispatch.
        x = features.clone()
        x[..., 7] *= .01
        x = x.clamp(-4, 4)
        gate = self.active(features) & self.supported(features)
        return 12*torch.tanh(self.head(x))*gate.to(x.dtype).unsqueeze(-1)*self.gain


def main():
    OUT.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    for relative in ('tools/rl/v1068_supported_teacher.py', 'tools/rl/v1067_macro_teacher_training.py',
                     'tools/rl/v1062_terminal_teacher_policy.py', 'tools/rl/v985_fast_campaign.py',
                     'touhou_rl/training_arena/logic.py', 'touhou_rl/training_arena/phase_logic.py'):
        target = OUT/'sources'/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/relative, target)
    trained = Path('.tmp_v1067_macro_teacher_training_20261130')
    plan = json.loads((trained/'plan.json').read_text())
    update = json.loads((trained/'update.json').read_text())
    assert sha256(trained/'policy.ts') == update['checkpoint_sha256']
    old = torch.jit.load(str(trained/'policy.ts')).state_dict()
    results = json.loads(Path('.tmp_v1065_macro_teacher_recovery_20261130/results.json').read_text())
    examples = []
    for selected in plan['selected_successful_macros']:
        record = results['choice_sources'][str(selected['choice'])]
        path = Path(record['path'])
        assert sha256(path) == record['sha256']
        folder = path.with_suffix('')/f"campaign-{selected['seed']}"
        assert sha256(folder/'trajectory.npz') == selected['trajectory_sha256']
        with np.load(folder/'trajectory.npz', allow_pickle=False) as data:
            examples.append(torch.from_numpy(data['features'][:4].copy()))
    examples = torch.cat(examples)
    states = json.loads(Path('.tmp_v1058_terminal_branch_teacher_20261130/states.json').read_text())['states']
    prefixes = {s['seed']: (Path(s['folder']), REFERENCE) for s in states}
    save_json(OUT/'plan.json', {'teacher_training_plan_sha256': sha256(trained/'plan.json'), 'trained_head_sha256': update['checkpoint_sha256'],
              'reference_sha256': sha256(REFERENCE), 'binary_sha256': sha256(BINARY), 'support_rows': len(examples), 'radii': [.25, .5, 1.],
              'support': 'current phase, player xy, current18 candidate margins, owned Boss timer; no seed, future rollout, resource edit or time rewind at inference',
              'selection': 'highest actual full-ending student rescues on8 selected training states; ties choose narrower support',
              'scope': 'training diagnosis; subsequent64 roots are training, final acceptance still natural-start online and fresh64'})
    records = []
    for index, radius in enumerate((.25, .5, 1.)):
        folder = OUT/f'candidate-{index}'
        folder.mkdir()
        model = SupportTeacherPolicy(REFERENCE, sha256(REFERENCE), examples, radius)
        state = model.state_dict()
        state.update(old)
        model.load_state_dict(state)
        checkpoint = folder/'policy.ts'
        export_phase(model, checkpoint)
        with torch.inference_mode():
            assert bool(model.supported(examples).all())
            assert torch.equal(model.head[-1].weight, old['head.2.weight'])
        rows = batch_campaigns(BINARY, '/root/v400-data/game', folder/'critical-student', [s['seed'] for s in states],
                               checkpoint, RECIPE, env_class=PhaseLogicEnv, warm_prefixes=prefixes)
        record = {'radius': radius, 'checkpoint': str(checkpoint), 'checkpoint_sha256': sha256(checkpoint),
                  'episodes': rows, 'summary': summary(rows), 'scope': 'selected training-state student continuations'}
        records.append(record)
        save_json(folder/'results.json', record)
        print('supported student', radius, summary(rows), flush=True)
    selected = max(records, key=lambda item: item['summary']['normal_clears'])
    save_json(OUT/'selection.json', {'candidates': records, 'selected': selected['checkpoint'], 'scope': 'training states only'})
    checkpoint = Path(selected['checkpoint'])
    manifest = json.loads(Path('.tmp_v1057_diverse_prefix_collection_20261130/manifest.json').read_text())
    assert manifest['usable']
    prefixes = {s['seed']: (Path(s['folder']), REFERENCE) for s in manifest['prefixes']}
    rows = []
    for start in range(0, 64, 8):
        rows.extend(batch_campaigns(BINARY, '/root/v400-data/game', OUT/'training', manifest['training_roots'][start:start+8], checkpoint,
                                    RECIPE, env_class=PhaseLogicEnv, warm_prefixes=prefixes))
        save_json(OUT/'training-progress.json', {'summary': summary(rows)})
    save_json(OUT/'results.json', {'checkpoint': str(checkpoint), 'checkpoint_sha256': sha256(checkpoint), 'episodes': rows,
              'summary': summary(rows), 'scope': 'training roots only; no acceptance claim', 'goal_complete': False})
    print('supported student training roots', summary(rows), flush=True)


if __name__ == '__main__':
    main()
