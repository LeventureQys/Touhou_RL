"""Train a centered bounded residual on all actual eleven-teacher actions."""
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1224_centered_terminal_body import CenteredTerminalBody
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

OUT = Path('.tmp_v1225_centered_terminal_training_20261130')
DATA = Path('.tmp_v1215_diverse_fullscope_terminal_data_20261130')
OLD = Path('.tmp_v1219_diverse_fullscope_body_refinement_20261130/raw_policy.ts')

def main():
    OUT.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(1225)
    torch.backends.cuda.matmul.allow_tf32 = False
    for source in (Path(__file__), ROOT / 'tools/rl/v1224_centered_terminal_body.py'):
        shutil.copy2(source, OUT / source.name)
    meta = json.loads((DATA / 'manifest.json').read_text())
    assert sha256(DATA / 'teacher_actions.npz') == meta['teacher_actions_sha256']
    with np.load(DATA / 'teacher_actions.npz', allow_pickle=False) as data:
        all_x = torch.from_numpy(data['features'][:, :522].copy())
        changed = torch.from_numpy(data['changed'].copy())
        all_y = torch.from_numpy(data['action'].copy()).long()
    x, y, anchors = all_x[changed], all_y[changed], all_x[~changed]
    assert len(x) == 1653
    source = torch.jit.load(str(OLD)).eval()
    actor = CenteredTerminalBody(OLD)
    assert all(torch.equal(v, actor.base.state_dict()[k]) for k, v in source.base.state_dict().items())
    torch.jit.script(actor.eval()).save(str(OUT / 'initial.ts'))
    with torch.no_grad():
        old_predictions = source(x)[0].argmax(-1)
        corrected = actor(x)[0].argmax(-1)
    initial_errors = torch.nonzero(old_predictions != y).flatten()
    assert len(initial_errors) == 4
    diagnostic = []
    for name, model in [('old', source), ('centered', actor)]:
        model.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x[initial_errors])[0], y[initial_errors])
        loss.backward()
        diagnostic.append({'model': name, 'loss': float(loss.detach()),
            'head_gradient_norms': {k: None if v.grad is None else float(v.grad.norm()) for k, v in model.head.named_parameters()}})
    save_json(OUT / 'initial_diagnostic.json', {'old_errors': initial_errors.tolist(),
        'centered_initial_correct': int((corrected == y).sum()), 'gradient_diagnostic': diagnostic})
    steps = 10000
    save_json(OUT / 'plan.json', {'source_body_sha256': sha256(OLD),
        'data_manifest_sha256': sha256(DATA / 'manifest.json'), 'optimizer_steps': steps,
        'optimizer_restart': True, 'prior_fine_steps': 24250, 'source_body_steps': 10000,
        'teacher_action_rows': len(x), 'architecture_change': 'subtract common raw action residual offset before16*tanh',
        'scope': 'true action labels on actual teacher states, frozen original NN, no future inference; not whole-game capability'})
    frozen = {k: v.clone() for k, v in actor.base.state_dict().items()}
    actor.cuda()
    x, y, anchors = x.cuda(), y.cuda(), anchors.cuda()
    parameters = list(actor.head.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=.0001, weight_decay=.001)
    hard = initial_errors.cuda()
    metrics = []
    for step in range(steps):
        ids = torch.cat((torch.randint(len(x), (128,), device='cuda'),
                         hard[torch.randint(len(hard), (64,), device='cuda')]))
        a = anchors[torch.randint(len(anchors), (256,), device='cuda')]
        logits = actor(x[ids])[0]
        anchor_logits = actor(a)[0]
        with torch.no_grad():
            prior = actor.base(a)[0]
        ce = F.cross_entropy(logits, y[ids])
        kl = F.kl_div(anchor_logits.log_softmax(-1), prior.softmax(-1), reduction='batchmean')
        loss = ce + .05 * kl
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.)
        optimizer.step()
        if (step + 1) % 1000 == 0:
            with torch.no_grad():
                scores = actor(x)[0]
                hard = F.cross_entropy(scores, y, reduction='none').topk(64).indices
                correct = int((scores.argmax(-1) == y).sum())
            record = {'step': step + 1, 'teacher_correct': correct, 'ce': float(ce.detach()), 'kl': float(kl.detach())}
            metrics.append(record)
            torch.save({'model': {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()},
                'optimizer': optimizer.state_dict(), 'steps': step + 1}, OUT / f'checkpoint-step-{step+1}.pt')
            print('centered action body', record, flush=True)
    weights = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
    assert all(torch.equal(v, weights['base.' + k]) for k, v in frozen.items())
    torch.save({'model': weights, 'optimizer': optimizer.state_dict(), 'steps': steps,
                'plan_sha256': sha256(OUT / 'plan.json')}, OUT / 'optimizer.pt')
    cpu = CenteredTerminalBody(OLD).eval()
    cpu.load_state_dict(weights)
    jit = torch.jit.script(cpu)
    jit.save(str(OUT / 'raw_policy.ts'))
    with torch.no_grad():
        predictions = jit(x.cpu())[0].argmax(-1)
    save_json(OUT / 'update.json', {'optimizer_steps': steps, 'optimizer_restart': True,
        'all_frozen_prior_tensors_equal': True, 'teacher_action_correct': int((predictions == y.cpu()).sum()),
        'teacher_action_rows': len(x), 'old_four_correct': int((predictions[initial_errors] == y.cpu()[initial_errors]).sum()),
        'checkpoint_sha256': sha256(OUT / 'raw_policy.ts'), 'metrics': metrics,
        'scope': 'training-label fit and real update only; timing gate and actual native evaluation still required'})

if __name__ == '__main__':
    main()
