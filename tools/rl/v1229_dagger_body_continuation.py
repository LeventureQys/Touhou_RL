"""Continue real Adam action learning on verified current-student DAgger states."""
import json
from pathlib import Path
import shutil
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1224_centered_terminal_body import CenteredTerminalBody
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

OUT = Path('.tmp_v1229_dagger_body_continuation_20261130')
DATA = Path('.tmp_v1221_current_student_terminal_data_20261130')
OLD = Path('.tmp_v1225_centered_terminal_training_20261130/raw_policy.ts')

def main():
    OUT.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(1229)
    torch.backends.cuda.matmul.allow_tf32 = False
    shutil.copy2(__file__, OUT / 'runner_source.py')
    deadline = time.monotonic() + 1800
    while not (DATA / 'manifest.json').exists():
        if time.monotonic() > deadline:
            raise TimeoutError('real current-student DAgger input replay required')
        time.sleep(3)
    meta = json.loads((DATA / 'manifest.json').read_text())
    assert sha256(DATA / 'teacher_actions.npz') == meta['teacher_actions_sha256']
    with np.load(DATA / 'teacher_actions.npz', allow_pickle=False) as data:
        features = torch.from_numpy(data['features'][:, :522].copy())
        labels = torch.from_numpy(data['action'].copy()).long()
        flags = torch.from_numpy(data['changed'].copy())
    x, y, anchors = features[flags], labels[flags], features[~flags]
    assert len(x) == meta['positive'] == 2233
    actor = CenteredTerminalBody(OLD).eval()
    torch.jit.script(actor).save(str(OUT / 'initial.ts'))
    with torch.no_grad():
        old = actor(x)[0].argmax(-1)
    assert bool((old[:1653] == y[:1653]).all())
    hard = torch.nonzero(old != y).flatten()
    assert len(hard) > 0
    frozen = {k: v.clone() for k, v in actor.base.state_dict().items()}
    save_json(OUT / 'plan.json', {'source_body_sha256': sha256(OLD), 'data_manifest_sha256': sha256(DATA / 'manifest.json'),
        'optimizer_steps': 18000, 'prior_fine_steps': 10000, 'additional_steps': 8000, 'optimizer_restart': False,
        'teacher_action_rows': len(x), 'initial_correct': int((old == y).sum()), 'previous_covered_correct': 1653,
        'scope': 'continued centered action body over11 expert paths plus4 current-student DAgger paths; actual actions, frozen original NN; no future inference'})
    actor.cuda()
    x, y, anchors, hard = x.cuda(), y.cuda(), anchors.cuda(), hard.cuda()
    parameters = list(actor.head.parameters())
    saved = torch.load(OLD.with_name('optimizer.pt'), map_location='cpu', weights_only=False)
    assert saved['steps'] == 10000
    optimizer = torch.optim.AdamW(parameters, lr=.0001, weight_decay=.001)
    optimizer.load_state_dict(saved['optimizer'])
    metrics = []
    for step in range(8000):
        ids = torch.cat((torch.randint(len(x), (128,), device='cuda'), hard[torch.randint(len(hard), (64,), device='cuda')]))
        a = anchors[torch.randint(len(anchors), (256,), device='cuda')]
        scores = actor(x[ids])[0]
        anchor_scores = actor(a)[0]
        with torch.no_grad():
            prior = actor.base(a)[0]
        ce = F.cross_entropy(scores, y[ids])
        kl = F.kl_div(anchor_scores.log_softmax(-1), prior.softmax(-1), reduction='batchmean')
        loss = ce + .05 * kl
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.)
        optimizer.step()
        if (step+1) % 1000 == 0:
            with torch.no_grad():
                scores = actor(x)[0]
                hard = F.cross_entropy(scores, y, reduction='none').topk(64).indices
            record = {'step': 10000+step+1, 'teacher_correct': int((scores.argmax(-1) == y).sum()), 'ce': float(ce.detach()), 'kl': float(kl.detach())}
            metrics.append(record)
            torch.save({'model': {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()},
                'optimizer': optimizer.state_dict(), 'steps': 10000+step+1}, OUT / f'checkpoint-step-{10000+step+1}.pt')
            print('current student body continuation', record, flush=True)
    weights = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
    assert all(torch.equal(v, weights['base.'+k]) for k, v in frozen.items())
    torch.save({'model': weights, 'optimizer': optimizer.state_dict(), 'steps': 18000,
        'plan_sha256': sha256(OUT / 'plan.json')}, OUT / 'optimizer.pt')
    cpu = CenteredTerminalBody(OLD).eval()
    cpu.load_state_dict(weights)
    jit = torch.jit.script(cpu)
    jit.save(str(OUT / 'raw_policy.ts'))
    with torch.no_grad():
        predictions = jit(x.cpu())[0].argmax(-1)
    fit = predictions == y.cpu()
    save_json(OUT / 'update.json', {'optimizer_steps': 18000, 'prior_fine_steps': 10000, 'additional_steps': 8000,
        'optimizer_restart': False, 'all_frozen_prior_tensors_equal': True, 'teacher_action_correct': int(fit.sum()),
        'teacher_action_rows': len(x), 'previous1653_correct': int(fit[:1653].sum()), 'new580_correct': int(fit[1653:].sum()),
        'checkpoint_sha256': sha256(OUT / 'raw_policy.ts'), 'metrics': metrics, 'scope': 'actual current-student data fit only; no native acceptance claim'})

if __name__ == '__main__':
    main()
