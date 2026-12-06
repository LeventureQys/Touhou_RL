"""Continue a saved gate with a margin at its actual deployed0.95 decision cut."""
import argparse
import json
import math
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1263_expert_aware_policy import ExpertAwareCampaignPolicy
from tools.rl.v1261_campaign_update_audit import main as audit_update
from tools.rl.v1328_bounded_frozen_evaluation import evaluate
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

SOURCE = Path('.tmp_v1324_incremental48_preservation_gate_20261201')
DATA = Path('.tmp_v1324_incremental48_preservation_data_20261201')
WIN = Path('.tmp_v1324_incremental48_winning_coverage_20261201')
BODY = Path('.tmp_v1319_incremental48_body_training_20261201/raw_policy.ts')


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    torch.set_num_threads(1)
    torch.manual_seed(1329)
    torch.backends.cuda.matmul.allow_tf32 = False
    meta = json.loads((DATA / 'manifest.json').read_text())
    source_update = json.loads((SOURCE / 'update.json').read_text())
    assert sha256(DATA / 'gate.npz') == meta['gate_sha256']
    available = [r for r in source_update['metrics'] if (SOURCE / f'checkpoint-step-{r["step"]}.pt').exists()]
    def rank(r):
        return (meta['positive'] - r['positive_above_point95'] + r['effective_negative_above_point95'],
                r['effective_negative_above_point95'], -r['minimum_positive_logit'], r['step'])
    selected = min(available, key=rank)
    source_checkpoint = SOURCE / f'checkpoint-step-{selected["step"]}.pt'
    previous = torch.load(source_checkpoint, map_location='cpu', weights_only=False)
    assert previous['steps'] == selected['step']
    assert {int(s['step']) for s in previous['optimizer']['state'].values()} == {selected['step']}
    actor = ExpertAwareCampaignPolicy(BODY, sha256(BODY)).eval()
    actor.load_state_dict(previous['model'])
    initial_weights = {name: value.clone() for name, value in actor.state_dict().items()}
    torch.jit.script(actor).save(str(args.out / 'initial.ts'))
    with np.load(SOURCE / 'arbitration.npz', allow_pickle=False) as data:
        effective = data['effective_disagreement'].copy()
    with np.load(DATA / 'gate.npz', allow_pickle=False) as data:
        labels = data['intervene'].copy()
        keep = (labels > .5) | effective
        actual_x, actual_y = data['features'][keep].copy(), labels[keep].copy()
    actor.cuda()
    x, y = torch.from_numpy(actual_x).cuda(), torch.from_numpy(actual_y).cuda()
    with torch.no_grad():
        p = torch.cat([actor.base(values[:, :522])[0] for values in x.split(512)])
        proposed = torch.cat([actor.inner.action_logits(values, prior) for values, prior in zip(x.split(512), p.split(512))])
    pos, neg = torch.nonzero(y > .5).flatten(), torch.nonzero(y < .5).flatten()
    parameters = [p for p in actor.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=.000001, weight_decay=.001)
    optimizer.load_state_dict(previous['optimizer'])
    for group in optimizer.param_groups:
        group['lr'] = .000001
    cutoff, margin = math.log(.95 / .05), .25
    def all_scores():
        with torch.no_grad():
            return torch.cat([actor.paired_score(x[i:i + 2048], p[i:i + 2048], proposed[i:i + 2048])
                              for i in range(0, len(x), 2048)])
    scores = all_scores()
    hard_pos = pos[scores[pos].topk(min(128, len(pos)), largest=False).indices]
    hard_neg = neg[scores[neg].topk(min(512, len(neg))).indices]
    metrics = []
    updates = 0
    for step in range(4000):
        pi = torch.cat((pos[torch.randint(len(pos), (64,), device='cuda')],
                        hard_pos[torch.randint(len(hard_pos), (64,), device='cuda')]))
        ni = torch.cat((neg[torch.randint(len(neg), (128,), device='cuda')],
                        hard_neg[torch.randint(len(hard_neg), (256,), device='cuda')]))
        ids = torch.cat((pi, ni))
        logits = actor.paired_score(x[ids], p[ids], proposed[ids])
        loss = F.relu(margin - (logits[:len(pi)] - cutoff)).mean() + F.relu(margin + logits[len(pi):] - cutoff).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.)
        optimizer.step()
        updates = step + 1
        if updates % 200 == 0:
            scores = all_scores()
            hard_pos = pos[scores[pos].topk(min(128, len(pos)), largest=False).indices]
            hard_neg = neg[scores[neg].topk(min(512, len(neg))).indices]
            record = {'additional_steps': updates, 'total_steps': selected['step'] + updates,
                'positive_false_negatives': int((scores[pos] <= cutoff).sum()),
                'negative_false_positives': int((scores[neg] > cutoff).sum()),
                'minimum_positive_margin': float(scores[pos].min() - cutoff),
                'minimum_negative_margin': float(cutoff - scores[neg].max()), 'hinge': float(loss.detach())}
            metrics.append(record)
            save_json(args.out / 'progress.json', record)
            print('deployed-cut margin refinement', record, flush=True)
            if min(record['minimum_positive_margin'], record['minimum_negative_margin']) > .15:
                break
    total = selected['step'] + updates
    weights = {name: value.detach().cpu().clone() for name, value in actor.state_dict().items()}
    assert all(torch.equal(value, weights[name]) for name, value in initial_weights.items() if name.startswith(('base.', 'inner.')))
    assert {int(s['step']) for s in optimizer.state_dict()['state'].values()} == {total}
    save_json(args.out / 'plan.json', {'kind': 'campaign', 'body_sha256': sha256(BODY),
        'reference_sha256': json.loads((SOURCE / 'plan.json').read_text())['reference_sha256'],
        'data_manifest_sha256': sha256(DATA / 'manifest.json'), 'optimizer_steps': total,
        'prior_fine_steps': selected['step'], 'additional_steps': updates, 'optimizer_restart': False,
        'source_checkpoint_sha256': sha256(source_checkpoint), 'selected_training_metric': selected,
        'fixed_deployed_threshold': .95, 'signed_margin': margin, 'learning_rate': .000001,
        'scope': 'actual saved Adam continuation; hinge at deployed decision cut, hard current-observation labels only, no dev/final gradients'})
    torch.save({'model': weights, 'optimizer': optimizer.state_dict(), 'steps': total,
                'plan_sha256': sha256(args.out / 'plan.json')}, args.out / 'optimizer.pt')
    cpu = ExpertAwareCampaignPolicy(BODY, sha256(BODY)).eval()
    cpu.load_state_dict(weights)
    torch.jit.script(cpu).save(str(args.out / 'raw_policy.ts'))
    save_json(args.out / 'update.json', {'optimizer_steps': total, 'additional_steps': updates,
        'checkpoint_sha256': sha256(args.out / 'raw_policy.ts'), 'metrics': metrics,
        'all_frozen_action_body_tensors_equal': True, 'goal_complete': False})
    del actor, optimizer, parameters, x, y, p, proposed, scores, actual_x, actual_y, logits, loss
    torch.cuda.empty_cache()
    audit_update(SimpleNamespace(source=args.out, data=DATA, out=args.out / 'update-audit', kind='campaign_gate', body=BODY))
    if not metrics or min(metrics[-1]['minimum_positive_margin'], metrics[-1]['minimum_negative_margin']) <= .15:
        save_json(args.out / 'incomplete_margin.json', {'last': metrics[-1], 'native_started': False})
        return 2
    cpu.threshold = .95
    policy = args.out / 'policy.ts'
    model = torch.jit.script(cpu)
    model.save(str(policy))
    winning = json.loads((WIN / 'manifest.json').read_text())
    checked = mismatches = 0
    with torch.inference_mode():
        for source in winning['sources']:
            path = Path(source['filtered_path'])
            assert sha256(path) == source['filtered_sha256']
            with np.load(path, allow_pickle=False) as data:
                values, expected = torch.from_numpy(data['features']), data['reference_action']
            actual = []
            for part in values.split(256):
                logits = model(part)[0]
                top = logits.topk(2, dim=-1).values
                for i in torch.nonzero(top[:, 0] - top[:, 1] < 1e-4).flatten().tolist():
                    logits[i] = model(part[i])[0]
                actual.append(logits.argmax(-1).numpy())
            mismatches += int((np.concatenate(actual) != expected).sum())
            checked += len(values)
    assert checked == winning['rows'] and mismatches == 0
    save_json(args.out / 'winning_behavior_verification.json', {'checkpoint_sha256': sha256(policy),
        'actual_potential_change_inputs_checked': checked, 'recorded_winning_action_mismatches': mismatches,
        'scope': 'all new42k-body potential changes across original123 training wins; offline source-action coverage only'})
    evaluate(policy, args.out / 'evaluation', 12)
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    try:
        sys.exit(main(args))
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
