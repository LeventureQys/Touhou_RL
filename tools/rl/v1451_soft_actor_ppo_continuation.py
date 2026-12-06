"""Continue actual Adam with fullEnding returns and an observed Phi control variate."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1445_soft_risk_actor import SoftRiskActor, RISK
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

SOURCE = Path('.tmp_v1446_soft_actor_terminal_ppo_20261201')
SOURCE_AUDIT = Path('.tmp_v1447_soft_actor_ppo_audit_20261201/verification.json')
INITIAL = Path('.tmp_v1445_soft_risk_actor_initial_20261201/initial.ts')
PHI = Path('.tmp_v1414_phi_training_cohort_20261201/natural')
PHI_AUDITS = Path('.tmp_v1422_phi_cohort_audit_20261201')


def main(args):
    args.out.mkdir(exist_ok=False); shutil.copy2(__file__, args.out / Path(__file__).name)
    torch.set_num_threads(1); torch.manual_seed(1451)
    verified = json.loads(SOURCE_AUDIT.read_text())
    old = json.loads((SOURCE / 'verification.json').read_text())
    assert verified['actual_actor_updates'] == old['actual_actor_updates'] == 832
    assert verified['all_exact_CPU1_current_encodings_equal'] and verified['frozen_risk_predictor_equal']
    assert sha256(SOURCE / 'last.pt') == old['last_checkpoint_sha256']
    meta = json.loads((SOURCE / 'manifest.json').read_text())
    assert sha256(SOURCE / 'behavior.npz') == meta['behavior_sha256']
    assert sha256(INITIAL) == old['initial_checkpoint_sha256']
    with np.load(SOURCE / 'behavior.npz', allow_pickle=False) as data:
        behavior = {k: data[k].copy() for k in data.files}
    reference_returns = np.empty(len(behavior['seed']), np.float32); reference_sources = []
    for seed in sorted(set(behavior['seed'].tolist())):
        assert 37000 <= seed < 37112
        folder = PHI / f'campaign-{seed}'
        row = json.loads((folder / 'episode.json').read_text())
        audit_path = PHI_AUDITS / f'campaign-{seed}' / 'verification.json'
        audit = json.loads(audit_path.read_text())
        assert audit['source_record_sha256'] == sha256(folder / 'episode.json')
        assert audit['all_actual72_inputs_equal'] and audit['native_events_and_terminal_reward_equal']
        reference_returns[behavior['seed'] == seed] = float(row['normal_cleared'])
        reference_sources.append({'seed': seed, 'Phi_terminal_return': int(row['normal_cleared']),
            'episode_sha256': sha256(folder / 'episode.json'), 'full_control_audit_sha256': sha256(audit_path)})
    # This is an action-independent, actually observed baseline per root.
    # It changes the variance of the same fullNormal1/else0 policy gradient.
    # No counterfactual outcome is assigned to an untested action.
    behavior['Phi_reference_return'] = reference_returns
    np.savez_compressed(args.out / 'behavior.npz', **behavior)
    manifest = dict(meta)
    manifest.update(behavior_sha256=sha256(args.out / 'behavior.npz'), reused_actual_episodes=True,
        source_behavior_sha256=meta['behavior_sha256'], source_behavior=str(SOURCE / 'behavior.npz'),
        reference_sources=reference_sources, no_new_native_samples=True,
        baseline='observed Phi fullEnding outcome, constant per root and independent of sampled actions')
    save_json(args.out / 'manifest.json', manifest)
    starting = torch.load(SOURCE / 'last.pt', map_location='cpu', weights_only=False)
    model = SoftRiskActor(RISK).eval(); model.load_state_dict(starting['model'])
    initial = torch.jit.load(str(INITIAL)).eval()
    frozen = {k: p.detach().cpu().clone() for k, p in model.state_dict().items()
        if not k.startswith(('actor.', 'critic.')) and k not in ('risk_gain', 'phi_adjustment')}
    save_json(args.out / 'plan.json', {'source_update_audit_sha256': sha256(SOURCE_AUDIT),
        'starting_checkpoint_sha256': sha256(SOURCE / 'last.pt'), 'starting_actor_updates': 832,
        'initial_behavior_checkpoint_sha256': sha256(INITIAL), 'source_actor_checkpoint_sha256': old['checkpoint_sha256'],
        'additional_epochs_max': args.epochs, 'actor_learning_rate': 3e-4, 'target_KL': .02,
        'same_actual_behavior_and_RNG': True, 'reference_sources': reference_sources,
        'fullNormal_terminal_reward': True, 'gamma': 1., 'lambda': 1., 'no_new_native_samples': True,
        'no_internal16_development_final_gradients': True, 'goal_complete': False})
    model.cuda().train()
    C, L, U, A, option, old_logp, returns, baseline = [torch.from_numpy(behavior[k]).cuda() for k in
        ('encoded_context', 'encoded_local', 'encoded_utility', 'encoded_active', 'option', 'log_prob', 'terminal_return', 'Phi_reference_return')]
    fit = torch.nonzero(A).flatten(); assert len(fit) == meta['actual_actor_training_decisions']
    temperature = meta['sampling_temperature']
    with torch.inference_mode():
        initial_gpu = SoftRiskActor(RISK).eval(); initial_gpu.load_state_dict(initial.state_dict()); initial_gpu.cuda()
        logit = torch.cat([initial_gpu.from_encoded(C[j:j + 256], L[j:j + 256], U[j:j + 256], A[j:j + 256])[0] for j in range(0, len(C), 256)]) / temperature
        error = float((logit.log_softmax(-1).gather(1, option[:, None]).flatten() - old_logp).abs().max())
        assert error < 1e-4
        old_probability = logit.softmax(-1)
        del initial_gpu
    save_json(args.out / 'preupdate_probability_verification.json', {'all_original_sampled_boundaries': len(C),
        'maximum_logp_error': error, 'unchanged_threshold': 1e-4, 'additional_actor_updates': 0})
    advantage = returns - baseline
    advantage = advantage / advantage[fit].std().clamp_min(1e-6)
    optimizer = torch.optim.Adam([{'params': list(model.actor.parameters()) + [model.risk_gain, model.phi_adjustment], 'lr': 1e-4},
        {'params': list(model.critic.parameters()), 'lr': 3e-4}])
    optimizer.load_state_dict(starting['optimizer']); optimizer.param_groups[0]['lr'] = 3e-4
    assert {int(s['step']) for s in optimizer.state.values()} == {832}
    torch.save(starting, args.out / 'selected-start.pt')
    selected_path = args.out / 'selected-start.pt'; selected_updates = 832
    updates, history = 832, []; began = time.perf_counter()
    for epoch in range(args.epochs):
        for index in fit[torch.randperm(len(fit), device=fit.device)].split(256):
            logits, value = model.from_encoded(C[index], L[index], U[index], A[index])
            scaled = logits / temperature
            logp = scaled.log_softmax(-1).gather(1, option[index, None]).flatten()
            ratio = (logp - old_logp[index]).exp()
            actor = -torch.minimum(ratio * advantage[index], ratio.clamp(.9, 1.1) * advantage[index]).mean()
            critic = F.mse_loss(value, returns[index])
            entropy = -(scaled.softmax(-1) * scaled.log_softmax(-1)).sum(-1).mean()
            loss = actor + .5 * critic - .001 * entropy
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], .5)
            optimizer.step(); updates += 1
        with torch.no_grad():
            current = torch.cat([model.from_encoded(C[j:j + 256], L[j:j + 256], U[j:j + 256], A[j:j + 256])[0] for j in range(0, len(C), 256)]) / temperature
            kl = float(F.kl_div(current[fit].log_softmax(-1), old_probability[fit], reduction='batchmean'))
            changed = int((current.argmax(-1) != logit.argmax(-1)).sum())
        record = {'additional_epoch': epoch + 1, 'cumulative_actor_updates': updates,
            'additional_actor_updates': updates - 832, 'behavior_KL_active': kl,
            'changed_greedy_options_on_same_behavior': changed, 'actor_loss': float(actor.detach()),
            'value_loss': float(critic.detach()), 'risk_gain': float(model.risk_gain.detach()),
            'Phi_adjustment': float(model.phi_adjustment.detach()), 'seconds': time.perf_counter() - began}
        history.append(record); save_json(args.out / 'progress.json', record)
        path = args.out / f'epoch-{epoch + 1}.pt'
        torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
            'critic_warm_optimizer': starting['critic_warm_optimizer'], 'actual_actor_updates': updates,
            'actual_value_warm_updates': 500, 'additional_actor_updates': updates - 832, 'metrics': record}, path)
        print('fullEnding Phi-baseline PPO continuation', json.dumps(record), flush=True)
        if kl <= .02:
            selected_path, selected_updates = path, updates
        else:
            break
    shutil.copyfile(path, args.out / 'last.pt')
    selected = torch.load(selected_path, map_location='cpu', weights_only=False)
    model.cpu().eval(); model.load_state_dict(selected['model'])
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in frozen.items())
    export = torch.jit.script(model); export.save(str(args.out / 'policy.ts'))
    changed, count = 0, 0
    with torch.inference_mode():
        for j in range(0, len(C), 256):
            xx = torch.from_numpy(behavior['features'][j:j + 256]); pp = torch.from_numpy(behavior['prior'][j:j + 256])
            a = model.option_logits(xx, pp)[0]; b = export.option_logits(xx, pp)[0]
            assert torch.equal(a, b)
            changed += int((a.argmax(-1) != initial.option_logits(xx, pp)[0].argmax(-1)).sum()); count += len(xx)
    save_json(args.out / 'verification.json', {'checkpoint_sha256': sha256(args.out / 'policy.ts'),
        'last_checkpoint_sha256': sha256(args.out / 'last.pt'), 'selected_checkpoint': str(selected_path),
        'selected_checkpoint_sha256': sha256(selected_path), 'initial_checkpoint_sha256': sha256(INITIAL),
        'starting_checkpoint_sha256': old['checkpoint_sha256'], 'starting_actor_updates': 832,
        'actual_actor_updates': updates, 'actual_additional_actor_updates': updates - 832,
        'selected_actor_updates': selected_updates, 'selected_additional_actor_updates': selected_updates - 832,
        'actual_value_warm_updates': 500, 'additional_value_warm_updates': 0,
        'actual_sampled_option_decisions': len(C), 'actual_actor_training_decisions': len(fit),
        'actual_full_campaigns': 8, 'new_full_campaigns': 0, 'sampled_fullNormal_successes': old['sampled_fullNormal_successes'],
        'preSGD_maximum_logp_error': error, 'preSGD_threshold_unchanged': 1e-4,
        'frozen_reference_equal': True, 'frozen_risk_predictor_equal': True,
        'python_jit_actual_inputs_equal': count, 'changed_greedy_options_on_behavior': changed,
        'root_constant_Phi_baseline': True, 'gamma': 1., 'lambda': 1., 'history': history,
        'scope': 'continued actual Adam on reused fullEnding experience, no new games and no frozen capability claim', 'goal_complete': False})
    print('continued fullNormal soft actor PPO complete', updates, selected_updates, changed, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=24)
    main(p.parse_args())
