"""Check true observation aliases and gradients at the new actual gate errors."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.rl.v1209_fullscope_terminal_policy import FullScopeTerminalPolicy
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

def main():
    out=Path('.tmp_v1235_gate_error_diagnostics_20261130');out.mkdir(exist_ok=False);torch.set_num_threads(1)
    source=Path('.tmp_v1231_full_coverage_gate_training_20261130');data=Path('.tmp_v1230_full_coverage_gate_data_20261130')
    body=Path('.tmp_v1229_dagger_body_continuation_20261130/raw_policy.ts')
    saved=torch.load(source/'optimizer.pt',map_location='cpu',weights_only=False);assert saved['steps']==20000
    actor=FullScopeTerminalPolicy(body,sha256(body));actor.load_state_dict(saved['model']);actor.eval()
    with np.load(data/'gate.npz',allow_pickle=False) as d:x=d['features'].copy();y=d['intervene'].copy()
    with np.load(source/'training_arbitration.npz',allow_pickle=False) as d:disagreement=d['disagreement'].copy()
    chosen=np.flatnonzero((y>.5)|disagreement);values=torch.from_numpy(x[chosen])
    with torch.no_grad():scores=torch.cat([actor.gate_logits(v) for v in values.split(512)])
    flags=(scores>0)!=(torch.from_numpy(y[chosen])>.5);errors=chosen[flags.numpy()]
    positives=np.flatnonzero(y>.5)
    physical=np.concatenate((x[:,:6],x[:,8:18],x[:,20:339],x[:,393:576]),axis=-1).clip(-4,4)
    clocks=np.round(x[:,394:490].reshape(-1,4,24)[:,:,5:8]*3600).astype(np.int32)%256
    def key(i):return hashlib.sha256(physical[i].tobytes()+clocks[i].tobytes()).digest()
    lookup={}
    for i in positives:lookup.setdefault(key(i),[]).append(int(i))
    pairs=[]
    for i in np.flatnonzero(y<.5):
        for p in lookup.get(key(i),[]):
            assert np.array_equal(physical[i],physical[p]) and np.array_equal(clocks[i],clocks[p])
            pair=torch.from_numpy(x[[p,i],:522])
            with torch.no_grad():prior=actor.base(pair)[0];centered=(prior-prior.amax(-1,keepdim=True)).clamp(-16,0)/8
            pairs.append({'positive_row':p,'negative_row':int(i),'all_gate_observable_inputs_equal':bool(torch.equal(centered[0],centered[1])),
                          'maximum_prior_relative_difference':float((centered[0]-centered[1]).abs().max())})
    selected=errors[:256];features=torch.from_numpy(x[selected]);clamped=features.clamp(-4,4)
    physical_t=torch.cat((clamped[...,:6],clamped[...,8:18],torch.zeros_like(clamped[...,18:20]),clamped[...,20:339],clamped[...,393:522],
                          actor.gate.phase_embedding(actor.phase(features)),clamped[...,522:576]),dim=-1)
    pre=actor.gate.context[0](physical_t);activations=actor.gate.context(physical_t)
    actor.zero_grad(set_to_none=True);loss=F.binary_cross_entropy_with_logits(actor.gate_logits(features),torch.from_numpy(y[selected]));loss.backward()
    gradients={k:None if v.grad is None else float(v.grad.norm()) for k,v in actor.named_parameters() if k.startswith(('gate.context','gate.adaptive','clock_projection'))}
    save_json(out/'verification.json',{'source_checkpoint_sha256':sha256(source/'raw_policy.ts'),'actual_optimizer_steps':saved['steps'],
        'data_manifest_sha256':sha256(data/'manifest.json'),'positive_rows':len(positives),'effective_errors_at_point5':len(errors),
        'physical_alias_pairs':pairs,'exact_gate_observable_opposite_label_pairs':sum(r['all_gate_observable_inputs_equal'] for r in pairs),
        'error_rows_inspected':len(selected),'context_preact_maximum':float(pre.detach().abs().max()),
        'context_fraction_saturated_abs_above_point9999':float((activations.detach().abs()>.9999).float().mean()),
        'gradient_norms':gradients,'clock_projection_weight_norm':float(actor.clock_projection.weight.detach().norm()),
        'scope':'exact opposite-label observation checks in actual training data and actual error gradients; no fullgame or heldout claim'})
    print('actual gate errors',len(errors),'exact opposite-label aliases',sum(r['all_gate_observable_inputs_equal'] for r in pairs),
          'context saturation fraction',float((activations.detach().abs()>.9999).float().mean()),flush=True)

if __name__=='__main__':main()
