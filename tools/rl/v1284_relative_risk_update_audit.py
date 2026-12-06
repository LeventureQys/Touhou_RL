"""Audit actual joint-stage updates without treating training fit as acceptance."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.rl.v1258_wide_campaign_policy import WideCampaignBody
from tools.rl.v1280_relative_risk_policy import RelationalCampaignPolicy as ExpertAwareCampaignPolicy,RelationalTerminalPolicy as ExpertAwareTerminalPolicy
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

def main(args):
    args.out.mkdir(exist_ok=False);torch.set_num_threads(1)
    plan=json.loads((args.source/'plan.json').read_text());update=json.loads((args.source/'update.json').read_text())
    saved=torch.load(args.source/'optimizer.pt',map_location='cpu',weights_only=False)
    assert saved['plan_sha256']==sha256(args.source/'plan.json') and saved['steps']==plan['optimizer_steps']==update['optimizer_steps']
    states=saved['optimizer']['state'];assert states and {int(v['step'])for v in states.values()}=={saved['steps']}
    assert all(torch.isfinite(v['exp_avg']).all()and torch.isfinite(v['exp_avg_sq']).all()for v in states.values())
    reference=torch.jit.load(str(REFERENCE)).eval()
    if args.kind=='body':
        actor=WideCampaignBody(REFERENCE,sha256(REFERENCE)).eval();assert plan['reference_sha256']==sha256(REFERENCE)
    else:
        assert sha256(args.body)==plan['body_sha256']
        cls=ExpertAwareCampaignPolicy if args.kind=='campaign_gate' else ExpertAwareTerminalPolicy
        actor=cls(args.body,sha256(args.body)).eval();prior=torch.jit.load(str(args.body)).eval()
        assert all(torch.equal(v,saved['model']['inner.'+k])for k,v in prior.state_dict().items())
    actor.load_state_dict(saved['model'])
    assert all(torch.equal(v,actor.base.state_dict()[k])for k,v in reference.state_dict().items())
    jit=torch.jit.load(str(args.source/'raw_policy.ts')).eval()
    assert jit.state_dict().keys()==saved['model'].keys() and all(torch.equal(v,saved['model'][k])for k,v in jit.state_dict().items())
    initial=torch.jit.load(str(args.source/'initial.ts')).eval();changed=[k for k,v in jit.state_dict().items()if not torch.equal(v,initial.state_dict()[k])]
    assert changed and all(not k.startswith(('base.','inner.'))for k in changed)
    meta=json.loads((args.data/'manifest.json').read_text());assert sha256(args.data/'manifest.json')==plan['data_manifest_sha256']
    name='teacher_actions.npz'if args.kind=='body'else'gate.npz';key='teacher_actions_sha256'if args.kind=='body'else'gate_sha256'
    assert sha256(args.data/name)==meta[key]
    with np.load(args.data/name,allow_pickle=False)as d:
        x=d['features'].copy();flags=d['changed'].copy()if args.kind=='body'else d['intervene']>.5
        labels=d['action'][flags].copy()if args.kind=='body'else None
    indices=np.unique(np.r_[np.flatnonzero(flags),np.linspace(0,len(x)-1,min(4096,len(x))).astype(int)])
    differences=0;maximum=0.;proposed_differences=0
    with torch.no_grad():
        for values in torch.from_numpy(x[indices]).split(64):
            py,pyv=actor(values);ts,tsv=jit(values)
            assert torch.allclose(py,ts,atol=1e-5) and torch.allclose(pyv,tsv,atol=1e-5)
            differences+=int((py.argmax(-1)!=ts.argmax(-1)).sum());maximum=max(maximum,float((py-ts).abs().max()))
            if args.kind=='terminal_gate':
                p=actor.base(values[:,:522])[0];proposed=actor.proposed_logits(values,p);expected=actor.inner(values[:,:522])[0]
                assert torch.allclose(proposed,expected,atol=1e-5)
                proposed_differences+=int((proposed.argmax(-1)!=expected.argmax(-1)).sum())
        correct=None
        if args.kind=='body':
            predicted=torch.cat([jit(v)[0].argmax(-1)for v in torch.from_numpy(x[flags]).split(256)])
            correct=int((predicted==torch.from_numpy(labels)).sum());assert correct==update['teacher_action_correct']
    assert differences==proposed_differences==0
    save_json(args.out/'verification.json',{'source':str(args.source),'source_plan_sha256':sha256(args.source/'plan.json'),
        'optimizer_sha256':sha256(args.source/'optimizer.pt'),'checkpoint_sha256':sha256(args.source/'raw_policy.ts'),
        'actual_optimizer_steps':saved['steps'],'optimizer_parameter_states':len(states),'all_adam_step_counters_equal':True,
        'all_frozen_reference_tensors_equal':True,'all_exported_tensors_equal':True,'changed_parameter_tensors':changed,
        'real_input_rows':len(indices),'python_jit_action_mismatches':0,'maximum_logit_difference':maximum,
        'teacher_actions_correct':correct,'centered_terminal_proposal_action_mismatches':proposed_differences,
        'scope':'saved optimizer, frozen NN and actual-input export verification; training labels only, not native fullgame or heldout stability'})
    print('joint/paired update independently audited',args.kind,saved['steps'],len(indices),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','data','out'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--body',type=Path);p.add_argument('--kind',choices=('body','campaign_gate','terminal_gate'),required=True)
    main(p.parse_args())
