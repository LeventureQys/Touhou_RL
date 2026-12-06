"""Verify dense behavior update/export and measure retained real anchor actions."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl.v1179_dense_resource_policy import DenseResourcePolicy
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from touhou_rl.training_arena.logic import sha256

def main():
    torch.set_num_threads(1);source=Path('.tmp_v1180_dense_resource_training_20261130');data=Path('.tmp_v1178_resource_behavior_data_20261130')
    out=Path('.tmp_v1181_dense_update_audit_20261130');out.mkdir(exist_ok=False)
    plan=json.loads((source/'plan.json').read_text());saved=torch.load(source/'optimizer.pt',map_location='cpu',weights_only=False)
    assert saved['steps']==plan['optimizer_steps']==6000 and saved['plan_sha256']==sha256(source/'plan.json')
    assert {int(v['step']) for v in saved['optimizer']['state'].values()}=={6000}
    assert sha256(data/'manifest.json')==plan['data_manifest_sha256']
    meta=json.loads((data/'manifest.json').read_text())
    assert sha256(data/'behavior.npz')==meta['behavior_sha256'] and sha256(data/'anchors.npz')==meta['anchors_sha256']
    with np.load(data/'behavior.npz',allow_pickle=False) as d:
        x=torch.from_numpy(d['features'].copy());changed=torch.from_numpy(d['changed'].copy());y=torch.from_numpy(d['action'].copy())
    with np.load(data/'anchors.npz',allow_pickle=False) as d:ax=torch.from_numpy(d['features'].copy())
    actor=DenseResourcePolicy(REFERENCE,sha256(REFERENCE),x[changed]);actor.load_state_dict(saved['model']);actor.eval()
    reference=torch.jit.load(str(REFERENCE),map_location='cpu').eval();jit=torch.jit.load(str(source/'raw_policy.ts'),map_location='cpu').eval()
    assert all(torch.equal(v,saved['model']['base.'+k]) for k,v in reference.state_dict().items())
    assert jit.state_dict().keys()==saved['model'].keys() and all(torch.equal(v,saved['model'][k]) for k,v in jit.state_dict().items())
    mismatches=0;teacher_correct=0;anchor_changed=0;near_tie_changes=0
    with torch.inference_mode():
        for block in torch.cat((x,ax)).split(128):
            py,pv=actor(block);ts,tv=jit(block);assert torch.allclose(py,ts,atol=1e-5) and torch.allclose(pv,tv,atol=1e-5)
            mismatches+=int((py.argmax(-1)!=ts.argmax(-1)).sum())
        teacher_correct=int((jit(x[changed])[0].argmax(-1)==y[changed]).sum())
        anchors=torch.cat((x[~changed],ax))
        for block in anchors.split(128):
            actual=jit(block)[0];prior=reference(block[...,:522])[0]
            for scores in (actual,prior):
                pass
            difference=actual.argmax(-1)!=prior.argmax(-1)
            anchor_changed+=int(difference.sum());gaps=prior.topk(2,dim=-1).values
            near_tie_changes+=int((difference&((gaps[:,0]-gaps[:,1])<.1)).sum())
    assert mismatches==0
    save_json(out/'verification.json',{'source':str(source),'checkpoint_sha256':sha256(source/'raw_policy.ts'),
              'optimizer_sha256':sha256(source/'optimizer.pt'),'actual_optimizer_steps':6000,
              'optimizer_parameter_states':len(saved['optimizer']['state']),'all_frozen_base_tensors_equal':True,'all_exported_tensors_equal':True,
              'real_input_rows':len(x)+len(ax),'python_jit_action_mismatches':mismatches,
              'teacher_action_correct':teacher_correct,'teacher_action_rows':int(changed.sum()),'retention_anchor_rows':len(anchors),
              'retention_anchor_argmax_changes':anchor_changed,'retention_anchor_changes_prior_gap_below_point1':near_tie_changes,
              'scope':'actual saved update/export and sampled anchor diagnostics only; not held-out or native full-game success'})
    print('dense update audit',teacher_correct,'/',int(changed.sum()),'anchor changes',anchor_changed,'/',len(anchors),flush=True)

if __name__=='__main__':main()
