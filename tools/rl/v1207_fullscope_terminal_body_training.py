"""Train all genuine6B teacher corrections, including ordinary enemies."""
import json
from pathlib import Path
import shutil
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl.v1206_fullscope_terminal_body import FullScopeTerminalBody
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

OUT=Path('.tmp_v1207_fullscope_terminal_body_training_20261130')
DATA=Path('.tmp_v1208_fullscope_terminal_data_20261130')
OLD=Path('.tmp_v1128_mpc_only_distillation_20261130/raw_policy.ts')

def main():
    OUT.mkdir(exist_ok=False);torch.set_num_threads(1);torch.manual_seed(1207);torch.backends.cuda.matmul.allow_tf32=False
    for rel in ('tools/rl/v1207_fullscope_terminal_body_training.py','tools/rl/v1206_fullscope_terminal_body.py'):
        shutil.copy2(ROOT/rel,OUT/Path(rel).name)
    actor=FullScopeTerminalBody(OLD);torch.jit.script(actor.eval()).save(str(OUT/'initial.ts'))
    deadline=time.monotonic()+2700
    while not (DATA/'manifest.json').exists():
        if time.monotonic()>deadline:raise TimeoutError('complete fullscope native data required')
        time.sleep(5)
    meta=json.loads((DATA/'manifest.json').read_text());assert meta['source_changed_total']==437
    assert sha256(DATA/'teacher_actions.npz')==meta['teacher_actions_sha256'] and sha256(DATA/'gate.npz')==meta['gate_sha256']
    with np.load(DATA/'teacher_actions.npz',allow_pickle=False) as d:
        allx=torch.from_numpy(d['features'][:,:522].copy());all_y=torch.from_numpy(d['action'].copy()).long();flags=torch.from_numpy(d['changed'].copy())
    x=allx[flags];y=all_y[flags];anchors=allx[~flags]
    assert len(x)==437 and len(anchors)>1000
    old=torch.jit.load(str(OLD),map_location='cpu').eval()
    with torch.inference_mode():covered=old.active(x)
    with torch.inference_mode():assert torch.allclose(actor(x[covered])[0],old(x[covered])[0],atol=1e-5)
    frozen={k:v.clone() for k,v in actor.base.state_dict().items()}
    save_json(OUT/'plan.json',{'source_body_sha256':sha256(OLD),'data_manifest_sha256':sha256(DATA/'manifest.json'),
              'old_covered_corrections':int(covered.sum()),'newly_covered_ordinary_enemy_corrections':int((~covered).sum()),
              'optimizer_steps':6000,'optimizer_restart':True,'source_body_steps':10000,
              'scope':'same head architecture and frozen prior; replace Boss-only scope by entire6B mobile zeroBomb; all437 genuine teacher actions, no future inference'})
    actor.cuda();x,y,anchors,covered=[v.cuda() for v in (x,y,anchors,covered)]
    optimizer=torch.optim.AdamW(actor.head.parameters(),lr=.0001,weight_decay=.001);metrics=[]
    new=torch.nonzero(~covered).flatten()
    for step in range(6000):
        ids=torch.cat((torch.randint(len(x),(128,),device='cuda'),new[torch.randint(len(new),(32,),device='cuda')]))
        a=anchors[torch.randint(len(anchors),(256,),device='cuda')]
        logits,_=actor(x[ids]);anchor_logits,_=actor(a)
        with torch.no_grad():prior,_=actor.base(a)
        ce=F.cross_entropy(logits,y[ids]);kl=F.kl_div(anchor_logits.log_softmax(-1),prior.softmax(-1),reduction='batchmean')
        loss=ce+.5*kl;optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(actor.head.parameters(),1.);optimizer.step()
        if (step+1)%1000==0:
            row={'step':step+1,'ce':float(ce.detach()),'kl':float(kl.detach())};metrics.append(row);print('fullscope action body',row,flush=True)
    weights={k:v.detach().cpu().clone() for k,v in actor.state_dict().items()}
    assert all(torch.equal(v,weights['base.'+k]) for k,v in frozen.items())
    torch.save({'model':weights,'optimizer':optimizer.state_dict(),'steps':6000,'source_body_steps':10000,'plan_sha256':sha256(OUT/'plan.json')},OUT/'optimizer.pt')
    cpu=FullScopeTerminalBody(OLD);cpu.load_state_dict(weights);jit=torch.jit.script(cpu.eval());jit.save(str(OUT/'raw_policy.ts'))
    with torch.inference_mode():pred=jit(x.cpu())[0].argmax(-1)
    fit=pred==y.cpu()
    save_json(OUT/'update.json',{'optimizer_steps':6000,'source_body_steps':10000,'optimizer_restart':True,'all_frozen_prior_tensors_equal':True,
              'teacher_action_correct':int(fit.sum()),'teacher_action_rows':len(fit),'old_covered_correct':int(fit[covered.cpu()].sum()),
              'newly_covered_correct':int(fit[~covered.cpu()].sum()),'checkpoint_sha256':sha256(OUT/'raw_policy.ts'),'metrics':metrics,
              'scope':'full teacher-action fit only; intervention gate and native whole-game evaluation still required'})
    print('fullscope body fit',int(fit.sum()),'/',len(fit),'new ordinary enemies',int(fit[~covered.cpu()].sum()),flush=True)

if __name__=='__main__':main()
