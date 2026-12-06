"""Learn actual joint-stage teacher actions, caching only frozen NN prior outputs."""
import json
import math
from pathlib import Path
import shutil
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.rl.v1258_wide_campaign_policy import WideCampaignBody
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

OUT=Path('.tmp_v1319_incremental48_body_training_20261201')
DATA=Path('.tmp_v1294_gradient_data_stream_20261201/panel-48')

def prior_logits(base,x):
    result=[]
    with torch.no_grad():
        for values in x.split(1024):result.append(base(values[...,:522])[0])
    return torch.cat(result)

def main():
    OUT.mkdir(exist_ok=False);torch.set_num_threads(1);torch.manual_seed(1259);torch.backends.cuda.matmul.allow_tf32=False
    for p in (Path(__file__),ROOT/'tools/rl/v1258_wide_campaign_policy.py'):shutil.copy2(p,OUT/p.name)
    save_json(OUT/'waiting_plan.json',{'data':str(DATA),'fixed_gradient_roots':list(range(36628,36676)),
        'prior_optimizer':'.tmp_v1303_incremental32_body_training_20261201/optimizer.pt','prior_steps':34000,'additional_steps':8000,
        'excluded_validation_roots':list(range(36676,36692)),
        'scope':'waiting and source preparation are not completed SGD; preserve all old datasets/checkpoints; no dev/final labels'})
    deadline=time.monotonic()+21600
    while not (DATA/'manifest.json').exists():
        if time.monotonic()>deadline:raise TimeoutError('real joint-stage teacher data required')
        time.sleep(5)
    while True:
        available=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
        if available>=8*1024**3:break
        if time.monotonic()>deadline:raise TimeoutError('8GiB host available memory required before materializing expanded real data')
        time.sleep(10)
    save_json(OUT/'resource_precheck.json',{'host_MemAvailable_bytes':available,'minimum_available_bytes':8*1024**3})
    meta=json.loads((DATA/'manifest.json').read_text())
    assert meta['new_training_panel']==list(range(36628,36676)), 'Fixed48 gradient roots required; internal validation excluded'
    assert sha256(DATA/'teacher_actions.npz')==meta['teacher_actions_sha256'] and sha256(DATA/'gate.npz')==meta['gate_sha256']
    with np.load(DATA/'teacher_actions.npz',allow_pickle=False)as d:
        positive=d['changed'];px=d['features'][positive].copy();py=d['action'][positive].copy()
    assert len(px)==meta['positive']>=3290
    with np.load(DATA/'gate.npz',allow_pickle=False)as d:
        negatives=np.flatnonzero(d['intervene']<.5);chosen=np.sort(np.random.default_rng(1259).choice(negatives,min(131072,len(negatives)),replace=False));anchors=d['features'][chosen].copy()
    np.save(OUT/'anchor_indices.npy',chosen)
    previous=torch.load(Path('.tmp_v1303_incremental32_body_training_20261201/optimizer.pt'),map_location='cpu',weights_only=False);assert previous['steps']==34000
    actor=WideCampaignBody(REFERENCE,sha256(REFERENCE)).eval();actor.load_state_dict(previous['model']);frozen={k:v.clone()for k,v in actor.base.state_dict().items()}
    actor.cuda();x=torch.from_numpy(px).cuda();y=torch.from_numpy(py).long().cuda();a=torch.from_numpy(anchors).cuda()
    assert bool(actor.active(x).all()) and bool(actor.active(a).all())
    p=prior_logits(actor.base,x);ap=prior_logits(actor.base,a)
    gap=(p.amax(-1)-p.gather(-1,y[:,None]).squeeze(-1)).max();gain=max(1.,float(math.ceil((float(gap)+2)/32)))
    actor.gain.fill_(gain)
    initial=WideCampaignBody(REFERENCE,sha256(REFERENCE)).eval();initial.load_state_dict({k:v.detach().cpu().clone()for k,v in actor.state_dict().items()})
    torch.jit.script(initial).save(str(OUT/'initial.ts'))
    save_json(OUT/'plan.json',{'reference_sha256':sha256(REFERENCE),'data_manifest_sha256':sha256(DATA/'manifest.json'),
        'optimizer_steps':42000,'prior_fine_steps':34000,'additional_steps':8000,'optimizer_restart':False,'positive_rows':len(x),'negative_anchor_rows':len(a),
        'prior_optimizer_sha256':sha256(Path('.tmp_v1303_incremental32_body_training_20261201/optimizer.pt')),'cached_prior':'frozen reference NN logits on same actual current features; no native future query',
        'maximum_positive_prior_gap':float(gap),'residual_gain':gain,'input_encoder_features':756,
        'scope':'joint4B/5 PS0 and6B mobile zeroBomb, native current16+32 geometry, actual complete teacher paths; first3 original NN unchanged, full cold eval required'})
    parameters=[v for v in actor.parameters()if v.requires_grad];optimizer=torch.optim.AdamW(parameters,lr=.0001,weight_decay=.001);optimizer.load_state_dict(previous['optimizer'])
    for group in optimizer.param_groups:group['lr']=.0001
    hard=torch.arange(len(x),device='cuda');metrics=[]
    for step in range(8000):
        if step==6000:
            for group in optimizer.param_groups:group['lr']=.00001
        ids=torch.cat((torch.randint(len(x),(256,),device='cuda'),hard[torch.randint(len(hard),(64,),device='cuda')]))
        ai=torch.randint(len(a),(256,),device='cuda')
        scores=actor.action_logits(x[ids],p[ids]);anchor=actor.action_logits(a[ai],ap[ai])
        ce=F.cross_entropy(scores,y[ids]);kl=F.kl_div(anchor.log_softmax(-1),ap[ai].softmax(-1),reduction='batchmean')
        loss=ce+.1*kl;optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(parameters,1.);optimizer.step()
        if(step+1)%1000==0:
            with torch.no_grad():
                scores=actor.action_logits(x,p);hard=F.cross_entropy(scores,y,reduction='none').topk(min(64,len(x))).indices
                correct=int((scores.argmax(-1)==y).sum())
            record={'step':34000+step+1,'teacher_correct':correct,'teacher_rows':len(x),'ce':float(ce.detach()),'kl':float(kl.detach())};metrics.append(record)
            torch.save({'model':{k:v.detach().cpu().clone()for k,v in actor.state_dict().items()},'optimizer':optimizer.state_dict(),'steps':34000+step+1},OUT/f'checkpoint-step-{34000+step+1}.pt')
            print('joint wide action body',record,flush=True)
    weights={k:v.detach().cpu().clone()for k,v in actor.state_dict().items()};assert all(torch.equal(v,weights['base.'+k])for k,v in frozen.items())
    torch.save({'model':weights,'optimizer':optimizer.state_dict(),'steps':42000,'plan_sha256':sha256(OUT/'plan.json')},OUT/'optimizer.pt')
    cpu=WideCampaignBody(REFERENCE,sha256(REFERENCE)).eval();cpu.load_state_dict(weights);jit=torch.jit.script(cpu);jit.save(str(OUT/'raw_policy.ts'))
    with torch.no_grad():
        values=torch.cat([jit(v)[0]for v in torch.from_numpy(px).split(512)]);fit=values.argmax(-1)==torch.from_numpy(py)
        targets=values.gather(-1,torch.from_numpy(py).long()[:,None]).squeeze(-1)
        other=values.scatter(-1,torch.from_numpy(py).long()[:,None],float('-inf')).amax(-1)
    save_json(OUT/'update.json',{'optimizer_steps':42000,'prior_fine_steps':34000,'additional_steps':8000,'teacher_action_correct':int(fit.sum()),'teacher_action_rows':len(x),
        'all_frozen_prior_tensors_equal':True,'minimum_actual_cpu_teacher_margin':float((targets-other).min()),
        'checkpoint_sha256':sha256(OUT/'raw_policy.ts'),'metrics':metrics,'scope':'actual joint-stage action update and CPU teacher fit only; intervention and complete natural evaluation still required'})

if __name__=='__main__':
    main()
    from types import SimpleNamespace
    from tools.rl.v1261_campaign_update_audit import main as audit_saved_update
    audit_saved_update(SimpleNamespace(source=OUT,data=DATA,out=OUT/'update-audit',kind='body',body=None))
