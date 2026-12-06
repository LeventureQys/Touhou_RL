"""Distill verified continuously correcting teachers into current-state logits."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import tools.rl.v1107_diverse_teacher_training as training
from tools.rl.v1068_supported_teacher import descriptors
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

ORIGINAL_DATASET=training.teacher_dataset
SOURCES=(Path('.tmp_v1116_receding_horizon_teacher_20261130'),
         Path('.tmp_v1117_receding_horizon_teacher_36505_20261130'),
         Path('.tmp_v1118_receding_horizon_teacher_36516_20261130'))
PROOFS=(Path('.tmp_v1119_mpc_full_hashes_20261130/verification.json'),
        Path('.tmp_v1122_mpc_36505_full_hashes_20261130/verification.json'),
        Path('.tmp_v1123_mpc_36516_full_hashes_20261130/verification.json'))
OUT=Path('.tmp_v1120_mpc_distillation_20261130')
EXTRA_MPC_MANIFESTS=()
MPC_ONLY=False


class FullGeometryActionHead(nn.Module):
    def __init__(self,directions):
        super().__init__()
        self.phase_embedding=nn.Embedding(1024,16)
        self.context=nn.Sequential(nn.Linear(482,128),nn.Tanh())
        self.action=nn.Sequential(nn.Linear(139,96),nn.Tanh(),nn.Linear(96,4))
        self.register_buffer('directions',directions)
        self.register_buffer('candidate_indices',torch.arange(18))
        nn.init.zeros_(self.action[-1].weight);nn.init.zeros_(self.action[-1].bias)

    def forward(self,features,prior):
        contexts=features[...,394:490].unflatten(-1,(4,24))
        bosses=(contexts[...,0]>.5)&(contexts[...,1]>.5)
        slot=bosses.to(torch.long).argmax(-1)
        phase=torch.round(contexts[...,8]*512).long().gather(-1,slot.unsqueeze(-1)).squeeze(-1).clamp(0,1023)
        # All native bullet/laser geometry, mobile-state bits, cooldown and
        # current interpreter contexts. Explicit global time/score is omitted.
        physical=torch.cat((features[...,:6],features[...,8:339],features[...,393:522],self.phase_embedding(phase)),dim=-1)
        context=self.context(physical)
        risk=features[...,339:393].unflatten(-1,(18,3))
        previous=self.candidate_indices==(torch.round(features[...,12]*71).long()//4).unsqueeze(-1)
        conditional=(prior-prior.amax(-1,keepdim=True)).unflatten(-1,(18,4)).clamp(-16,0)/8
        repeated=context.unsqueeze(-2)+torch.zeros_like(risk[...,:1])
        return self.action(torch.cat((repeated,risk,self.directions+torch.zeros_like(risk),
                          previous.to(features.dtype).unsqueeze(-1),conditional),dim=-1)).flatten(-2)


class MPCDistilledPolicy(training.GeometryTeacherPolicy):
    def __init__(self,phases,examples,radius=1.,scope_mode=0):
        super().__init__(phases,examples,radius,scope_mode)
        self.head=FullGeometryActionHead(self.base.directions.detach().clone())


def dataset(manifest_path):
    tx,tm,_,segments,continuations=ORIGINAL_DATASET(manifest_path)
    examples={x.numpy().tobytes():(x.numpy().copy(),mask.numpy().copy()) for x,mask in zip(tx,tm)}
    if MPC_ONLY:
        examples={};segments=[];continuations=[]
    model=torch.jit.load(str(training.REFERENCE)).eval();records=[];deadline=time.monotonic()+1800
    source_proofs=list(zip(SOURCES,PROOFS))
    for manifest_path_extra in EXTRA_MPC_MANIFESTS:
        while not manifest_path_extra.exists():
            if time.monotonic()>deadline:raise TimeoutError(f'actual additional MPC manifest missing: {manifest_path_extra}')
            time.sleep(10)
        more=json.loads(manifest_path_extra.read_text());assert more['usable_for_training']
        for entry in more['sources']:
            assert sha256(Path(entry['folder'])/'episode.json')==entry['record_sha256']
            assert sha256(Path(entry['proof']))==entry['proof_sha256']
            source_proofs.append((Path(entry['folder']),Path(entry['proof'])))
    assert len({str(source) for source,_ in source_proofs})==len(source_proofs)
    for source,proof_path in source_proofs:
        while not (source/'episode.json').exists():
            if time.monotonic()>deadline:raise TimeoutError(f'actual teacher episode missing: {source}')
            time.sleep(5)
        row=json.loads((source/'episode.json').read_text())
        assert row['mode']=='mpc_teacher' and row['seed']<38000 and row['end']!='query_cap'
        if not row['normal_cleared']:
            records.append({'source':str(source),'used':False,'end':row['end']});continue
        while not proof_path.exists():
            if time.monotonic()>deadline:raise TimeoutError(f'independent successful input proof missing: {proof_path}')
            time.sleep(5)
        proof=json.loads(proof_path.read_text())
        assert proof['all_per_frame_hashes_equal'] and proof['per_frame_mismatches']==0
        assert proof['seed']==row['seed'] and proof['frames']==row['frames']
        assert row['final_native_status']['cleared']==1 and row['final_native_status']['supervisor']==9
        assert row['final_native_status']['practice']==row['final_native_status']['retries']==0
        assert sha256(source/'trajectory.npz')==row['trajectory_sha256']
        assert row['checkpoint_sha256']==sha256(training.REFERENCE)
        with np.load(source/'trajectory.npz',allow_pickle=False) as data:
            x=torch.from_numpy(data['features'].copy());actions=data['action'].copy()
        baseline=[]
        with torch.inference_mode():
            for chunk in x.split(512):
                logits,_=model(chunk);top=logits.topk(2,dim=-1).values
                for i in torch.nonzero(top[:,0]-top[:,1]<1e-4).flatten().tolist():logits[i]=model(chunk[i])[0]
                baseline.extend(logits.argmax(-1).tolist())
        changed=np.asarray(baseline)!=actions
        eligible=(x[:,8].numpy()>.5)|(x[:,11].numpy()>.5)
        used=0
        for vector,action in zip(x[changed&eligible].numpy(),actions[changed&eligible]):
            contexts=vector[394:490].reshape(4,24)
            if not np.any((contexts[:,0]>.5)&(contexts[:,1]>.5)):continue
            key=vector.tobytes()
            if key not in examples:examples[key]=(vector,np.zeros(72,np.bool_))
            examples[key][1][int(action)]=True;used+=1
        # These actual successful-path states use the unchanged prior's own
        # greedy action, so they can preserve behavior without contradictory
        # anchors at the corrective demonstrations themselves.
        continuations.append(x[~changed][::4])
        record={'source':str(source),'used':True,'record_sha256':sha256(source/'episode.json'),
                'trajectory_sha256':row['trajectory_sha256'],'proof_sha256':sha256(proof_path),
                'actual_neural_deviations':int(changed.sum()),'used_mobile_corrective_states':used,
                'teacher_future_decisions':row['future_decisions'],'native_clear':True}
        records.append(record);segments.append(record)
    assert sum(r.get('used_mobile_corrective_states',0) for r in records)>=50
    result_x=torch.from_numpy(np.stack([r[0] for r in examples.values()]))
    result_m=torch.from_numpy(np.stack([r[1] for r in examples.values()]))
    _,phase=descriptors(result_x)
    save_json(OUT/'mpc_sources.json',{'sources':records,'mpc_only':MPC_ONLY,
              'scope':'verified full-ending teacher demonstrations; corrections are state-only training targets; no future queries in distilled policy'})
    return result_x,result_m,sorted(set(phase.long().tolist())),segments,continuations


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--steps',type=int,default=10000)
    parser.add_argument('--extra-mpc-manifests',type=Path,nargs='*',default=[])
    parser.add_argument('--initial-head',type=Path)
    parser.add_argument('--mpc-only',action='store_true')
    args=parser.parse_args();OUT=args.out;EXTRA_MPC_MANIFESTS=tuple(args.extra_mpc_manifests);MPC_ONLY=args.mpc_only
    training.GeometryTeacherPolicy=MPCDistilledPolicy
    training.teacher_dataset=dataset
    training.ONLY_SUCCESSFUL_ANCHORS=True
    training.CANDIDATE_SCOPES=((0,1.),(1,1.))
    training.EXTRA_SOURCES=('tools/rl/v1120_mpc_distillation.py',)
    training.INITIAL_HEAD=args.initial_head
    training.main(argparse.Namespace(out=OUT,steps=args.steps,teachers=Path('.tmp_v1106_fork_teacher_manifest_20261130/manifest.json')))
