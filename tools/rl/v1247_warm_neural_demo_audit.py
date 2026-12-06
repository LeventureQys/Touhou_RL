"""Audit real warm-prefix neural suffixes, preserving their actual warm provenance."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.rl.v904_logic_learning import action_mask,load_policy,save_json
from tools.rl.v912_normal_campaign import cleared
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from touhou_rl.training_arena.logic import sha256
OUT=Path('.tmp_v1247_warm_neural_demo_audit_20261130')
CHECKPOINT=Path('.tmp_v1243_wide_gate_refinement_20261130/candidate-0/policy.ts')

def audit(source,checkpoint,draws):
    row=json.loads((source/"episode.json").read_text());assert sha256(source/"trajectory.npz")==row["trajectory_sha256"]
    assert row["checkpoint_sha256"]==sha256(checkpoint)
    assert row["warm_prefix"] is not None and row["start_stage"]==7
    prefix=Path(row["warm_prefix"]["folder"]);meta=json.loads((prefix/"metadata.json").read_text())
    assert sha256(prefix/"metadata.json")==row["warm_prefix"]["metadata_sha256"]
    assert sha256(prefix/"prefix.npy")==meta["prefix_sha256"] and len(np.load(prefix/"prefix.npy",allow_pickle=False))==meta["frames"]
    assert meta["seed"]==row["seed"] and sha256(Path(meta["source"])/"episode.json")==meta["source_record_sha256"]
    original=json.loads((Path(meta["source"])/"episode.json").read_text())
    assert original["checkpoint_sha256"]==sha256(REFERENCE)
    assert sha256(Path(meta["source"])/"trajectory.npz")==original["trajectory_sha256"]
    assert row["mode"]=="student" and row["action_source"]=="neural policy" and row["forced_first_action"] is None and row["teacher_fork"] is None
    assert row["reset_state"]["stage"]==0 and row["final_native_status"]["retries"]==row["final_native_status"]["practice"]==0
    assert row["normal_cleared"]==cleared(row["final_native_status"],row["visited_stages"])
    assert all(all(cfg[key]==0 for key in ("musicMode","playSounds","musicVolume","sfxVolume")) for cfg in row["audio"])
    with np.load(source/"trajectory.npz",allow_pickle=False) as data:part={key:data[key].copy() for key in data.files}
    x=part["features"];n=len(x);state=row["final_state"];mask=part["stochastic"].astype(bool)
    assert row["sample_from_stage"] in (3,7)
    expected_mask=(part["stage"]>=row["sample_from_stage"])&(x[:,8]>.5) if row["mode"]=="sample" else np.zeros(n,bool)
    assert np.array_equal(mask,expected_mask)
    assert np.array_equal(part["mask"],np.array([action_mask(a) for a in part["action"]]))
    died=np.maximum(0,np.r_[x[1:,5]*4,state["deaths"]]-x[:,5]*4)
    spent=np.maximum(0,x[:,3]*8-np.r_[x[1:,3]*8,state["bombs_remaining"]])
    changed=np.r_[part["stage"][1:],state["stage"]]!=part["stage"]
    assert np.allclose(part["native_deaths_delta"],died,atol=1e-6,rtol=0)
    assert np.allclose(part["native_bombs_spent"],spent,atol=1e-6,rtol=0)
    assert np.array_equal(part["native_stage_change"],changed)
    advanced=np.diff(np.r_[meta["frames"],part["frame"]]);assert np.all((advanced>=1)&(advanced<=2))
    reward=.00001*advanced-3*died-.03*spent+10*changed
    reward[-1]+=100 if row["normal_cleared"] else 0 if row["end"]=="frame_cap" else -8
    assert np.allclose(part["reward"],reward,atol=2e-5,rtol=0)
    assert np.isclose(part["reward"].sum(),row["return"],atol=1e-5)
    model=load_policy(checkpoint);torch.set_num_threads(1)
    original_model=load_policy(REFERENCE)
    assert model.residual_stage==7 and model.prefix_policy_sha256==sha256(REFERENCE)
    assert all(torch.equal(v,model.base.state_dict()[k]) for k,v in original_model.state_dict().items())
    with np.load(Path(meta["source"])/"trajectory.npz",allow_pickle=False) as data:
        prior_features=data["features"][:meta["source_decisions"]].copy()
    with torch.no_grad():assert not bool(model.inner.active(torch.from_numpy(prior_features)).any())
    generator=torch.Generator().manual_seed(row["sampling_rng_seed"])
    max_log_error=0.;draw_count=0;greedy_count=0
    for start in range(0,n,512):
        end=min(n,start+512);samples=torch.from_numpy(x[start:end]).float()
        with torch.inference_mode():
            logits,_=model(samples);top=logits.topk(2,dim=-1).values
            for index in torch.nonzero(top[:,0]-top[:,1]<1e-4).flatten().tolist():logits[index]=model(samples[index])[0]
            actions=torch.from_numpy(part["action"][start:end]).long();active=torch.from_numpy(mask[start:end])
            assert torch.equal(logits.argmax(-1)[~active],actions[~active])
            greedy_count+=int((~active).sum())
            if active.any():
                scaled=logits/row["sampling_temperature"];probabilities=scaled.softmax(-1)
                logprob=scaled.log_softmax(-1).gather(-1,actions[:,None]).squeeze(-1)
                error=(logprob[active]-torch.from_numpy(part["log_prob"][start:end])[active]).abs()
                max_log_error=max(max_log_error,float(error.max()))
                for index in torch.nonzero(active).flatten().tolist():
                    if draw_count>=draws:break
                    selected=int(torch.multinomial(probabilities[index],1,generator=generator))
                    assert selected==int(actions[index]),(row["seed"],start+index,"sampling generator mismatch")
                    draw_count+=1
    assert max_log_error<1e-4,max_log_error
    result={"source":str(source),"record_sha256":sha256(source/"episode.json"),"seed":row["seed"],"decisions":n,
            "deterministic_actions_checked":greedy_count,"stochastic_probabilities_checked":int(mask.sum()),
            "sampling_draws_exact":draw_count,"max_log_probability_error":max_log_error,"deaths":float(died.sum()),
            "bombs_spent":float(spent.sum()),"reward_recomputed":True,"native_flags_valid":True,"normal_cleared":row["normal_cleared"]}
    print("fast rollout audited",row["seed"],n,"draws",draw_count,"log error",max_log_error,flush=True)
    return result

def full_inputs(source,row):
    meta=row['warm_prefix'];folder=Path(meta['folder']);p=folder/'prefix.npy'
    if 'metadata_sha256' in meta:
        verified=json.loads((folder/'metadata.json').read_text());assert sha256(p)==verified['prefix_sha256']
    else:assert sha256(p)==meta['prefix_sha256']
    past=np.load(p,allow_pickle=False)
    with np.load(source/'trajectory.npz',allow_pickle=False) as d:masks=d['mask'].copy();frames=d['frame'].copy()
    steps=np.diff(np.r_[len(past),frames]);assert np.all((steps>=0)&(steps<=2))
    result=np.r_[past,np.repeat(masks,steps)].astype(np.uint16);assert len(result)==row['frames'];return result

def one(job):
    source,teacher=job;result=audit(source,CHECKPOINT,0)
    student=json.loads((source/'episode.json').read_text());target=json.loads((teacher/'episode.json').read_text())
    a=full_inputs(source,student);b=full_inputs(teacher,target);n=min(len(a),len(b));different=np.flatnonzero(a[:n]!=b[:n])
    result['teacher_source']=str(teacher);result['teacher_record_sha256']=sha256(teacher/'episode.json')
    result['same_complete_teacher_inputs']=np.array_equal(a,b)
    result['first_input_divergence_frame']=None if not len(different) and len(a)==len(b) else int(different[0]+1) if len(different) else n+1
    result['teacher_frames']=len(b);result['neural_frames']=len(a)
    return result

def main():
    OUT.mkdir(exist_ok=False);shutil.copy2(__file__,OUT/'runner_source.py')
    data=json.loads(Path('.tmp_v1221_current_student_terminal_data_20261130/manifest.json').read_text());jobs=[]
    for item in data['sources']:
        teacher=Path(item['source']);row=json.loads((teacher/'episode.json').read_text())
        source=CHECKPOINT.parent/'training'/f"campaign-{row['seed']}"
        assert source.joinpath('episode.json').exists()
        jobs.append((source,teacher))
    assert len(jobs)==15
    with ProcessPoolExecutor(max_workers=3) as pool:rows=list(pool.map(one,jobs))
    save_json(OUT/'verification.json',{'checkpoint_sha256':sha256(CHECKPOINT),'episodes':rows,
        'actual_neural_suffix_decisions':sum(r['decisions'] for r in rows),
        'same_complete_teacher_input_paths':sum(r['same_complete_teacher_inputs'] for r in rows),
        'natural_cold_episodes':0,'warm_prefix_episodes':len(rows),
        'scope':'actual2frame neural suffix actions, event rewards and frozen phi prefix identity; warm training demonstrations only, not cold qualification or held-out95% acceptance'})
    print('warm genuine NN suffix audits passed',len(rows),'same complete teacher inputs',sum(r['same_complete_teacher_inputs'] for r in rows),flush=True)
if __name__=='__main__':main()
