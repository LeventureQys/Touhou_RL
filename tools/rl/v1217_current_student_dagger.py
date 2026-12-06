"""Collect teacher corrections on current-student states, preserving its frozen early actor."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl.v904_logic_learning import save_json,action_mask
from tools.rl.v912_normal_campaign import cleared
from tools.rl.v1058_terminal_branch_teacher import REFERENCE,RECIPE
from tools.rl.v1103_fork_teacher import BINARY,GAME
from tools.rl.v906_logic_rescue import AttachedBranches
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv
from touhou_rl.training_arena.fork_logic import ForkPhaseEnv
from touhou_rl.training_arena.logic import sha256
from touhou_rl.v400.gym.protocol import HarnessError



def observation(env,previous,cooldown,model):
    state,short,reply=env.observe(previous,cooldown,RECIPE)
    if int(model.input_features)==522:return state,short,reply
    assert int(model.input_features)==576
    other,long,peek=env.observe(previous,cooldown,replace(RECIPE,horizon=32))
    assert state==other and reply['hash']==peek['hash'] and int(peek['advanced'])==0
    assert np.array_equal(short[:339],long[:339]) and np.array_equal(short[393:],long[393:])
    return state,np.r_[short,long[339:393]],reply


def query(parent,template,out,choices,previous,cooldown,model,horizon,forced_steps):
    results=[]
    with ExitStack() as stack:
        for i,choice in enumerate(choices):
            env=stack.enter_context(ForkPhaseEnv(parent,template,out/f'branch-{i}'))
            state,vector,_=observation(env,previous,cooldown,model)
            results.append({'env':env,'choice':choice,'state':state,'vector':vector,'cooldown':cooldown,
                    'deaths':state['deaths'],'bombs':state['bombs_remaining'],'fatal_at':horizon+1,
                    'actions':[],'observations':[],'cost':0.,'done':False,'status':env.status()})
        for step in range(horizon):
            active=[r for r in results if not r['done']]
            if not active:break
            vectors=torch.from_numpy(np.stack([r['vector'] for r in active]))
            with torch.inference_mode():
                logits,_=model(vectors)
                top=logits.topk(2,dim=-1).values
                for i in torch.nonzero(top[:,0]-top[:,1]<1e-4).flatten().tolist():logits[i]=model(vectors[i])[0]
                actions=logits.argmax(-1).tolist();logp=logits.log_softmax(-1)
            tickets=[]
            for i,r in enumerate(active):
                action=actions[i]
                if r['choice'] is not None and step<forced_steps:action=r['choice']
                r['actions'].append(action);r['observations'].append(r['vector'].copy())
                if step<forced_steps:r['cost']-=float(logp[i,action])
                tickets.append(r['env'].submit_fast_step(action,action_mask(action),r['cooldown'],RECIPE,2))
            for r,ticket in zip(active,tickets):
                before=r['state']
                state,vector,cd,info,native=r['env'].receive_fast_step(ticket)
                if not info['terminated']:state,vector,_=observation(r['env'],r['actions'][-1],cd,model)
                fatal=(before['player_state'] in (0,3) and state['player_state']==2 and state['bombs_remaining']<=0) or state['deaths']>r['deaths']
                if fatal:r['fatal_at']=min(r['fatal_at'],step)
                r.update(state=state,vector=vector,cooldown=cd,status=native,
                         done=info['terminated'] or native['supervisor']==9 or bool(native['retry_menu']))
        for r in results:
            won=cleared(r['status'],[0,1,2,4,5,7])
            missed=r['state']['deaths']-r['deaths']
            fatal=int(r['fatal_at']<=horizon)
            # A delayed collision is only a search heuristic. Success is still
            # decided by the eventual real full campaign ending below.
            r['score']=(-int(won),missed,fatal,-r['fatal_at'],
                        max(0,r['bombs']-r['state']['bombs_remaining']),r['cost'])
            r.pop('env')
    return results


def main(args):
    torch.set_num_threads(1)
    assert args.seed<38000 and 1<=args.horizon<=128 and 1<=args.forced_steps<=16
    args.out.mkdir(exist_ok=False)
    for rel in ('tools/rl/v1217_current_student_dagger.py','touhou_rl/training_arena/fork_logic.py'):
        target=args.out/'sources'/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,target)
    manifest=json.loads(Path('.tmp_v1089_diverse_training_reference_20261130/manifest.json').read_text());assert manifest['usable']
    meta=next(m for m in manifest['prefixes'] if m['seed']==args.seed)
    folder=Path(meta['folder']);assert json.loads((folder/'metadata.json').read_text())==meta
    assert sha256(folder/'prefix.npy')==meta['prefix_sha256'] and meta['checkpoint_sha256']==sha256(REFERENCE)
    prefix_source=Path(meta['source'])/'episode.json'
    assert sha256(prefix_source)==meta['source_record_sha256']
    prefix_record=json.loads(prefix_source.read_text())
    prefix_visited=[0]+[e['state']['stage'] for e in prefix_record['events'] if e['event']=='stage_enter' and e['frame']<=meta['frames']]
    assert prefix_visited==[0,1,2,4,5,7]
    checkpoint=Path(args.checkpoint)
    model=torch.jit.load(str(checkpoint)).eval()
    expert=torch.jit.load(str(REFERENCE)).eval()
    assert model.prefix_policy_sha256==sha256(REFERENCE) and model.residual_stage==7 and model.input_features==576
    original=expert.state_dict();actual_base=model.base.state_dict()
    assert original.keys()==actual_base.keys() and all(torch.equal(v,actual_base[k]) for k,v in original.items())
    save_json(args.out/'plan.json',{'seed':args.seed,'backend_sha256':sha256(BINARY),'checkpoint_sha256':sha256(checkpoint),'prefix_checkpoint_sha256':sha256(REFERENCE),'expert_checkpoint_sha256':sha256(REFERENCE),
              'prefix_metadata_sha256':sha256(folder/'metadata.json'),'horizon_frames':args.horizon*2,
              'forced_frames':args.forced_steps*2,'max_normal_commit_frames':32,'repair_commit_frames':8,'repair_trigger_frames':32,'observation_features':576,
              'scope':'privileged training teacher with real future forks; never a deployed state-only policy or final acceptance'})
    rows=[];log=[];corrections=0;future_decisions=0;started=time.perf_counter()
    with PhaseLogicEnv(BINARY,GAME,args.out/'parent') as env:
        reset=env.reset(args.seed);assert reset==meta['reset_state'] and env.reset_reply['hash']==meta['reset_hash']
        env.sequence(np.load(folder/'prefix.npy',allow_pickle=False))
        previous,cooldown=meta['previous'],meta['cooldown']
        state,vector,_=observation(env,previous,cooldown,model)
        assert np.array_equal(vector[:522],np.load(folder/'expected_observation.npy',allow_pickle=False))
        differences={k:[meta['state'][k],v] for k,v in state.items() if meta['state'][k]!=v}
        assert set(differences).issubset({'stage_generation'})
        native=env.status();assert native==meta['native']
        for serial in range(args.max_queries):
            if cleared(native,[0,1,2,4,5,7]) or native['supervisor']==9 or native['retry_menu'] or env.done:break
            engine=AttachedBranches(env);parent_hash=engine.hash();before=env.state()
            # A just-finished stage loader can still be exiting. Observe only;
            # do not weaken native Ready(), step frames, or copy a live thread.
            debug_log=[];deadline=time.monotonic()+.5
            while True:
                debug=env.client.debug();debug_log.append(debug)
                if debug.get('threads')=='1':break
                if debug.get('setupState')!='0' or debug.get('subthread')!='0':break
                if time.monotonic()>=deadline:break
                time.sleep(.005)
            assert engine.hash()==parent_hash and env.state()==before
            template=None;refusal=None
            if debug.get('threads')=='1' and debug.get('subthread')=='0' and debug.get('setupState')=='0':
                try:
                    template=engine.park()
                except HarnessError as error:
                    if 'ERR park-unsafe' not in str(error):raise
                    refusal=str(error)
                    assert engine.hash()==parent_hash and env.state()==before
            if template is None:
                # Cooperative stage setup needs real frames, not wall-clock
                # waiting. Let the unchanged actor cross that boundary; no
                # fork or future supervision is allowed during active loading.
                with torch.inference_mode():action=int(model(torch.from_numpy(vector))[0].argmax())
                old=state;actual=vector.copy()
                state,vector,cooldown,info,native=env.fast_step(action,action_mask(action),cooldown,RECIPE,2)
                if not info['terminated']:state,vector,_=observation(env,action,cooldown,model)
                rows.append((actual,action,action_mask(action),env.frames,old['stage'],max(0,state['deaths']-old['deaths']),
                             max(0,old['bombs_remaining']-state['bombs_remaining']),0))
                previous=action
                log.append({'origin_frame':before['frame'],'kind':'unchanged actor across native loading boundary',
                            'debug':debug,'native_park_refusal':refusal,'candidates':0,'committed_decisions':1,'repaired':False})
                save_json(args.out/'loading-progress.json',{'frames':env.frames,'debug':debug,'fork_guard_preserved':True})
                continue
            if len(debug_log)>1:save_json(args.out/f'fork_wait-{serial}.json',{'debug':debug_log,'tracked_state_unchanged':True,'native_guard_preserved':True})
            origin=env.frames
            baseline=query(env,template,args.out/'queries'/f'q-{serial}'/'baseline',[None],previous,cooldown,model,args.horizon,args.forced_steps)[0]
            future_decisions+=len(baseline['actions']);best=baseline;probed=1;candidates=[]
            if (baseline['score'][1]>0 or baseline['score'][2]>0) and -baseline['score'][3]<16:
                shoot=int(baseline['actions'][0]//2%2)
                actions=[move*4+shoot*2+bomb for move in range(18) for bomb in range(2)]
                reference=query(env,template,args.out/'queries'/f'q-{serial}'/'reference-baseline',[None],previous,cooldown,expert,args.horizon,args.forced_steps)[0]
                future_decisions+=len(reference['actions']);candidates=[reference]
                for start in range(0,len(actions),12):
                    current=query(env,template,args.out/'queries'/f'q-{serial}'/f'alternatives-{start}',
                                  actions[start:start+12],previous,cooldown,expert,args.horizon,args.forced_steps)
                    future_decisions+=sum(len(r['actions']) for r in current);candidates.extend(current)
                probed+=len(candidates)
                best=min([baseline]+candidates,key=lambda r:r['score'])
            assert engine.hash()==parent_hash and env.state()==before
            if candidates:
                labels=args.out/'query_labels'/f'q-{serial}';labels.mkdir(parents=True)
                np.save(labels/'observation.npy',vector)
                save_json(labels/'outcomes.json',{'origin_frame':origin,'observation_sha256':sha256(labels/'observation.npy'),
                          'cases':[{'forced_action':r['choice'],'actor_role':'student' if r is baseline else 'expert-reference','score':r['score'],'decisions':len(r['actions']),
                                    'final_state':r['state'],'final_native':r['status']} for r in [baseline]+candidates],
                          'selected_forced_action':best['choice'],
                          'scope':'actual short-horizon native death and hit labels only; not full-ending counterfactual labels; teacher full ending evaluated separately'})
            repaired=best is not baseline;corrections+=int(repaired)
            advance=4 if repaired else 16
            if not repaired and baseline['score'][2]>0:advance=min(advance,max(1,int(-baseline['score'][3])-15))
            commit=min(advance,len(best['actions']))
            for j,action in enumerate(best['actions'][:commit]):
                # The committed actual parent must reproduce the queried real
                # future exactly; this catches history and fork leakage.
                _,actual,_=observation(env,previous,cooldown,model)
                expected=best['observations'][j]
                assert len(expected) in (522,576) and np.array_equal(actual[:len(expected)],expected),(serial,j,'parent/fork observation')
                old=state
                state,vector,cooldown,info,native=env.fast_step(action,action_mask(action),cooldown,RECIPE,2)
                if not info['terminated']:state,vector,_=observation(env,action,cooldown,model)
                rows.append((actual,action,action_mask(action),env.frames,old['stage'],max(0,state['deaths']-old['deaths']),
                             max(0,old['bombs_remaining']-state['bombs_remaining']),int(repaired)))
                previous=action
                if env.done or native['supervisor']==9 or native['retry_menu']:break
            log.append({'origin_frame':origin,'candidates':probed,'baseline_score':baseline['score'],'selected_score':best['score'],
                        'selected_forced_action':best['choice'],'committed_decisions':commit,'repaired':repaired})
            if serial%32==0 or repaired:
                save_json(args.out/'progress.json',{'queries':serial+1,'frame':env.frames,'corrections':corrections,'future_decisions':future_decisions,
                          'actual_deaths':state['deaths'],'native':native})
                print('mpc teacher',args.seed,'frame',env.frames,'queries',serial+1,'corrections',corrections,'deaths',state['deaths'],flush=True)
        won=cleared(native,[0,1,2,4,5,7]);ended=env.done or native['supervisor']==9 or bool(native['retry_menu'])
        arrays={key:np.asarray([r[i] for r in rows],dtype=np.float32 if i in (0,5,6) else np.int64)
                for i,key in enumerate(('features','action','mask','frame','stage','native_deaths_delta','native_bombs_spent','teacher_corrected'))}
        np.savez_compressed(args.out/'trajectory.npz',**arrays)
        save_json(args.out/'queries.json',{'queries':log})
        env.close()
        save_json(args.out/'episode.json',{'seed':args.seed,'mode':'mpc_teacher','normal_cleared':won,'end':'normal_clear' if won else 'native_failure' if ended else 'query_cap',
                  'frames':env.frames,'decisions':len(rows),'deaths':state['deaths'],'final_state':state,'final_native_status':native,
                  'reset_state':reset,'reset_hash':env.reset_reply['hash'],'warm_prefix':meta,'visited_stages':[0,1,2,4,5,7],
                  'corrections':corrections,'future_decisions':future_decisions,'checkpoint_sha256':sha256(checkpoint),'checkpoint_path':str(checkpoint),'prefix_checkpoint_sha256':sha256(REFERENCE),'expert_checkpoint_sha256':sha256(REFERENCE),'dagger':True,
                  'trajectory_sha256':sha256(args.out/'trajectory.npz'),'audio':env.audio,'seconds':time.perf_counter()-started,
                  'scope':'actual receding-horizon teacher outcome only; uses privileged future queries; not a state-only student or independent acceptance'})
        print('mpc teacher ending',args.seed,won,env.frames,state['deaths'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,default=Path('.tmp_v1210_fullscope_terminal_training_20261130/candidate-0/policy.ts'))
    parser.add_argument('--seed',type=int,default=36507)
    parser.add_argument('--out',type=Path,default=Path('.tmp_v1217_current_student_dagger_36507_20261130'))
    parser.add_argument('--horizon',type=int,default=48)
    parser.add_argument('--forced-steps',type=int,default=16)
    parser.add_argument('--max-queries',type=int,default=8192)
    main(parser.parse_args())
