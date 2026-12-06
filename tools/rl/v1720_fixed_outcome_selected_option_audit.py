"""Measure previously untested choices selected by the new frozen Ending heads."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from tools.rl.v431_audio_cfg_audit import decode
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1347_temporal_option_training import canonical_prior
from tools.rl.v1377_fullending_option_teacher import batch_campaigns
from tools.rl.v1378_fullending_teacher_audit import audit
from tools.rl.v1541_west8_trigger_endings import BINARY, identity
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1660_repeat_audio_registry_audit import FIELDS
from touhou_rl.training_arena.logic import sha256


def measure(seed,index,options,row,parent,out):
    src=Path(row['source'])
    episode=read(src/'episode.json')
    with np.load(src/'trajectory.npz',allow_pickle=False) as trace:
        data={key:trace[key] for key in ('features','action','mask','frame','stage','option','option_decision')}
    assert sha256(src/'episode.json')==row['source_record_sha256'] and sha256(src/'trajectory.npz')==row['trajectory_sha256']
    games=batch_campaigns(out,[seed]*len(options),parent,src,episode,data,index,options)
    checks={}
    for game in games:
        c=game['forced_option']
        source=out/f'option-{c:02d}'/f'campaign-{seed}'
        review=out/f'audit-{c:02d}'
        observed=audit(source,parent,review,replay=True)
        assert observed['all_replayed576_equal'] and observed['native_final_equal'] and game['end']!='frame_cap'
        for cfg in (source/'game/th08.cfg',review/'engine/game/th08.cfg'):
            audio=decode(cfg); assert all(audio.get(k)==0 for k in FIELDS),cfg
        checks[c]={'normal_cleared':observed['normal_cleared'],'controls':observed['decisions'],
                   'audit_sha256':sha256(review/'verification.json'),'episode_sha256':sha256(source/'episode.json')}
    return seed,checks


def main(args):
    identity()
    torch.set_num_threads(1)
    fit=read(args.fit/'verification.json')
    plan=read(args.fit/'plan.json')
    observed=read(args.branches/'verification.json')
    student=read(args.student/'verification.json')
    assert all(x['training_only'] for x in (fit,observed,student))
    path=args.base/'include_current.ts'
    assert sha256(path)==plan['parent_sha256']==read(args.student/'plan.json')['checkpoint_sha256']
    actors={}
    for n,r in fit['models'].items():
        file=args.fit/f'{n}.ts'
        assert sha256(file)==r['checkpoint_sha256']
        actors[n]=torch.jit.load(str(file)).eval()
    sources={r['seed']:r for r in student['rows']}
    rows=[]
    jobs=[]
    for row in observed['rows']:
        seed,index=row['seed'],row['branch_index']
        assert seed not in plan['protected_never_gradient']
        with np.load(args.branches/'short'/f'seed-{seed}-index-{index}'/'trace.npz',allow_pickle=False) as trace:
            x=trace['initial_features']
        p=canonical_prior(actors['terminal'].reference,x[None,:])[0]
        with torch.inference_mode():
            choices={n:int(m.option_logits(torch.from_numpy(x),torch.from_numpy(p))[0].argmax()) for n,m in actors.items()}
        outcomes={a['option']:a['normal_cleared'] for a in row['arms']}
        missing=sorted(set(choices.values())-outcomes.keys())
        if missing:
            jobs.append((seed,index,missing,sources[seed],path,args.out/f'seed-{seed}-index-{index}'))
        rows.append({'seed':seed,'index':index,'frozen_choices':choices,'already_measured':outcomes,'new_options':missing})
    assert jobs
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__,args.out/Path(__file__).name)
    save_json(args.out/'plan.json',{'training_only':True,'source_sha256':sha256(__file__),'Phi_arms_proof_sha256':sha256(args.branches/'verification.json'),
              'fit_proof_sha256':sha256(args.fit/'verification.json'),'parent_sha256':sha256(path),'binary_sha256':sha256(BINARY),
              'SDL_AUDIODRIVER':'dummy','new_queries':[[s,i,c] for s,i,c,_,_,_ in jobs],
              'scope':'at actual training origins; frozen heads select just the initial 8-frame option; same parent continuation'})
    new={}
    with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
        for done in as_completed([pool.submit(measure,*j) for j in jobs]):
            seed,values=done.result()
            new[seed]=values
    stats={n:0 for n in actors}
    for row in rows:
        result=new.get(row['seed'],{})
        row['new_audited_endings']=result
        all_outcomes=row['already_measured']|{c:r['normal_cleared'] for c,r in result.items()}
        for name,choice in row['frozen_choices'].items():
            stats[name]+=int(all_outcomes[choice])
    summary={'training_only':True,'gradient_updates':0,'actual_origins':len(rows),'initial_choices_with_clear':stats,
              'new_full_native_replays':sum(len(x) for x in new.values()),'new_actual_controls':sum(a['controls'] for x in new.values() for a in x.values())}
    save_json(args.out/'verification.json',{**summary,'rows':rows})
    print('measured previously unknown selected endings',summary,flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('fit','base','branches','student','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json',{'error':repr(error)})
        raise
