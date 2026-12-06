"""Compare verified-prefix training with full online neural campaigns."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl.v904_logic_learning import Recipe,save_json
from tools.rl.v985_fast_campaign import batch_campaigns
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv


def collect(job):
    label,out=job
    checkpoint=Path('.tmp_v1038_terminal_group_update_20261130/initial.ts')
    reference=Path('.tmp_v1008_phase_feature_training_20261130/masked/policy.ts')
    seeds=[36000,36004]
    prefixes={seed:(Path(f'.tmp_v1037_terminal_prefix_verified_20261130/seed-{seed}'),reference) for seed in seeds}
    recipe=Recipe(horizon=16,margin=4.,aim=.04,target_y=368.,bomb_margin=-2.)
    rows=batch_campaigns('/root/v1004_native_phase_20261130/build/th08-sim','/root/v400-data/game',out/label,seeds,
                         checkpoint,recipe,env_class=PhaseLogicEnv,warm_prefixes=prefixes if label=='cached' else None)
    save_json(out/f'{label}.json',{'episodes':rows})
    return label,rows


def main(args):
    out=args.out;out.mkdir(exist_ok=False)
    for relative in ('tools/rl/v1040_terminal_prefix_parity.py','tools/rl/v985_fast_campaign.py','touhou_rl/training_arena/phase_logic.py'):
        target=out/'sources'/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/relative,target)
    torch.set_num_threads(1)
    save_json(out/'plan.json',{'checkpoint_sha256':sha256('.tmp_v1038_terminal_group_update_20261130/initial.ts'),
              'source_sha256':sha256(ROOT/'tools/rl/v985_fast_campaign.py'),'seeds':[36000,36004],
              'scope':'actual online vs verified-input-prefix continuation; repeats of training seeds, not held-out success'})
    with ProcessPoolExecutor(max_workers=2) as pool:
        completed=dict(pool.map(collect,[(label,out) for label in ('cached','online')]))
    results=[]
    for seed in (36000,36004):
        original=next(row for row in completed['online'] if row['seed']==seed)
        cached=next(row for row in completed['cached'] if row['seed']==seed)
        with np.load(out/'online'/f'campaign-{seed}'/'trajectory.npz',allow_pickle=False) as data:
            reference={key:data[key].copy() for key in data.files}
        with np.load(out/'cached'/f'campaign-{seed}'/'trajectory.npz',allow_pickle=False) as data:
            actual={key:data[key].copy() for key in data.files}
        index=int(np.flatnonzero(reference['stage']==7)[0])
        keys=('features','action','mask','frame','stage','native_deaths_delta','native_bombs_spent','native_stage_change','reward')
        equal={key:np.array_equal(reference[key][index:],actual[key]) for key in keys}
        assert all(equal.values()),(seed,equal)
        assert cached['final_native_status']==original['final_native_status']
        differences={key:[original['final_state'][key],value] for key,value in cached['final_state'].items() if value!=original['final_state'][key]}
        assert set(differences).issubset({'stage_generation'}),differences
        assert cached['normal_cleared']==original['normal_cleared'] and cached['warm_prefix'] is not None and original['warm_prefix'] is None
        results.append({'seed':seed,'suffix_decisions':len(actual['action']),'equal':equal,'native_final_equal':True,
                        'observer_origin_differences':differences,'normal_cleared':cached['normal_cleared']})
    save_json(out/'verification.json',{'cases':results,'scope':'two complete actual online vs prefix continuations; does not establish independent policy success'})
    print('cached training parity verified',results,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    main(parser.parse_args())
