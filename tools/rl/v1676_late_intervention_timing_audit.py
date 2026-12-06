"""Locate the first student changes on revalidated matched 6B failures and rescues."""

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from tools.rl.v431_audio_cfg_audit import decode
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1562_stage5_formal_development import REGISTRY
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1660_repeat_audio_registry_audit import EXPECTED_PANEL, FIELDS
from touhou_rl.training_arena.logic import sha256


def main(args):
    original=read(args.teacher/'verification.json')
    sample=read(args.students/'verification.json')
    assert original['training_only'] and sample['training_only'] and sample['audited_endings']==4
    base={row['seed']:row for row in original['rows']}
    reports=[]
    configs=[]
    for row in sample['rows']:
        seed,name,start=row['seed'],row['policy'],row['start_decision']
        original_row=base[seed]
        original_run=Path(original_row['source'])
        prefix=read(args.teacher/f'seed-{seed}'/'matched-prefix.json')
        assert sha256(original_run/'episode.json')==prefix['source_episode_sha256']
        trajectory=original_run/'trajectory.npz'
        assert sha256(trajectory)==prefix['source_trajectory_sha256']
        root=args.students/f'{name}-{seed}'
        course=root/f"option-{row['first_actual_option']:02d}"/f'campaign-{seed}'
        record=read(course/'episode.json')
        native_audit=root/'audit'/'verification.json'
        assert sha256(course/'episode.json')==row['episode_sha256'] and sha256(native_audit)==row['audit_sha256']
        assert read(native_audit)['all_replayed576_equal'] and record['normal_cleared']==row['normal_cleared']
        assert record['warm_prefix']['source_decisions']==start and sha256(course/'trajectory.npz')==record['trajectory_sha256']
        with np.load(course/'trajectory.npz',allow_pickle=False) as chosen, np.load(trajectory,allow_pickle=False) as raw:
            ix=np.flatnonzero(chosen['action']!=chosen['reference_action'])
            assert len(ix)>0
            first=int(ix[0]); absolute=start+first
            for field in ('action','mask','frame'):
                assert np.array_equal(chosen[field][:first],raw[field][start:absolute])
            state=chosen['features'][first]
            assert np.array_equal(state,raw['features'][absolute])
            onset=int(raw['frame'][absolute-1])
            before=(int(state[2]*4),int(state[3]*8))
            pre6B=prefix['controls_before_6B']
        reference_query=read(args.teacher/f'seed-{seed}'/'queries.json')['queries']
        teacher=next(query['origin_frame'] for query in reference_query if query.get('repaired'))
        configs.extend((course/'game'/'th08.cfg',root/'audit'/'engine'/'game'/'th08.cfg'))
        reports.append({'seed':seed,'policy':name,'native_clear':row['normal_cleared'],
            'teacher_first_intervention_frame':teacher,'student_first_physical_change_frame':onset,
            'frames_after_6B_entry':onset-prefix['entry_frame'],'resources_at_first_change':list(before),
            'exact_pre6B_inputs':pre6B,'same_as_original_until_first_physical_change':True,
            'actual_intervention_starts':row['actual_interventions'],'continuation_audit_sha256':row['audit_sha256']})
    assert len(configs)==8
    for path in configs:
        result=decode(path)
        assert all(result.get(key)==0 for key in FIELDS),str(path)
    registry={p.name:sha256(p) for p in REGISTRY.glob('panel-*.json')}
    assert registry=={'panel-000.json':EXPECTED_PANEL}
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__,args.out/Path(__file__).name)
    save_json(args.out/'verification.json',{'training_only':True,'actual_paired_rows':len(reports),
        'private_audio_configs_muted':len(configs),'registry_snapshot':registry,'gradient_updates':0,
        'source_sha256':sha256(__file__),'students_sha256':sha256(args.students/'verification.json'),
        'teacher_sha256':sha256(args.teacher/'verification.json'),'rows':reports})
    print('audited matched student first interventions',reports,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('teacher','students','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    assert not args.out.exists()
    main(args)
