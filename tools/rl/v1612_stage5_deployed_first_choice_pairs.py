"""Measure two frozen behaviors from their true first choices on training seeds."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1058_terminal_branch_teacher import BINARY, REFERENCE
from tools.rl.v1541_west8_trigger_endings import identity
from tools.rl.v1572_stage5_timing_contrasts import baseline
from tools.rl.v1576_stage5_terminal_policy_screen import candidate_end, find_first
from touhou_rl.training_arena.logic import sha256

SEEDS = tuple(range(37400,37432))
NAMES = ('refit', 'rerank')


def read(path):
    return json.loads(path.read_text())


@lru_cache(maxsize=1)
def actors(paths):
    torch.set_num_threads(1)
    return tuple(torch.jit.load(p).eval() for p in paths)


def scan(job):
    item, paths = job
    _, episode, d = baseline(item)
    models = actors(paths)
    found = {name: {'proposal': p, 'eligible_observations_checked': n}
        for name, (p,n) in zip(NAMES, (find_first(m,d) for m in models))}
    present = [v['proposal'] for v in found.values() if v['proposal'] is not None]
    earliest = None
    if present:
        j = min(p['source_index'] for p in present)
        assert d['stage'][j-1] == d['stage'][j] == 5
        x = torch.from_numpy(d['features'][j])
        earlier = torch.tensor(int(d['action'][j-1]))
        now = {}
        with torch.inference_mode():
            for name, model in zip(NAMES, models):
                prior = model.reference(x[:522])[0]
                current = int(prior.argmax())
                assert current == int(d['action'][j])
                scores, dist, choice = model.decide(x,prior,earlier)
                proposal = found[name]['proposal']
                assert bool(choice) == (proposal is not None and proposal['source_index']==j)
                now[name] = {'choice':int(choice), 'scores':scores.tolist(),
                    'support_distances':[s if np.isfinite(s) else None for s in dist.tolist()]}
        earliest = {'source_index':j, 'frame':int(d['frame'][j-1]), 'original_action':current,
            'previous_action':int(earlier), 'observations':x.tolist(), 'simultaneous_decisions':now}
    return {**item, 'Phi_clear':episode['normal_cleared'], 'first':found, 'earliest':earliest}


def native(job):
    item, proposal, folder, paths = job
    source, episode, d = baseline(item)
    i = proposal['source_index']
    assert d['stage'][i-1] == d['stage'][i+4] == 5
    assert int(d['frame'][i-1])==proposal['frame'] and int(d['action'][i])==proposal['baseline_action']
    result = candidate_end(source,episode,d,proposal,folder,actors(paths)[0])
    assert result['native_full576_replayed'] and result['native_new_suffix']
    branch=folder/proposal['arm']
    record=read(branch/'episode.json')
    assert record['source_index']==i and record['forced_action']==proposal['action']
    assert record['source_record_sha256']==item['record_sha256']
    assert record['normal_cleared']==result['normal_cleared']
    return {'origin_key':[item['seed'],i,proposal['action']], 'observed_in':'new_native_suffix',
        'episode':str(branch), 'episode_sha256':sha256(branch/'episode.json'), **result}


def assign(row, known, indices, rows, out):
    jobs, labels = {}, {}
    for name in NAMES:
        p = row['first'][name]['proposal']
        if p is None:
            labels[name] = {'observed_in':'natural_reference', 'normal_cleared':row['Phi_clear'],
                'native_new_suffix':False, 'controls':0, 'origin_key':None}
            continue
        key = row['seed'],p['source_index'],p['action']
        i = indices.get(key)
        if i is not None and np.isfinite(known['clear_delta'][i]):
            assert int(known['reference'][i]) == p['baseline_action']
            assert int(known['previous'][i]) == p['previous_action']
            assert bool(known['phi_clear'][i]) == row['Phi_clear']
            d = int(known['clear_delta'][i])+int(row['Phi_clear'])
            assert d in (0,1)
            # Reconfirm the original aligned observation at this caller's exact index.
            if rows is None:
                _, _, rows = baseline(row)
            assert np.array_equal(rows['features'][key[1]],known['features'][i])
            labels[name] = {'observed_in':'exact_previously_measured_arm', 'normal_cleared':bool(d),
                'native_new_suffix':False, 'controls':0, 'origin_key':list(key), 'dataset_row':i}
        else:
            labels[name]=key
            jobs.setdefault(key,(p,out/f"seed-{key[0]}-i-{key[1]}-a-{key[2]}"))
    return jobs, labels


def main(cohort, refit, rerank, known, independent, out):
    identity()
    alloc, episodes = (read(cohort/n) for n in ('plan.json','verification.json'))
    assert alloc['disjoint_from_development_validation_and_final'] and tuple(alloc['seeds'])==SEEDS
    assert tuple(a['seed'] for a in episodes['rows'])==SEEDS and episodes['actual_audited_games']==32
    assert all(a['all_physical_actions_equal_reference'] for a in episodes['rows'])
    paths = (str(refit/'policy.ts'),str(rerank/'policy.ts'))
    policy_ids, excluded = {}, set(alloc['known_seeds_excluded_from_allocation'])
    frozen = torch.jit.load(str(REFERENCE)).eval()
    for name, directory, model in zip(NAMES,(refit,rerank),actors(paths)):
        p, v = (read(directory/f) for f in ('plan.json','verification.json'))
        assert v['checkpoint_sha256']==sha256(directory/'policy.ts') and v['plan_sha256']==sha256(directory/'plan.json')
        assert all(torch.equal(t,model.reference.state_dict()[k]) for k,t in frozen.state_dict().items())
        policy_ids[name] = v['checkpoint_sha256']
        excluded.update(p['heldout_roots'])
    held = read(independent/'plan.json')
    assert held['reservation_valid_if_interrupted'] and held['not_final_acceptance']
    excluded.update(held['seeds'])
    knowledge = known/'action_risk.npz'
    proof = read(known/'verification.json')
    assert proof['training_only'] and sha256(knowledge)==proof['data_sha256']
    excluded.update(proof['protected_roots'])
    assert set(SEEDS).isdisjoint(excluded)
    with np.load(knowledge,allow_pickle=False) as file:
        data = {name:file[name] for name in file.files}
    mapping = {(int(s),int(i),int(a)):j for j,(s,i,a) in enumerate(zip(data['seed'],data['origin_index'],data['action']))}
    assert len(mapping)==len(data['seed'])
    cases = [{**a,'audit':str(cohort/'audit'/f"campaign-{a['seed']}"/'verification.json'),
        'audit_sha256':a['all_action_audit_sha256']} for a in episodes['rows']]
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/Path(__file__).name)
    files=(Path(__file__).relative_to(ROOT).as_posix(),'tools/rl/v1576_stage5_terminal_policy_screen.py',
        'tools/rl/v1557_stage5_first_trigger_endings.py','tools/rl/v1567_stage5_coverage_endings.py',
        'tools/rl/v1508_early_stage_paired_endings.py','tools/rl/v1509_early_stage_paired_audit.py',
        'touhou_rl/training_arena/campaign_logic.py','touhou_rl/training_arena/logic.py')
    locked={p:sha256(p) for p in files}
    save_json(out/'plan.json',{'seeds':SEEDS,'Phi_sha256':sha256(REFERENCE),'policies':policy_ids,
        'source_sha256':locked,'new_paired_validation_plan_sha256':sha256(independent/'plan.json'),
        'cohort_proof_sha256':sha256(cohort/'verification.json'),'known_outcomes_sha256':sha256(knowledge),
        'excluded_roots':sorted(excluded),'training_only':True,'binary_sha256':sha256(BINARY),'SDL_AUDIODRIVER':'dummy',
        'label_rule':'same physical arm at same origin deduplicated; each exact new first proposal followed by frozen Phi and independently replayed'})
    context = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=3,mp_context=context) as pool:
        scans = list(pool.map(scan,[(c,paths) for c in cases]))
        save_json(out/'first_proposals.json',{'observations':scans,'source_policies':policy_ids})
        labeled = []
        for off in range(0,len(scans),4):
            assert all(sha256(p)==h for p,h in locked.items())
            assert [sha256(p) for p in paths]==list(policy_ids.values())
            pending, labels = [], []
            for row in scans[off:off+4]:
                jobs, found = assign(row,data,mapping,None,out)
                pending.extend((row,p,folder,paths) for p,folder in jobs.values())
                labels.append((row,found))
            completed = list(pool.map(native,pending))
            for row,found in labels:
                by_key={tuple(a['origin_key']):a for a in completed}
                actual={name:by_key[entry] if isinstance(entry,tuple) else entry for name,entry in found.items()}
                labeled.append({**row,'outcomes':actual})
            save_json(out/'progress.json',{'measured_training_roots':len(labeled),'rows':labeled})
    assert tuple(r['seed'] for r in labeled)==SEEDS
    initials={name:sum(r['outcomes'][name]['normal_cleared'] for r in labeled) for name in NAMES}
    distinct_native={tuple(a['origin_key']):a for r in labeled for a in r['outcomes'].values() if a['native_new_suffix']}
    proof_alt={name:[r['seed'] for r in labeled if r['outcomes'][name]['normal_cleared'] and not r['Phi_clear']] for name in NAMES}
    support_loss={name:[r['seed'] for r in labeled if not r['outcomes'][name]['normal_cleared'] and r['Phi_clear']] for name in NAMES}
    result={'actual_training_roots':len(labeled),'Phi_clears':sum(r['Phi_clear'] for r in labeled),'policy_clears':initials,
        'actual_distinct_new_native_endings':len(distinct_native),'actual_new_audited_controls':sum(r['controls'] for r in distinct_native.values()),
        'rescues':proof_alt,'regressions':support_loss,
        'both_policies_fail_where_Phi_failed':[r['seed'] for r in labeled if not r['Phi_clear'] and not any(v['normal_cleared'] for v in r['outcomes'].values())],
        'hindsight_upper_bound':sum(r['Phi_clear'] or any(v['normal_cleared'] for v in r['outcomes'].values()) for r in labeled),
        'training_only':True,'gradient_updates':0}
    save_json(out/'verification.json',{**result,'rows':labeled})
    print('deployed first-choice outcomes verified',result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('cohort','refit','rerank','known','independent','out'):
        p.add_argument('--'+n,required=True,type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    os.environ['SDL_AUDIODRIVER']='dummy'
    assert not a.out.exists()
    try:
        main(a.cohort,a.refit,a.rerank,a.known,a.independent,a.out)
    except Exception as e:
        if a.out.is_dir():
            save_json(a.out/'execution_failure.json',{'error':repr(e)})
        raise
