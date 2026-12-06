"""Attach genuine current geometry32 to every teacher-path gate state."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from pathlib import Path
import shutil
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.rl import v1148_dual_collision_features as replay
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

OUT=Path('.tmp_v1193_full_gate_geometry_20261130');replay.OUT=OUT

def main():
    OUT.mkdir(exist_ok=False);(OUT/'shards').mkdir();shutil.copy2(__file__,OUT/'runner_source.py')
    source=Path('.tmp_v1190_intervention_gate_data_20261130');manifest=json.loads((source/'manifest.json').read_text())
    assert sha256(source/'gate.npz')==manifest['gate_sha256']
    with np.load(source/'gate.npz',allow_pickle=False) as d:x=d['features'].copy();y=d['intervene'].copy()
    jobs=[];offset=0
    for item in manifest['sources']:
        folder=Path(item['source']);assert sha256(folder/'episode.json')==item['record_sha256']
        row=json.loads((folder/'episode.json').read_text())
        with np.load(folder/'trajectory.npz',allow_pickle=False) as d:
            original=d['features'].copy();stages=d['stage'].copy()
        indices=np.flatnonzero(np.isin(stages,[4,5])&(original[:,8]>.5)&(original[:,3]==0))
        assert len(indices)==item['all_eligible_rows'];expected=x[offset:offset+len(indices)];assert np.array_equal(expected,original[indices])
        jobs.append((f"gate-{row['seed']}",folder,indices,expected));offset+=len(indices)
    save_json(OUT/'plan.json',{'source_manifest_sha256':sha256(source/'manifest.json'),'original522_rows':len(x),
              'teacher_rows_to_replay':offset,'safe_reference_anchors':len(x)-offset,'workers':4,'scope':'all selected current native states; zero future advance per auxiliary observation'})
    paths={}
    with ProcessPoolExecutor(max_workers=4) as pool:
        pending=[pool.submit(replay.attach,job) for job in jobs]
        for future in as_completed(pending):
            label,path=future.result();paths[label]=path;save_json(OUT/'progress.json',{'completed_jobs':len(paths),'total_jobs':len(jobs)})
    arrays=[]
    for label,_,_,_ in jobs:
        with np.load(paths[label],allow_pickle=False) as d:arrays.append(d['features'].copy())
    anchors=Path('.tmp_v1178_resource_behavior_data_20261130/anchors.npz')
    m=json.loads(anchors.with_name('manifest.json').read_text());assert sha256(anchors)==m['anchors_sha256']
    with np.load(anchors,allow_pickle=False) as d:arrays.append(d['features'].copy())
    combined=np.concatenate(arrays);assert np.array_equal(combined[:,:522],x)
    np.savez_compressed(OUT/'gate.npz',features=combined,intervene=y)
    save_json(OUT/'manifest.json',{**manifest,'observation_features':576,'gate_sha256':sha256(OUT/'gate.npz'),
              'source522_manifest_sha256':sha256(source/'manifest.json'),'all_original522_equal':True,
              'scope':'all actual81516 teacher/anchor current states, same intervention labels, genuine native read-only geometry54 appended; no future logic at inference'})
    print('full current geometry gate data verified',len(combined),flush=True)

if __name__=='__main__':main()
