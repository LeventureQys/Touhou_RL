"""Distinguish identical gameplay prefixes from extra sampled Ending frames."""
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.rl.v1247_warm_neural_demo_audit import full_inputs,CHECKPOINT
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

def main():
    out=Path('.tmp_v1249_neural_demo_equivalence_20261130');out.mkdir(exist_ok=False)
    prior=Path('.tmp_v1247_warm_neural_demo_audit_20261130/verification.json');audit=json.loads(prior.read_text())
    assert len(audit['episodes'])==15 and audit['actual_neural_suffix_decisions']==263130
    rows=[]
    for item in audit['episodes']:
        source=Path(item['source']);teacher=Path(item['teacher_source'])
        row=json.loads((source/'episode.json').read_text());target=json.loads((teacher/'episode.json').read_text())
        assert sha256(source/'episode.json')==item['record_sha256'] and sha256(teacher/'episode.json')==item['teacher_record_sha256']
        a=full_inputs(source,row);b=full_inputs(teacher,target)
        same=len(a)>=len(b) and np.array_equal(a[:len(b)],b)
        rows.append({'seed':row['seed'],'same_all_inputs_through_teacher_clear_frame':same,
            'additional_recorded_ending_frames':len(a)-len(b),'same_final_global_deaths':row['deaths']==target['deaths'],
            'first_input_divergence_frame':item['first_input_divergence_frame']})
    save_json(out/'verification.json',{'checkpoint_sha256':sha256(CHECKPOINT),'suffix_audit_sha256':sha256(prior),'episodes':rows,
        'all_gameplay_input_prefixes_equal_count':sum(r['same_all_inputs_through_teacher_clear_frame'] for r in rows),
        'same_global_deaths_count':sum(r['same_final_global_deaths'] for r in rows),
        'scope':'14 paths may differ only by4/36 extra Ending frames; one current-student path has a true earlier input difference; all15 genuine NN outcomes already audited; no heldout claim'})
    print('neural inputs equal through teacher clear frame',sum(r['same_all_inputs_through_teacher_clear_frame']for r in rows),'/15',flush=True)

if __name__=='__main__':main()
