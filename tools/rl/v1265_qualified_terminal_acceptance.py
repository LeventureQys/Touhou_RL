"""Prepare a frozen candidate and allocate fresh final roots only after32 audited dev."""
import json
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.rl import v1010_native_acceptance as acceptance
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

OUT=Path('.tmp_v1265_qualified_terminal_acceptance_20261130')
CHECKPOINT=Path('.tmp_v1243_wide_gate_refinement_20261130/candidate-0/policy.ts')
IDENTITY='74e3f19202b1bb1454d160fac0f6bba2f151b95979934a98626e6b1264f3dfcd'
AUDIT=Path('.tmp_v1255_terminal_evaluation_continuation_20261130/development-audit')

def main():
    OUT.mkdir(exist_ok=False);shutil.copy2(__file__,OUT/'runner_source.py')
    assert sha256(CHECKPOINT)==IDENTITY
    previous=json.loads(Path('.tmp_v1213_acceptance_backend_negative_20261130/frozen_config.json').read_text())
    config={**previous,'checkpoint':str(CHECKPOINT),'checkpoint_sha256':IDENTITY,'backend':'native576-campaign-v1'}
    config['source_sha256']={p:sha256(ROOT/p)for p in acceptance.required_sources(config['backend'])}
    assert sha256(Path(config['binary']))==config['binary_sha256']
    reference=Path('.tmp_v920_campaign_runtime_20261130/draw_reference/th08-sim')
    assert sha256(reference)==config['draw_reference_sha256']
    path=OUT/'frozen_config.json';save_json(path,config)
    save_json(OUT/'plan.json',{'checkpoint_sha256':IDENTITY,'config_sha256':sha256(path),
        'qualification_source':str(AUDIT),'qualification_minimum':30,'required_cold_development_episodes':32,
        'final_criterion':'same frozen actor, two fresh32 panels each>=30 and total>=61; allNNactions and two full drawing-reference traces independently audited',
        'scope':'standing user-authorized95% gate; wait for complete real dev audit, no seed allocation before qualification; no automation'})
    deadline=time.monotonic()+3600
    while not (AUDIT/'verification.json').exists():
        if time.monotonic()>deadline:raise TimeoutError('complete independent cold32 development audit required')
        time.sleep(5)
    qualification=json.loads((AUDIT/'verification.json').read_text())
    assert qualification['checkpoint_sha256']==IDENTITY and len(qualification['episodes'])==32
    success=sum(r['normal_cleared']for r in qualification['episodes'])
    save_json(OUT/'qualification.json',{'source_verification_sha256':sha256(AUDIT/'verification.json'),
        'normal_clears':success,'campaigns':32,'fresh_panel_not_yet_allocated':True})
    code=acceptance.main(SimpleNamespace(config=path,game=Path('/root/v400-data/game'),reference=reference,
        development_audit=AUDIT,registry=Path('.tmp_v955_acceptance_registry_20261130'),out=OUT/'final-panel',batch=8))
    final=OUT/'final-panel/results.json'
    result=json.loads(final.read_text())if final.exists()else None
    save_json(OUT/'driver_result.json',{'exit_code':code,'development_normal_clears':success,
        'final_allocated':final.exists(),'final_passed':bool(result and result.get('passed')),
        'final_status':None if result is None else result.get('status'),
        'goal_complete':False,'scope':'goal achievement still requires primary review of actual final64 independent evidence; rejection below30 allocates no panel'})
    print('qualified final gate finished','dev',success,'code',code,'final passed',bool(result and result.get('passed')),flush=True)
    return code

if __name__=='__main__':sys.exit(main())
