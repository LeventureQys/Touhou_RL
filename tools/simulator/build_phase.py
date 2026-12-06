"""Append current ECL timing observations to a frozen native394 build."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

from build import digest


def main(args):
    args.out.mkdir(parents=True,exist_ok=False);shutil.copy2(__file__,args.out/'builder_source.py')
    expected=json.loads((args.release/'release.json').read_text())['variants']['optimized']
    archive=args.release/'optimized/source.tar.gz'
    assert digest(archive)==expected['source_archive_sha256']
    assert expected['binary_sha256']=='0ad87e11706e5424d1a0363d6b4cf631422e19e3c44004fcdd02be7db7ab2634'
    with tarfile.open(archive,'r:gz') as source:source.extractall(args.out,filter='data')
    snapshot=args.out/'source';original=digest(snapshot/'src/native_features.cpp')
    for name in ('native_phase.cpp','native_phase.hpp'):shutil.copy2(Path(__file__).with_name(name),snapshot/'src'/name)
    path=snapshot/'src/sim_batch.cpp';text=path.read_text()
    anchor='if ((operation == 1 || operation == 3) && memory[3]'
    assert text.count(anchor)==1;text=text.replace(anchor,'if ((operation == 1 || operation == 3 || operation == 5) && memory[3]')
    anchor='        previous = sequence;';assert text.count(anchor)==1
    addition='''        if (operation==5 || operation==6) {
            unsigned cooldown=memory[50];
            if (operation==5) {
                cooldown=cooldown>advanced?cooldown-advanced:0;
                if ((memory[49]%2) && beforeBomb>0) cooldown=32;
            }
            float parameters[3],observation[522];
            std::memcpy(parameters,memory+52,sizeof(parameters));
            if (SimEncodeObservation(memory[49],cooldown,memory[51],parameters[0],parameters[1],parameters[2],memory[55],observation) && SimEncodePhaseFeatures(observation+394)) {
                std::memcpy(memory+64,observation,sizeof(observation));
                memory[57]=cooldown;memory[58]=1;memory[59]=522;
                SimWriteNativeStatus(memory+600);
            }
        }
'''
    path.write_text('#include "native_phase.hpp"\n'+text.replace(anchor,addition+anchor))
    with (snapshot/'CMakeLists.txt').open('a') as stream:
        stream.write('\ntarget_sources(th08-modern PRIVATE src/native_phase.cpp)\nset_source_files_properties(src/native_phase.cpp PROPERTIES COMPILE_OPTIONS "-O2;-ffp-contract=off")\n')
    assert digest(snapshot/'src/native_features.cpp')==original
    plan={'parent_binary_sha256':expected['binary_sha256'],'parent_source_sha256':digest(archive),'unchanged_native394_encoder_sha256':original,
          'change':'read-only current ECL timers/phase and laser timings; new shared operations5/6; old operations unchanged','physics_changes':False}
    (args.out/'build_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    with (args.out/'build.log').open('x') as stream:
        subprocess.run(['cmake','-S',str(snapshot),'-B',str(args.out/'build'),'-G','Ninja','-DTH08_RL_HARNESS=ON','-DCMAKE_BUILD_TYPE=Debug'],check=True,stdout=stream,stderr=subprocess.STDOUT)
        subprocess.run(['cmake','--build',str(args.out/'build'),'-j',str(args.jobs)],check=True,stdout=stream,stderr=subprocess.STDOUT)
    plan.update(binary_sha256=digest(args.out/'build/th08-sim'))
    (args.out/'build_result.json').write_text(json.dumps(plan,indent=2)+'\n');print('phase observer built',plan,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--jobs',type=int,default=6);main(parser.parse_args())
