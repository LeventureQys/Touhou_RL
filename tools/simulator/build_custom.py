"""Add a non-physics ECL laser observer to an isolated frozen simulator source."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import time

from build import digest


def main(args):
    args.out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,args.out/"builder_source.py")
    started=time.time()
    archive=args.release/"headless/source.tar.gz"
    expected=json.loads((args.release/"release.json").read_text())["variants"]["headless"]
    assert digest(archive)==expected["source_archive_sha256"]
    with tarfile.open(archive,"r:gz") as source:
        source.extractall(args.out,filter="data")
    snapshot=args.out/"source"
    for name in ("custom_lasers.cpp","custom_lasers.hpp"):
        shutil.copy2(Path(__file__).with_name(name),snapshot/"src"/name)
    path=snapshot/"src/EclExIns.cpp"
    text=path.read_text(encoding="utf-8-sig")
    original='    g_Player.CalcLaserHitbox(&position, &outerSize, &origin,\n                             enemy->vm.rotation.z, 0);'
    assert text.count(original)==3
    for kind in (1,2,3):
        replacement=(f'    SimRecordCustomLaser({kind}, &position.x, &outerSize.x, &origin.x, enemy->vm.rotation.z);\n'+original)
        # Move through the three source locations, without replacing an inserted call again.
        marker=("UpdateNarrowRotatingLaserHitbox","UpdateMediumRotatingLaserHitbox","UpdateWideRotatingLaserHitbox")[kind-1]
        start=text.index('void __fastcall '+marker)
        index=text.index(original,start)
        text=text[:index]+replacement+text[index+len(original):]
    path.write_text('#include "custom_lasers.hpp"\n'+text)
    if args.child_observers:
        path=snapshot/"src/rlharness/fork.cpp";text=path.read_text(encoding="utf-8-sig")
        anchor='        "PLAYER", "EVENTS", "HAZARDS",'
        assert text.count(anchor)==1
        text=text.replace(anchor,anchor+' "SIMCUSTOM", "SIMHIT",')
        path.write_text(text)
    if args.all_lasers:
        path=snapshot/"src/Player.cpp";text=path.read_text(encoding="utf-8-sig")
        anchor='u32 Player::CalcLaserHitbox(Float3 *position, Float3 *size, Float3 *origin, f32 angle, i32 graze)\n{'
        assert text.count(anchor)==1
        text=text.replace(anchor,anchor+'\n    SimRecordCustomLaser(0, &position->x, &size->x, &origin->x, angle);')
        for kind,method in ((1,'i32 Player::CheckBulletCollision('),(2,'i32 Player::CheckLethalCollision('),(3,'u32 Player::CalcLaserHitbox(')):
            begin=text.index(method);index=text.index('    this->Die();',begin)
            origin='&origin->x' if kind==3 else '&position->x'
            angle='angle' if kind==3 else '0.0f'
            insertion=f'    SimRecordNativeHit({kind}, &position->x, &size->x, {origin}, {angle}, &this->position.x);\n'
            text=text[:index]+insertion+text[index:]
        path.write_text('#include "custom_lasers.hpp"\n'+text)
    path=snapshot/"src/main.cpp";text=path.read_text(encoding="utf-8-sig")
    anchor='bool PumpOneFrame()\n{'
    assert text.count(anchor)==1
    text=text.replace(anchor,anchor+'\n    SimClearCustomLasers();')
    path.write_text('#include "custom_lasers.hpp"\n'+text)
    path=snapshot/"src/rlharness/rlharness.cpp";text=path.read_text(encoding="utf-8-sig")
    output_anchor='bool RebindControlFds(int inFd, int outFd)'
    assert text.count(output_anchor)==1
    text=text.replace(output_anchor,'FILE *SimObserverOutput() { return g_out; }\n\n'+output_anchor)
    anchor='        else if (strcmp(line, "STEP") == 0)'
    assert text.count(anchor)==1
    text=text.replace(anchor,'        else if (strcmp(line, "SIMCUSTOM") == 0)\n            HandleSimCustomLasers(args ? args : (char *)"");\n'
                      '        else if (strcmp(line, "SIMHIT") == 0)\n            HandleSimNativeHits(args ? args : (char *)"");\n'+anchor)
    path.write_text('#include "custom_lasers.hpp"\n'+text)
    with (snapshot/"CMakeLists.txt").open("a") as stream:
        stream.write('\ntarget_sources(th08-modern PRIVATE src/custom_lasers.cpp)\n')
    if args.native_features:
        for name in ("native_features.cpp","native_features.hpp"):
            shutil.copy2(Path(__file__).with_name(name),snapshot/"src"/name)
        path=snapshot/"src/rlharness/rlharness.cpp";text=path.read_text()
        anchor='        else if (strcmp(line, "STEP") == 0)'
        text=text.replace(anchor,'        else if (strcmp(line, "SIMOBS") == 0)\n            HandleSimObservation(args ? args : (char *)"");\n'+anchor)
        path.write_text('#include "native_features.hpp"\n'+text)
        if args.child_observers:
            path=snapshot/"src/rlharness/fork.cpp";text=path.read_text()
            anchor='"ENEMIES ", "HAZARDS "'
            assert text.count(anchor)==1
            path.write_text(text.replace(anchor,anchor+', "SIMOBS "'))
        path=snapshot/"src/sim_batch.cpp";text=path.read_text()
        text='#include "native_features.hpp"\n#include <cstring>\n'+text
        anchor='        const unsigned operation = memory[2];'
        assert text.count(anchor)==1
        text=text.replace(anchor,anchor+'\n        const float beforeBomb=g_GameManager.globals?g_GameManager.globals->bombsRemaining:0;')
        text=text.replace('if (operation == 1 && memory[3]', 'if ((operation == 1 || operation == 3) && memory[3]')
        anchor='        previous = sequence;'
        assert text.count(anchor)==1
        addition='''        memory[58]=0;
        if (operation==3 || operation==4) {
            unsigned cooldown=memory[50];
            if (operation==3) {
                cooldown=cooldown>advanced?cooldown-advanced:0;
                if ((memory[49]%2) && beforeBomb>0) cooldown=32;
            }
            float parameters[3],observation[394];
            std::memcpy(parameters,memory+52,sizeof(parameters));
            if (SimEncodeObservation(memory[49],cooldown,memory[51],parameters[0],parameters[1],parameters[2],memory[55],observation)) {
                std::memcpy(memory+64,observation,sizeof(observation));
                memory[57]=cooldown;memory[58]=1;memory[59]=394;
                SimWriteNativeStatus(memory+600);
            }
        }
'''
        path.write_text(text.replace(anchor,addition+anchor))
        with (snapshot/"CMakeLists.txt").open("a") as stream:
            stream.write('\ntarget_sources(th08-modern PRIVATE src/native_features.cpp)\n')
            if args.optimize_features:
                stream.write('set_source_files_properties(src/native_features.cpp PROPERTIES COMPILE_OPTIONS "-O2;-ffp-contract=off")\n')
    plan={"source_archive":str(archive),"source_archive_sha256":digest(archive),
          "baseline_binary_sha256":expected["binary_sha256"],"change":"record actual ECL outer laser collision arguments; new read-only SIMCUSTOM command",
          "physics_changes":False,"existing_protocol_changes":False,"all_laser_calls":args.all_lasers,
          "child_observers":args.child_observers,"native_features":args.native_features,
          "optimize_features":args.optimize_features,"started":started}
    (args.out/"build_plan.json").write_text(json.dumps(plan,indent=2)+"\n")
    with (args.out/"build.log").open("x") as stream:
        subprocess.run(["cmake","-S",str(snapshot),"-B",str(args.out/"build"),"-G","Ninja","-DTH08_RL_HARNESS=ON","-DCMAKE_BUILD_TYPE=Debug"],check=True,stdout=stream,stderr=subprocess.STDOUT)
        subprocess.run(["cmake","--build",str(args.out/"build"),"-j",str(args.jobs)],check=True,stdout=stream,stderr=subprocess.STDOUT)
    binary=args.out/"build/th08-sim"
    plan.update(binary=str(binary),binary_sha256=digest(binary),seconds=time.time()-started)
    (args.out/"build_result.json").write_text(json.dumps(plan,indent=2)+"\n")
    print("custom laser observer built",plan["binary_sha256"],plan["seconds"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--jobs",type=int,default=4)
    parser.add_argument("--all-lasers",action="store_true")
    parser.add_argument("--child-observers",action="store_true")
    parser.add_argument("--native-features",action="store_true")
    parser.add_argument("--optimize-features",action="store_true",help="optimize the read-only encoder only; leave native physics compile flags unchanged")
    main(parser.parse_args())
