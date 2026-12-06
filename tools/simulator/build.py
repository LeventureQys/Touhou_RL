"""Build an isolated logic simulator from the user's installed engine source."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    source = args.source.resolve(strict=True)
    snapshot = out / "source"
    snapshot.mkdir()
    identities = {}
    for name in ("src", "scripts", "config", "cmake", "3rdparty"):
        shutil.copytree(source / name, snapshot / name)
    for name in ("CMakeLists.txt", "LICENSE"):
        shutil.copy2(source / name, snapshot / name)
    (snapshot / "resources").mkdir()
    shutil.copy2(source / "resources/modern-icon.png", snapshot / "resources/modern-icon.png")
    for path in sorted(snapshot.rglob("*")):
        if path.is_file():
            identities[str(path.relative_to(snapshot))] = digest(path)
    for name in ("sim_batch.hpp", "sim_batch.cpp"):
        shutil.copy2(Path(__file__).parent / name, snapshot / "src" / name)
    harness = snapshot / "src/rlharness/rlharness.cpp"
    text = harness.read_text(encoding="utf-8-sig")
    anchor = '        else if (strcmp(line, "STEP") == 0)'
    if text.count(anchor) != 1:
        raise ValueError("unsupported harness dispatch layout")
    text = '#include "sim_batch.hpp"\n' + text.replace(
        anchor, '        else if (strcmp(line, "SIMSTATUS") == 0)\n'
                '            HandleSimStatus(args ? args : (char *)"");\n'
                '        else if (strcmp(line, "SIMSEQ") == 0)\n'
                '            HandleSimSequence(args ? args : (char *)"");\n'
                '        else if (strcmp(line, "SIMSHM") == 0)\n'
                '            HandleSimShared(args ? args : (char *)"");\n' + anchor)
    export = 'RlU64 CurrentStateHash()'
    if text.count(export) != 1:
        raise ValueError("unsupported tracked-field export layout")
    text = text.replace(export, 'bool CopySimFields(unsigned *fields) { return TrackedFields(fields); }\n\n' + export)
    harness.write_text(text, encoding="utf-8")
    cmake = snapshot / "CMakeLists.txt"
    with cmake.open("a", encoding="utf-8") as stream:
        stream.write('\ntarget_sources(th08-modern PRIVATE src/sim_batch.cpp)\n'
                     'set_target_properties(th08-modern PROPERTIES OUTPUT_NAME "th08-sim")\n')
        if args.optimize:
            stream.write('target_compile_options(th08-modern PRIVATE -O2 -fkeep-inline-functions '
                         '-fno-strict-aliasing -ffp-contract=off)\n')
    if args.skip_draw:
        main = snapshot / "src/main.cpp"
        text = main.read_text(encoding="utf-8-sig")
        begin = '    g_Supervisor.d3dDevice->BeginScene();'
        end = '    GameWindow::Present();'
        start = text.index('bool PumpOneFrame()')
        first, last = text.index(begin, start), text.index(end, start) + len(end)
        text = text[:first] + '    if (!IsShadowRole()) {\n' + text[first:last] + '\n    }' + text[last:]
        main.write_text(text, encoding="utf-8")
    if args.serial_loading:
        for name in ("serial_loading.cpp", "serial_loading.hpp"):
            shutil.copy2(Path(__file__).parent / name, snapshot / "src" / name)
        compat = snapshot / "src/modern/linux/linux_compat.cpp"
        text = compat.read_text()
        text = '#include "serial_loading.hpp"\n' + text
        text = text.replace('    handle->result = handle->start(handle->parameter);',
                            '    const bool serial = SimSerialEnabled();\n'
                            '    if (serial) SimSerialBegin();\n'
                            '    handle->result = handle->start(handle->parameter);\n'
                            '    if (serial) SimSerialFinish();')
        text = text.replace('void Sleep(DWORD milliseconds) { usleep(static_cast<useconds_t>(milliseconds) * 1000); }',
                            'void Sleep(DWORD milliseconds) {\n'
                            '    if (SimSerialEnabled() && SimSerialSleep()) return;\n'
                            '    usleep(static_cast<useconds_t>(milliseconds) * 1000);\n}')
        text = text.replace('    if (pthread_create(&handle->thread, NULL, ThreadTrampoline, handle) != 0)',
                            '    if (SimSerialEnabled()) SimSerialReserve();\n'
                            '    if (pthread_create(&handle->thread, NULL, ThreadTrampoline, handle) != 0)')
        compat.write_text(text)
        main = snapshot / "src/main.cpp"
        text = '#include "serial_loading.hpp"\n' + main.read_text(encoding="utf-8-sig")
        text = text.replace('    ++g_frameCount;', '    if (SimSerialEnabled()) SimSerialFrameFinished();\n    ++g_frameCount;', 1)
        main.write_text(text)
        with cmake.open("a") as stream:
            stream.write('target_sources(th08-modern PRIVATE src/serial_loading.cpp)\n')
    plan = {"source": str(source), "source_files_sha256": identities, "optimize": args.optimize,
            "skip_draw": args.skip_draw, "serial_loading": args.serial_loading,
            "asset_policy": "game archives supplied at runtime, kept outside source snapshot",
            "build_started": time.time()}
    (out / "build_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    log = out / "build.log"
    with log.open("x") as stream:
        subprocess.run(["cmake", "-S", str(snapshot), "-B", str(out / "build"), "-G", "Ninja",
                        "-DTH08_RL_HARNESS=ON", "-DCMAKE_BUILD_TYPE=Debug"], check=True,
                       stdout=stream, stderr=subprocess.STDOUT)
        subprocess.run(["cmake", "--build", str(out / "build"), "-j", str(args.jobs)], check=True,
                       stdout=stream, stderr=subprocess.STDOUT)
    binary = out / "build/th08-sim"
    plan.update(binary=str(binary), binary_sha256=digest(binary), seconds=time.time()-plan["build_started"])
    (out / "build_result.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(json.dumps({key: plan[key] for key in ("binary", "binary_sha256", "seconds", "skip_draw", "optimize")}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--skip-draw", action="store_true")
    p.add_argument("--optimize", action="store_true")
    p.add_argument("--serial-loading", action="store_true")
    p.add_argument("--jobs", type=int, default=6)
    args = p.parse_args()
    if not 1 <= args.jobs <= 12:
        p.error("jobs must be between 1 and 12")
    build(args)
