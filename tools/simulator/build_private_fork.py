"""Build isolated native forks without changing gameplay or the wire protocol."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

from build import digest


def main(args):
    args.out.mkdir(parents=True, exist_ok=False)
    args.release.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, args.out/'builder_source.py')
    parent_binary = args.parent/'build/th08-sim'
    assert digest(parent_binary) == 'e941a00379c4cb784afdd3337a8505208221bf49a454c3f1b65e82f2c3c8e3c9'
    source = args.out/'source'
    shutil.copytree(args.parent/'source', source, symlinks=True)
    path = source/'src/rlharness/fork.cpp'
    original = digest(path)
    text = path.read_text()
    include = '#include "rlharness.hpp"'
    assert text.count(include) == 1
    text = text.replace(include, include+'\n#include "private_fork_data.hpp"')
    branch = '    if (pid == 0) {\n        close(pipefd[0]);'
    assert text.count(branch) == 1
    text = text.replace(branch, branch+'\n        if (!th08_private_fork::Prepare()) _exit(75);')
    child = '                // No inherited caller channel survives in the spawned process.'
    assert text.count(child) == 1
    text = text.replace(child, '''                // Inherited sibling handles belong to the template, not this child.
                for (unsigned i = 0; i < 32; ++i) {
                    g_children[i].pid = -1; g_children[i].input = -1;
                    g_children[i].output = -1; g_children[i].id = 0;
                }
                g_nextChild = 0;
                if (!th08_private_fork::Prepare()) _exit(75);
'''+child)
    if args.allow_child_shm:
        # SIMSHM's existing handler replies through stdout, whereas HELLO and
        # STATE use the rebound control descriptor. Both must reach the child's
        # private output pipe; the parked template's stdout is /dev/null.
        output_anchor = '                if (!RebindControlFds(toChild[0], fromChild[1])) _exit(74);'
        assert text.count(output_anchor) == 1
        text = text.replace(output_anchor, '''                if (dup2(fromChild[1], STDOUT_FILENO) < 0) _exit(76);
'''+output_anchor)
        anchor = '    if (!readOnly && (sscanf(cmd, "STEP %u %u %c", &mask, &frames, &extra) != 2 ||'
        assert text.count(anchor) == 1
        text = text.replace(anchor, '''    // A teacher may attach its own futex mailbox. The existing native
    // mailbox validates every subsequent operation and input as before.
    const char sharedPrefix[] = "SIMSHM /dev/shm/touhou_fork_";
    const bool sharedChannel = strncmp(cmd, sharedPrefix, sizeof(sharedPrefix)-1) == 0;
    if (!readOnly && !sharedChannel && (sscanf(cmd, "STEP %u %u %c", &mask, &frames, &extra) != 2 ||''')
    path.write_text(text)
    shutil.copy2(Path(__file__).with_name('private_fork_data.hpp'), path.with_name('private_fork_data.hpp'))
    plan = {'parent_binary_sha256': digest(parent_binary), 'parent_fork_source_sha256': original,
            'private_fork_source_sha256': digest(path), 'private_data_helper_sha256': digest(path.with_name('private_fork_data.hpp')),
            'change': 'fork-only private muted config/cwd, independent read-only file offsets and child-handle bookkeeping',
            'gameplay_changes': False, 'protocol_format_changes': False,
            'teacher_child_shared_memory': bool(args.allow_child_shm),
            'new_child_command_prefixes': ['SIMSHM /dev/shm/touhou_fork_'] if args.allow_child_shm else [],
            'native394_encoder_sha256': digest(source/'src/native_features.cpp'),
            'native_phase_encoder_sha256': digest(source/'src/native_phase.cpp'),
            'scope': 'new independent source/build/release paths; not deployed before real state/feature/hash/isolation validation'}
    (args.out/'build_plan.json').write_text(json.dumps(plan, indent=2)+'\n')
    with (args.out/'build.log').open('x') as log:
        subprocess.run(['cmake', '-S', str(source), '-B', str(args.out/'build'), '-G', 'Ninja',
                        '-DTH08_RL_HARNESS=ON', '-DCMAKE_BUILD_TYPE=Debug'], check=True, stdout=log, stderr=subprocess.STDOUT)
        subprocess.run(['cmake', '--build', str(args.out/'build'), '-j', str(args.jobs)], check=True, stdout=log, stderr=subprocess.STDOUT)
    binary = args.out/'build/th08-sim'
    plan['binary_sha256'] = digest(binary)
    shutil.copy2(binary, args.release/'th08-sim')
    with tarfile.open(args.release/'source.tar.gz', 'w:gz') as archive:
        archive.add(source, arcname='source')
    shutil.copy2(args.out/'build.log', args.release/'build.log')
    plan['source_archive_sha256'] = digest(args.release/'source.tar.gz')
    (args.out/'build_result.json').write_text(json.dumps(plan, indent=2)+'\n')
    (args.release/'release.json').write_text(json.dumps(plan, indent=2)+'\n')
    print('private-fork build complete, validation pending', json.dumps(plan), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('parent', 'out', 'release'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=6)
    parser.add_argument('--allow-child-shm', action='store_true')
    main(parser.parse_args())
