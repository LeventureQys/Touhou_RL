"""Preserve an observer build on the shared local asset drive."""

import argparse
import json
from pathlib import Path
import shutil
import tarfile

from build import digest


def main(args):
    args.out.mkdir(parents=True,exist_ok=False)
    report=json.loads((args.source/"build_result.json").read_text())
    binary=Path(report["binary"])
    assert digest(binary)==report["binary_sha256"]
    shutil.copy2(binary,args.out/"th08-sim")
    for name in ("build_plan.json","build_result.json","build.log","builder_source.py"):
        shutil.copy2(args.source/name,args.out/name)
    with tarfile.open(args.out/"source.tar.gz","x:gz") as archive:
        archive.add(args.source/"source",arcname="source")
    release={"binary":str(args.out/"th08-sim"),"binary_sha256":digest(args.out/"th08-sim"),
             "source_archive_sha256":digest(args.out/"source.tar.gz"),"original_build":str(args.source),
             "baseline_binary_sha256":report["baseline_binary_sha256"],"physics_changes":False,
             "scope":"local assets only; observer verification must be supplied separately"}
    (args.out/"release.json").write_text(json.dumps(release,indent=2)+"\n")
    print("local observer packaged",release["binary_sha256"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    main(parser.parse_args())
