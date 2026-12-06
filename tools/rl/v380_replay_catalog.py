"""Catalog TH08 replays by input behaviour, to shortlist W3 event candidates.

Reads real ``.rpy`` files through the reconstruction's own decoder
(``third_party/th08/scripts/replay_file.py``), then characterises each stage's
input stream: hold runs, direction switches, focus/bomb use, and candidate
windows with high switch rates.

This does **not** identify aimed bullets, bosses or danger.  It narrows 100+ files
to a reviewable shortlist of "segments where the player was actively moving" so a
human can then watch those windows in-game.  The output says so in every record.

    python tools/rl/v380_replay_catalog.py --dir th08_replay --out <new-dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPLAY_SCRIPTS = ROOT / "third_party/th08/scripts"
for path in (ROOT, REPLAY_SCRIPTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from replay_file import decode, inspect  # noqa: E402

from touhou_rl.v380.replay import (  # noqa: E402
    ReplayError,
    decode_records,
    rank_candidates,
    summarise,
    unknown_flag_frames,
    window_stats,
)

HEADER_BYTES = 0x24
WINDOW = 300
STRIDE = 150


def stage_payload(data: bytes, stage: dict, extended: bool) -> bytes:
    stride = 6 if extended else 2
    start = stage["offset"] + HEADER_BYTES
    size = stage["inputRecords"] * stride
    end = start + size
    if end > len(data):
        raise ReplayError(
            f"stage {stage['index']} claims {size} input bytes but the file ends first"
        )
    return data[start:end]


def analyse(path: Path, *, max_candidates: int = 3) -> dict:
    raw = path.read_bytes()
    data = decode(raw)
    info = inspect(path)
    extended = bool(info["extended"])
    stages = []
    candidates = []
    for stage in info["stages"]:
        records = decode_records(
            stage_payload(data, stage, extended), extended=extended, allow_unknown_flags=True
        )
        flags = unknown_flag_frames(records)
        stats = summarise(records)
        windows = window_stats(records, window=WINDOW, stride=STRIDE)
        ranked = rank_candidates(windows, limit=max_candidates)
        stages.append(
            {
                "index": stage["index"],
                "name": stage["name"],
                "rngSeed": stage["rngSeed"],
                # Bits this decoder does not interpret are reported, never dropped.
                "unknownFlagFrames": flags,
                "unknownFlagTotal": sum(flags.values()),
                **stats,
            }
        )
        for stat in ranked:
            entry = {
                "file": path.name,
                "stage": stage["index"],
                "stageName": stage["name"],
                **stat.as_dict(),
                "why": (
                    "high horizontal switch rate: a proxy for active dodging, not "
                    "an identified aimed-shot segment"
                ),
            }
            candidates.append(entry)
    return {
        "file": path.name,
        "difficulty": info["difficultyName"],
        "shot": info["shotName"],
        "player": info["player"],
        "practice": info["practice"],
        "extendedRecords": extended,
        "stages": stages,
        "candidates": candidates,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser("v380-replay-catalog", description=__doc__)
    parser.add_argument("--dir", default=str(ROOT / "th08_replay"))
    parser.add_argument("--out", default=str(ROOT / "Document/Update/Alpha/v3.8.0/evidence/replay-catalog-v1"))
    parser.add_argument("--per-file-candidates", type=int, default=2)
    parser.add_argument("--limit-files", type=int, default=0)
    args = parser.parse_args(argv)

    out = Path(args.out)
    if out.exists():
        print(f"refusing to reuse {out}; choose a new --out", file=sys.stderr)
        return 2
    directory = Path(args.dir)
    files = sorted(directory.glob("*.rpy"))
    if args.limit_files:
        files = files[: args.limit_files]
    if not files:
        print(f"no .rpy files under {directory}", file=sys.stderr)
        return 2

    entries, failures = [], []
    for path in files:
        try:
            entries.append(analyse(path, max_candidates=args.per_file_candidates))
        except Exception as exc:  # noqa: BLE001 - a bad file is a result
            failures.append({"file": path.name, "error": f"{type(exc).__name__}: {exc}"})

    difficulties = Counter(entry["difficulty"] for entry in entries)
    all_candidates = [item for entry in entries for item in entry["candidates"]]
    all_candidates.sort(key=lambda item: (item["switchRate"], item["switches"]), reverse=True)
    flag_bits: Counter[str] = Counter()
    flag_frames = 0
    total_frames = 0
    for entry in entries:
        for stage in entry["stages"]:
            total_frames += stage["frames"]
            flag_frames += stage["unknownFlagTotal"]
            flag_bits.update(stage["unknownFlagFrames"].keys())

    payload = {
        "schema": "v380-replay-catalog/1",
        "role": (
            "input-behaviour catalog for event shortlisting; inputs only, no claim "
            "about bullets, danger or difficulty of the segment"
        ),
        "directory": str(directory),
        "files": len(files),
        "parsed": len(entries),
        "failed": failures,
        "difficultyCounts": dict(difficulties),
        "windowFrames": WINDOW,
        "strideFrames": STRIDE,
        "unknownFlagBits": dict(flag_bits),
        "unknownFlagFrames": flag_frames,
        "decodedFrames": total_frames,
        "candidates": all_candidates[:50],
        "perFile": entries,
    }
    out.mkdir(parents=True, exist_ok=False)
    destination = out / "catalog.json"
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(
        json.dumps(
            {
                "out": str(destination),
                "parsed": len(entries),
                "failed": len(failures),
                "candidates": len(all_candidates),
                "top": all_candidates[:3],
            },
            indent=2,
        )
    )
    return 0 if entries else 1


if __name__ == "__main__":
    raise SystemExit(main())
