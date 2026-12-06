"""Build one labelled gameplay montage from a frozen candidate window.

Reviewing F2 visually means looking at the *original* PNGs of a candidate
window, in order, and asking whether a stream of bullets is visibly aimed at the
player.  Opening 48 separate images per candidate is impractical; this tool
tiles a handful of real captures (never crops away the playfield border, never
resamples the pixels it shows beyond the tiling scale) into one sheet with the
stage/logic frame and active-bullet count burned in.

The sheet is a viewing aid only.  It is not a review artefact, carries no
annotation, and cannot be cited as evidence that a candidate is F2.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PLAYFIELD = (32, 16, 32 + 384, 16 + 448)  # full native image, game origin offset


def load(source, sample_indices):
    capture = ROOT / source
    proofs = [json.loads(line) for line in
              (capture / 'proofs.jsonl').read_text(encoding='utf-8').splitlines()]
    rows = []
    for index in sample_indices:
        proof = proofs[index]
        path = capture / proof['imagePath']
        rows.append(dict(sample=index, path=path, proof=proof,
                         stage_frame=int(proof['stateSummary']['stageFrames']),
                         logic_frame=int(proof['logicFrame']),
                         active=int(proof['stateSummary']['activeBullets'])))
    return rows


def montage(rows, out, *, columns=3, crop=True, scale=1, factor=1.0):
    cells = []
    for row in rows:
        with Image.open(row['path']) as handle:
            image = handle.convert('RGB')
            if crop:
                image = image.crop(PLAYFIELD)
            if factor != 1.0:
                image = image.resize((max(1, int(image.width * factor)),
                                      max(1, int(image.height * factor))), Image.LANCZOS)
            elif scale != 1:
                image = image.resize((image.width * scale, image.height * scale), Image.NEAREST)
            cells.append(image)
    width, height = cells[0].size
    rows_count = (len(cells) + columns - 1) // columns
    sheet = Image.new('RGB', (columns * width, rows_count * (height + 18)), (0, 0, 0))
    draw = ImageDraw.Draw(sheet)
    for i, (cell, row) in enumerate(zip(cells, rows)):
        x, y = (i % columns) * width, (i // columns) * (height + 18)
        sheet.paste(cell, (x, y + 18))
        draw.text((x + 4, y + 3),
                  f'sample {row["sample"]} stage {row["stage_frame"]} logic {row["logic_frame"]} bullets {row["active"]}',
                  fill=(255, 255, 120))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out, sheet.size


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True,
                        help='capture dir, e.g. third_party/th08/build/rl/exact/v376-f2-train-20261104-r1')
    parser.add_argument('--samples', required=True,
                        help='comma separated sampleIndex values (spread them to see motion)')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--columns', type=int, default=3)
    parser.add_argument('--no-crop', action='store_true')
    parser.add_argument('--scale', type=int, default=1)
    parser.add_argument('--factor', type=float, default=1.0,
                        help='fractional rescale for contact sheets (e.g. 0.5)')
    args = parser.parse_args(argv)
    indices = [int(value) for value in args.samples.split(',') if value.strip()]
    rows = load(args.source, indices)
    path, size = montage(rows, args.out, columns=args.columns, crop=not args.no_crop,
                         scale=args.scale, factor=args.factor)
    print(json.dumps(dict(out=str(path), size=size, rows=[{k: row[k] for k in
                        ('sample', 'stage_frame', 'logic_frame', 'active')} for row in rows],
                          image=rows[0]['path'].relative_to(ROOT).as_posix()), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
