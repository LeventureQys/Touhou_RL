"""Offline, unreviewed contact sheets for exact raw captures; never F2 labels."""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import re
import sys
from pathlib import Path, PureWindowsPath

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from touhou_rl import exact_audit


class ReviewPackError(ValueError):
    pass


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def inside(root, name):
    if not isinstance(name, str) or not name or PureWindowsPath(name).drive or name.startswith(('/', '\\')):
        raise ReviewPackError('relative raw asset path required')
    path = (root / name.replace('\\', '/')).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ReviewPackError('asset missing or escapes raw: ' + name)
    return path


def document(path):
    return json.loads(path.read_text(encoding='utf-8'))


def frame_number(value):
    """Raw state summaries encode counters as floats; reject bool/NaN/fractions."""
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or int(value) != value:
        raise ReviewPackError('stage/frame must be a finite nonnegative integral number')
    return int(value)


def generate(raw, out, source_id, *, stage=0, stride=60, window=48, structural=False):
    raw, out = Path(raw).resolve(), Path(out).resolve()
    if out.exists() or out.is_relative_to(raw) or raw.is_relative_to(out):
        raise ReviewPackError('output must be new and outside raw (not its ancestor)')
    if not re.fullmatch(r'[A-Za-z0-9_-]+', source_id or ''):
        raise ReviewPackError('safe source-id required')
    if type(stride) is not int or stride <= 0 or type(window) is not int or window < 48 or stage < 0:
        raise ReviewPackError('positive stride, window >=48 and nonnegative stage required')
    audit = exact_audit.audit_exact_dataset(raw, deep=not structural, expect_exact=True, require_proof=True)
    manifest_path = inside(raw, 'frame-proof.json')
    manifest = document(manifest_path)
    proof_ref, teacher_ref = manifest['proofRows'], manifest['auditState']
    proof_path = inside(raw, proof_ref['path'])
    teacher_path = inside(raw, teacher_ref.get('path', 'audit-state.jsonl'))
    for path, ref in ((proof_path, proof_ref), (teacher_path, teacher_ref)):
        if sha(path) != ref['sha256'].lower():
            raise ReviewPackError('upstream SHA mismatch: ' + path.name)
    rows = [json.loads(line) for line in proof_path.read_text(encoding='utf-8').splitlines()]
    stage_rows, by_frame = [], {}
    occurrences = {}
    for row in rows:
        state = row['stateSummary']
        if frame_number(state['stage']) != stage:
            continue
        frame = frame_number(state['stageFrames'])
        state['stageFrames'] = frame
        occurrences.setdefault(frame, []).append(row['sampleIndex'])
        stage_rows.append(row)
    ambiguous = {frame: indices for frame, indices in occurrences.items() if len(indices) > 1}
    unique_rows = [row for row in stage_rows if row['stateSummary']['stageFrames'] not in ambiguous]
    for row in unique_rows:
        frame = row['stateSummary']['stageFrames']
        if by_frame and frame <= next(reversed(by_frame)):
            raise ReviewPackError('unique stage frames must increase in source order')
        by_frame[frame] = row
    selected, rejected = [], []
    for start in range(0, len(stage_rows), stride):
        chunk = stage_rows[start:start + window]
        reason = None
        if len(chunk) != window:
            reason = 'short_window'
        elif any(any(f - delta in ambiguous for delta in (4, 2, 0))
                 for f in (r['stateSummary']['stageFrames'] for r in chunk)):
            reason = 'ambiguous_stage_frame'
        elif any(any(f - delta not in by_frame for delta in (4, 2, 0))
                 for f in (r['stateSummary']['stageFrames'] for r in chunk)):
            reason = 'missing_exact_past_frame'
        if reason:
            rejected.append(dict(stage_sample_start=start, reason=reason))
        else:
            selected.append((start, chunk))
    needed = {r['logicFrame'] for _, chunk in selected for row in chunk
              for r in (by_frame[row['stateSummary']['stageFrames'] - d] for d in (4, 2, 0))}
    teachers = {}
    with teacher_path.open(encoding='utf-8') as stream:
        for line_no, line in enumerate(stream, 1):
            item = json.loads(line)
            logic = item['logicFrame']
            if logic in needed:
                if logic in teachers:
                    raise ReviewPackError('duplicate teacher logic frame')
                teachers[logic] = (line_no, item)
    source = dict(capture=dict(id=source_id, sha256=sha(manifest_path)),
                  proof=dict(id=proof_path.name, sha256=sha(proof_path)))
    assets = {}
    def asset(path):
        uri = path.as_uri()
        if uri not in assets:
            assets[uri] = dict(uri=uri, sha256=sha(path), bytes=path.stat().st_size)
        return assets[uri]
    for path in (manifest_path, proof_path, teacher_path):
        asset(path)
    def image(row):
        path = inside(raw, row['imagePath'])
        ref = asset(path)
        if ref['sha256'] != row['imageSha256'].lower():
            raise ReviewPackError('selected PNG SHA mismatch')
        return dict(frame=row['stateSummary']['stageFrames'], sha256=ref['sha256'], uri=ref['uri'])
    candidates, reviews, sections = [], [], []
    for start, chunk in selected:
        eid = f'{source_id}-s{stage}-i{chunk[0]["sampleIndex"]}'
        review_rows, cards = [], []
        for row in chunk:
            frame, logic = row['stateSummary']['stageFrames'], row['logicFrame']
            line_no, memory = teachers.get(logic, (None, None))
            if memory is None or memory.get('ticket') != row['ticket'] or memory.get('sampleIndex') != row['sampleIndex']:
                raise ReviewPackError('missing/mismatched same-hold audit-state')
            images = [image(by_frame[frame - d]) for d in (4, 2, 0)]
            observation = dict(frame=frame, observed_through=frame, units='image_px', image_size=[640, 480],
                               player_px=None, source=source, images=images, bullet_tracks=[])
            privileged = dict(kind='privileged_memory_audit_not_pixel_annotation', student_input=False,
                              uri=teacher_path.as_uri(), sha256=teacher_ref['sha256'].lower(), line=line_no,
                              ticket=row['ticket'], logic_frame=logic,
                              player_game_xy=[memory.get('state', {}).get('player_x'), memory.get('state', {}).get('player_y')],
                              teacher_tracks_to_fill=[], producer_id='same-hold-memory-audit')
            review_rows.append(dict(status='context_only', unknown_reason='requires_visual_review',
                                    observation=observation, annotation=None, privileged_audit=privileged))
            pictures = ''.join(f'<figure><a href="{html.escape(im["uri"], quote=True)}"><img loading="lazy" width="320" src="{html.escape(im["uri"], quote=True)}"></a><figcaption>stage frame {im["frame"]}</figcaption></figure>' for im in images)
            cards.append(f'<article><h3>stage {stage} / frame {frame} / {frame / 60:.3f}s (60Hz nominal), sample {row["sampleIndex"]}</h3>{pictures}<details><summary>Privileged memory audit — not pixel annotation</summary><p>ticket {row["ticket"]}, logic {logic}; <a href="{html.escape(teacher_path.as_uri(), quote=True)}">audit-state.jsonl</a> line {line_no}; player game xy {html.escape(str(privileged["player_game_xy"]))}. This is memory data, not an independent visual measurement.</p></details></article>')
        candidates.append(dict(event_id=eid, source_id=source_id, stage=stage, stage_sample_start=start,
                               sample_indices=[r['sampleIndex'] for r in chunk],
                               frames=[r['stateSummary']['stageFrames'] for r in chunk], status='not_reviewed'))
        reviews.append(dict(event_id=eid, frozen=False, rows=review_rows))
        sections.append(f'<section><h2>{html.escape(eid)} — not_reviewed</h2>{"".join(cards)}</section>')
    payload = dict(schema='v376-review-template-pending/1', frozen=False, source_id=source_id,
                   audit_mode='structural_diagnostic_only' if structural else 'deep',
                   independent_visual_review=False, source=source, events=reviews)
    index = '<!doctype html><meta charset="utf-8"><title>Pending visual review</title><style>figure{display:inline-block}article{border-bottom:1px solid #888}img{max-width:100%}</style><h1>UNREVIEWED — no F2 claim</h1><p>Original PNG references; no image copies. Memory audit is privileged and is not independent visual evidence. Stage time is nominal frame / 60, not wall time.</p>' + ''.join(sections)
    instructions = '''# Pending offline review pack

This pack is NOT accepted by f2_dataset build: pending schema, frozen=false,
null annotations, missing independent player/track measurements. Audit success
only establishes raw identity, never F2 presence or visual validity. Structural
mode is diagnosis only. No label, split, training or F2-pass claim is generated.

Open index.html locally (file://); PNGs stay at their original file URIs.
Do not move/change the raw dataset. asset-index.json binds source bytes by SHA.
Candidates are deterministic source-order windows, not detected F2 events.
Stride counts stage-filtered sample indices, not elapsed frames. Each row has
exact f-4, f-2, f images; missing past rejects the entire window.
All occurrences of a duplicated (stage,stageFrames) are excluded as ambiguous;
no first/last representative is chosen. Windows citing ambiguous current/past
frames are rejected; candidates.json records every excluded sample index.

Independent reviewer workflow:
1. Review original pixels first, independently from privileged audit-state.
   Fill observation.player_px (full image coordinates), bullet_tracks samples
   with frame/xy/visible=true/image_sha256. Images must remain <= current frame.
2. For a supported F2 aimed stream, replace annotation=null with the complete
   f2_labels.validate_event_annotation contract: observation_sha256 (computed
   AFTER observation editing), family=F2, event_type=aimed_stream, distinct
   reviewer.id/method=independent_pixel_annotation and teacher.producer_id,
   explicit tolerances, pixel_tracks, teacher.tracks, and emissions. Teacher
   artifact_sha256 is the original audit-state SHA. Pixel tracks must be measured
   from PNGs, NEVER copied from the memory file. Retain unknown/context_only for
   unresolved rows; bullet_tracks=[] is deliberately incomplete, not a negative.
3. Match independently measured pixel tracks to frame-local memory slot:N
   (e.g. slot:17). Slot reuse is NOT a persistent lifetime. Use multiple distinct
   slot IDs for distinct emitted bullets when applicable; independently document
   which samples belong to each visible lifecycle. Do not concatenate recycled
   slot lifetimes to invent motion. Current validator requires slot:N for teacher
   tracks; unsupported/reused identity ambiguity stays unknown and is handed off.
   Prove at least two distinct visible emissions from the SAME emitter: emission
   frame/track_id/emitter_id, origin_px, velocity_px_per_frame derived from two
   visible samples, causal aim_player_frame/aim_image_sha256/aim_player_px and
   independent player_pixel_annotation. Every cited frame must be in that row's
   causal images (extend ONLY with exact past/current images, never future).
4. Privileged audit-state supplies game-space teacher coordinates; convert to
   full native PNG coordinates (+32,+16 per current f2_dataset contract). Its
   references/player hints are explicitly memory audit, not visual annotations.
5. A separate reviewer must check the independent evidence and bindings. Export
   each selected event as its own {frozen:true, rows:[...]} review only AFTER
   review, alongside a separately preregistered/frozen multi-source plan. Do not
   merely flip frozen: this template intentionally lacks valid observations and
   annotations. Event selection, split assignment and final freeze are a separate
   handoff; no acceptance or independence is asserted by this generator.
'''
    out.mkdir(parents=True, exist_ok=False)
    def save(name, obj):
        (out / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    save('audit.json', audit)
    save('candidates.json', dict(schema='v376-review-candidates/1', status='not_reviewed', source=source,
                                  excluded_ambiguous_frames=[dict(stage=stage, frame=f, sample_indices=ids)
                                                             for f, ids in ambiguous.items()],
                                  excluded_ambiguous_frame_count=len(ambiguous),
                                  excluded_ambiguous_row_count=sum(map(len, ambiguous.values())),
                                  candidates=candidates, rejected=rejected))
    save('review-template.json', payload)
    (out / 'index.html').write_text(index, encoding='utf-8')
    (out / 'README.md').write_text(instructions, encoding='utf-8')
    save('asset-index.json', dict(schema='v376-review-assets/1', assets=list(assets.values()),
                                 outputs=[dict(path=p.name, sha256=sha(p)) for p in sorted(out.iterdir())]))
    return dict(candidates=len(candidates), rejected=len(rejected), out=str(out))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--source-id', required=True)
    parser.add_argument('--stage', type=int, default=0)
    parser.add_argument('--stage0', dest='stage', action='store_const', const=0)
    parser.add_argument('--stride', type=int, default=60, help='stage-filtered sample-index stride')
    parser.add_argument('--window', type=int, default=48)
    parser.add_argument('--structural', action='store_true', help='diagnostic only; skips upstream deep audit')
    args = parser.parse_args(argv)
    try:
        print(json.dumps(generate(args.raw, args.out, args.source_id, stage=args.stage,
                                  stride=args.stride, window=args.window, structural=args.structural)))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f'review-pack refused: {exc}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
