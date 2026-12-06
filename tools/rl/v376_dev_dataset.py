#!/usr/bin/env python
"""Build a train/validation-only development dataset; the sealed test split is never opened.

Why this exists
---------------
The production builder (``touhou_rl.f2_dataset.build``) refuses a plan without all
three splits, and its gate later re-audits every split including the sealed test
one.  A D6 experiment that adds an independent replay to the *training* pool
therefore cannot reuse it without reading test assets.

This tool builds a **development-only** dataset instead:

* the six existing train/validation events are copied byte-for-byte (same SHA) out
  of the frozen r4 dataset, keeping every step/history/label relation intact;
* the new replay's events are materialised with the *production* per-event
  builder (``f2_dataset._event_payload``), which re-verifies each review row
  against the raw teacher pool, the replay cursor and the PNG bytes;
* the manifest declares ``dev_only: true`` and lists **no** test entries, so a
  loader can prove that nothing sealed was reachable.

Nothing is written into the old dataset, cache or run directories.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from touhou_rl import f2_dataset  # noqa: E402
from touhou_rl.tactical_data import file_sha  # noqa: E402

SCHEMA = 'v376-f2-bc-events/1'
SPLITS = ('train', 'validation')


class DevDatasetError(RuntimeError):
    pass


def _require(condition, message):
    if not condition:
        raise DevDatasetError(message)


def _json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _write_once(path, value):
    path = Path(path)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
    return path


def _copy_base(manifest, out):
    """Copy every train/validation event of the frozen dataset, byte for byte."""
    obj = _json(manifest)
    _require(obj.get('schema') == SCHEMA, 'F2 events manifest required')
    manifest = Path(manifest)
    copied, skipped = [], []
    for ref in obj['events']:
        if 'test' in ref['path'].lower():
            skipped.append(ref['path'])
            continue
        source = (manifest.parent / ref['path']).resolve()
        _require(file_sha(source) == ref['sha256'], 'base event SHA mismatch: ' + ref['path'])
        event = _json(source)
        split = event.get('split')
        _require(split in SPLITS, 'a copied event is not train/validation')
        directory = out / event['event_id']
        directory.mkdir()
        for name in ('pixels', 'history', 'labels'):
            section = event['labels'] if name == 'labels' else event['inputs'][name]
            asset = (source.parent / section['path']).resolve()
            _require(file_sha(asset) == section['sha256'], f'base {name} SHA mismatch')
            target = directory / f'{name}.pt'
            shutil.copyfile(asset, target)
            section['path'] = target.name
            section['sha256'] = file_sha(target)
        evidence = (source.parent / event['label_evidence']['path']).resolve()
        _require(file_sha(evidence) == event['label_evidence']['sha256'], 'base evidence SHA mismatch')
        shutil.copyfile(evidence, directory / 'label-evidence.json')
        event['label_evidence'] = dict(path='label-evidence.json',
                                       sha256=file_sha(directory / 'label-evidence.json'))
        _write_once(directory / 'event.json', event)
        copied.append(dict(path=f"{event['event_id']}/event.json",
                           sha256=file_sha(directory / 'event.json'),
                           event_id=event['event_id'], split=split,
                           template_group=event['template_group'], rows=event['rows']))
    _require(len(copied) == 6, f'expected six train/validation events, copied {len(copied)}')
    _require(len(skipped) == 3 and all('test' in path.lower() for path in skipped),
             'the sealed split must be identifiable and untouched')
    return obj, copied, skipped


def _new_source(capture, source_id, replay, teacher_name='audit-state.jsonl'):
    capture = Path(capture).resolve()
    replay = Path(replay).resolve()
    proof = capture / 'frame-proof.json'
    collect = capture / 'collect-report.json'
    teacher = capture / teacher_name
    for path in (proof, collect, teacher):
        _require(path.is_file(), f'missing asset {path}')
    document = _json(collect)
    identity = document.get('capture_identity', document)
    _require(identity.get('source') == 'replay' and identity.get('frame_proof') == 'exact',
             'capture is not an exact replay capture')
    _require(identity.get('replay_sha256') == file_sha(replay), 'capture replay binding mismatch')
    _require(identity.get('exact_manifest_sha256') == file_sha(proof), 'capture proof binding mismatch')
    provenance = _json(proof).get('collectionProvenance', {})
    _require(provenance.get('replaySha256') == file_sha(replay)
             and provenance.get('configSha256') == identity.get('config_sha256'),
             'capture-start provenance missing or mismatched')

    def ref(path):
        return dict(path=Path(path).resolve().relative_to(ROOT).as_posix(), sha256=file_sha(Path(path)))

    return dict(id=source_id, replay=ref(replay), exact_manifest=ref(proof),
                collect_config=ref(collect), teacher_artifact=ref(teacher),
                collection_config_sha256=identity['config_sha256'])


def _new_events(capture, source_id, review_root, stage, deep, out):
    capture = Path(capture)
    review_root = Path(review_root)
    reviews = sorted(review_root.glob('*-review.json'))
    _require(len(reviews) >= 3, f'at least three reviews required, found {len(reviews)}')
    source = _new_source(capture, source_id, _json(capture / 'collect-report.json')
                         .get('capture_identity', {}).get('replay'))
    upstream = f2_dataset._load_source(ROOT, source, deep=deep)
    built = []
    for review in reviews:
        document = _json(review)
        _require(document.get('frozen') is True, 'frozen review required: ' + review.name)
        _require(document.get('source_id') == source_id, 'review source id mismatch')
        event_id = document.get('event_id')
        _require(isinstance(event_id, str) and event_id, f'{review.name}: review must name its event')
        spec = dict(event_id=event_id, source_id=source_id, stage=stage, split='train',
                    template_group=f'd6-{event_id}-group',
                    episode_id=f'd6-{event_id}-episode', derived_group=f'd6-{event_id}-derived',
                    review=dict(path=review.resolve().relative_to(ROOT).as_posix(),
                                sha256=file_sha(review)))
        payload = f2_dataset._event_payload(ROOT, spec, source, upstream)
        directory = out / event_id
        directory.mkdir()
        for name in ('pixels', 'history', 'labels'):
            torch.save(payload[name], directory / f'{name}.pt')
        _write_once(directory / 'label-evidence.json', payload['label_evidence'])
        event = {key: spec[key] for key in
                 ('event_id', 'source_id', 'stage', 'split', 'template_group', 'episode_id', 'derived_group')}
        event.update(schema=SCHEMA, family='F2', rows=len(payload['steps']), steps=payload['steps'],
                     inputs={name: f2_dataset._ref(directory, directory / f'{name}.pt')
                             for name in ('pixels', 'history')},
                     labels=f2_dataset._ref(directory, directory / 'labels.pt'),
                     label_evidence=f2_dataset._ref(directory, directory / 'label-evidence.json'),
                     input_pixel_hashes=payload['input_pixel_hashes'])
        _write_once(directory / 'event.json', event)
        built.append(dict(path=f'{event_id}/event.json', sha256=file_sha(directory / 'event.json'),
                          event_id=event_id, split='train', rows=len(payload['steps']),
                          supervised=int(payload['labels']['action_valid'].sum()),
                          selection=document.get('selection')))
    return built, source


def _sources(args):
    specs = []
    for entry in args.new_source or ():
        try:
            capture, source_id, review_root = entry.split('::')
        except ValueError:
            raise DevDatasetError('--new-source must be capture::source_id::review_root') from None
        specs.append((capture, source_id, review_root))
    if args.new_capture is not None:
        specs.append((str(args.new_capture), args.new_source_id, str(args.new_review_root)))
    _require(specs, 'at least one --new-source is required')
    identities = [source_id for _capture, source_id, _root in specs]
    _require(len(set(identities)) == len(identities), 'duplicate --new-source id')
    return specs


def build(args):
    out = Path(args.out).resolve()
    _require(not out.exists(), 'new output directory required')
    out.mkdir(parents=True)
    base, copied, skipped = _copy_base(args.base_manifest, out)
    new_events, new_sources = [], []
    for capture, source_id, review_root in _sources(args):
        events, source = _new_events(capture, source_id, review_root, args.new_stage, args.deep, out)
        new_events.extend(events)
        new_sources.append(source)
    groups = {}
    for entry in copied + new_events:
        groups.setdefault(entry['split'], set()).add(
            _json(out / entry['path'])['template_group'])
    manifest = dict(
        schema=SCHEMA, objective='f2_behavior_cloning', original_G4=False,
        upstream_deep=args.deep is True, dev_only=True,
        dev_purpose=('D6 transfer experiment: the six frozen train/validation events plus three events '
                     'from one independent replay; the sealed test split is not copied, referenced or read'),
        derived_from=dict(manifest=str(Path(args.base_manifest).resolve()),
                          sha256=file_sha(args.base_manifest)),
        new_sources=new_sources,
        new_replay_captures=[source['exact_manifest']['path'] for source in new_sources],
        config_sha256=base.get('config_sha256'),
        events=copied + new_events,
        split_groups={split: sorted(groups[split]) for split in SPLITS},
        sealed_entries_skipped=skipped,
        alignment_diagnostics=base.get('alignment_diagnostics'),
    )
    _write_once(out / 'manifest.json', manifest)
    summary = dict(out=str(out), manifest_sha256=file_sha(out / 'manifest.json'),
                   events={split: sum(1 for entry in manifest['events'] if entry['split'] == split)
                           for split in SPLITS},
                   new_events=new_events, skipped_sealed=skipped, dev_only=True)
    print(json.dumps(summary, indent=2))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--base-manifest', type=Path, required=True)
    parser.add_argument('--new-source', action='append', default=None,
                        help='capture::source_id::review_root (repeatable)')
    parser.add_argument('--new-capture', type=Path, default=None)
    parser.add_argument('--new-source-id', default=None)
    parser.add_argument('--new-review-root', type=Path, default=None)
    parser.add_argument('--new-stage', type=int, default=1)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--no-deep', action='store_true')
    args = parser.parse_args(argv)
    args.deep = not args.no_deep
    try:
        return build(args)
    except (DevDatasetError, f2_dataset.F2DatasetError) as error:
        print('DEV DATASET REFUSED: ' + str(error), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
