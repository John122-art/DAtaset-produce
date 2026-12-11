#!/usr/bin/env python3
"""Verify and restore all original generated outputs, including intermediate files."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tarfile

ROOT = Path(__file__).resolve().parents[1]

def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024), b''): h.update(block)
    return h.hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--destination', type=Path, default=ROOT)
    p.add_argument('--verify-only', action='store_true')
    p.add_argument('--unit', help='Optional exact unit name, for partial restore or checking')
    p.add_argument('--manifest', type=Path, default=ROOT/'metadata/generated_outputs_manifest.json')
    args = p.parse_args()
    spec = json.loads(args.manifest.read_text())
    assert spec['complete'], 'Output packaging has not completed'
    destination = args.destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    links = []
    count = 0
    for unit in spec['units']:
        if args.unit and unit['unit'] != args.unit: continue
        for item in unit['archives']:
            archive = ROOT/item['path']
            index = ROOT/item['manifest']
            assert sha256(archive) == item['sha256'], f'Archive checksum mismatch: {archive}'
            assert sha256(index) == item['manifest_sha256'], f'Manifest checksum mismatch: {index}'
            with gzip.open(index, 'rt') as f: expected = {r['path']:r for r in map(json.loads, f)}
            assert len(expected) == item['entries']
            with tarfile.open(archive, 'r:gz') as tar:
                for entry in tar:
                    record = expected.pop(entry.name)
                    relative = PurePosixPath(entry.name)
                    assert not relative.is_absolute() and '..' not in relative.parts
                    assert relative.parts[:2] == ('DrivoR-main', 'outputs')
                    target = destination.joinpath(*relative.parts)
                    if not args.verify_only:
                        parent = target.parent.resolve()
                        assert parent == destination or destination in parent.parents, f'Unsafe parent: {target}'
                        target.parent.mkdir(parents=True, exist_ok=True)
                        assert not target.is_symlink(), f'Refusing to overwrite symlink: {target}'
                    if record['type'] == 'directory':
                        assert entry.isdir()
                        if not args.verify_only: target.mkdir(exist_ok=True)
                    elif record['type'] == 'symlink':
                        assert entry.issym() and entry.linkname == record['target']
                        if not args.verify_only: links.append((target, entry.linkname))
                    else:
                        assert entry.isfile() and entry.size == record['bytes']
                        h = hashlib.sha256()
                        reader = tar.extractfile(entry)
                        out = None if args.verify_only else target.open('wb')
                        try:
                            for block in iter(lambda:reader.read(1024*1024), b''):
                                h.update(block)
                                if out: out.write(block)
                        finally:
                            if out: out.close()
                            reader.close()
                        assert h.hexdigest() == record['sha256'], f'File checksum mismatch: {entry.name}'
                        if not args.verify_only:
                            target.chmod(record['mode'])
                            os.utime(target, ns=(record['mtime_ns'],record['mtime_ns']))
                        count += 1
            assert not expected, f'Missing archive entries: {archive}'
            print(f"Verified {item['path']} ({count} files)", flush=True)
    if args.unit: assert any(u['unit']==args.unit for u in spec['units']), 'Unknown unit'
    if not args.verify_only:
        for target, link in links:
            target.symlink_to(link)
    print(f'Complete: {count} files verified; external NAVSIM files are not included.')

if __name__ == '__main__': main()
