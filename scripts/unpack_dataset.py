"""Verify and unpack Stage-3 archives, optionally adapting paths for this machine."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--navsim-root', type=Path, help='Dataset root containing sensor_blobs/, navsim_logs/ and maps/')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / 'metadata/data_manifest.json').read_text())
    assert manifest['complete'], 'Dataset packaging is incomplete'
    data = root / 'data'
    bundle = data / 'stage3_instance_full'
    if bundle.exists():
        raise SystemExit(f'Refusing to overwrite existing data: {bundle}')
    for record in manifest['splits']:
        archive = root / record['archive']
        h = hashlib.sha256()
        with archive.open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024**2), b''):
                h.update(block)
        assert h.hexdigest() == record['sha256'], f'Archive checksum mismatch: {archive}'
        with tarfile.open(archive, 'r:gz') as tar:
            for member in tar:
                target = (data / member.name).resolve()
                if not member.isfile() or not target.is_relative_to(bundle.resolve()):
                    raise ValueError(f'Unexpected archive member: {member.name}')
                tar.extract(member, data)
        index = bundle / record['split'] / 'dataset_index.jsonl'
        temporary = index.with_suffix('.local.tmp')
        count = 0
        with index.open() as source, temporary.open('x') as dest:
            for line in source:
                row = json.loads(line)
                labels = (bundle / row['grounding_npz']).resolve()
                assert labels.is_relative_to(bundle.resolve()) and labels.is_file(), labels
                row['grounding_npz'] = str(labels)
                if args.navsim_root:
                    row['images'] = {cam: str(args.navsim_root.resolve() / 'sensor_blobs' / value)
                                     for cam, value in row['images'].items()}
                dest.write(json.dumps(row, ensure_ascii=False) + '\n')
                count += 1
        assert count == record['scenes'], (count, record['scenes'])
        temporary.replace(index)
        print(f'{record["split"]}: verified {count} scenes and labels; {index}', flush=True)


if __name__ == '__main__':
    main()
