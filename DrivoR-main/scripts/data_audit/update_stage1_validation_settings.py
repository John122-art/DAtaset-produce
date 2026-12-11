"""Allow validation-only changes without changing Stage-1 generation caches."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import uuid


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--prompt", type=Path, required=True)
    parser.add_argument("--world-size", type=int, required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--subset", required=True)
    parser.add_argument("--scenes", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--deep-scenes", type=int, required=True)
    parser.add_argument("--apply", action="store_true", help="Otherwise only check and report")
    args = parser.parse_args()
    if args.world_size < 1 or args.scenes < 0 or args.deep_scenes < 0:
        parser.error("Invalid rank count or scene count")
    expected = {"world_size": args.world_size, "split": args.split, "subset": args.subset,
                "scenes": args.scenes, "seed": args.seed,
                "data_root": str(args.data_root.resolve()), "prompt": str(args.prompt.resolve()),
                "prompt_sha256": hashlib.sha256(args.prompt.read_bytes()).hexdigest(),
                "deep_scenes": args.deep_scenes, "stage1": True}
    output = args.output.resolve()
    changes = []
    # Preflight every existing shard before writing anything.
    for path in sorted((output / "shards").glob("rank_*/run_config.json")):
        rank = int(path.parent.name.removeprefix("rank_"))
        desired = {**expected, "rank": rank}
        old = read_json(path)
        differences = {key: {"old": old.get(key), "new": desired.get(key)}
                       for key in old.keys() | desired.keys() if old.get(key) != desired.get(key)}
        if not 0 <= rank < args.world_size or set(old) != set(desired) or set(differences) - {"deep_scenes"}:
            raise ValueError(f"Generation settings changed in {path}: {differences}; "
                             "restore the original generation settings or use a new OUTPUT_DIR")
        if differences:
            changes.append((path, old, desired))
    if not changes:
        print("[validation settings] No validation-only setting update needed.", flush=True)
        return
    for path, old, desired in changes:
        print(f"[validation settings] {path.parent.name}: deep_scenes "
              f"{old['deep_scenes']} -> {desired['deep_scenes']}; generation unchanged", flush=True)
    if not args.apply:
        print("[validation settings] Check only; no files changed.", flush=True)
        return
    backup = output / "validation_setting_updates" / uuid.uuid4().hex
    for path, old, desired in changes:
        write_json(backup / path.parent.name / "run_config.json", old)
        complete = path.parent / "COMPLETE.json"
        if complete.is_file():
            write_json(backup / path.parent.name / "COMPLETE.json", read_json(complete))
            # An old validation result cannot certify the new validation settings.
            complete.unlink()
        write_json(path, desired)
    write_json(backup / "update.json", {"allowed_change": "deep_scenes only",
               "shards": [path.parent.name for path, _, _ in changes],
               "new_deep_scenes": args.deep_scenes,
               "generation_caches_modified": False})
    print(f"[validation settings] Original settings backed up to {backup}; "
          "workers will rerun validation. Texts and grounding caches retained.", flush=True)


if __name__ == "__main__":
    main()
