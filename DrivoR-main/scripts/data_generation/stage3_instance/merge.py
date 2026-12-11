"""Stage-3 merge: shards -> <partition>/dataset_index.jsonl (same row contract as stage2_focus/merge.py,
so SceneTextIndex / SteerTextDataset read it unchanged; the per-camera 'items' are extra)."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
from common import CAMERAS, fingerprint, read_json, write_json  # noqa: E402
import instance_policy as ip  # noqa: E402
from worker import PARTITIONS  # noqa: E402

AUDIT_ONLY_KEYS = ("outline", "bbox")


def merge_partition(output, partition, world_size):
    root = Path(output).resolve() / partition
    (root / "COMPLETE.json").unlink(missing_ok=True)
    seen, counts, settings = set(), Counter(), None
    temporary = root / f"dataset_index.jsonl.{os.getpid()}.tmp"
    try:
        with temporary.open("w", encoding="utf-8") as index:
            for rank in range(world_size):
                shard = root / "shards" / f"rank_{rank:04d}"
                config = read_json(shard / "run_config.json")
                complete = read_json(shard / "COMPLETE.json")
                assert complete["configuration_hash"] == fingerprint(config) and complete["rank"] == rank
                assert config["partition"] == partition and config["world_size"] == world_size
                shared = {k: v for k, v in config.items() if k != "rank"}
                settings = settings or shared
                assert settings == shared, "Rank settings differ"
                manifest = read_json(shard / "prepared/manifest.json")
                assert not manifest.get("skipped"), "Missing images cannot silently shrink the dataset"
                for record in manifest["records"]:
                    token = record["token"]
                    assert token not in seen, f"duplicate scene {token}"
                    seen.add(token)
                    scene = read_json(shard / "instances/scenes" / f"{token}.json")
                    assert scene["input_hash"] == fingerprint(record) and scene["policy"] == ip.POLICY_VERSION
                    mask = shard / "instances/masks" / f"{token}.npz"
                    with np.load(mask, allow_pickle=False) as labels:
                        assert str(labels["scene_token"]) == token
                        assert labels["camera_order"].tolist() == list(CAMERAS)
                        valid = labels["valid"].tolist()
                        counts["grounded_items"] += int(labels["item_valid"].sum())
                    text = {}
                    for camera in CAMERAS:
                        view = scene["scene_text"][camera]
                        items = [{k: v for k, v in item.items() if k not in AUDIT_ONLY_KEYS} for item in view["items"]]
                        text[camera] = {"text": view["text"], "categories": view["categories"], "items": items}
                        counts["items"] += len(items)
                        counts["empty_cameras"] += not items
                    index.write(json.dumps({"scene_token": token, "log_name": record["log_name"],
                        "partition": partition, "camera_order": list(CAMERAS), "images": record["images"],
                        "driving_command": record["driving_command"], "navigation_text": record["navigation_text"],
                        "scene_text": text, "text_policy": ip.POLICY_VERSION,
                        "grounding_npz": str(mask), "grounding_valid": valid,
                        "grounding_role": "audit_only" if partition == "test" else "auxiliary_supervision"},
                        ensure_ascii=False, allow_nan=False) + "\n")
        os.replace(temporary, root / "dataset_index.jsonl")
    finally:
        temporary.unlink(missing_ok=True)
    summary = {"stage": 3, "partition": partition, "world_size": world_size, "dataset_scenes": len(seen),
               "text_policy": ip.POLICY_VERSION, "settings": settings, **counts}
    write_json(root / "summary.json", summary)
    write_json(root / "COMPLETE.json", {"dataset_scenes": len(seen), "summary_hash": fingerprint(summary)})
    print(f"Merged {partition}: {len(seen)} scenes, {counts['items']} items", flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--partition", choices=PARTITIONS, required=True)
    p.add_argument("--world-size", type=int, required=True)
    a = p.parse_args()
    merge_partition(a.output, a.partition, a.world_size)
