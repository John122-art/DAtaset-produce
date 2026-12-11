"""Stage-3 pilot report: statistics, consistency checks and which audit sheets to look at.

  python scripts/data_generation/inspect_stage3_pilot.py --bundle outputs/stage3_instance_pilot
(kept outside stage3_instance/ so the shard code hashes of existing outputs do not change)
Read-only; prints a report and writes <bundle>/pilot_report.json.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CAMERAS  # noqa: E402

INTERESTING = ("crossing", "vru", "beside", "oncoming", "traffic_light_red", "traffic_light", "stop_line",
               "crosswalk", "cone", "nearby")


def inspect_split(root, rng):
    rows = [json.loads(line) for line in (root / "dataset_index.jsonl").read_text(encoding="utf-8").splitlines()]
    per_camera = {c: Counter() for c in CAMERAS}
    roles, kinds, words, examples = Counter(), Counter(), [], []
    patches = defaultdict(list)
    problems = Counter()
    tokens_by_role = defaultdict(list)
    for row in rows:
        token = row["scene_token"]
        with np.load(row["grounding_npz"], allow_pickle=False) as npz:
            mask, valid, count = npz["item_mask"], npz["item_valid"], npz["item_count"]
            soft, first_valid = npz["soft_mask"], npz["valid"]
        if mask.shape != (4, 3, 3936) or valid.shape != (4, 3):
            problems["bad_shape"] += 1
        if not np.array_equal(soft, mask[:, 0]) or not np.array_equal(first_valid, valid[:, 0]):
            problems["first_item_mismatch"] += 1
        for ci, camera in enumerate(CAMERAS):
            view = row["scene_text"][camera]
            items = view["items"]
            per_camera[camera][len(items)] += 1
            if count[ci] != len(items):
                problems["count_mismatch"] += 1
            if (view["text"] or "") != (items[0]["text"] if items else ""):
                problems["text_not_first_item"] += 1
            for k, item in enumerate(items):
                roles[item["role"]] += 1
                kinds[item["kind"] if item["kind"] != "agent" else item["category"]] += 1
                words.append(len(item["text"].split()))
                examples.append(f"{token} {camera}: {item['text']}" + ("" if item["grounded"] else "  [text only]"))
                if bool(valid[ci, k]) != bool(item["grounded"]):
                    problems["grounded_flag_mismatch"] += 1
                if item["grounded"]:
                    m = mask[ci, k]
                    if not np.isclose(m.sum(), 1.0, atol=1e-4) or (m < 0).any():
                        problems["mask_not_normalised"] += 1
                    patches[item["kind"] if item["kind"] != "agent" else "agent"].append(int((m > 0).sum()))
                elif mask[ci, k].any():
                    problems["text_only_with_mask"] += 1
                if item["role"] in INTERESTING and token not in tokens_by_role[item["role"]]:
                    tokens_by_role[item["role"]].append(token)
            for k in range(len(items), 3):
                if valid[ci, k] or mask[ci, k].any():
                    problems["label_beyond_items"] += 1
    shards = sorted((root / "shards").glob("rank_*"))
    stage = {name: Counter() for name in ("context", "plan", "attributes", "instances")}
    for shard in shards:
        for name in stage:
            path = shard / name / "summary.json"
            if path.is_file():
                for key, value in json.loads(path.read_text()).items():
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        stage[name][key] += value
    rejected, routes = Counter(), Counter()
    for shard in shards:
        for path in (shard / "plan" / "scenes").glob("*.json"):
            scene = json.loads(path.read_text())
            rejected.update(scene.get("rejected", {}))
            routes["with_route" if scene["route_available"] else "without_route"] += 1
    colors, types = Counter(), Counter()
    for shard in shards:
        for path in (shard / "attributes" / "scenes").glob("*.json"):
            for result in json.loads(path.read_text())["items"].values():
                if result["attributes"]:
                    colors[result["attributes"]["color"]] += 1
                    types[result["attributes"]["type"]] += 1
    return {
        "scenes": len(rows),
        "items_per_camera": {c: {str(k): v for k, v in sorted(per_camera[c].items())} for c in CAMERAS},
        "roles": dict(roles.most_common()), "kinds": dict(kinds.most_common()),
        "words_per_sentence": {"mean": round(float(np.mean(words)), 2) if words else 0, "max": max(words, default=0)},
        "label_patches": {k: {"median": int(np.median(v)), "max": int(max(v))} for k, v in patches.items()},
        "colors": dict(colors.most_common()), "types": dict(types.most_common()),
        "stage_summaries": {k: dict(v) for k, v in stage.items()},
        "plan_rejected": dict(rejected.most_common()), "routes": dict(routes),
        "consistency_problems": dict(problems),
        "audit_suggestions": {role: tokens[:3] for role, tokens in tokens_by_role.items()},
        "random_sentences": rng.sample(examples, min(25, len(examples))),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    rng = random.Random(a.seed)
    report = {}
    for split in ("train", "val", "test"):
        root = a.bundle / split
        if (root / "dataset_index.jsonl").is_file():
            report[split] = inspect_split(root, rng)
    (a.bundle / "pilot_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    for split, r in report.items():
        print(f"\n===== {split}: {r['scenes']} scenes =====")
        for key in ("items_per_camera", "roles", "kinds", "words_per_sentence", "label_patches", "colors", "types",
                    "plan_rejected", "routes", "consistency_problems"):
            print(f"{key}: {json.dumps(r[key], ensure_ascii=False)}")
        for name, values in r["stage_summaries"].items():
            print(f"{name} summary: {json.dumps(values, ensure_ascii=False)}")
        print("audit sheets to look at (role: tokens -> shards/rank_*/instances/audit/<token>.jpg):")
        for role, tokens in r["audit_suggestions"].items():
            print(f"  {role}: {' '.join(tokens)}")
        print("random sentences:")
        for line in r["random_sentences"]:
            print("  " + line)
    print(f"\nwritten: {a.bundle / 'pilot_report.json'}")


if __name__ == "__main__":
    main()
