"""Stage-3 instance texts and labels per scene (plan + Qwen-Drive attributes -> dataset files).

Per camera, in the plan's priority order: road users that Qwen-Drive reports as not visible
are dropped; the template sentence is built (instance_policy.item_text); equal sentences get
'nearer' / 'farther'; the first MAX_ITEMS items are kept.

masks/<token>.npz
  item_mask  (4, 3, 3936) float32   label of each kept item (zeros for text-only items)
  item_valid (4, 3) bool            item has a grounding label
  item_count (4,) int64
  soft_mask (4, 3936), valid (4,)   = the first item, so the existing SteerTextDataset (one text
                                      and one label per camera) reads these files unchanged
scenes/<token>.json : scene_text[cam] = {"text": first item, "categories": [...], "items": [...]}
"""
import argparse
from collections import Counter
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from common import CAMERAS, IMAGE_SIZE, fingerprint, read_json, write_json, write_npz  # noqa: E402
import instance_policy as ip  # noqa: E402

BUILD_SCHEMA = "stage3_instances_v1"
NUM_PATCHES = 48 * 82
PALETTE = ("#ff3b30", "#34c759", "#0a84ff", "#ffcc00")


def compose_camera(items, masks, rows, attributes):
    entries, dropped = [], Counter()
    for item in items:
        attrs = None
        if item["kind"] == "agent":
            result = attributes.get(item["item_id"])
            if result is None:
                raise ValueError(f"missing Qwen attributes for {item['item_id']}")
            if result["status"] == "ok":
                if not result["attributes"]["visible"]:
                    dropped["not_visible"] += 1
                    continue
                attrs = dict(result["attributes"])
                if not result["type_compatible"]:
                    attrs["type"] = "unknown"                     # keep the colour, use the GT class noun
        entries.append({"text": ip.item_text(item, attrs), "distance": item["distance"], "item": item,
                        "attributes": attrs})
    entries, extra = ip.disambiguate(entries)
    dropped["duplicate"] += len(extra)
    dropped["over_limit"] += max(0, len(entries) - ip.MAX_ITEMS)
    entries = entries[:ip.MAX_ITEMS]
    label = np.zeros((ip.MAX_ITEMS, NUM_PATCHES), np.float32)
    valid = np.zeros(ip.MAX_ITEMS, bool)
    out = []
    for k, e in enumerate(entries):
        item = e["item"]
        if item["grounded"]:
            label[k] = masks[rows[item["item_id"]]]
            valid[k] = True
        out.append({"text": e["text"], "kind": item["kind"], "category": item["category"], "role": item["role"],
                    "grounded": bool(item["grounded"]), "item_id": item["item_id"],
                    "distance": round(float(item["distance"]), 2), "gt_index": item.get("gt_index"),
                    "map_ids": item.get("map_ids"), "attributes": e["attributes"],
                    "outline": item.get("outline"), "bbox": item.get("bbox")})
    return out, label, valid, dropped


def render(record, scene_text, path):
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
    tiles = []
    for camera in CAMERAS:
        image = Image.open(record["images"][camera]).convert("RGB").resize(IMAGE_SIZE)
        draw = ImageDraw.Draw(image)
        for k, item in enumerate(scene_text[camera]["items"]):
            color = PALETTE[k % len(PALETTE)]
            for ring in item["outline"] or []:
                draw.line([tuple(p) for p in ring], fill=color, width=3)
            y = IMAGE_SIZE[1] - 26 * (len(scene_text[camera]["items"]) - k)
            mark = "" if item["grounded"] else "  [text only]"
            draw.rectangle((0, y - 2, IMAGE_SIZE[0], y + 22), fill="black")
            draw.text((8, y), f"{k + 1}. {item['text']}{mark}", font=font, fill=color)
        draw.rectangle((0, 0, 240, 26), fill="black")
        draw.text((8, 3), f"{camera}  {record['navigation_text']}", font=font, fill="white")
        tiles.append(image)
    sheet = Image.new("RGB", (IMAGE_SIZE[0] * 2, IMAGE_SIZE[1] * 2))
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % 2) * IMAGE_SIZE[0], (i // 2) * IMAGE_SIZE[1]))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=90)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--attributes", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--render", type=int, default=0, help="audit sheets for the first N scenes")
    a = p.parse_args()
    manifest = read_json(a.prepared / "manifest.json")
    for name in ("scenes", "masks", "audit"):
        (a.output / name).mkdir(parents=True, exist_ok=True)
    counts, words = Counter(), []
    for n, record in enumerate(manifest["records"]):
        token = record["token"]
        plan = read_json(a.plan / "scenes" / f"{token}.json")
        if plan["input_hash"] != fingerprint(record):
            raise ValueError(f"{token}: plan from other inputs")
        described = read_json(a.attributes / "scenes" / f"{token}.json")
        if described["plan_hash"] != fingerprint(plan["items"]):
            raise ValueError(f"{token}: attributes were made for another plan")
        with np.load(a.plan / "masks" / f"{token}.npz", allow_pickle=False) as data:
            masks = data["item_mask"]
            assert data["item_id"].tolist() == [i["item_id"] for i in plan["items"]]
        rows = {item["item_id"]: item["mask_row"] for item in plan["items"]}
        scene_text = {}
        item_mask = np.zeros((len(CAMERAS), ip.MAX_ITEMS, NUM_PATCHES), np.float32)
        item_valid = np.zeros((len(CAMERAS), ip.MAX_ITEMS), bool)
        item_count = np.zeros(len(CAMERAS), np.int64)
        for ci, camera in enumerate(CAMERAS):
            items = [i for i in plan["items"] if i["camera"] == camera]
            kept, label, valid, dropped = compose_camera(items, masks, rows, described["items"])
            counts.update({f"dropped_{k}": v for k, v in dropped.items()})
            item_mask[ci], item_valid[ci], item_count[ci] = label, valid, len(kept)
            scene_text[camera] = {"text": kept[0]["text"] if kept else "",
                                  "categories": [kept[0]["category"]] if kept else [], "items": kept}
            for item in kept:
                counts[f"kept_{item['category']}"] += 1
                counts["kept_grounded"] += item["grounded"]
                words.append(len(item["text"].split()))
            counts["empty_cameras"] += not kept
        write_npz(a.output / "masks" / f"{token}.npz", item_mask=item_mask, item_valid=item_valid,
                  item_count=item_count, soft_mask=item_mask[:, 0], valid=item_valid[:, 0],
                  camera_order=np.asarray(CAMERAS), scene_token=np.asarray(token), grid_shape=np.asarray([48, 82]),
                  image_size=np.asarray(IMAGE_SIZE))
        write_json(a.output / "scenes" / f"{token}.json", {"schema": BUILD_SCHEMA, "policy": ip.POLICY_VERSION,
                   "token": token, "input_hash": fingerprint(record), "scene_text": scene_text})
        if n < a.render:
            render(record, scene_text, a.output / "audit" / f"{token}.jpg")
        print(f"instances {token}: " + " | ".join(f"{c}: " + "; ".join(i["text"] for i in scene_text[c]["items"])
                                                   for c in CAMERAS), flush=True)
    write_json(a.output / "summary.json", {"schema": BUILD_SCHEMA, "policy": ip.POLICY_VERSION,
               "scenes": len(manifest["records"]), "rendered": min(a.render, len(manifest["records"])),
               "words_per_item": {"mean": float(np.mean(words)) if words else 0.0,
                                  "max": int(max(words)) if words else 0}, **counts})


if __name__ == "__main__":
    main()
