"""Stage-1 grounding-label fix: post-processing of the merged stage-1 output.

Recomputes the per-view patch targets of every scene in <bundle>/training_index.jsonl
with three changes relative to build_grounding.py (stage 1):
  1. nearest n : a class mentioned n times in a view's text selects that view's n nearest
                 projected GT boxes of the class (stage 1 used ALL boxes of the class);
  2. coverage  : a view whose target covers more than 40% of the 3936 patches gets
                 valid=False (no supervision);
  3. barrier   : not supervised (many NAVSIM barriers are unannotated).
The rule is the stage-2 one, imported unchanged from stage2_focus/build_focus_grounding.py
(project_view, label_view -> focus_policy.select_nearest / coverage_exceeded / SUPERVISED),
with the same geometry (geometry.project_box / patch_distribution) and NPZ schema
(build_grounding.pack_grounding_arrays). Texts are NOT changed.

Nothing under <bundle> is modified. Output:
  <output>/masks/<token>.npz   same schema as the stage-1 NPZ  -> GROUNDING_OVERRIDE=<output>/masks
  <output>/scenes/<token>.json selected / rejected boxes and per-view statistics
  <output>/summary.json        old vs new label statistics
  <output>/COMPLETE.json       written last, after every NPZ passed the checks
CPU only (drivorpython env: shapely, nuplan-devkit). Resumable with --resume.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
DATA_GEN = HERE.parent
sys.path[:0] = [str(DATA_GEN), str(DATA_GEN / "stage2_focus")]
from common import CAMERAS, IMAGE_SIZE, fingerprint, read_json, sha256, write_json, write_npz  # noqa: E402
from build_grounding import pack_grounding_arrays  # noqa: E402
from build_focus_grounding import label_view, project_view  # noqa: E402
import focus_policy as fp  # noqa: E402

LABEL_SCHEMA = "stage1_fix_v1"


def view_stats(caption, old_valid, old_boxes, new_valid, selected, rejected):
    mentions = Counter(caption["categories"]) if caption["text"].strip() else Counter()
    supervised_mentions = sum(n for c, n in mentions.items() if c in fp.SUPERVISED)
    if new_valid:
        reason = "valid"
    elif not caption["text"].strip():
        reason = "empty_text"
    elif rejected is not None:
        reason = rejected["reason"]                      # coverage_exceeded
    elif supervised_mentions == 0:
        reason = "only_unsupervised_classes"             # e.g. only barrier mentioned
    else:
        reason = "no_projected_box_of_mentioned_class"
    return {"old_valid": bool(old_valid), "new_valid": bool(new_valid), "reason": reason,
            "old_boxes": int(old_boxes), "new_boxes": len(selected),
            "mentions": int(sum(mentions.values())), "supervised_mentions": int(supervised_mentions),
            "barrier_mentions": int(mentions.get("barrier", 0))}


def check_npz(path, token, caption_by_camera, max_coverage):
    """Independent checks of a written label file."""
    with np.load(path, allow_pickle=False) as z:
        assert str(z["scene_token"]) == token and z["camera_order"].tolist() == list(CAMERAS)
        soft, valid = z["soft_mask"], z["valid"]
        assert soft.shape == (4, 3936) and valid.shape == (4,) and np.isfinite(soft).all()
        assert not set(z["box_category"].tolist()) - set(fp.SUPERVISED), "unsupervised class selected"
        for ci, camera in enumerate(CAMERAS):
            row = soft[ci]
            if valid[ci]:
                assert abs(float(row.sum()) - 1.0) < 1e-4 and (row >= 0).all()
                assert np.count_nonzero(row) <= max_coverage * row.size
            else:
                assert not row.any()
            picked = Counter(z["box_category"][z["box_camera_index"] == ci].tolist())
            mentioned = Counter(caption_by_camera[camera]["categories"])
            assert all(n <= mentioned[c] for c, n in picked.items()), "more boxes than mentions"


def process_task(task):
    shard, tokens, captions, args = task
    out = Path(args["output"])
    gt_all = read_json(Path(shard) / "prepared/ground_truth.json")
    gt = {t: gt_all[t] for t in tokens}
    del gt_all
    records = {r["token"]: r for r in read_json(Path(shard) / "prepared/manifest.json")["records"]}
    results = []
    for token in tokens:
        caption = captions[token]
        source = gt[token]
        input_hash = fingerprint({"record": records[token], "gt": source, "caption": caption,
            "near": args["near"], "radius": args["radius"], "max_coverage": args["max_coverage"],
            "geometry_sha256": args["geometry_sha256"], "policy_sha256": args["policy_sha256"],
            "label_schema": LABEL_SCHEMA})
        scene_path, mask_path = out / "scenes" / f"{token}.json", out / "masks" / f"{token}.npz"
        if args["resume"] and scene_path.is_file() and mask_path.is_file():
            old = read_json(scene_path)
            with np.load(mask_path, allow_pickle=False) as z:
                if old.get("input_hash") == input_hash and str(z["input_hash"]) == input_hash:
                    results.append({"token": token, "views": old["view_stats"], "resumed": True})
                    continue
        old_npz = Path(shard) / "grounding/masks" / f"{token}.npz"
        with np.load(old_npz, allow_pickle=False) as z:
            assert str(z["scene_token"]) == token
            old_valid = z["valid"].tolist()
            old_counts = Counter(z["box_camera_index"].tolist())
        cameras, distributions, flags, stats = {}, [], [], {}
        for ci, camera in enumerate(CAMERAS):
            objects = project_view(source, ci, args["near"], args["radius"])
            distribution, valid, selected, rejected = label_view(objects, source["boxes"], caption[camera],
                                                                 args["max_coverage"])
            distributions.append(distribution)
            flags.append(valid)
            cameras[camera] = {"objects": objects, "selected_gt_indices": [o["gt_index"] for o in selected],
                               "valid": valid, "rejected": rejected}
            stats[camera] = view_stats(caption[camera], old_valid[ci], old_counts.get(ci, 0), valid, selected, rejected)
        write_npz(mask_path, **pack_grounding_arrays(token, cameras, distributions, flags, input_hash))
        check_npz(mask_path, token, caption, args["max_coverage"])
        write_json(scene_path, {"token": token, "input_hash": input_hash, "image_size": IMAGE_SIZE,
            "coordinate_format": "xyxy", "label_schema": LABEL_SCHEMA, "source_npz": str(old_npz),
            "cameras": cameras, "view_stats": stats})
        results.append({"token": token, "views": stats, "resumed": False})
    return results


def summarise(results, args, started):
    per_cam = {c: Counter() for c in CAMERAS}
    boxes = {c: {"old": [], "new": [], "supervised_mentions": []} for c in CAMERAS}
    scenes_without_valid = 0
    for r in results:
        if not any(v["new_valid"] for v in r["views"].values()):
            scenes_without_valid += 1
        for c, v in r["views"].items():
            per_cam[c]["views"] += 1
            per_cam[c]["old_valid"] += v["old_valid"]
            per_cam[c]["new_valid"] += v["new_valid"]
            per_cam[c][f"reason_{v['reason']}"] += 1
            if v["old_valid"] and not v["new_valid"]:
                per_cam[c][f"lost_{v['reason']}"] += 1
            if v["new_valid"]:
                boxes[c]["new"].append(v["new_boxes"])
                boxes[c]["supervised_mentions"].append(v["supervised_mentions"])
            if v["old_valid"]:
                boxes[c]["old"].append(v["old_boxes"])
    mean = lambda xs: round(float(np.mean(xs)), 3) if xs else None  # noqa: E731
    cameras = {c: dict(per_cam[c], mean_boxes_old_valid_view=mean(boxes[c]["old"]),
                       mean_boxes_new_valid_view=mean(boxes[c]["new"]),
                       mean_supervised_mentions_new_valid_view=mean(boxes[c]["supervised_mentions"]))
               for c in CAMERAS}
    total = Counter()
    for c in CAMERAS:
        total.update({k: v for k, v in per_cam[c].items()})
    return {"label_schema": LABEL_SCHEMA, "scenes": len(results),
            "resumed_scenes": sum(r["resumed"] for r in results),
            "scenes_without_any_valid_view": scenes_without_valid, "views": dict(total), "per_camera": cameras,
            "selection": "nearest n projected GT boxes per supervised class mentioned n times",
            "supervised_categories": list(fp.SUPERVISED), "max_coverage": args["max_coverage"],
            "near_plane_m": args["near"], "radius_m": args["radius"], "camera_order": list(CAMERAS),
            "text_changed": False, "seconds": round(time.time() - started, 1)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bundle", type=Path, required=True, help="Merged stage-1 output (training_index.jsonl)")
    p.add_argument("--output", type=Path, required=True, help="New directory; the bundle is never modified")
    p.add_argument("--workers", type=int, default=8, help="Processes; each loads one shard ground_truth.json")
    p.add_argument("--near", type=float, default=0.1)
    p.add_argument("--radius", type=float, default=50.0)
    p.add_argument("--max-coverage", type=float, default=fp.MAX_COVERAGE)
    p.add_argument("--limit", type=int, default=0, help="Only the first N scenes (trial run)")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if a.near <= 0 or a.radius <= 0 or not 0 < a.max_coverage <= 1 or a.workers < 1:
        p.error("near/radius/workers must be positive and max-coverage in (0, 1]")
    bundle, out = a.bundle.resolve(), a.output.resolve()
    if out == bundle or bundle / "shards" in (out, *out.parents):
        p.error("Write to a new directory, not into the stage-1 bundle or its shards")
    if (out / "COMPLETE.json").exists() and not a.resume:
        p.error(f"{out} is already complete; use a new --output or --resume")
    for sub in ("masks", "scenes"):
        (out / sub).mkdir(parents=True, exist_ok=a.resume)

    rows = [json.loads(line) for line in (bundle / "training_index.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    if a.limit:
        rows = rows[:a.limit]
    texts = read_json(bundle / "scene_text.json")
    by_shard = defaultdict(list)
    for row in rows:
        assert row["camera_order"] == list(CAMERAS)
        by_shard[str(Path(row["grounding_npz"]).parents[2])].append(row["scene_token"])
    for shard in by_shard:
        # Same projection settings as the stage-1 labels being replaced.
        old = read_json(Path(shard) / "grounding/summary.json")
        if old["near_plane_m"] != a.near or old["radius_m"] != a.radius:
            raise ValueError(f"{shard}: stage-1 used near={old['near_plane_m']} radius={old['radius_m']}")
        if old["camera_order"] != list(CAMERAS):
            raise ValueError(f"{shard}: camera order {old['camera_order']}")

    common_args = {"output": str(out), "near": a.near, "radius": a.radius, "max_coverage": a.max_coverage,
                   "resume": a.resume, "geometry_sha256": sha256(DATA_GEN / "geometry.py"),
                   "policy_sha256": sha256(DATA_GEN / "stage2_focus/focus_policy.py")}
    chunks = max(1, math.ceil(2 * a.workers / len(by_shard)))
    tasks = []
    for shard, tokens in sorted(by_shard.items()):
        size = math.ceil(len(tokens) / chunks)
        for i in range(0, len(tokens), size):
            part = tokens[i:i + size]
            tasks.append((shard, part, {t: texts[t] for t in part}, common_args))
    print(f"{len(rows)} scenes in {len(by_shard)} shards -> {len(tasks)} tasks on {a.workers} workers", flush=True)

    started, results, done = time.time(), [], 0
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures = [pool.submit(process_task, t) for t in tasks]
        for future in as_completed(futures):
            part = future.result()
            results.extend(part)
            done += 1
            print(f"[{done}/{len(tasks)}] {len(results)}/{len(rows)} scenes, {time.time() - started:.0f}s", flush=True)
    assert len(results) == len(rows) == len({r["token"] for r in results})

    summary = summarise(results, common_args, started)
    summary.update(bundle=str(bundle), training_index_sha256=sha256(bundle / "training_index.jsonl"),
                   scene_text_sha256=sha256(bundle / "scene_text.json"), limit=a.limit or None)
    write_json(out / "summary.json", summary)
    write_json(out / "index.json", {r["token"]: f"masks/{r['token']}.npz" for r in results})
    write_json(out / "COMPLETE.json", {"label_schema": LABEL_SCHEMA, "scenes": len(results),
                                       "summary_sha256": sha256(out / "summary.json")})
    print(json.dumps({k: summary[k] for k in ("scenes", "scenes_without_any_valid_view", "views")}, indent=2))
    print(f"Done. Use GROUNDING_OVERRIDE={out / 'masks'}")


if __name__ == "__main__":
    main()
