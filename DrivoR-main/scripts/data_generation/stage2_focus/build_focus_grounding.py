"""Stage-2 grounding labels: nearest-n GT boxes per mentioned class, coverage cap.

Reuses geometry.project_box / patch_distribution (0.1 m near-plane clipping,
exact union area per 14x14 patch) and build_grounding.pack_grounding_arrays
unchanged. Only the box-selection rule differs from stage 1:
  * supervised classes: vehicle, pedestrian, bicycle, traffic_cone (no barrier);
  * a class mentioned n times selects its n nearest projected GT boxes;
  * a view whose target covers more than 40% of patches gets valid=False.
Stream mode only; render audit images with the existing render_2d_boxes.py.
"""
import argparse
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from common import CAMERAS, IMAGE_SIZE, fingerprint, read_json, sha256, write_json, write_npz  # noqa: E402
from geometry import patch_distribution, project_box  # noqa: E402
from build_grounding import pack_grounding_arrays  # noqa: E402
import focus_policy as fp  # noqa: E402

LABEL_SCHEMA = "stage2_focus_v1"


def project_view(source, index, near, radius):
    objects = []
    for gi, (box, category) in enumerate(zip(source["boxes"], source["names"])):
        if category not in fp.SUPERVISED or np.linalg.norm(np.asarray(box)[:2]) > radius:
            continue
        projected = project_box(box, source["cam_K"][index], source["lidar_to_camera"][index], near)
        if projected is not None:
            projected.pop("segments", None)
            objects.append(dict(projected, category=category, gt_index=gi))
    return objects


def label_view(objects, gt_boxes, caption, max_coverage):
    """Return (distribution, valid, selected, rejected_reason)."""
    selected = fp.select_nearest(objects, gt_boxes, caption["categories"]) if caption["text"].strip() else []
    distribution, valid = patch_distribution([o["bbox"] for o in selected])
    if valid and fp.coverage_exceeded(distribution, max_coverage):
        return np.zeros_like(distribution), False, [], {"reason": "coverage_exceeded",
            "covered_patches": int(np.count_nonzero(distribution)),
            "rejected_gt_indices": [o["gt_index"] for o in selected]}
    return distribution, valid, selected, None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--captions", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--near", type=float, default=0.1)
    p.add_argument("--radius", type=float, default=50.0)
    p.add_argument("--max-coverage", type=float, default=fp.MAX_COVERAGE)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if a.near <= 0 or a.radius <= 0 or not 0 < a.max_coverage <= 1:
        p.error("near/radius must be positive and max-coverage in (0, 1]")
    for sub in ("masks", "scenes"):
        (a.output / sub).mkdir(parents=True, exist_ok=a.resume)
    manifest = read_json(a.prepared / "manifest.json")
    assert manifest["camera_order"] == list(CAMERAS)
    gt = read_json(a.prepared / "ground_truth.json")
    meta = read_json(a.captions / "metadata.json")
    if meta["manifest_sha256"] != sha256(a.prepared / "manifest.json"):
        raise ValueError("Captions were generated for a different input manifest")
    assert meta["text_policy"] == fp.POLICY_VERSION
    captions = read_json(a.captions / "scene_text.json")
    records = [r for r in manifest["records"] if r["token"] in captions]
    assert len(records) == len(captions), "Captions contain unknown scene tokens"
    geometry_hash = sha256(HERE.parent / "geometry.py")
    policy_hash = sha256(HERE / "focus_policy.py")
    index, valid_views, rejected_views, resumed = {}, 0, 0, 0
    for record in records:
        token = record["token"]
        source = gt[token]
        input_hash = fingerprint({"record": record, "gt": source, "caption": captions[token],
            "near": a.near, "radius": a.radius, "max_coverage": a.max_coverage,
            "geometry_sha256": geometry_hash, "policy_sha256": policy_hash, "label_schema": LABEL_SCHEMA})
        scene_path, mask_path = a.output / "scenes" / f"{token}.json", a.output / "masks" / f"{token}.npz"
        if a.resume and scene_path.is_file() and mask_path.is_file():
            old = read_json(scene_path)
            with np.load(mask_path, allow_pickle=False) as target:
                if old.get("input_hash") == input_hash and str(target["input_hash"]) == input_hash:
                    valid_views += int(target["valid"].sum())
                    rejected_views += sum(bool(v.get("rejected")) for v in old["cameras"].values())
                    index[token] = {"boxes": f"scenes/{token}.json", "mask": f"masks/{token}.npz"}
                    resumed += 1
                    continue
        cameras, distributions, flags = {}, [], []
        for ci, camera in enumerate(CAMERAS):
            objects = project_view(source, ci, a.near, a.radius)
            distribution, valid, selected, rejected = label_view(objects, source["boxes"], captions[token][camera],
                                                                 a.max_coverage)
            distributions.append(distribution)
            flags.append(valid)
            valid_views += int(valid)
            rejected_views += rejected is not None
            cameras[camera] = {"objects": objects, "selected_gt_indices": [o["gt_index"] for o in selected],
                               "valid": valid, "rejected": rejected}
        write_npz(mask_path, **pack_grounding_arrays(token, cameras, distributions, flags, input_hash))
        write_json(scene_path, {"token": token, "input_hash": input_hash, "image_size": IMAGE_SIZE,
            "coordinate_format": "xyxy", "label_schema": LABEL_SCHEMA, "cameras": cameras})
        index[token] = {"boxes": f"scenes/{token}.json", "mask": f"masks/{token}.npz"}
        print(f"Labelled {token}: valid={flags}", flush=True)
    write_json(a.output / "index.json", index)
    write_json(a.output / "summary.json", {"scenes": len(records), "views": 4 * len(records),
        "resumed_scenes": resumed, "valid_grounding_views": valid_views,
        "coverage_rejected_views": rejected_views, "label_schema": LABEL_SCHEMA,
        "selection": "nearest n projected GT boxes per supervised class mentioned n times",
        "supervised_categories": list(fp.SUPERVISED), "max_coverage": a.max_coverage,
        "near_plane_m": a.near, "radius_m": a.radius, "camera_order": CAMERAS, "grid_mask": False,
        "manifest_sha256": sha256(a.prepared / "manifest.json"),
        "gt_sha256": sha256(a.prepared / "ground_truth.json"),
        "caption_sha256": sha256(a.captions / "scene_text.json")})


if __name__ == "__main__":
    main()
