"""Validate a stage-2 focus shard; adapted from stage2/validate.py.

Raw-frame/image/calibration checks are unchanged. Text checks replay the
deterministic focus cleaning with the recorded accepted repairs, and grounding
checks replay the nearest-n + coverage rule (full reprojection on sampled scenes).
"""
import argparse
from pathlib import Path
import pickle
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import RobertaTokenizer  # noqa: E402
from common import CAMERAS, IMAGE_SIZE, read_json, sha256, write_json  # noqa: E402
from navigation import navigation_text, qwen_navigation_text  # noqa: E402
import focus_policy as fp  # noqa: E402
from build_focus_grounding import LABEL_SCHEMA, label_view, project_view  # noqa: E402

REPLAY_KEYS = ("text", "categories", "objects", "context", "removed", "normalizations",
               "token_count", "status", "format_normalization", "item_count")


def assert_annotation_boxes_match(raw_boxes, saved_boxes):
    """JSON turns an empty (0, 7) array into []; restore only that lost shape."""
    raw, saved = np.asarray(raw_boxes), np.asarray(saved_boxes)
    if saved.shape == (0,) and raw.shape == (0, 7):
        saved = saved.reshape(0, 7)
    np.testing.assert_array_equal(raw, saved)


def check_view(entry, image, command, tokenizer):
    attempts = entry["attempts"]
    assert 1 <= len(attempts) <= 2
    for call in attempts:
        assert call["image"] == image and len(call["image_grid_thw"]) == 1
        assert f"Active navigation command: [{command}]" in call["question"]
    assert entry["navigation_command"] == command
    if entry["status"] == "generation_failed":
        assert attempts[-1]["error"] and not entry["text"] and not entry["repairs"]
        return
    replacements = fp.accepted_replacements(entry["repairs"])
    for repair in entry["repairs"]:
        assert 1 <= len(repair["attempts"]) <= 2
        for call in repair["attempts"]:
            assert call["image"] == image, "Repair must use the same current image"
        if repair["accepted"]:
            assert fp.check_repair(repair["attempts"][-1]["answer"], repair["category"], tokenizer) == repair["replacement"]
    cleaned = fp.clean_focus(attempts[-1]["answer"], tokenizer, replacements)
    for key in REPLAY_KEYS:
        assert entry[key] == cleaned[key], key
    assert cleaned["token_count"] <= fp.MAX_TOKENS and len(cleaned["objects"]) <= fp.MAX_ITEMS
    assert set(cleaned["categories"]) <= set(fp.CATEGORIES)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--captions", type=Path, required=True)
    p.add_argument("--grounding", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--roberta", type=Path, default=Path("/mnt/zhaozc_workspace/project/LQH/RoBERTa"))
    p.add_argument("--deep-scenes", type=int, default=0, help="0 reprojects every scene; otherwise evenly sample N")
    a = p.parse_args()
    if a.deep_scenes < 0:
        p.error("--deep-scenes must be nonnegative")
    manifest = read_json(a.prepared / "manifest.json")
    gt = read_json(a.prepared / "ground_truth.json")
    texts = read_json(a.captions / "scene_text.json")
    meta = read_json(a.captions / "metadata.json")
    assert meta["text_policy"] == fp.POLICY_VERSION and meta["phrase_repair"]["enabled"]
    assert not meta["loading_errors"] and not meta["planner_instantiated"]
    ground_meta = read_json(a.grounding / "summary.json")
    assert ground_meta["label_schema"] == LABEL_SCHEMA
    assert meta["manifest_sha256"] == ground_meta["manifest_sha256"] == sha256(a.prepared / "manifest.json")
    assert ground_meta["caption_sha256"] == sha256(a.captions / "scene_text.json")
    assert ground_meta["gt_sha256"] == sha256(a.prepared / "ground_truth.json")
    tokenizer = RobertaTokenizer.from_pretrained(a.roberta, local_files_only=True)
    records = {r["token"]: r for r in manifest["records"]}
    assert set(texts) == set(records), "Every scene must be retained"
    tokens = list(texts)
    deep = set(tokens if not a.deep_scenes else [tokens[i] for i in np.linspace(
        0, max(0, len(tokens) - 1), min(a.deep_scenes, len(tokens)), dtype=int)])
    data_split = manifest.get("data_split", "test" if manifest["split"] == "navtest" else "trainval")
    views = valid_views = max_tokens = 0
    last_log, frames_by_token = None, {}
    for token, record in records.items():
        log_path = Path(manifest["data_root"]) / "navsim_logs" / data_split / (record["log_name"] + ".pkl")
        if log_path != last_log:
            with log_path.open("rb") as f:
                frames_by_token = {frame["token"]: frame for frame in pickle.load(f)}
            last_log = log_path
        frame = frames_by_token[token]
        assert int(frame["timestamp"]) == record["timestamp"]
        np.testing.assert_array_equal(frame["driving_command"], record["driving_command"])
        assert navigation_text(record["driving_command"]) == record["navigation_text"]
        assert_annotation_boxes_match(frame["anns"]["gt_boxes"], gt[token]["boxes"])
        assert list(frame["anns"]["gt_names"]) == gt[token]["names"]
        np.testing.assert_allclose(frame["lidar2ego"], np.eye(4), atol=1e-8)
        for ci, camera in enumerate(CAMERAS):
            raw = frame["cams"][camera.upper()]
            path = (Path(manifest["data_root"]) / "sensor_blobs" / data_split / raw["data_path"]).resolve()
            assert str(path) == record["images"][camera] and sha256(path) == record["image_sha256"][camera]
            with Image.open(path) as image:
                width, height = image.size
            k = np.array(raw["cam_intrinsic"], dtype=float)
            k[0, [0, 2]] *= IMAGE_SIZE[0] / width
            k[1, [1, 2]] *= IMAGE_SIZE[1] / height
            np.testing.assert_allclose(k, gt[token]["cam_K"][ci])
            t = np.eye(4)
            t[:3, :3] = raw["sensor2lidar_rotation"]
            t[:3, 3] = raw["sensor2lidar_translation"]
            np.testing.assert_allclose(np.linalg.inv(t), gt[token]["lidar_to_camera"][ci])
        cache = read_json(a.captions / "scenes" / f"{token}.json")
        audit = cache["audit"]
        assert cache["rule_status"] == fp.scene_status(audit, CAMERAS)
        assert cache["scene_text"] == texts[token]
        command = qwen_navigation_text(record["driving_command"], meta["qwen_nav_commands"])
        scene = read_json(a.grounding / "scenes" / f"{token}.json")
        with np.load(a.grounding / "masks" / f"{token}.npz", allow_pickle=False) as target:
            assert target["camera_order"].tolist() == list(CAMERAS) and str(target["scene_token"]) == token
            assert str(target["input_hash"]) == scene["input_hash"]
            masks, valid = target["soft_mask"], target["valid"]
            assert masks.shape == (4, 3936) and valid.shape == (4,) and np.isfinite(masks).all()
            np.testing.assert_allclose(masks.sum(axis=1), valid.astype(float), atol=1e-6)
            valid_views += int(valid.sum())
            for ci, camera in enumerate(CAMERAS):
                entry = audit[camera]
                check_view(entry, record["images"][camera], command, tokenizer)
                assert texts[token][camera] == {k: entry[k] for k in ("text", "categories")}
                assert cache["scene_context"][camera] == entry["context"]
                max_tokens = max(max_tokens, entry["token_count"])
                source = scene["cameras"][camera]
                if token in deep:
                    objects = project_view(gt[token], ci, ground_meta["near_plane_m"], ground_meta["radius_m"])
                    assert [o["gt_index"] for o in objects] == [o["gt_index"] for o in source["objects"]]
                    for fresh, saved in zip(objects, source["objects"]):
                        np.testing.assert_allclose(fresh["bbox"], saved["bbox"], atol=1e-5)
                else:
                    objects = source["objects"]
                distribution, ok, selected, rejected = label_view(
                    objects, gt[token]["boxes"], texts[token][camera], ground_meta["max_coverage"])
                assert source["selected_gt_indices"] == [o["gt_index"] for o in selected]
                assert bool(valid[ci]) == source["valid"] == ok
                assert (source["rejected"] is None) == (rejected is None)
                if not entry["text"].strip():
                    assert not ok, "Empty camera must not receive grounding supervision"
                if token in deep:
                    np.testing.assert_allclose(distribution, masks[ci], atol=1e-6)
                views += 1
    write_json(a.output, {"status": "passed", "prepared_scenes": len(records), "caption_views": views,
        "valid_grounding_views": valid_views, "deep_reprojected_scenes": len(deep),
        "max_roberta_tokens": max_tokens, "camera_order": CAMERAS, "text_policy": fp.POLICY_VERSION,
        "label_schema": LABEL_SCHEMA,
        "checks": ["raw frame/images/GT and current command", "native intrinsics/inverse extrinsics",
                   "focus cleaning replay with accepted same-image repairs", "nearest-n + coverage selection replay",
                   "mask shapes/normalization", "sampled or full GT reprojection and mask reconstruction"],
        "visual_review": "numeric checks do not establish visual caption factuality"})
    print(f"PASS: {len(records)} scenes, {views} captions, {valid_views} valid targets, {len(deep)} deep checks", flush=True)


if __name__ == "__main__":
    main()
