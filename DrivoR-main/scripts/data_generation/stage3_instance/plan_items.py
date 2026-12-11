"""Stage-3 items per camera: planning-relevant GT road users and map elements, their image
regions, 48 x 82 patch labels, and the crops that Qwen-Drive will describe.

Road users: NAVSIM GT boxes (prepared/ground_truth.json) projected with geometry.project_box
(unchanged); each box goes to the camera where its projection is largest. Map elements:
context from extract_context.py, projected with instance_geometry. Selection and roles:
instance_policy. Outputs (per scene): plan/scenes/<token>.json, plan/masks/<token>.npz,
plan/crops/<token>/<item_id>.jpg.
"""
import argparse
from collections import Counter
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "stage2_focus")]
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from common import CAMERAS, IMAGE_SIZE, fingerprint, read_json, write_json, write_npz  # noqa: E402
from geometry import project_box  # noqa: E402
import focus_policy as fp  # noqa: E402  (coverage cap shared with stage 2)
import instance_geometry as ig  # noqa: E402
import instance_policy as ip  # noqa: E402

PLAN_SCHEMA = "stage3_plan_v1"
CROP_MARGIN = 0.15        # relative margin around the box
CROP_MIN = 48             # px in the original image


def project_all(gt, radius):
    """Every GT box within `radius`, projected into every camera (for occlusion and assignment)."""
    out = []
    for gi, (box, name) in enumerate(zip(gt["boxes"], gt["names"])):
        if np.hypot(box[0], box[1]) > radius:
            continue
        views = {}
        for ci, camera in enumerate(CAMERAS):
            projected = project_box(box, gt["cam_K"][ci], gt["lidar_to_camera"][ci])
            if projected is not None:
                b = projected["bbox"]                                   # clamped to the image
                pixels = np.asarray(projected["segments"], dtype=np.float64).reshape(-1, 2)
                full = np.prod(pixels.max(axis=0) - pixels.min(axis=0))  # whole projection, unclamped
                area = (b[2] - b[0]) * (b[3] - b[1])
                views[camera] = {"bbox": b, "area": area, "near_clipped": projected["near_clipped"],
                                 "visible_fraction": float(area / full) if full > 0 else 0.0}
        out.append({"gt_index": gi, "category": name, "box": box,
                    "distance": float(np.hypot(box[0], box[1])), "views": views})
    return out


def crossing_direction(box, velocity, gt, camera_index, near=0.1):
    """Image side a crossing road user comes from: project its box centre now and after
    CROSSING_HORIZON seconds (constant GT velocity) into its camera and compare x."""
    centre = np.asarray(box[:3], dtype=np.float64)
    later = centre + np.array([velocity[0], velocity[1], 0.0]) * ip.CROSSING_HORIZON
    points = ig.to_camera(np.stack([centre, later]), gt["lidar_to_camera"][camera_index])
    if (points[:, 2] < near).any():
        return None
    pixels = ig.project(points, gt["cam_K"][camera_index])
    return ip.crossing_side(pixels[0, 0], pixels[1, 0])


def agent_items(projected, context, centerline, ego_s, gt):
    items, rejected = [], Counter()
    for obj in projected:
        if obj["category"] not in ip.AGENT_CATEGORIES or obj["distance"] > ip.AGENT_RADIUS:
            continue
        velocity = context["velocities"][obj["gt_index"]]
        rel = ip.agent_relation(obj["box"], velocity, centerline, ego_s)
        role = ip.agent_role(obj["category"], rel)
        if role is None:
            continue
        if not obj["views"]:
            rejected["not_in_any_camera"] += 1
            continue
        camera = max(obj["views"], key=lambda c: obj["views"][c]["area"])
        bbox = obj["views"][camera]["bbox"]
        if obj["views"][camera]["visible_fraction"] < ip.MIN_AGENT_VISIBLE:
            rejected["mostly_outside_image"] += 1                 # edge sliver or box reaching behind the camera
            continue
        if bbox[2] - bbox[0] < ip.MIN_BOX_PX or bbox[3] - bbox[1] < ip.MIN_BOX_PX:
            rejected["too_small"] += 1
            continue
        nearer = [o["views"][camera]["bbox"] for o in projected
                  if o is not obj and camera in o["views"] and o["distance"] < obj["distance"] - 0.5]
        hidden = ig.occluded_fraction(bbox, nearer)
        if hidden > ip.MAX_OCCLUSION:
            rejected["occluded"] += 1
            continue
        crossing_from = crossing_direction(obj["box"], velocity, gt, CAMERAS.index(camera)) if role == "crossing" else None
        place = context["places"][obj["gt_index"]]
        items.append({"kind": "agent", "category": obj["category"], "gt_index": obj["gt_index"],
                      "camera": camera, "role": role, "relation": rel, "distance": obj["distance"], "place": place,
                      "bbox": [round(v, 2) for v in bbox], "occluded_fraction": round(hidden, 3),
                      "crossing_from": crossing_from})
    return items, rejected


def map_items(route, gt, ground_z, projected, rejected):
    """Lane lines / crosswalks / stop lines as image regions; the traffic light as text only.
    The image boxes of GT objects (cars standing on a crosswalk, the lead car over the lane
    lines) are cut out of a map region; regions less than half visible are not used."""
    items = []
    if route is None:
        return items

    def best_camera(ground, kind):
        best = None
        for ci, camera in enumerate(CAMERAS):
            region, full_area = ig.ground_region(ground, ground_z, gt["cam_K"][ci], gt["lidar_to_camera"][ci],
                                                 with_full_area=True)
            if region is None or region.area < ip.MIN_REGION_PX2:
                continue
            if kind != "lane_lines" and region.area < ip.MIN_MAP_VISIBLE * full_area:
                rejected[f"{kind}_mostly_outside_{camera}"] += 1  # e.g. a stop line right under the vehicle
                continue
            visible = ig.remove_boxes(region, [o["views"][camera]["bbox"] for o in projected if camera in o["views"]])
            if visible is None or visible.area < max(ip.MIN_REGION_PX2, ip.MIN_GROUND_VISIBLE * region.area):
                rejected[f"{kind}_hidden_{camera}"] += 1
                continue
            if best is None or visible.area > best[1].area:
                best = (camera, visible)
        return best

    lines = [lane[k] for lane in route["lanes"] if lane["end_s"] > 0 for k in ("left", "right")]
    ground = ig.lane_line_ground(lines)
    found = best_camera(ground, "lane_lines") if ground is not None and not ground.is_empty else None
    if found:
        items.append({"kind": "lane_lines", "category": "lane_lines", "camera": found[0], "role": "lane_lines",
                      "distance": ip.LANE_LINES_DISTANCE, "region": found[1], "map_ids": [lane["id"] for lane in route["lanes"]]})
    for kind in ("crosswalk", "stop_line"):
        for element in sorted(route[kind], key=lambda e: e["s"]):
            if not 0 < element["s"] <= ip.NEAR_AHEAD + 15:
                continue
            found = best_camera(ig.ground_polygon(element["polygon"]), kind)
            if found:
                items.append({"kind": kind, "category": kind, "camera": found[0], "role": kind,
                              "distance": float(element["s"]), "region": found[1], "map_ids": [element["id"]]})
                break                                          # the first one along the route
    light = route.get("traffic_light")
    if light is not None:
        items.append({"kind": "traffic_light", "category": "traffic_light", "camera": "cam_f0",
                      "role": "traffic_light_red" if light["is_red"] else "traffic_light",
                      "distance": float(max(light["start_s"], 0.0)), "is_red": bool(light["is_red"]),
                      "map_ids": [light["connector_id"]]})
    return items


def save_crop(image_path, bbox, destination):
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        sx, sy = image.width / IMAGE_SIZE[0], image.height / IMAGE_SIZE[1]
        x0, y0, x1, y1 = bbox[0] * sx, bbox[1] * sy, bbox[2] * sx, bbox[3] * sy
        w, h = max(x1 - x0, CROP_MIN), max(y1 - y0, CROP_MIN)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        w, h = w * (1 + 2 * CROP_MARGIN), h * (1 + 2 * CROP_MARGIN)
        box = (max(0, int(cx - w / 2)), max(0, int(cy - h / 2)),
               min(image.width, int(np.ceil(cx + w / 2))), min(image.height, int(np.ceil(cy + h / 2))))
        destination.parent.mkdir(parents=True, exist_ok=True)
        image.crop(box).save(destination, quality=95)
    return [int(v) for v in box]


def plan_scene(record, gt, context, output, radius):
    route = context["route"]
    centerline = np.asarray(route["centerline"], dtype=np.float64) if route else None
    ego_s, route_offset = 0.0, None
    if centerline is not None:
        s0, d0, _, _ = ip.polyline_frenet(centerline, [[0.0, 0.0]])
        ego_s, route_offset = float(s0[0]), float(d0[0])
        if abs(route_offset) > ip.MAX_ROUTE_OFFSET:            # PDM centerline not through the ego: unusable
            route, centerline = None, None
    ground_z, ground_source = ig.estimate_ground_z(gt["boxes"], gt["names"])
    projected = project_all(gt, radius)
    agents, rejected = agent_items(projected, context, centerline, ego_s, gt)
    items = ip.assign_lead(agents + map_items(route, gt, ground_z, projected, rejected))
    chosen = ip.select_per_camera(items, CAMERAS)
    token = record["token"]
    masks, planned = [], []
    for camera in CAMERAS:
        for k, item in enumerate(chosen[camera]):
            item_id = f"{camera}_{k}"
            entry = {key: value for key, value in item.items() if key != "region"}
            entry["item_id"] = item_id
            if item["kind"] == "agent":
                region = ig.box_region(item["bbox"])
                crop = output / "crops" / token / f"{item_id}.jpg"
                entry["crop"] = str(crop)
                entry["crop_box_original"] = save_crop(record["images"][camera], item["bbox"], crop)
            else:
                region = item.get("region")
            if region is not None:
                distribution, ok = ig.region_distribution(region)
                if ok and item["kind"] != "agent" and fp.coverage_exceeded(distribution):   # large near cars are valid
                    ok, entry["rejected"] = False, "coverage_exceeded"
                entry["outline"] = ig.region_outline(region)
            else:
                distribution, ok = np.zeros(48 * 82, np.float32), False      # text-only item
            entry["grounded"] = bool(ok)
            entry["mask_row"] = len(masks)
            masks.append(distribution if ok else np.zeros_like(distribution))
            planned.append(entry)
    write_npz(output / "masks" / f"{token}.npz", item_mask=np.asarray(masks, np.float32).reshape(-1, 48 * 82),
              item_id=np.asarray([e["item_id"] for e in planned], dtype="U16"), scene_token=np.asarray(token),
              grid_shape=np.asarray([48, 82]), camera_order=np.asarray(CAMERAS))
    scene = {"schema": PLAN_SCHEMA, "policy": ip.POLICY_VERSION, "token": token,
             "input_hash": fingerprint(record), "ground_z": ground_z, "ground_z_source": ground_source,
             "route_available": route is not None, "route_offset": route_offset,
             "items": planned, "rejected": dict(rejected)}
    write_json(output / "scenes" / f"{token}.json", scene)
    return scene


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--context", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--radius", type=float, default=60.0, help="GT boxes used for camera assignment and occlusion")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    manifest = read_json(a.prepared / "manifest.json")
    ground_truth = read_json(a.prepared / "ground_truth.json")
    assert manifest["camera_order"] == list(CAMERAS) and tuple(manifest["image_size"]) == tuple(IMAGE_SIZE)
    for name in ("scenes", "masks", "crops"):
        (a.output / name).mkdir(parents=True, exist_ok=a.resume)
    counts = Counter()
    for record in manifest["records"]:
        token = record["token"]
        path = a.output / "scenes" / f"{token}.json"
        if a.resume and path.is_file() and (a.output / "masks" / f"{token}.npz").is_file():
            scene = read_json(path)
            if scene.get("input_hash") != fingerprint(record) or scene.get("policy") != ip.POLICY_VERSION:
                raise ValueError(f"{path}: plan from other inputs/policy; use a new output directory")
            counts["reused"] += 1
        else:
            context = read_json(a.context / "scenes" / f"{token}.json")
            if context["input_hash"] != fingerprint(record):
                raise ValueError(f"{token}: context from other inputs")
            scene = plan_scene(record, ground_truth[token], context, a.output, a.radius)
            counts["written"] += 1
        for item in scene["items"]:
            counts[f"items_{item['kind'] if item['kind'] != 'agent' else item['category']}"] += 1
            counts["grounded_items"] += item["grounded"]
        counts["scenes_without_route"] += not scene["route_available"]
        print(f"plan {token}: " + "; ".join(f"{i['item_id']} {i['role']}" for i in scene["items"]), flush=True)
    write_json(a.output / "summary.json", {"schema": PLAN_SCHEMA, "policy": ip.POLICY_VERSION,
                                           "scenes": len(manifest["records"]), **counts})


if __name__ == "__main__":
    main()
