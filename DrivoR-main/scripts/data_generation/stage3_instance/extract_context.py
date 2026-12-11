"""Stage-3 per-scene context in the ego frame (current frame only), from official NAVSIM code.

  * frames      : SceneLoader frame dicts of the scenes in prepared/manifest.json (same scene
                  filter as prepare_navsim.py); ego pose / boxes / velocities through
                  Scene._build_ego_status / Scene._build_annotations;
  * route       : NAVSIM metric cache (MetricCacheLoader) -> PDM-Closed centerline (PDMPath or,
                  in caches of other navsim versions, its Shapely LineString) and its on-route
                  lane ids, i.e. the route PDM-Closed follows in the PDMS metric;
  * map         : nuPlan map via Scene._build_map_api; lane boundaries of the lanes on the
                  centerline, crosswalks and stop lines crossed by the route ahead;
  * traffic light: frame['traffic_lights'] (lane-connector id, is_red) of the first
                  lane connector of the route ahead;
  * ego frame   : DrivoRTargetBuilder._geometry_local_coords (the BEV-target transform).
The route and the traffic-light state are privileged (GT) information: they select and label
training items and the oracle (upper-bound) test text only.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from common import ROOT, fingerprint, read_json, write_json  # noqa: E402
from selection import scene_selection  # noqa: E402
import instance_policy as ip  # noqa: E402

sys.path[:0] = [str(ROOT), str(ROOT / "nuplan-devkit")]
import numpy as np  # noqa: E402
from shapely.geometry import LineString, Point  # noqa: E402
from shapely.ops import substring  # noqa: E402

CONTEXT_SCHEMA = "stage3_context_v1"
ROUTE_BEHIND, ROUTE_AHEAD, ROUTE_STEP = 20.0, 80.0, 1.0   # m, sampled centerline around the ego
ON_PATH_TOLERANCE = 0.5                                    # m, lane baseline vs centerline
MAP_AHEAD = 45.0                                           # m, crosswalks / stop lines
LIGHT_AHEAD = 60.0                                         # m, first route connector with a light


def local(geometry, origin):
    from navsim.agents.drivoR.drivor_features import DrivoRTargetBuilder
    return DrivoRTargetBuilder._geometry_local_coords(geometry, origin)


def coords(geometry):
    return np.asarray(geometry.coords, dtype=np.float64)[:, :2].round(3).tolist()


def route_context(metric_cache, map_api, ego_pose, traffic_lights):
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer
    # The cached centerline is a PDMPath in the navsim source, but caches written by other navsim
    # versions store the Shapely LineString itself: use the LineString in both cases.
    path = metric_cache.centerline
    path = path.linestring if hasattr(path, "linestring") else path
    if not isinstance(path, LineString) or path.length <= 0:
        return None
    ego_s = float(path.project(Point(ego_pose.x, ego_pose.y)))
    distances = np.arange(max(0.0, ego_s - ROUTE_BEHIND), min(path.length, ego_s + ROUTE_AHEAD) + 1e-6, ROUTE_STEP)
    if len(distances) < 2:
        return None
    centerline_global = LineString([path.interpolate(float(d)).coords[0][:2] for d in distances])
    centerline = coords(local(centerline_global, ego_pose))

    lanes, connectors = [], []
    for lane_id in getattr(metric_cache, "route_lane_ids", None) or []:
        obj = map_api.get_map_object(lane_id, SemanticMapLayer.LANE)
        layer = "lane"
        if obj is None:
            obj = map_api.get_map_object(lane_id, SemanticMapLayer.LANE_CONNECTOR)
            layer = "lane_connector"
        if obj is None:
            continue
        baseline = obj.baseline_path.linestring
        if baseline.distance(Point(ego_pose.x, ego_pose.y)) > ROUTE_AHEAD + 20:
            continue
        samples = [baseline.interpolate(f, normalized=True) for f in np.linspace(0, 1, 11)]
        if max(p.distance(path) for p in samples) > ON_PATH_TOLERANCE:
            continue                                                  # route lane, but not our lane
        start_s = float(path.project(Point(*baseline.coords[0][:2]))) - ego_s
        end_s = float(path.project(Point(*baseline.coords[-1][:2]))) - ego_s
        if end_s < -ROUTE_BEHIND or start_s > ROUTE_AHEAD:
            continue
        entry = {"id": str(lane_id), "layer": layer, "start_s": round(start_s, 2), "end_s": round(end_s, 2)}
        if layer == "lane":
            entry["left"] = coords(local(obj.left_boundary.linestring, ego_pose))
            entry["right"] = coords(local(obj.right_boundary.linestring, ego_pose))
            lanes.append(entry)
        else:
            connectors.append(entry)

    lights = {str(cid): bool(red) for cid, red in traffic_lights}
    light = None
    for conn in sorted(connectors, key=lambda c: c["start_s"]):
        if -2.0 <= conn["start_s"] <= LIGHT_AHEAD and conn["id"] in lights:
            light = {"connector_id": conn["id"], "is_red": lights[conn["id"]], "start_s": conn["start_s"]}
            break

    ahead = substring(path, ego_s, min(path.length, ego_s + MAP_AHEAD))
    corridor = ahead.buffer(3.0) if not ahead.is_empty else None
    ground = {"crosswalk": [], "stop_line": []}
    if corridor is not None:
        layers = {"crosswalk": SemanticMapLayer.CROSSWALK, "stop_line": SemanticMapLayer.STOP_LINE}
        found = map_api.get_proximal_map_objects(point=ego_pose.point, radius=MAP_AHEAD + 10, layers=list(layers.values()))
        for name, layer in layers.items():
            for obj in found[layer]:
                if not obj.polygon.intersects(corridor):
                    continue
                s = float(path.project(obj.polygon.centroid)) - ego_s
                ground[name].append({"id": str(obj.id), "s": round(s, 2),
                                     "polygon": coords(local(obj.polygon, ego_pose).exterior)})
    return {"ego_s_global": ego_s, "centerline": centerline, "lanes": lanes,
            "connectors": connectors, "traffic_light": light, **ground}


def agent_places(boxes, ego_pose, map_api):
    """Per GT box: is its centre on a lane / lane connector (the road) or on a crosswalk
    (nuPlan map is_in_layer, global frame)."""
    from nuplan.common.actor_state.state_representation import Point2D
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer
    cos, sin = np.cos(ego_pose.heading), np.sin(ego_pose.heading)
    places = []
    for box in np.asarray(boxes, dtype=np.float64).reshape(-1, 7):
        point = Point2D(ego_pose.x + cos * box[0] - sin * box[1], ego_pose.y + sin * box[0] + cos * box[1])
        on_road = map_api.is_in_layer(point, SemanticMapLayer.LANE) or \
            map_api.is_in_layer(point, SemanticMapLayer.LANE_CONNECTOR)
        places.append({"on_road": bool(on_road),
                       "on_crosswalk": bool(map_api.is_in_layer(point, SemanticMapLayer.CROSSWALK))})
    return places


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--metric-cache", type=Path, required=True, help="NAVSIM metric cache of this split")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    from nuplan.common.actor_state.state_representation import StateSE2
    from navsim.common.dataclasses import Scene, SceneFilter, SensorConfig
    from navsim.common.dataloader import MetricCacheLoader, SceneLoader

    manifest = read_json(a.prepared / "manifest.json")
    ground_truth = read_json(a.prepared / "ground_truth.json")
    config, _, _ = scene_selection(manifest["split"], manifest["subset"], manifest["seed"],
                                   manifest["rank"], manifest["world_size"])
    data_root = Path(manifest["data_root"])
    log_root = data_root / "navsim_logs" / manifest["data_split"]
    sensor_root = data_root / "sensor_blobs" / manifest["data_split"]
    (a.output / "scenes").mkdir(parents=True, exist_ok=a.resume)
    metric = MetricCacheLoader(a.metric_cache)
    by_log = defaultdict(list)
    for record in manifest["records"]:
        by_log[record["log_name"]].append(record)
    maps, stats = {}, defaultdict(int)
    for log, records in by_log.items():
        pending = [r for r in records if not (a.resume and (a.output / "scenes" / f"{r['token']}.json").is_file())]
        stats["reused"] += len(records) - len(pending)
        if not pending:
            continue
        loader = SceneLoader(log_root, sensor_root, SceneFilter(**dict(config, log_names=[log], max_scenes=None)),
                             SensorConfig.build_no_sensors())
        for record in pending:
            token = record["token"]
            current = loader.scene_frames_dicts[token][3]
            assert current["token"] == token
            ego = Scene._build_ego_status(current)
            ego_pose = StateSE2(*ego.ego_pose)
            ann = Scene._build_annotations(current)
            gt = ground_truth[token]
            # Scenes without any GT box are valid (empty arrays); compare as (N, 7) in both cases.
            if not np.allclose(np.asarray(ann.boxes, dtype=np.float64).reshape(-1, 7),
                               np.asarray(gt["boxes"], dtype=np.float64).reshape(-1, 7), atol=1e-5):
                raise ValueError(f"{token}: boxes differ from prepared/ground_truth.json")
            map_name = current["map_location"]
            if map_name not in maps:
                maps[map_name] = Scene._build_map_api(map_name)
            route, pose_check = None, None
            if token in metric.metric_cache_paths:
                cache = metric.get_from_token(token)
                rear = cache.ego_state.rear_axle
                pose_check = {"dxy": float(np.hypot(rear.x - ego_pose.x, rear.y - ego_pose.y)),
                              "dheading": float(abs(ip.wrap(rear.heading - ego_pose.heading)))}
                route = route_context(cache, maps[map_name], ego_pose, current["traffic_lights"])
                stats["route"] += route is not None
            else:
                stats["missing_metric_cache"] += 1
            velocities = np.asarray(ann.velocity_3d, dtype=np.float64).reshape(-1, 3)[:, :2].round(3).tolist()
            context = {"schema": CONTEXT_SCHEMA, "policy": ip.POLICY_VERSION, "token": token,
                       "input_hash": fingerprint(record), "map_name": map_name,
                       "ego_pose_global": [float(v) for v in ego.ego_pose], "pose_check": pose_check,
                       "ego_velocity": [float(v) for v in ego.ego_velocity], "velocities": velocities,
                       "places": agent_places(ann.boxes, ego_pose, maps[map_name]),
                       "route": route}
            write_json(a.output / "scenes" / f"{token}.json", context)
            stats["written"] += 1
            print(f"context {token}: route={'yes' if route else 'no'}"
                  f"{'' if not route else ', lanes %d, light %s, crosswalks %d, stop lines %d' % (len(route['lanes']), route['traffic_light'] is not None, len(route['crosswalk']), len(route['stop_line']))}",
                  flush=True)
    write_json(a.output / "summary.json", {"schema": CONTEXT_SCHEMA, "scenes": len(manifest["records"]), **stats,
                                           "metric_cache": str(a.metric_cache)})


if __name__ == "__main__":
    main()
