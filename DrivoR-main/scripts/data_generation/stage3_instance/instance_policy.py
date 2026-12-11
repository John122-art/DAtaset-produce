"""Stage-3 instance texts: which items matter for the ego's next seconds, how they relate to
the ego route, and the short template sentence of each item. numpy only (unit-testable).

Frames: NAVSIM ego frame (x forward, y left); boxes are (x, y, z, l, w, h, yaw) as in
Scene._build_annotations. The route centerline is the PDM-Closed centerline of the NAVSIM
metric cache, already transformed into the ego frame by extract_context.py.
"""
import json
import math
import re

import numpy as np

POLICY_VERSION = "stage3_instance_v1"

AGENT_CATEGORIES = ("vehicle", "pedestrian", "bicycle", "traffic_cone")
MAP_KINDS = ("lane_lines", "crosswalk", "stop_line")
TEXT_ONLY_KINDS = ("traffic_light",)            # NAVSIM has no 3D traffic-light heads: text only

MAX_ITEMS = 3            # items per camera kept in the dataset
PLAN_ITEMS = 5           # items per camera planned (spares for invisible / duplicate agents)
AGENT_RADIUS = 50.0      # m, GT boxes considered
LANE_HALF_WIDTH = 1.75   # m, |lateral offset| from the route centerline that counts as our lane
NEXT_LANE = 5.25         # m, |lateral offset| up to which a road user is in the adjacent lane
AHEAD = 50.0             # m, lead vehicle search range along the route
NEAR_AHEAD = 30.0        # m, range for road users / cones / crossing traffic
BEHIND = 20.0            # m, following vehicle range
MOVING_SPEED = 1.0       # m/s; slower agents are never labelled crossing / oncoming
BESIDE_LON = 10.0        # m, |longitudinal| range of vehicles close beside the ego ...
BESIDE_LAT = 7.5         # m, ... up to two lanes out
VRU_MOVING_SPEED = 0.5   # m/s
VRU_STANDING_LAT = 3.5   # m, standing pedestrians / cyclists count only this close to the route
NEARBY = 30.0            # m, other visible road users: lowest priority, fill free slots of a camera
MIN_BOX_PX = 12.0        # px (1148 x 672 image), minimum projected width and height
MIN_AGENT_VISIBLE = 0.5  # fraction of a road user's projected box inside the image (edge slivers / near-clipped out)
MIN_MAP_VISIBLE = 0.3    # same for crosswalks / stop lines (not for lane lines, whose near part is never visible)
MAX_OCCLUSION = 0.6      # fraction of a box covered by nearer GT boxes
MIN_REGION_PX2 = 150.0   # px^2, minimum visible area of a map region
MIN_GROUND_VISIBLE = 0.5 # map regions: fraction left after removing the GT boxes in front of them
MAX_ROUTE_OFFSET = 3.0   # m, ego distance from the route centerline above which the route is not used
IMAGE_WIDTH = 1148       # px, DrivoR image width (common.IMAGE_SIZE[0]); boxes are in this image
CROSSING_HORIZON = 1.0   # s, crossing direction = image motion of the box centre over this time
CROSSING_MIN_SHIFT_PX = 2.0

COLORS = ("white", "black", "gray", "silver", "red", "blue", "green", "yellow", "orange",
          "brown", "beige", "unknown")
COLOR_ALIASES = {"grey": "gray", "dark gray": "gray", "dark grey": "gray", "light gray": "silver",
                 "light grey": "silver", "tan": "beige", "gold": "beige", "purple": "unknown", "pink": "unknown"}
TYPES = ("car", "SUV", "van", "pickup truck", "truck", "bus", "motorcycle", "bicycle", "pedestrian",
         "traffic cone", "unknown")
TYPE_ALIASES = {"suv": "SUV", "sedan": "car", "pickup": "pickup truck", "cone": "traffic cone",
                "person": "pedestrian", "motorbike": "motorcycle", "minivan": "van"}
TYPES_FOR = {"vehicle": {"car", "SUV", "van", "pickup truck", "truck", "bus", "motorcycle"},
             "pedestrian": {"pedestrian"}, "bicycle": {"bicycle", "motorcycle"},
             "traffic_cone": {"traffic cone"}}
CATEGORY_WORD = {"vehicle": "vehicle", "pedestrian": "pedestrian", "bicycle": "cyclist",
                 "traffic_cone": "traffic cone"}

# Lower = more important for the ego's next seconds.
PRIORITY = {"lead": 0, "vru": 1, "crossing": 1, "traffic_light_red": 1, "following": 2,
            "adjacent": 2, "beside": 2, "oncoming": 2, "cone": 2, "traffic_light": 2, "stop_line": 2,
            "crosswalk": 2, "lane_lines": 2, "in_lane": 3, "nearby": 4}
LANE_LINES_DISTANCE = 10.0   # m, nominal distance used to order the lane lines among priority-2 items

MAP_TEXT = {"lane_lines": "the lane lines of our lane", "crosswalk": "the crosswalk in front of us",
            "stop_line": "the stop line in front of us"}


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def polyline_frenet(line, points):
    """Arc length s, signed lateral offset d (left > 0), path heading at s, and whether the
    projection falls strictly inside the polyline (not clamped to an end)."""
    line = np.asarray(line, dtype=np.float64)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if line.ndim != 2 or line.shape[0] < 2 or line.shape[1] != 2:
        raise ValueError("polyline needs >= 2 points of (x, y)")
    seg = line[1:] - line[:-1]
    length = np.linalg.norm(seg, axis=1)
    keep = length > 1e-9
    if not keep.any():
        raise ValueError("degenerate polyline")
    start, seg, length = line[:-1][keep], seg[keep], length[keep]
    cum = np.concatenate([[0.0], np.cumsum(length)])
    rel = pts[:, None, :] - start[None]
    t = np.clip((rel * seg[None]).sum(-1) / length[None] ** 2, 0.0, 1.0)
    proj = start[None] + t[..., None] * seg[None]
    dist = np.linalg.norm(pts[:, None, :] - proj, axis=-1)
    k = dist.argmin(axis=1)
    rows = np.arange(len(pts))
    tk = t[rows, k]
    tangent = seg[k] / length[k][:, None]
    offset = pts - proj[rows, k]
    cross = tangent[:, 0] * offset[:, 1] - tangent[:, 1] * offset[:, 0]
    d = np.where(cross >= 0, 1.0, -1.0) * dist[rows, k]
    s = cum[k] + tk * length[k]
    heading = np.arctan2(tangent[:, 1], tangent[:, 0])
    inside = ~(((k == 0) & (tk <= 0.0)) | ((k == len(length) - 1) & (tk >= 1.0)))
    return s, d, heading, inside


def lane_of(lateral):
    if abs(lateral) <= LANE_HALF_WIDTH:
        return "ours"
    if abs(lateral) <= NEXT_LANE:
        return "left" if lateral > 0 else "right"
    return "off_left" if lateral > 0 else "off_right"


def agent_relation(box, velocity, centerline, ego_s):
    """Route-relative relation of one GT box. Behind the ego, or beyond the centerline, the
    ego frame is used (straight-road assumption)."""
    x, y, yaw = float(box[0]), float(box[1]), float(box[6])
    frame = "ego"
    lon, lat, path_heading = x, y, 0.0
    if centerline is not None and x >= 0:
        s, d, heading, inside = polyline_frenet(centerline, [[x, y]])
        if inside[0]:
            lon, lat, path_heading, frame = float(s[0] - ego_s), float(d[0]), float(heading[0]), "route"
    relative = wrap(yaw - path_heading)
    speed = float(np.hypot(*velocity[:2])) if velocity is not None else 0.0
    motion = "same"
    if speed >= MOVING_SPEED:
        if abs(relative) > 3 * math.pi / 4:
            motion = "oncoming"
        elif abs(relative) > math.pi / 4:
            motion = "crossing"
    return {"lon": lon, "lat": lat, "lane": lane_of(lat), "motion": motion, "speed": speed,
            "relative_heading": relative, "distance": float(np.hypot(x, y)), "frame": frame}


def agent_role(category, rel):
    """Role of a road user for planning, or None when it does not matter (lead is chosen later
    among the 'in_lane' vehicles)."""
    lon, lat, lane, motion = rel["lon"], rel["lat"], rel["lane"], rel["motion"]
    if category == "vehicle":
        if motion == "crossing" and 0 < lon <= NEAR_AHEAD and abs(lat) <= 2 * NEXT_LANE:
            return "crossing"
        if lane == "ours" and motion != "oncoming":
            if 0 < lon <= AHEAD:
                return "in_lane"
            if -BEHIND <= lon < 0:
                return "following"
            return None
        if motion == "oncoming" and lane in ("ours", "left", "right") and 0 < lon <= NEAR_AHEAD:
            return "oncoming"
        if lane in ("left", "right") and -10.0 <= lon <= NEAR_AHEAD:
            return "adjacent"
        if abs(lon) <= BESIDE_LON and abs(lat) <= BESIDE_LAT:
            return "beside"                     # close to the ego, one more lane out (cut-in / door risk)
        return "nearby" if rel["distance"] <= NEARBY else None
    if category in ("pedestrian", "bicycle"):
        # Moving road users up to the adjacent lane; standing ones (e.g. on the sidewalk) only close to our lane.
        reach = NEXT_LANE if rel["speed"] >= VRU_MOVING_SPEED else VRU_STANDING_LAT
        if -5.0 <= lon <= NEAR_AHEAD and abs(lat) <= reach:
            return "vru"
        return "nearby" if rel["distance"] <= NEARBY else None
    if category == "traffic_cone":
        return "cone" if 0 < lon <= NEAR_AHEAD and abs(lat) <= LANE_HALF_WIDTH + 1.0 else None
    return None


def assign_lead(items):
    """The nearest 'in_lane' vehicle ahead becomes the lead vehicle (priority 0)."""
    in_lane = [it for it in items if it.get("role") == "in_lane"]
    if in_lane:
        min(in_lane, key=lambda it: it["relation"]["lon"])["role"] = "lead"
    for it in items:
        it["priority"] = PRIORITY[it["role"]]
    return items


def select_per_camera(items, cameras, limit=PLAN_ITEMS):
    """Most important first: (priority, distance); at most `limit` per camera."""
    out = {}
    for camera in cameras:
        mine = sorted((it for it in items if it["camera"] == camera),
                      key=lambda it: (it["priority"], it["distance"]))
        out[camera] = mine[:limit]
    return out


# ------------------------------------------------------------------ text
# Left / right / centre always refer to the IMAGE of the camera the item is assigned to
# (centre of the image = reference), never to the ego vehicle. The role words below carry
# the planning meaning (our lane, next lane, oncoming, crossing) without any left / right.
def image_position(bbox, width=IMAGE_WIDTH):
    """Horizontal thirds of the image, from the centre of the projected box."""
    centre = (bbox[0] + bbox[2]) / 2
    if centre < width / 3:
        return "on the left"
    if centre > 2 * width / 3:
        return "on the right"
    return "in the center"


def crossing_side(x_now, x_later, min_shift=CROSSING_MIN_SHIFT_PX):
    """Image side a crossing road user comes from: moving rightwards in the image = from the left."""
    shift = x_later - x_now
    if abs(shift) < min_shift:
        return None
    return "left" if shift > 0 else "right"


def relation_phrase(role, rel, crossing_from=None, category="vehicle", place=None):
    """place: {"on_road", "on_crosswalk"} of the box centre from the nuPlan map (extract_context.py)."""
    lon, lane = rel["lon"], rel["lane"]
    place = place or {}
    if role in ("lead", "in_lane"):
        return "in our lane"
    if role == "following":
        return "following us"
    if role == "crossing":
        return f"crossing from the {crossing_from}" if crossing_from else "crossing our path"
    if role == "oncoming":
        return "oncoming"
    if role == "adjacent":
        return "in the next lane"
    if role == "beside":
        return "beside us"
    if role in ("vru", "cone"):
        if lane == "ours":
            return "in our lane"
        return "on the crosswalk" if place.get("on_crosswalk") else "near our lane"
    if role == "nearby":
        if category in ("pedestrian", "bicycle"):          # people are not "in the next lane" (often sidewalk)
            if place.get("on_crosswalk"):
                return "on the crosswalk"
            if place.get("on_road"):
                return "on the road"
            return "near our lane" if abs(rel["lat"]) <= NEXT_LANE else "by the road"
        if lane == "ours":
            return "in our lane"
        if lane in ("left", "right"):
            return "in the next lane"
        return "in another lane" if place.get("on_road") else "by the road"
    raise ValueError(f"no relation phrase for role {role}")


def agent_noun(category, attributes):
    color = (attributes or {}).get("color", "unknown")
    kind = (attributes or {}).get("type", "unknown")
    if category == "vehicle":
        noun = kind if kind in TYPES_FOR["vehicle"] else "vehicle"
        return noun if color == "unknown" else f"{color} {noun}"
    if category in ("pedestrian", "bicycle"):
        noun = CATEGORY_WORD[category]
        return noun if color == "unknown" else f"{noun} in {color}"
    return CATEGORY_WORD[category]


def item_text(item, attributes=None):
    kind = item["kind"]
    if kind == "agent":
        return (f"the {agent_noun(item['category'], attributes)} {image_position(item['bbox'])}, "
                f"{relation_phrase(item['role'], item['relation'], item.get('crossing_from'), item['category'], item.get('place'))}")
    if kind in MAP_TEXT:
        return MAP_TEXT[kind]
    if kind == "traffic_light":
        return "the traffic light for our lane is red" if item["is_red"] else "the traffic light for our lane is not red"
    raise ValueError(f"unknown item kind {kind}")


def disambiguate(entries):
    """entries: list of dicts with 'text' and 'distance', in priority order, one camera.
    Equal texts become 'the nearer ...' / 'the farther ...'; a third copy is dropped."""
    groups = {}
    for e in entries:
        groups.setdefault(e["text"], []).append(e)
    dropped = []
    for text, group in groups.items():
        if len(group) < 2 or not text.startswith("the "):
            continue
        group = sorted(group, key=lambda e: e["distance"])
        group[0]["text"] = "the nearer " + text[4:]
        group[1]["text"] = "the farther " + text[4:]
        dropped += group[2:]
    ids = {id(e) for e in dropped}
    return [e for e in entries if id(e) not in ids], dropped


# ------------------------------------------------------------------ Qwen answers
def parse_attributes(answer):
    """{"visible": bool, "color": one of COLORS, "type": one of TYPES}; raises ValueError."""
    match = re.search(r"\{.*\}", answer, re.S)
    if not match:
        raise ValueError("no JSON object")
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc}") from exc
    if not isinstance(obj, dict) or not {"visible", "color", "type"} <= set(obj):
        raise ValueError("missing keys")
    visible = obj["visible"]
    if isinstance(visible, str) and visible.strip().lower() in ("true", "false", "yes", "no"):
        visible = visible.strip().lower() in ("true", "yes")
    if not isinstance(visible, bool):
        raise ValueError("visible must be true/false")
    color = str(obj["color"]).strip().lower()
    color = COLOR_ALIASES.get(color, color)
    if color not in COLORS:
        raise ValueError(f"color {color!r} not in vocabulary")
    raw_type = str(obj["type"]).strip()
    kind = TYPE_ALIASES.get(raw_type.lower(), raw_type)
    match_type = [t for t in TYPES if t.lower() == kind.lower()]
    if not match_type:
        raise ValueError(f"type {raw_type!r} not in vocabulary")
    return {"visible": visible, "color": color, "type": match_type[0]}


def compatible_type(category, kind):
    return kind in TYPES_FOR[category]
