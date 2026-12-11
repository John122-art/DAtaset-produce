"""Image regions of stage-3 items on the 1148 x 672 DrivoR image and their 48 x 82 patch labels.

GT boxes use geometry.project_box unchanged. Map elements (lane lines, crosswalks, stop
lines) are ground polygons in the ego frame: lifted to the estimated ground height,
transformed with the same lidar_to_camera / cam_K as project_box (lidar2ego is identity,
checked by prepare_navsim.py), clipped at the camera near plane and projected.
region_distribution is geometry.patch_distribution for an arbitrary Shapely region
(same exact-area loop); patch_distribution(boxes) == region_distribution(union of boxes).
"""
from pathlib import Path
import sys

import numpy as np
from shapely.geometry import LineString, MultiPolygon, Polygon, box as rectangle
from shapely.ops import unary_union

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from common import IMAGE_SIZE, PATCH_SIZE  # noqa: E402

LANE_LINE_HALF_WIDTH = 0.15                       # m, painted line drawn 0.3 m wide on the ground
LANE_LINE_ROI = (0.5, -15.0, 40.0, 15.0)          # ego frame x0, y0, x1, y1 (m)
GROUND_ROI = (0.5, -25.0, 45.0, 25.0)


def image_rectangle():
    return rectangle(0, 0, IMAGE_SIZE[0], IMAGE_SIZE[1])


def to_camera(points, lidar_to_camera):
    transform = np.asarray(lidar_to_camera, dtype=np.float64)
    return np.asarray(points, dtype=np.float64) @ transform[:3, :3].T + transform[:3, 3]


def clip_polygon_near(points, near=0.1):
    """Sutherland-Hodgman against the camera plane z = near (keeps z >= near)."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 3:
        return pts[:0]
    out = []
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        a_in, b_in = a[2] >= near, b[2] >= near
        if a_in:
            out.append(a)
        if a_in != b_in:
            t = (near - a[2]) / (b[2] - a[2])
            p = a + t * (b - a)
            p[2] = near
            out.append(p)
    return np.asarray(out, dtype=np.float64).reshape(-1, 3)


def project(points_camera, intrinsics):
    pixels = np.asarray(points_camera) @ np.asarray(intrinsics, dtype=np.float64).T
    pixels = pixels[:, :2] / pixels[:, 2:3]
    if not np.isfinite(pixels).all():
        raise ValueError("Non-finite projection")
    return pixels


def _polygons(geometry):
    if geometry is None or geometry.is_empty:
        return []
    if isinstance(geometry, Polygon):
        return [geometry]
    if isinstance(geometry, MultiPolygon):
        return list(geometry.geoms)
    return [g for g in getattr(geometry, "geoms", []) if isinstance(g, Polygon)]


def ground_region(ground_geometry, ground_z, intrinsics, lidar_to_camera, near=0.1, with_full_area=False):
    """Ego-frame ground polygon(s) -> visible image region (Shapely) or None; with_full_area also returns
    the area of the whole projection (after the near-plane clip, before cutting to the image)."""
    parts, full_area = [], 0.0
    for polygon in _polygons(ground_geometry):
        xy = np.asarray(polygon.exterior.coords, dtype=np.float64)[:-1]
        if len(xy) < 3:
            continue
        lifted = np.column_stack([xy, np.full(len(xy), float(ground_z))])
        clipped = clip_polygon_near(to_camera(lifted, lidar_to_camera), near)
        if len(clipped) < 3:
            continue
        pixels = Polygon(project(clipped, intrinsics)).buffer(0)
        full_area += pixels.area
        visible = pixels.intersection(image_rectangle())
        if not visible.is_empty and visible.area > 0:
            parts.append(visible)
    region = unary_union(parts) if parts else None
    if region is not None and (region.is_empty or region.area <= 0):
        region = None
    return (region, full_area) if with_full_area else region


def lane_line_ground(lines):
    """Ego-frame lane boundary polylines -> 0.3 m wide ground strips inside LANE_LINE_ROI."""
    strips = [LineString(line).buffer(LANE_LINE_HALF_WIDTH, cap_style=2) for line in lines if len(line) >= 2]
    if not strips:
        return None
    return unary_union(strips).intersection(rectangle(*LANE_LINE_ROI))


def ground_polygon(points):
    """Ego-frame map polygon (crosswalk / stop line) restricted to the area ahead."""
    polygon = Polygon(points).buffer(0)
    return polygon.intersection(rectangle(*GROUND_ROI))


def box_region(bbox):
    return rectangle(*bbox).intersection(image_rectangle())


def region_distribution(region):
    """Exact area of `region` per 14 x 14 patch, normalised; same loop as patch_distribution."""
    width, height = IMAGE_SIZE
    result = np.zeros((height // PATCH_SIZE, width // PATCH_SIZE), dtype=np.float32)
    if region is None:
        return result.reshape(-1), False
    union = region.intersection(rectangle(0, 0, width, height))
    if union.is_empty or union.area <= 0:
        return result.reshape(-1), False
    x0, y0, x1, y1 = union.bounds
    for row in range(max(0, int(y0 // PATCH_SIZE)), min(result.shape[0], int(np.ceil(y1 / PATCH_SIZE)))):
        for col in range(max(0, int(x0 // PATCH_SIZE)), min(result.shape[1], int(np.ceil(x1 / PATCH_SIZE)))):
            cell = rectangle(col * PATCH_SIZE, row * PATCH_SIZE, (col + 1) * PATCH_SIZE, (row + 1) * PATCH_SIZE)
            result[row, col] = union.intersection(cell).area / PATCH_SIZE**2
    total = float(result.sum())
    if total == 0:
        return result.reshape(-1), False
    result /= total
    return result.reshape(-1), True


def remove_boxes(region, bboxes):
    """`region` minus the image boxes of GT objects (they stand on / in front of the ground)."""
    boxes = [box_region(b) for b in bboxes]
    boxes = [b for b in boxes if not b.is_empty]
    if not boxes:
        return region
    rest = region.difference(unary_union(boxes))
    return None if rest.is_empty or rest.area <= 0 else rest


def occluded_fraction(bbox, nearer_bboxes):
    """Fraction of `bbox` covered by the union of the boxes of nearer GT objects."""
    target = box_region(bbox)
    if target.is_empty or target.area <= 0:
        return 1.0
    others = [box_region(b) for b in nearer_bboxes]
    others = [o for o in others if not o.is_empty]
    if not others:
        return 0.0
    return float(unary_union(others).intersection(target).area / target.area)


def region_outline(region):
    """Exterior rings in pixels, for JSON audit files and rendering."""
    return [np.asarray(p.exterior.coords, dtype=np.float32).round(1).tolist() for p in _polygons(region)]


def estimate_ground_z(boxes, names, radius=30.0, default=0.0):
    """Median bottom height of nearby GT vehicles; NAVSIM boxes are (x, y, z, l, w, h, yaw)."""
    bottoms = [b[2] - b[5] / 2 for b, n in zip(boxes, names)
               if n == "vehicle" and np.hypot(b[0], b[1]) <= radius]
    if not bottoms:
        return float(default), "default"
    return float(np.median(bottoms)), f"median_of_{len(bottoms)}_vehicle_bottoms"
