"""Unit tests of the stage-3 policy (numpy only) and, when Shapely / nuplan-devkit are available,
of the image-region geometry.   python scripts/data_generation/stage3_instance/test_instance_policy.py"""
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import instance_policy as ip  # noqa: E402

STRAIGHT = np.column_stack([np.arange(-20.0, 81.0), np.zeros(101)])


def box(x, y, yaw=0.0):
    return [x, y, 0.8, 4.5, 1.9, 1.6, yaw]


class PolicyTest(unittest.TestCase):
    def test_frenet_straight_and_curve(self):
        s, d, h, inside = ip.polyline_frenet(STRAIGHT, [[10.0, 2.0], [5.0, -3.0], [100.0, 0.0]])
        np.testing.assert_allclose(s[:2], [30.0, 25.0])
        np.testing.assert_allclose(d[:2], [2.0, -3.0])
        np.testing.assert_allclose(h[:2], [0.0, 0.0])
        self.assertEqual(inside.tolist(), [True, True, False])
        theta = np.linspace(0, math.pi / 2, 200)                       # left turn, radius 20 m
        arc = np.column_stack([20 * np.sin(theta), 20 - 20 * np.cos(theta)])
        s, d, h, inside = ip.polyline_frenet(arc, [[20 * np.sin(0.5) * 0.9, 20 - 20 * np.cos(0.5) * 0.9 + 2.0]])
        self.assertTrue(inside[0] and d[0] > 0)                        # inside of a left turn is left

    def test_relation_and_roles(self):
        ego_s = 20.0
        lead = ip.agent_relation(box(15, 0.5), [8, 0], STRAIGHT, ego_s)
        self.assertEqual((lead["lane"], lead["motion"], lead["frame"]), ("ours", "same", "route"))
        self.assertAlmostEqual(lead["lon"], 15.0)
        self.assertEqual(ip.agent_role("vehicle", lead), "in_lane")
        left = ip.agent_relation(box(12, 3.5), [8, 0], STRAIGHT, ego_s)
        self.assertEqual((left["lane"], ip.agent_role("vehicle", left)), ("left", "adjacent"))
        oncoming = ip.agent_relation(box(20, 3.0, math.pi), [-8, 0], STRAIGHT, ego_s)
        self.assertEqual((oncoming["motion"], ip.agent_role("vehicle", oncoming)), ("oncoming", "oncoming"))
        crossing = ip.agent_relation(box(18, -4.0, math.pi / 2), [0, 6], STRAIGHT, ego_s)
        self.assertEqual(ip.agent_role("vehicle", crossing), "crossing")
        parked_across = ip.agent_relation(box(18, -4.0, math.pi / 2), [0, 0], STRAIGHT, ego_s)
        self.assertEqual(parked_across["motion"], "same")                  # slow: never crossing
        behind = ip.agent_relation(box(-8, 0.3), [5, 0], STRAIGHT, ego_s)
        self.assertEqual((behind["frame"], ip.agent_role("vehicle", behind)), ("ego", "following"))
        far_side = ip.agent_relation(box(10, 12.0), [0, 0], STRAIGHT, ego_s)
        self.assertEqual(ip.agent_role("vehicle", far_side), "nearby")             # fills free slots only
        self.assertIsNone(ip.agent_role("vehicle", ip.agent_relation(box(30, 15.0), [0, 0], STRAIGHT, ego_s)))
        ped = ip.agent_relation(box(8, -3.0), [0, 0], STRAIGHT, ego_s)
        self.assertEqual(ip.agent_role("pedestrian", ped), "vru")
        self.assertEqual(ip.agent_role("pedestrian", ip.agent_relation(box(8, -9.0), [0, 0], STRAIGHT, ego_s)), "nearby")
        standing_sidewalk = ip.agent_relation(box(8, -4.5), [0, 0], STRAIGHT, ego_s)
        walking_sidewalk = ip.agent_relation(box(8, -4.5), [1.2, 0], STRAIGHT, ego_s)
        self.assertEqual(ip.agent_role("pedestrian", standing_sidewalk), "nearby")
        self.assertEqual(ip.agent_role("pedestrian", walking_sidewalk), "vru")
        beside = ip.agent_relation(box(2, -6.5), [0, 0], STRAIGHT, ego_s)        # two lanes out, next to us
        self.assertEqual((beside["lane"], ip.agent_role("vehicle", beside)), ("off_right", "beside"))
        self.assertEqual(ip.agent_role("vehicle", ip.agent_relation(box(20, -6.5), [0, 0], STRAIGHT, ego_s)), "nearby")

    def test_lead_priority_and_selection(self):
        rel = lambda lon: {"lon": lon}  # noqa: E731
        items = [{"role": "in_lane", "relation": rel(30), "camera": "cam_f0", "distance": 30},
                 {"role": "in_lane", "relation": rel(12), "camera": "cam_f0", "distance": 12},
                 {"role": "lane_lines", "camera": "cam_f0", "distance": ip.LANE_LINES_DISTANCE},
                 {"role": "adjacent", "relation": rel(20), "camera": "cam_f0", "distance": 20},
                 {"role": "vru", "relation": rel(9), "camera": "cam_f0", "distance": 9},
                 {"role": "following", "relation": rel(-6), "camera": "cam_b0", "distance": 6},
                 {"role": "nearby", "relation": rel(-3), "camera": "cam_b0", "distance": 3}]
        ip.assign_lead(items)
        self.assertEqual([it["role"] for it in items][:2], ["in_lane", "lead"])
        chosen = ip.select_per_camera(items, ("cam_f0", "cam_b0", "cam_l0", "cam_r0"), limit=3)
        self.assertEqual([it["role"] for it in chosen["cam_f0"]], ["lead", "vru", "lane_lines"])
        self.assertEqual([it["role"] for it in chosen["cam_b0"]], ["following", "nearby"])   # nearby only fills
        self.assertEqual(chosen["cam_l0"], [])
        wide = ip.select_per_camera(items, ("cam_f0",), limit=5)
        self.assertEqual([it["role"] for it in wide["cam_f0"]], ["lead", "vru", "lane_lines", "adjacent", "in_lane"])

    def test_texts(self):
        rel = {"lon": 15.0, "lat": 0.2, "lane": "ours"}
        centre, left, right = [520, 300, 640, 380], [100, 300, 200, 360], [900, 300, 1000, 360]
        item = {"kind": "agent", "category": "vehicle", "role": "lead", "relation": rel, "bbox": centre}
        self.assertEqual(ip.item_text(item, {"color": "white", "type": "SUV"}), "the white SUV in the center, in our lane")
        self.assertEqual(ip.item_text(item, {"color": "unknown", "type": "unknown"}), "the vehicle in the center, in our lane")
        self.assertEqual(ip.item_text(item, None), "the vehicle in the center, in our lane")
        adj = dict(item, role="adjacent", relation={"lon": 2.0, "lat": -3.4, "lane": "right"}, bbox=right)
        self.assertEqual(ip.item_text(adj, {"color": "red", "type": "car"}), "the red car on the right, in the next lane")
        cross = dict(item, role="crossing", bbox=left, crossing_from="left")
        self.assertEqual(ip.item_text(cross, {"color": "blue", "type": "car"}), "the blue car on the left, crossing from the left")
        self.assertEqual(ip.item_text(dict(cross, crossing_from=None), None), "the vehicle on the left, crossing our path")
        side_car = dict(item, role="beside", relation={"lon": 1.0, "lat": -6.0, "lane": "off_right"}, bbox=right)
        self.assertEqual(ip.item_text(side_car, {"color": "orange", "type": "SUV"}), "the orange SUV on the right, beside us")
        parked = dict(item, role="nearby", relation={"lon": 9.0, "lat": 8.0, "lane": "off_left"}, bbox=left)
        self.assertEqual(ip.item_text(parked, {"color": "white", "type": "car"}), "the white car on the left, by the road")
        walker = {"kind": "agent", "category": "pedestrian", "role": "nearby", "bbox": right,
                  "relation": {"lon": 6.0, "lat": -4.0, "lane": "right"}}
        self.assertEqual(ip.item_text(walker, {"color": "blue", "type": "pedestrian"}),
                         "the pedestrian in blue on the right, near our lane")
        far_walker = dict(walker, relation={"lon": 6.0, "lat": -8.0, "lane": "off_right"})
        self.assertEqual(ip.item_text(far_walker, None), "the pedestrian on the right, by the road")
        self.assertEqual(ip.item_text(dict(far_walker, place={"on_crosswalk": True, "on_road": True}), None),
                         "the pedestrian on the right, on the crosswalk")
        self.assertEqual(ip.item_text(dict(far_walker, place={"on_crosswalk": False, "on_road": True}), None),
                         "the pedestrian on the right, on the road")
        self.assertEqual(ip.item_text(dict(parked, place={"on_road": True, "on_crosswalk": False}), None),
                         "the vehicle on the left, in another lane")
        vru_cw = {"kind": "agent", "category": "pedestrian", "role": "vru", "bbox": centre,
                  "relation": {"lon": 9.0, "lat": 2.5, "lane": "left"}, "place": {"on_crosswalk": True}}
        self.assertEqual(ip.item_text(vru_cw, None), "the pedestrian in the center, on the crosswalk")
        back = dict(item, role="following", relation={"lon": -8.0, "lat": 0.1, "lane": "ours"})
        self.assertEqual(ip.item_text(back, {"color": "silver", "type": "car"}), "the silver car in the center, following us")
        ped = {"kind": "agent", "category": "pedestrian", "role": "vru", "bbox": left,
               "relation": {"lon": 8.0, "lat": 3.0, "lane": "left"}}
        self.assertEqual(ip.item_text(ped, {"color": "black", "type": "pedestrian"}),
                         "the pedestrian in black on the left, near our lane")
        self.assertEqual(ip.item_text({"kind": "traffic_light", "is_red": True}), "the traffic light for our lane is red")
        self.assertEqual(ip.item_text({"kind": "crosswalk"}), "the crosswalk in front of us")
        for t in ("the white pickup truck on the right, crossing from the left",
                  "the cyclist in yellow on the right, near our lane"):
            self.assertLessEqual(len(t.split()), 11)          # longest templates

    def test_image_position_and_crossing_side(self):
        self.assertEqual(ip.image_position([0, 0, 300, 10]), "on the left")          # centre 150 < 382.7
        self.assertEqual(ip.image_position([500, 0, 650, 10]), "in the center")
        self.assertEqual(ip.image_position([900, 0, 1100, 10]), "on the right")
        self.assertEqual(ip.crossing_side(400.0, 460.0), "left")                     # moves right: from the left
        self.assertEqual(ip.crossing_side(400.0, 350.0), "right")
        self.assertIsNone(ip.crossing_side(400.0, 401.0))

    def test_disambiguate(self):
        same = "the white car in the center, in our lane"
        entries = [{"text": same, "distance": 25.0}, {"text": same, "distance": 10.0},
                   {"text": same, "distance": 40.0}, {"text": "the crosswalk in front of us", "distance": 12.0}]
        kept, dropped = ip.disambiguate(entries)
        self.assertEqual([e["text"] for e in kept], ["the farther white car in the center, in our lane",
                                                    "the nearer white car in the center, in our lane",
                                                    "the crosswalk in front of us"])
        self.assertEqual(len(dropped), 1)

    def test_parse_attributes(self):
        ok = ip.parse_attributes('```json\n{"visible": true, "color": "Grey", "type": "suv"}\n```')
        self.assertEqual(ok, {"visible": True, "color": "gray", "type": "SUV"})
        self.assertFalse(ip.parse_attributes('{"visible": "false", "color": "red", "type": "car"}')["visible"])
        for bad in ('{"visible": true, "color": "magenta", "type": "car"}', '{"color": "red", "type": "car"}',
                    'no json', '{"visible": 1, "color": "red", "type": "car"}', '{"visible": true, "color": "red", "type": "tram"}'):
            with self.assertRaises(ValueError):
                ip.parse_attributes(bad)
        self.assertTrue(ip.compatible_type("vehicle", "SUV") and not ip.compatible_type("vehicle", "pedestrian"))


class GeometryTest(unittest.TestCase):
    """Needs Shapely and nuplan-devkit (run in the DrivoR environment)."""

    @classmethod
    def setUpClass(cls):
        try:
            import instance_geometry  # noqa: F401
            from geometry import patch_distribution  # noqa: F401
        except ImportError as exc:
            raise unittest.SkipTest(f"geometry deps missing: {exc}")

    def test_region_distribution_matches_patch_distribution(self):
        import instance_geometry as ig
        from geometry import patch_distribution
        from shapely.ops import unary_union
        boxes = [[10.3, 20.7, 100.2, 90.9], [80.0, 50.0, 300.5, 200.25], [1100.0, 600.0, 1200.0, 700.0]]
        expected, ok1 = patch_distribution(boxes)
        got, ok2 = ig.region_distribution(unary_union([ig.box_region(b) for b in boxes]))
        self.assertTrue(ok1 and ok2)
        np.testing.assert_allclose(got, expected, atol=1e-6)

    def test_near_clip_and_ground_projection(self):
        import instance_geometry as ig
        tri = np.array([[0, 0, 5.0], [1, 0, -5.0], [0, 1, 5.0]])
        clipped = ig.clip_polygon_near(tri, 0.1)
        self.assertTrue((clipped[:, 2] >= 0.1 - 1e-9).all() and len(clipped) == 4)
        # forward-looking camera 1.5 m above the ground: x_cam = -y_ego, y_cam = -z_ego + 1.5, z_cam = x_ego
        T = np.eye(4)
        T[:3, :3] = [[0, -1, 0], [0, 0, -1], [1, 0, 0]]
        T[:3, 3] = [0, 1.5, 0]
        K = np.array([[600.0, 0, 574.0], [0, 600.0, 336.0], [0, 0, 1]])
        from shapely.geometry import box as rectangle
        region = ig.ground_region(rectangle(5, -1, 15, 1), 0.0, K, T)    # 2 m wide strip ahead, on the ground
        self.assertIsNotNone(region)
        x0, y0, x1, y1 = region.bounds
        self.assertGreater(y0, 336.0)                                    # below the horizon
        self.assertAlmostEqual((x0 + x1) / 2, 574.0, delta=1.0)          # centred
        self.assertIsNone(ig.ground_region(rectangle(-15, -1, -5, 1), 0.0, K, T))  # behind the camera
        region, full = ig.ground_region(rectangle(5, -1, 15, 1), 0.0, K, T, with_full_area=True)
        self.assertAlmostEqual(region.area, full, delta=1e-6)                   # wholly inside the image
        under, full = ig.ground_region(rectangle(0.2, -1, 6, 1), 0.0, K, T, with_full_area=True)
        self.assertLess(under.area, 0.3 * full)                                 # mostly under the camera
        lines = ig.lane_line_ground([[[0, 1.75], [40, 1.75]], [[0, -1.75], [40, -1.75]]])
        self.assertAlmostEqual(lines.area, 2 * 39.5 * 0.3, places=3)

    def test_occlusion(self):
        import instance_geometry as ig
        from shapely.geometry import box as rectangle
        rest = ig.remove_boxes(rectangle(0, 0, 100, 10), [[0, 0, 60, 10]])
        self.assertAlmostEqual(rest.area, 400.0)
        self.assertIsNone(ig.remove_boxes(rectangle(0, 0, 100, 10), [[0, 0, 100, 10]]))
        self.assertAlmostEqual(ig.occluded_fraction([0, 0, 10, 10], [[0, 0, 5, 10]]), 0.5)
        self.assertAlmostEqual(ig.occluded_fraction([0, 0, 10, 10], []), 0.0)
        z, src = ig.estimate_ground_z([[5, 0, 0.8, 4, 2, 1.6, 0], [50, 0, 3, 4, 2, 1.6, 0]], ["vehicle", "vehicle"])
        self.assertAlmostEqual(z, 0.0)
        self.assertEqual(src, "median_of_1_vehicle_bottoms")


if __name__ == "__main__":
    unittest.main(verbosity=2)
