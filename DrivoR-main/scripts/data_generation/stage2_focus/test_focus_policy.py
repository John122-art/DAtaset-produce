"""Unit tests for the stage-2 focus policy; no torch/transformers/shapely needed.

Run: python scripts/data_generation/stage2_focus/test_focus_policy.py
"""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from focus_policy import (CATEGORIES, MAX_ITEMS, check_item, clean_focus, coverage_exceeded,  # noqa: E402
                          head_category, normalize_category, parse_focus, repair_view, scene_status,
                          select_nearest)

CAMS = ("cam_f0", "cam_b0", "cam_l0", "cam_r0")


class WordTokenizer:
    """Stand-in for RoBERTa: one token per word plus two special tokens."""
    def encode(self, text, add_special_tokens=True):
        return [0] * (len(text.split()) + (2 if add_special_tokens else 0))


def answer(items, context=""):
    return json.dumps({"focus": [{"phrase": p, "category": c} for p, c in items], "context": context})


class Categories(unittest.TestCase):
    def test_aliases(self):
        self.assertEqual(normalize_category("Car"), "vehicle")
        self.assertEqual(normalize_category("zebra crossing"), "crosswalk")
        self.assertEqual(normalize_category("traffic-signal"), "traffic_light")
        self.assertEqual(normalize_category("road_marking"), "lane_boundary")
        self.assertIsNone(normalize_category("building"))
        self.assertIsNone(normalize_category(None))
        for c in CATEGORIES:
            self.assertEqual(normalize_category(c), c)

    def test_head_noun(self):
        self.assertEqual(head_category("a white pickup truck on the left"), "vehicle")
        self.assertEqual(head_category("two buses in the background"), "vehicle")
        self.assertEqual(head_category("a crosswalk sign on the right"), "traffic_sign")
        self.assertEqual(head_category("a pedestrian crossing sign"), "traffic_sign")
        self.assertEqual(head_category("white crosswalk lines across the lower image"), "crosswalk")
        self.assertEqual(head_category("a woman near the center"), "pedestrian")
        self.assertEqual(head_category("a red traffic light at the top"), "traffic_light")
        self.assertEqual(head_category("a grey building on the left"), "excluded")
        self.assertEqual(head_category("a pedestrian on the sidewalk"), "pedestrian")
        self.assertIsNone(head_category("a signal pole"))

    def test_correction_and_exclusion(self):
        def note(phrase, raw):
            return [n["reason"] for n in check_item(phrase, raw)[3]]
        self.assertEqual(check_item("a cyclist on the right", "pedestrian")[1:3], ("bicycle", None))
        self.assertEqual(note("a cyclist on the right", "pedestrian"), ["category_corrected"])
        self.assertEqual(note("a white SUV on the left", "other"), ["category_from_phrase"])
        self.assertEqual(note("a white SUV on the left", "car"), ["category_alias"])
        self.assertEqual(check_item("a billboard on the right", "traffic_sign")[2], "excluded_content")
        self.assertEqual(check_item("a crane structure in the background", "other")[2], "unknown_category")

    def test_v2_lexicon(self):
        self.assertEqual(head_category("a white directional arrow painted on the road surface"), "lane_boundary")
        self.assertEqual(head_category("yellow chevron markings on the road surface"), "lane_boundary")
        self.assertEqual(head_category("the visible junction or road branch toward the left"), "road_area")
        self.assertEqual(check_item("a junction on the left", "lane_boundary")[2], "excluded_content")
        self.assertEqual(check_item("the junction on the right side", "crosswalk")[2], "excluded_content")
        self.assertEqual(check_item("a grey convertible in the right lane", "vehicle")[1:3], ("vehicle", None))
        self.assertEqual(check_item("a left turn lane sign on the left", "traffic_sign")[1:3], ("traffic_sign", None))
        self.assertEqual(check_item("a yellow lane boundary line", "lane_boundary")[1:3], ("lane_boundary", None))
        self.assertEqual(check_item("an unknown thing in the right lane", "vehicle")[1:3], ("vehicle", None))
        self.assertEqual(head_category("a car in the left lane"), "vehicle")
        self.assertEqual(head_category("a white line separating lanes"), "lane_boundary")
        self.assertEqual(head_category("a street sign on the right"), "traffic_sign")
        self.assertEqual(head_category("orange cones along the road edge"), "traffic_cone")

    def test_v2_static_action_edit(self):
        phrase, category, reason, notes = check_item("a pedestrian walking on the sidewalk", "pedestrian")
        self.assertEqual((phrase, reason), ("a pedestrian on the sidewalk", None))
        self.assertEqual(notes[-1]["reason"], "remove_action_before_static_location")
        self.assertEqual(check_item("a dark SUV parked behind the silver van", "vehicle")[0],
                         "a dark SUV behind the silver van")
        self.assertEqual(check_item("the vehicles driving in the right lanes", "vehicle")[0],
                         "the vehicles in the right lanes")
        self.assertEqual(check_item("a silver sedan crossing the intersection", "vehicle")[2], "unverified_motion")
        self.assertEqual(check_item("distant vehicles traveling in the same direction", "vehicle")[0],
                         "distant vehicles in the same direction")
        self.assertEqual(check_item("a white truck traveling fast", "vehicle")[2], "unverified_motion")
        self.assertEqual(check_item("a pedestrian standing near the crosswalk", "pedestrian")[2], None)


class Cleaning(unittest.TestCase):
    tok = WordTokenizer()

    def test_rules(self):
        raw = answer([
            ("a white car near the center of the image", "car"),
            ("a pedestrian walking on the right", "pedestrian"),
            ("a stop sign reading STOP on the right", "sign"),
            ("a grey building in the background", "other"),
            ("a white car near the center of the image", "vehicle"),
            ("the car ahead in the center", "vehicle"),
            ("a cone that will fall", "traffic_cone"),
        ], "a signalized intersection")
        out = clean_focus(raw, self.tok)
        # v2: "walking on the right" is edited locally to "a pedestrian on the right".
        self.assertEqual(out["categories"], ["vehicle", "pedestrian"])
        self.assertEqual(out["objects"][1]["phrase"], "a pedestrian on the right")
        reasons = {r["reason"] for r in out["removed"]}
        self.assertEqual(reasons, {"sign_text", "excluded_content", "duplicate",
                                   "ambiguous_ego_relative_position", "future_or_advice"})
        self.assertEqual(out["context"], "a signalized intersection")
        self.assertEqual(out["status"], "ok")

    def test_caps_keep_order(self):
        items = [(f"a white car number {i} on the left", "vehicle") for i in range(8)]
        out = clean_focus(answer(items), self.tok)
        self.assertEqual(len(out["objects"]), MAX_ITEMS)
        self.assertTrue(out["objects"][0]["phrase"].endswith("0 on the left"))
        self.assertIn("item_cap", {r["reason"] for r in out["removed"]})

    def test_tolerant_parsing(self):
        fenced = "```json\n" + answer([("a bus on the left", "vehicle")]) + "\n```"
        self.assertEqual(clean_focus(fenced, self.tok)["format_normalization"], "json_fence_removed")
        prose = "Here you go: " + answer([("a bus on the left", "vehicle")]) + " done"
        self.assertEqual(clean_focus(prose, self.tok)["format_normalization"], "json_extracted")
        legacy = json.dumps({"objects": [{"phrase": "a bus on the left", "category": "vehicle"}]})
        self.assertEqual(clean_focus(legacy, self.tok)["categories"], ["vehicle"])
        self.assertEqual(parse_focus(json.dumps({"focus": ["a bus on the left"]}))[0][0]["category"], None)
        with self.assertRaises(ValueError):
            parse_focus("not json at all")
        self.assertEqual(clean_focus(answer([]), self.tok)["status"], "empty_scene")
        self.assertEqual(clean_focus(answer([("a tree", "other")]), self.tok)["status"], "filtered_empty")

    def test_context_rejected(self):
        out = clean_focus(answer([("a bus on the left", "vehicle")], "cars will turn left here"), self.tok)
        self.assertEqual(out["context"], "")
        self.assertIn("context_rejected", {r["reason"] for r in out["removed"]})


class Repair(unittest.TestCase):
    tok = WordTokenizer()

    def test_motion_phrase_is_rewritten_not_dropped(self):
        raw = answer([("a silver sedan crossing the intersection on the left", "vehicle"),
                      ("a red traffic light at the top", "traffic_light")])
        calls = []

        def generate(question):
            calls.append(question)
            return {"answer": json.dumps({"focus": [{"phrase": "a silver sedan in the intersection on the left",
                                                      "category": "vehicle"}]}), "finish_reason": "eos"}
        final, repairs = repair_view(raw, self.tok, generate, "front", "GO STRAIGHT")
        self.assertEqual(len(calls), 1)
        self.assertTrue(repairs[0]["accepted"])
        self.assertEqual(final["categories"], ["vehicle", "traffic_light"])
        self.assertEqual(final["objects"][0]["phrase"], "a silver sedan in the intersection on the left")
        audit = {c: dict(final, repairs=repairs) for c in CAMS}
        self.assertEqual(scene_status(audit, CAMS), "passed")

    def test_failed_repair_marks_review(self):
        raw = answer([("a pedestrian crossing the street", "pedestrian")])

        def generate(question):
            return {"answer": answer([("a pedestrian crossing the street", "pedestrian")]), "finish_reason": "eos"}
        final, repairs = repair_view(raw, self.tok, generate, "front", "TURN LEFT")
        self.assertFalse(repairs[0]["accepted"])
        self.assertEqual(len(repairs[0]["attempts"]), 2)
        self.assertEqual(final["status"], "filtered_empty")
        audit = {c: dict(final, repairs=repairs) for c in CAMS}
        self.assertEqual(scene_status(audit, CAMS), "needs_review")


class Grounding(unittest.TestCase):
    def test_nearest_n(self):
        boxes = [[30, 0, 0, 4, 2, 1.5, 0], [5, 1, 0, 4, 2, 1.5, 0], [12, -2, 0, 4, 2, 1.5, 0], [8, 0, 0, .5, .5, 1.8, 0]]
        objects = [{"gt_index": 0, "category": "vehicle"}, {"gt_index": 1, "category": "vehicle"},
                   {"gt_index": 2, "category": "vehicle"}, {"gt_index": 3, "category": "pedestrian"}]
        chosen = select_nearest(objects, boxes, ["vehicle", "vehicle", "barrier", "traffic_light"])
        self.assertEqual([o["gt_index"] for o in chosen], [1, 2])
        self.assertEqual(select_nearest(objects, boxes, ["barrier"]), [])

    def test_coverage(self):
        self.assertFalse(coverage_exceeded([1] * 40 + [0] * 60))
        self.assertTrue(coverage_exceeded([1] * 41 + [0] * 59))


class Scene(unittest.TestCase):
    def test_process_scene_retry_repair_and_failure(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from generate import process_scene
        record = {"images": {c: f"{c}.jpg" for c in CAMS}, "driving_command": [1, 0, 0, 0]}
        replies = {"cam_f0": ["not json", answer([("a white car crossing the junction on the left", "car")],
                                                 "a signalized intersection")],
                   "cam_b0": [answer([("a black SUV in the center of the image", "vehicle")])],
                   "cam_l0": [answer([])],
                   "cam_r0": ["broken", "still broken"]}

        def generate_answer(image, question, budget):
            camera = image[:-4]
            if "factual rewrite" in question:
                text = answer([("a white car in the junction on the left", "vehicle")])
            else:
                text = replies[camera].pop(0)
            return {"answer": text, "finish_reason": "eos", "image": image, "question": question,
                    "image_grid_thw": [[1, 44, 80]]}
        texts, contexts, audit = process_scene(record, "cam {camera_name} nav [{navigation_command}]",
                                               ("GO STRAIGHT", "TURN LEFT", "TURN RIGHT"), WordTokenizer(),
                                               generate_answer, 64)
        self.assertEqual(texts["cam_f0"], {"text": "a white car in the junction on the left", "categories": ["vehicle"]})
        self.assertEqual(len(audit["cam_f0"]["attempts"]), 2)
        self.assertTrue(audit["cam_f0"]["repairs"][0]["accepted"])
        self.assertEqual(contexts["cam_f0"], "a signalized intersection")
        self.assertEqual(audit["cam_l0"]["status"], "empty_scene")
        self.assertEqual(audit["cam_r0"]["status"], "generation_failed")
        self.assertEqual(texts["cam_r0"]["text"], "")
        self.assertEqual(audit["cam_f0"]["navigation_command"], "TURN LEFT")
        self.assertEqual(scene_status(audit, CAMS), "needs_review")


if __name__ == "__main__":
    unittest.main(verbosity=1)
