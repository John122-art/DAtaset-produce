"""Stage-2 'focus' text policy: navigation-relevant, groundable phrases per camera.

Kept in its own directory on purpose: stage-1 and the previous stage-2 cache
versions hash every *.py in their own directories, so editing those files would
invalidate in-flight resumes. Everything here only imports existing helpers.

Pipeline per camera view:
  tolerant JSON parsing -> category alias normalisation -> head-noun check
  (exclusion / correction) -> reused stage-1 safety regexes -> duplicate /
  item / word / RoBERTa-token caps -> optional same-image phrase repair.
Grounding target selection (nearest-n per mentioned class, coverage cap) is also
defined here so generation, label building and validation share one rule.
"""
from collections import Counter
import json
from pathlib import Path
import re
import sys
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# Reuse the stage-1 rules verbatim rather than re-inventing them.
from text_processing import AMBIGUOUS_POSITION, FORBIDDEN, MOTION, STATIC_CROSSING  # noqa: E402

POLICY_VERSION = "stage2_focus_v2"
CATEGORIES = ("vehicle", "pedestrian", "bicycle", "traffic_cone", "barrier",
              "traffic_light", "traffic_sign", "crosswalk", "stop_line", "lane_boundary")
# Classes that NAVSIM GT boxes can supervise. Barrier stays in the text but is
# not supervised: many barriers are unannotated in NAVSIM.
SUPERVISED = ("vehicle", "pedestrian", "bicycle", "traffic_cone")
ROAD_USERS = {"vehicle", "pedestrian", "bicycle"}
MAX_ITEMS, MAX_WORDS, MAX_TOKENS, MAX_CONTEXT_WORDS = 5, 60, 128, 12
MAX_COVERAGE = 0.4
EXCLUDED = "excluded"
ROAD_AREA = "road_area"
# Object classes whose own label is trusted when the earliest noun is only a road-area word
# ("a grey convertible in the right lane", "a left turn lane sign").
OBJECT_CATEGORIES = {"vehicle", "pedestrian", "bicycle", "traffic_cone", "barrier", "traffic_light", "traffic_sign"}

# Category-field aliases (model writes "car", "zebra_crossing", "traffic signal", ...).
CATEGORY_ALIASES = {
    "vehicle": ("vehicles", "car", "cars", "truck", "bus", "van", "suv", "sedan", "pickup",
                "pickup_truck", "motor_vehicle", "automobile"),
    "pedestrian": ("pedestrians", "person", "people", "human", "worker"),
    "bicycle": ("bicycles", "bike", "cyclist", "bicyclist", "motorcycle", "motorbike", "scooter"),
    "traffic_cone": ("cone", "cones", "traffic_cones", "pylon"),
    "barrier": ("barriers", "bollard", "barricade", "jersey_barrier", "guardrail"),
    "traffic_light": ("traffic_lights", "traffic_signal", "signal", "stoplight", "stop_light"),
    "traffic_sign": ("traffic_signs", "sign", "road_sign", "street_sign", "stop_sign", "yield_sign"),
    "crosswalk": ("crosswalks", "zebra_crossing", "pedestrian_crossing", "crosswalk_marking"),
    "stop_line": ("stop_lines", "stop_bar", "limit_line"),
    "lane_boundary": ("lane_boundaries", "lane_line", "lane_marking", "lane_markings",
                      "road_marking", "road_markings", "curb", "kerb", "road_edge",
                      "arrow", "road_arrow", "turn_arrow", "chevron", "chevron_markings"),
}
_ALIAS = {c: c for c in CATEGORIES}
_ALIAS.update({alias: c for c, aliases in CATEGORY_ALIASES.items() for alias in aliases})

# Head nouns found in phrases. Longest term wins at the earliest position.
# "pedestrian crossing" is deliberately absent: it is ambiguous with
# "a pedestrian crossing the road" (a pedestrian + motion, handled by repair).
HEAD_TERMS = {
    "vehicle": ("car", "sedan", "suv", "truck", "pickup", "pickup truck", "van", "minivan", "bus",
                "trailer", "taxi", "jeep", "vehicle", "coupe", "hatchback", "wagon", "rv",
                "recreational vehicle", "ambulance", "fire truck", "police car", "tractor",
                "convertible", "limousine", "limo", "motorhome", "camper", "box truck"),
    "pedestrian": ("pedestrian", "person", "people", "man", "men", "woman", "women", "child",
                   "children", "kid", "worker", "construction worker", "jogger", "officer",
                   "police officer", "crossing guard"),
    "bicycle": ("bicycle", "bike", "cyclist", "bicyclist", "motorcycle", "motorbike",
                "motorcyclist", "scooter", "moped"),
    "traffic_cone": ("traffic cone", "cone", "pylon"),
    "barrier": ("barrier", "jersey barrier", "concrete barrier", "bollard", "barricade",
                "guardrail", "guard rail"),
    "traffic_light": ("traffic light", "traffic signal", "signal light", "stoplight", "stop light"),
    "traffic_sign": ("traffic sign", "sign", "stop sign", "yield sign", "speed limit sign",
                     "street sign", "road sign", "crosswalk sign", "pedestrian crossing sign",
                     "one way sign", "warning sign"),
    "crosswalk": ("crosswalk", "zebra crossing", "crosswalk markings", "zebra stripes"),
    "stop_line": ("stop line", "stop bar", "limit line"),
    "lane_boundary": ("lane line", "lane marking", "lane divider", "dashed line", "solid line",
                      "double yellow line", "yellow line", "white line", "center line", "curb",
                      "kerb", "road edge", "edge line", "median", "road marking", "arrow", "turn arrow",
                      "directional arrow", "chevron", "chevron markings", "hatched markings",
                      "hatched area", "painted island", "lane boundary", "lane boundary line",
                      "boundary line", "box junction", "box junction marking"),
    EXCLUDED: ("building", "wall", "fence", "billboard", "advertisement", "advert", "tree", "bush",
               "shrub", "hedge", "vegetation", "sky", "cloud", "parking lot", "parking garage",
               "parking structure", "hood", "dashboard", "side mirror", "street lamp",
               "streetlight", "street light", "lamp post", "lamppost", "utility pole", "power line",
               "bus stop", "bus shelter", "storefront", "sidewalk", "road surface"),
    # v2: the road/junction itself is not an object to ground (the pilot echoed the prompt and
    # labelled "a junction on the left" as lane_boundary/crosswalk). Only decisive when the
    # model's own category is not an object class.
    ROAD_AREA: ("junction", "road branch", "intersection", "road", "roadway", "street", "lane",
                "ramp", "driveway", "parking space"),
}
_TERM_CATEGORY = {term: c for c, terms in HEAD_TERMS.items() for term in terms}
_HEAD = re.compile(r"\b(" + "|".join(
    re.escape(t).replace(r"\ ", r"\s+") + r"(?:e?s)?"
    for t in sorted(_TERM_CATEGORY, key=len, reverse=True)) + r")\b", re.I)
SIGN_TEXT = re.compile(r"[\"“”]|\b(?:reads|reading|that\s+says|saying|labell?ed|"
                       r"with\s+(?:the\s+)?(?:text|words?))\b", re.I)
REPAIRABLE = {"unverified_motion", "future_or_advice", "ambiguous_ego_relative_position", "sign_text"}
# v2: motion verbs missing from the stage-1 MOTION regex (seen in the pilot).
EXTRA_MOTION = re.compile(r"\b(?:traveling|travelling|travels|heading|heads)\b", re.I)
# v2: deterministic local edit adapted from stage2/text_policy.STATIC_ACTION: drop an action
# word right before a static location ("walking on the sidewalk" -> "on the sidewalk").
# In the pilot the VLM repeated such phrases verbatim in 254 of 673 rewrites.
STATIC_ACTION = re.compile(
    r"\b(?:(?:is|are|was|were)\s+)?"
    r"(?:driving|moving|walking|running|stopped|parked|turning|crossing|ascending|descending|climbing|"
    r"traveling|travelling|heading|waiting)"
    r"\s+(?=(?:in|on|at|near|along|beside|by|under|next\s+to|behind|across|around|inside|outside|"
    r"toward|towards)\b)", re.I)


def normalize_category(raw):
    if not isinstance(raw, str):
        return None
    key = re.sub(r"[\s\-]+", "_", raw.strip().lower())
    return _ALIAS.get(key)


def head_category(phrase):
    """Category of the earliest (longest) lexicon term in the phrase, or None."""
    match = _HEAD.search(phrase)
    if not match:
        return None
    word = re.sub(r"\s+", " ", match.group(1).lower())
    for candidate in (word, word[:-2], word[:-1]):  # undo the optional plural suffix
        if candidate in _TERM_CATEGORY:
            return _TERM_CATEGORY[candidate]
    return None


def _reject_constant(value):
    raise ValueError(f"Non-finite JSON constant: {value}")


def parse_focus(answer):
    """Return (items, context, format_normalization). Raises ValueError on schema failure."""
    text = answer.strip()
    normalization = "none"
    fenced = re.fullmatch(r"```(?:json)?\s*(\{[\s\S]*\})\s*```", text, re.I)
    if fenced:
        text, normalization = fenced.group(1), "json_fence_removed"
    try:
        payload = json.loads(text, parse_constant=_reject_constant)
    except ValueError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise
        payload = json.loads(text[start:end + 1], parse_constant=_reject_constant)
        normalization = "json_extracted"
    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object")
    items = payload.get("focus", payload.get("objects"))
    if not isinstance(items, list):
        raise ValueError("Expected a 'focus' list")
    context = payload.get("context", "")
    context = context if isinstance(context, str) else ""
    parsed = []
    for item in items:
        if isinstance(item, str):
            parsed.append({"phrase": item, "category": None})
        elif isinstance(item, dict) and isinstance(item.get("phrase"), str):
            parsed.append({"phrase": item["phrase"], "category": item.get("category")})
        else:
            parsed.append({"phrase": None, "category": None})
    return parsed, context, normalization


def _non_english(phrase):
    return (not re.search(r"[A-Za-z]", phrase)
            or any(ch.isalpha() and "LATIN" not in unicodedata.name(ch, "") for ch in phrase))


def check_item(phrase, raw_category):
    """Return (phrase, category, reason, notes) for one phrase, ignoring caps/duplicates.

    `phrase` may differ from the input only by the deterministic static-action edit.
    """
    if not phrase:
        return phrase, None, "empty_phrase", []
    if _non_english(phrase):
        return phrase, None, "non_english_script", []
    alias = normalize_category(raw_category)
    head = head_category(phrase)
    notes = []
    if head == EXCLUDED or (head == ROAD_AREA and alias not in OBJECT_CATEGORIES):
        return phrase, alias, "excluded_content", []
    if head == ROAD_AREA:
        head = None
    if head is not None and head != alias:
        category = head
        notes.append({"reason": "category_from_phrase" if alias is None else "category_corrected",
                      "raw_category": raw_category, "category": category})
    elif alias is None:
        return phrase, None, "unknown_category", []
    else:
        category = alias
        if isinstance(raw_category, str) and raw_category.strip().lower() != alias:
            notes.append({"reason": "category_alias", "raw_category": raw_category, "category": category})
    if category in ROAD_USERS:
        edited = " ".join(STATIC_ACTION.sub("", phrase).split())
        if edited != phrase:
            notes.append({"reason": "remove_action_before_static_location", "original": phrase,
                          "replacement": edited})
            phrase = edited
    if FORBIDDEN.search(phrase):
        return phrase, category, "future_or_advice", notes
    if category in ROAD_USERS and (MOTION.search(STATIC_CROSSING.sub("crosswalk", phrase))
                                   or EXTRA_MOTION.search(phrase)):
        return phrase, category, "unverified_motion", notes
    if AMBIGUOUS_POSITION.search(phrase):
        return phrase, category, "ambiguous_ego_relative_position", notes
    if SIGN_TEXT.search(phrase):
        return phrase, category, "sign_text", notes
    return phrase, category, None, notes


def clean_context(context):
    context = " ".join(context.split())
    if not context:
        return "", None
    if (len(context.split()) > MAX_CONTEXT_WORDS or _non_english(context) or FORBIDDEN.search(context)
            or MOTION.search(STATIC_CROSSING.sub("crosswalk", context)) or AMBIGUOUS_POSITION.search(context)):
        return "", {"context": context, "reason": "context_rejected"}
    return context, None


def clean_focus(answer, tokenizer, replacements=None):
    """Deterministic cleaning; `replacements` maps item index -> accepted repaired phrase."""
    items, context, normalization = parse_focus(answer)
    replacements = {int(k): v for k, v in (replacements or {}).items()}
    kept, removed, notes, seen, words = [], [], [], set(), 0
    for index, item in enumerate(items):
        phrase = replacements.get(index, item["phrase"])
        phrase = " ".join(phrase.split()) if isinstance(phrase, str) else ""
        phrase, category, reason, item_notes = check_item(phrase, item["category"])
        if reason is None and phrase.casefold() in seen:
            reason = "duplicate"
        if reason is None and len(kept) >= MAX_ITEMS:
            reason = "item_cap"
        if reason is None and words + len(phrase.split()) > MAX_WORDS:
            reason = "word_budget"
        if reason is None:
            candidate = ", ".join([o["phrase"] for o in kept] + [phrase])
            if len(tokenizer.encode(candidate, add_special_tokens=True)) > MAX_TOKENS:
                reason = "token_budget"
        if reason:
            removed.append({"index": index, "phrase": phrase, "category": category,
                            "raw_category": item["category"], "reason": reason})
            continue
        notes.extend(dict(n, index=index) for n in item_notes)
        kept.append({"phrase": phrase, "category": category})
        seen.add(phrase.casefold())
        words += len(phrase.split())
    context, context_removed = clean_context(context)
    text = ", ".join(o["phrase"] for o in kept)
    status = "ok" if kept else ("filtered_empty" if items else "empty_scene")
    return {"text": text, "categories": [o["category"] for o in kept], "objects": kept,
            "context": context, "removed": removed + ([context_removed] if context_removed else []),
            "normalizations": notes, "token_count": len(tokenizer.encode(text, add_special_tokens=True)),
            "status": status, "format_normalization": normalization, "item_count": len(items)}


def repair_question(phrase, category, camera_name, navigation_command):
    """Adapted from caption_repair.repair_caption (stage 1), plus the sign-text rule."""
    return (
        f"You are looking at the {camera_name} camera image of a self-driving car.\n"
        f"Active navigation command: [{navigation_command}]. This is route intent, not evidence of objects or road geometry.\n"
        "An earlier draft description needs a factual rewrite:\n"
        + json.dumps({"phrase": phrase, "category": category}) + "\n"
        "Look at this same image again. Describe ONLY this object's visible appearance and its "
        "current position IN THE IMAGE, including a relationship to the curb, lane, or crosswalk "
        "only if clearly visible. The draft is not ground truth. Do not invent details. "
        "Keep this object's category unchanged and do not describe other objects or buildings. "
        "Use one short phrase, at most 20 English words. Do not describe movement, future events, "
        "intentions, or driving advice. Do not use driving, walking, crossing, moving, stopped, "
        "parked, ascending, descending, or climbing as actions. Do not quote or read text on signs. "
        "Use image-relative locations, including for the rear camera. State where the object appears "
        "using left, right, center, upper, lower, foreground, or background OF THE IMAGE. Never use "
        "ego, our car, ahead, directly in front, or directly behind. "
        "If this object cannot be identified reliably in the image, return {\"focus\": []}. "
        "Otherwise return JSON only with exactly one item:\n"
        + json.dumps({"focus": [{"phrase": "...", "category": category}]}))


def check_repair(answer, category, tokenizer):
    """Return the accepted phrase or raise ValueError; empty list means 'not identifiable'."""
    items, _, _ = parse_focus(answer)
    if not items:
        return None
    if len(items) != 1:
        raise ValueError("Rewrite must contain exactly one item")
    phrase = " ".join((items[0]["phrase"] or "").split())
    if len(phrase.split()) > 20:
        raise ValueError("Rewrite exceeds 20 words")
    probe = clean_focus(json.dumps({"focus": [{"phrase": phrase, "category": category}]}), tokenizer)
    if probe["removed"] or probe["categories"] != [category]:
        raise ValueError("Rewrite still unsafe or changed category")
    return phrase


def repair_view(answer, tokenizer, generate, camera_name, navigation_command, max_attempts=2):
    """Same-image rewrite of unsafe phrases (stage-1 approach) instead of deleting road users.

    generate(question) must call the VLM on the same current image and return
    {"answer", "finish_reason", ...}. Returns (final_cleaned, repairs).
    """
    first = clean_focus(answer, tokenizer)
    repairs, accepted = [], {}
    for entry in first["removed"]:
        if entry.get("reason") not in REPAIRABLE or entry.get("category") is None:
            continue
        record = {"index": entry["index"], "original": entry["phrase"], "category": entry["category"],
                  "reason": entry["reason"], "accepted": False, "replacement": None, "attempts": []}
        question = repair_question(entry["phrase"], entry["category"], camera_name, navigation_command)
        for attempt in range(max_attempts):
            extra = "" if attempt == 0 else (
                "\nYour previous rewrite failed validation: " + str(record["attempts"][-1]["error"])
                + "\nCorrect that failure and keep the exact original category.")
            result = dict(generate(question + extra))
            result["error"] = None
            try:
                if result["finish_reason"] != "eos":
                    raise ValueError("generation_truncated")
                phrase = check_repair(result["answer"], entry["category"], tokenizer)
                if phrase is None:
                    result["error"] = "object_not_reliably_identified"
                    record["attempts"].append(result)
                    break
                record.update(accepted=True, replacement=phrase)
                accepted[entry["index"]] = phrase
            except (ValueError, TypeError) as exc:
                result["error"] = str(exc)
            record["attempts"].append(result)
            if record["accepted"]:
                break
        repairs.append(record)
    final = clean_focus(answer, tokenizer, accepted)
    return final, repairs


def accepted_replacements(repairs):
    return {r["index"]: r["replacement"] for r in repairs if r["accepted"]}


# ---------------- grounding target rule (shared by labels and validation) ----------------
def gt_distance(box):
    return float((box[0] ** 2 + box[1] ** 2) ** 0.5)


def select_nearest(objects, gt_boxes, categories):
    """For each supervised class mentioned n times, keep the n nearest projected GT boxes."""
    counts = Counter(c for c in categories if c in SUPERVISED)
    selected = []
    for category in SUPERVISED:
        if not counts[category]:
            continue
        candidates = sorted((o for o in objects if o["category"] == category),
                            key=lambda o: (gt_distance(gt_boxes[o["gt_index"]]), o["gt_index"]))
        selected.extend(candidates[:counts[category]])
    return selected


def coverage_exceeded(distribution, max_fraction=MAX_COVERAGE):
    covered = sum(1 for v in distribution if v > 0)
    return covered > max_fraction * len(distribution)


# ---------------- scene status (never used to drop scenes) ----------------
def view_needs_review(view):
    return (view["status"] not in {"ok", "empty_scene"}
            or any(not r["accepted"] for r in view.get("repairs", []))
            or any(r.get("reason") not in {"duplicate", "item_cap", "word_budget", "token_budget"}
                   and r.get("index") not in {x["index"] for x in view.get("repairs", []) if x["accepted"]}
                   for r in view.get("removed", []) if "index" in r))


def scene_status(audit, cameras):
    if set(audit) != set(cameras):
        raise ValueError("Missing camera audit")
    return "needs_review" if any(view_needs_review(audit[c]) for c in cameras) else "passed"


def empty_cameras(audit, cameras):
    return [c for c in cameras if not audit[c]["text"].strip()]


def fallback_cameras(audit, cameras):
    return [c for c in empty_cameras(audit, cameras) if audit[c]["status"] != "empty_scene"]
