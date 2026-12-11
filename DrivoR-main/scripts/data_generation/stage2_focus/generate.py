"""Stage-2 focus captions: one current image + current command per camera.

Adapted from stage2/generate.py (same reference loader, official encode path and
VQA decoding defaults). Differences: focus/context JSON, tolerant parsing and
category normalisation (focus_policy), one retry on JSON failure as in stage 1,
and stage-1 style same-image phrase repair instead of deleting road users.
"""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
sys.path[:0] = [str(HERE), str(SCRIPTS)]
from common import CAMERAS, CAMERA_NAMES, fingerprint, read_json, sha256, write_json  # noqa: E402
from caption_cache import load_scene_cache  # noqa: E402
from navigation import build_question, navigation_text, qwen_navigation_text  # noqa: E402
import focus_policy as fp  # noqa: E402

RETRY_SUFFIX = ("\nYour previous answer failed JSON/schema validation. Return exactly one JSON object "
                "{\"focus\": [{\"phrase\": \"...\", \"category\": \"...\"}], \"context\": \"...\"} using only these "
                "categories: " + ", ".join(fp.CATEGORIES) + ". No markdown fences or additional text.")


def failed_view(tokenizer, error):
    return {"text": "", "categories": [], "objects": [], "context": "", "removed": [], "normalizations": [],
            "token_count": len(tokenizer.encode("", add_special_tokens=True)), "status": "generation_failed",
            "format_normalization": "none", "item_count": 0, "error": error}


def process_view(image, question, camera_name, command, tokenizer, generate_answer, max_new_tokens):
    """generate_answer(image, question, budget) only ever sees this camera's current image."""
    attempts, cleaned = [], None
    for attempt in range(2):
        call = generate_answer(image, question + (RETRY_SUFFIX if attempt else ""), max_new_tokens * (attempt + 1))
        call["error"] = None
        try:
            if call["finish_reason"] != "eos":
                raise ValueError("generation_truncated")
            fp.clean_focus(call["answer"], tokenizer)  # schema check only
            cleaned = True
        except (ValueError, TypeError) as exc:
            call["error"] = str(exc)
        attempts.append(call)
        if cleaned:
            break
    if not cleaned:
        return dict(failed_view(tokenizer, attempts[-1]["error"]), attempts=attempts, repairs=[],
                    navigation_command=command)
    final, repairs = fp.repair_view(attempts[-1]["answer"], tokenizer,
                                    lambda q: generate_answer(image, q, 512), camera_name, command)
    return dict(final, error=None, attempts=attempts, repairs=repairs, navigation_command=command)


def process_scene(record, prompt, vocabulary, tokenizer, generate_answer, max_new_tokens):
    command = qwen_navigation_text(record["driving_command"], vocabulary)
    audit = {}
    for camera, name in zip(CAMERAS, CAMERA_NAMES):
        question = build_question(prompt, name, command)
        audit[camera] = process_view(record["images"][camera], question, name, command,
                                     tokenizer, generate_answer, max_new_tokens)
    # scene_text keeps the existing {text, categories} contract checked by caption_cache.load_scene_cache;
    # the optional context lines are stored next to it.
    texts = {c: {k: audit[c][k] for k in ("text", "categories")} for c in CAMERAS}
    return texts, {c: audit[c]["context"] for c in CAMERAS}, audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--prompt-file", type=Path, required=True)
    p.add_argument("--model", type=Path, default=Path("/mnt/zhaozc_workspace/project/LQH/Qwen-drive/checkpoint"))
    p.add_argument("--source", type=Path, default=Path("/mnt/zhaozc_workspace/project/LQH/Qwen-drive/Qwen-Drive-1.0-main/src"))
    p.add_argument("--reference-repo", type=Path, default=Path("/mnt/zhaozc_workspace/project/LQH/DrivoR-main-copy"))
    p.add_argument("--roberta", type=Path, default=Path("/mnt/zhaozc_workspace/project/LQH/RoBERTa"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--scenes", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    prompt = a.prompt_file.read_text(encoding="utf-8").strip()
    if "{camera_name}" not in prompt or "{navigation_command}" not in prompt:
        p.error("Focus prompt needs {camera_name} and {navigation_command}")
    manifest_path = a.prepared / "manifest.json"
    manifest = read_json(manifest_path)
    assert manifest["camera_order"] == list(CAMERAS)
    if not 0 <= a.scenes <= len(manifest["records"]) or a.max_new_tokens < 1:
        p.error("Invalid scene/token limit")
    records = manifest["records"][:a.scenes] if a.scenes else manifest["records"]
    for record in records:
        assert navigation_text(record["driving_command"]) == record["navigation_text"]
    a.output.mkdir(parents=True, exist_ok=a.resume)
    (a.output / "scenes").mkdir(exist_ok=True)
    # Same loader as stage2/generate.py: reference backend + official processor.
    sys.path.insert(0, str(a.reference_repo.resolve()))
    import torch
    import transformers
    from transformers import RobertaTokenizer
    from navsim.agents.qwen_text import backend
    assert Path(backend.__file__).resolve().is_relative_to(a.reference_repo.resolve())
    if a.device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("Device unavailable; use the documented PPU launcher")
        torch.cuda.set_device(torch.device(a.device))
    processor = backend.load_processor(a.model, source_path=a.source)
    package = backend.import_qwen_drive(a.source)
    from qwen_drive.modeling_qwen_drive import VQA_DECODE_DEFAULTS
    tokenizer = RobertaTokenizer.from_pretrained(a.roberta, local_files_only=True)
    meta = {"manifest_sha256": sha256(manifest_path), "camera_order": CAMERAS,
        "model": str(a.model.resolve()), "model_weight_bytes": (a.model / "model.safetensors").stat().st_size,
        "model_config_sha256": sha256(a.model / "config.json"),
        "model_weight_mtime_ns": (a.model / "model.safetensors").stat().st_mtime_ns,
        "source_hashes": backend.source_identity(a.source),
        "backend_source_hashes": {f.name: sha256(f) for f in Path(backend.__file__).parent.glob("*.py")},
        "pipeline_source_hashes": {str(f.relative_to(SCRIPTS)): sha256(f)
            for f in sorted([*SCRIPTS.glob("*.py"), *HERE.glob("*.py")])},
        "prompt": prompt, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "prompt_file": str(a.prompt_file.resolve()), "python": sys.executable,
        "torch": torch.__version__, "transformers": transformers.__version__, "dtype": "bfloat16",
        "attention": "eager", "current_image_pixels": processor.config.current_image_pixels,
        "device": a.device, "roberta_tokenizer": str(a.roberta), "max_text_tokens": fp.MAX_TOKENS,
        "scenes": len(records), "views": 4 * len(records), "batch_size": 1,
        "navigation_conditioned": True, "stage1": False, "stream_cache": True,
        "qwen_nav_commands": list(package.NAV_COMMANDS),
        "navigation_by_scene": {r["token"]: {"driving_command": r["driving_command"],
            "text": qwen_navigation_text(r["driving_command"], package.NAV_COMMANDS),
            "source": r["navigation_source"]} for r in records},
        "phrase_repair": {"enabled": True, "max_attempts_per_phrase": 2, "same_current_image": True,
                          "category_preserved": True, "reasons": sorted(fp.REPAIRABLE)},
        "text_policy": fp.POLICY_VERSION, "categories": list(fp.CATEGORIES),
        "supervised_categories": list(fp.SUPERVISED),
        "limits": {"items": fp.MAX_ITEMS, "words": fp.MAX_WORDS, "tokens": fp.MAX_TOKENS,
                   "context_words": fp.MAX_CONTEXT_WORDS},
        "model_calls_per_view": "1-2 plus repairs",
        "decoding": dict(VQA_DECODE_DEFAULTS, max_new_tokens=a.max_new_tokens),
        "loading_errors": {}, "planner_instantiated": False}
    version = fingerprint(meta)
    meta["cache_version"] = version
    if (a.output / "metadata.json").exists() and read_json(a.output / "metadata.json").get("cache_version") != version:
        raise ValueError("Caption policy/input version changed; use a new output directory")
    cached_scenes, pending = {}, []
    for record in records:
        for camera, path in record["images"].items():
            if sha256(path) != record["image_sha256"][camera]:
                raise ValueError(f"Source image changed: {path}")
        path = a.output / "scenes" / (record["token"] + ".json")
        cache = load_scene_cache(path, version, record) if a.resume else None
        if cache is None:
            pending.append(record)
        else:
            assert cache["rule_status"] == fp.scene_status(cache["audit"], CAMERAS)
            cached_scenes[record["token"]] = cache
    generator = backend.FrozenQwenTextGenerator(a.model, processor, a.device, "eager") if pending else None
    if generator:
        assert not generator.loading_report["loading_errors"]
    write_json(a.output / "metadata.json", meta)

    def generate_answer(image, question, budget):
        start = time.monotonic()
        inputs = processor.encode_batch([[image]], [question], system=None)
        assert inputs["image_grid_thw"].shape[0] == 1
        grid = inputs["image_grid_thw"].tolist()
        result = generator.generate(inputs, budget)[0]
        return {"answer": result["text"], "raw_text": result["raw_text"],
            "finish_reason": result["finish_reason"], "generated_tokens": result["generated_tokens"],
            "seconds": time.monotonic() - start, "question": question, "image": image, "image_grid_thw": grid}

    texts, contexts, reviews, statuses, removed, notes = {}, {}, [], Counter(), Counter(), Counter()
    empty_count = fallback_count = all_empty = repairs_tried = repairs_ok = 0
    for record in records:
        token = record["token"]
        cache = cached_scenes.get(token)
        if cache is None:
            text, context, audit = process_scene(record, prompt, package.NAV_COMMANDS, tokenizer,
                                                 generate_answer, a.max_new_tokens)
            cache = {"token": token, "cache_version": version, "input_hash": fingerprint(record),
                "rule_status": fp.scene_status(audit, CAMERAS), "scene_text": text,
                "scene_context": context, "audit": audit}
            write_json(a.output / "scenes" / (token + ".json"), cache)
        else:
            print(f"Reused scene {token}", flush=True)
        texts[token] = cache["scene_text"]
        contexts[token] = cache["scene_context"]
        audit = cache["audit"]
        empty_count += len(fp.empty_cameras(audit, CAMERAS))
        fallback_count += len(fp.fallback_cameras(audit, CAMERAS))
        all_empty += len(fp.empty_cameras(audit, CAMERAS)) == 4
        for camera in CAMERAS:
            view = audit[camera]
            statuses[view["status"]] += 1
            removed.update(r["reason"] for r in view["removed"])
            notes.update(n["reason"] for n in view["normalizations"])
            repairs_tried += len(view["repairs"])
            repairs_ok += sum(r["accepted"] for r in view["repairs"])
            if fp.view_needs_review(view):
                reviews.append({"token": token, "camera": camera, "status": view["status"],
                    "has_text": bool(view["text"]), "removed": view["removed"]})
            print(f'{token} {camera}: {view["status"]}, {view["token_count"]} tokens; {view["text"]}', flush=True)
    write_json(a.output / "scene_text.json", texts)
    write_json(a.output / "scene_context.json", contexts)
    write_json(a.output / "review_queue.json", {"tokens": sorted({v["token"] for v in reviews}),
        "views": reviews, "meaning": "Review only; every scene and camera is retained"})
    write_json(a.output / "summary.json", {"scenes": len(records), "views": 4 * len(records),
        "statuses": dict(statuses), "removed_reasons": dict(removed), "normalizations": dict(notes),
        "resumed_scenes": len(cached_scenes), "written_scenes": len(pending),
        "phrase_repairs_attempted": repairs_tried, "phrase_repairs_accepted": repairs_ok,
        "empty_text_views": empty_count, "empty_text_fallback_views": fallback_count,
        "all_texts_empty_scenes": all_empty, "review_views": len(reviews), "text_policy": fp.POLICY_VERSION})


if __name__ == "__main__":
    main()
