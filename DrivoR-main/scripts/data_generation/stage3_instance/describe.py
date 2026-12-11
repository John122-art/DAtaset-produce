"""Stage-3 attributes: Qwen-Drive names the colour and type of each planned road user.

One call per road user, on its crop only (no drawn markers, so no colour bias). The model
loading, encoding and decoding are those of stage2_focus/generate.py (reference backend +
official processor, VQA_DECODE_DEFAULTS, batch 1, one current image, one retry on schema
failure). The answer is a closed-vocabulary JSON (instance_policy.parse_attributes).
Spatial relations are NOT asked: they come from GT geometry (plan_items.py).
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
import instance_policy as ip  # noqa: E402

RETRY_SUFFIX = ("\nYour previous answer failed JSON/schema validation. Return exactly one JSON object "
                "{\"visible\": true or false, \"color\": \"...\", \"type\": \"...\"} using only the listed "
                "words. No markdown fences or additional text.")
CAMERA_NAME = dict(zip(CAMERAS, CAMERA_NAMES))


def describe_item(item, prompt, generate_answer, max_new_tokens):
    question = (prompt.replace("{camera_name}", CAMERA_NAME[item["camera"]])
                .replace("{category_word}", ip.CATEGORY_WORD[item["category"]]))
    attempts = []
    for attempt in range(2):
        call = generate_answer(item["crop"], question + (RETRY_SUFFIX if attempt else ""), max_new_tokens)
        try:
            if call["finish_reason"] != "eos":
                raise ValueError("generation_truncated")
            attributes = ip.parse_attributes(call["answer"])
            call["error"] = None
            attempts.append(call)
            return {"status": "ok", "attributes": attributes,
                    "type_compatible": ip.compatible_type(item["category"], attributes["type"]),
                    "attempts": attempts}
        except ValueError as exc:
            call["error"] = str(exc)
            attempts.append(call)
    return {"status": "generation_failed", "attributes": None, "type_compatible": False, "attempts": attempts}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--prompt-file", type=Path, required=True)
    p.add_argument("--model", type=Path, default=Path("/mnt/zhaozc_workspace/project/LQH/Qwen-drive/checkpoint"))
    p.add_argument("--source", type=Path, default=Path("/mnt/zhaozc_workspace/project/LQH/Qwen-drive/Qwen-Drive-1.0-main/src"))
    p.add_argument("--reference-repo", type=Path, default=Path("/mnt/zhaozc_workspace/project/LQH/DrivoR-main-copy"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    prompt = a.prompt_file.read_text(encoding="utf-8").strip()
    if "{camera_name}" not in prompt or "{category_word}" not in prompt:
        p.error("Attribute prompt needs {camera_name} and {category_word}")
    manifest = read_json(a.prepared / "manifest.json")
    (a.output / "scenes").mkdir(parents=True, exist_ok=a.resume)
    # Same loader as stage2_focus/generate.py: reference backend + official processor.
    sys.path.insert(0, str(a.reference_repo.resolve()))
    import torch
    import transformers
    from navsim.agents.qwen_text import backend
    assert Path(backend.__file__).resolve().is_relative_to(a.reference_repo.resolve())
    if a.device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("Device unavailable; use the documented PPU launcher")
        torch.cuda.set_device(torch.device(a.device))
    processor = backend.load_processor(a.model, source_path=a.source)
    backend.import_qwen_drive(a.source)
    from qwen_drive.modeling_qwen_drive import VQA_DECODE_DEFAULTS
    meta = {"policy": ip.POLICY_VERSION, "model": str(a.model.resolve()),
            "model_weight_bytes": (a.model / "model.safetensors").stat().st_size,
            "model_config_sha256": sha256(a.model / "config.json"),
            "source_hashes": backend.source_identity(a.source),
            "backend_source_hashes": {f.name: sha256(f) for f in Path(backend.__file__).parent.glob("*.py")},
            "pipeline_source_hashes": {f.name: sha256(f) for f in sorted(HERE.glob("*.py"))},
            "prompt": prompt, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "torch": torch.__version__, "transformers": transformers.__version__, "dtype": "bfloat16",
            "attention": "eager", "current_image_pixels": processor.config.current_image_pixels,
            "decoding": dict(VQA_DECODE_DEFAULTS, max_new_tokens=a.max_new_tokens), "batch_size": 1,
            "colors": list(ip.COLORS), "types": list(ip.TYPES), "planner_instantiated": False}
    version = fingerprint(meta)
    meta["cache_version"] = version
    if (a.output / "metadata.json").exists() and read_json(a.output / "metadata.json").get("cache_version") != version:
        raise ValueError("Attribute model/prompt/policy changed; use a new output directory")

    pending, plans = [], {}
    for record in manifest["records"]:
        token = record["token"]
        plan = read_json(a.plan / "scenes" / f"{token}.json")
        if plan["input_hash"] != fingerprint(record):
            raise ValueError(f"{token}: plan from other inputs")
        plans[token] = plan
        cache = a.output / "scenes" / f"{token}.json"
        if a.resume and cache.is_file():
            old = read_json(cache)
            if old.get("cache_version") != version or old.get("plan_hash") != fingerprint(plan["items"]):
                raise ValueError(f"{cache}: attribute cache from another version/plan; use a new output directory")
            continue
        pending.append(token)
    generator = backend.FrozenQwenTextGenerator(a.model, processor, a.device, "eager") if pending else None
    if generator:
        assert not generator.loading_report["loading_errors"]
    write_json(a.output / "metadata.json", meta)

    def generate_answer(image, question, budget):
        start = time.monotonic()
        inputs = processor.encode_batch([[image]], [question], system=None)
        assert inputs["image_grid_thw"].shape[0] == 1
        result = generator.generate(inputs, budget)[0]
        return {"answer": result["text"], "raw_text": result["raw_text"], "finish_reason": result["finish_reason"],
                "generated_tokens": result["generated_tokens"], "seconds": time.monotonic() - start,
                "question": question, "image": image}

    counts = Counter()
    for token in pending:
        plan = plans[token]
        items = {}
        for item in plan["items"]:
            if item["kind"] != "agent":
                continue
            items[item["item_id"]] = describe_item(item, prompt, generate_answer, a.max_new_tokens)
            result = items[item["item_id"]]
            counts[result["status"]] += 1
            if result["attributes"]:
                counts["invisible"] += not result["attributes"]["visible"]
                counts["type_incompatible"] += not result["type_compatible"]
            print(f"{token} {item['item_id']} {item['category']}: {result['status']} {result['attributes']}", flush=True)
        write_json(a.output / "scenes" / f"{token}.json", {"token": token, "cache_version": version,
                                                           "plan_hash": fingerprint(plan["items"]), "items": items})
    write_json(a.output / "summary.json", {"scenes": len(manifest["records"]), "described_scenes": len(pending),
                                           "reused_scenes": len(manifest["records"]) - len(pending), **counts})


if __name__ == "__main__":
    main()
