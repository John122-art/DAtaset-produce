"""Stage-3 instance worker (one rank), adapted from stage2_focus/worker.py; reuses prepare_navsim.py unchanged.

prepare_navsim.py (DrivoR env) -> extract_context.py (DrivoR env) -> plan_items.py (DrivoR env)
-> describe.py (Qwen env, one GPU) -> build_dataset.py (DrivoR env) -> COMPLETE.json
"""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
from common import ROOT, fingerprint, read_json, sha256, write_json  # noqa: E402

PARTITIONS = {"train": ("navtrain", "train"), "val": ("navtrain", "val"), "test": ("navtest", "all")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True, help="Bundle root; each partition gets its own directory")
    p.add_argument("--partition", choices=PARTITIONS, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--scenes", type=int, default=1, help="Per rank; 0 selects the full shard")
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--gpus", type=int, default=0, help="GPUs per node; ranks share them round-robin (0: one rank per GPU)")
    p.add_argument("--prompt", type=Path, required=True)
    p.add_argument("--train-metric-cache", type=Path, required=True)
    p.add_argument("--test-metric-cache", type=Path, required=True)
    p.add_argument("--render", type=int, default=0, help="Audit sheets for the first N scenes of this rank")
    p.add_argument("--one-scene-per-log", action="store_true",
                   help="Pilot: one scene per log (prepare_navsim without --all-scenes) for diversity")
    p.add_argument("--drivor-python", type=Path, required=True)
    p.add_argument("--qwen-python", type=Path, required=True)
    a = p.parse_args()
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    if min(a.scenes, a.seed, a.gpus, a.render) < 0 or not 0 <= rank < world:
        p.error("Invalid scene/rank settings")
    split, subset = PARTITIONS[a.partition]
    metric_cache = a.test_metric_cache if a.partition == "test" else a.train_metric_cache
    if not (metric_cache / "metadata").is_dir():
        p.error(f"Metric cache without metadata/: {metric_cache}")
    shard = a.output.resolve() / a.partition / "shards" / f"rank_{rank:04d}"
    shard.mkdir(parents=True, exist_ok=True)
    config = {"rank": rank, "world_size": world, "partition": a.partition, "split": split, "subset": subset,
              "scenes": a.scenes, "seed": a.seed, "data_root": str(a.data_root.resolve()),
              "prompt": str(a.prompt.resolve()), "prompt_sha256": sha256(a.prompt), "gpus": a.gpus,
              "metric_cache": str(metric_cache.resolve()), "stage": 3, "one_scene_per_log": a.one_scene_per_log,
              "orchestration_hashes": {f.name: sha256(f) for f in sorted(Path(__file__).parent.glob("*.py"))}}
    config_path = shard / "run_config.json"
    if config_path.exists() and read_json(config_path) != config:
        raise ValueError("Stage-3 shard settings/code changed; use a new OUTPUT_DIR")
    write_json(config_path, config)
    (shard / "COMPLETE.json").unlink(missing_ok=True)

    def run(python, script, *args):
        cmd = [str(python), "-B", str(SCRIPTS / script), *map(str, args)]
        print(f"[{a.partition} rank {rank}] {shlex.join(cmd)}", flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)

    prepared = shard / "prepared"
    manifest_path = prepared / "manifest.json"
    if manifest_path.is_file() and (prepared / "ground_truth.json").is_file():
        old = read_json(manifest_path)
        expected = {"rank": rank, "world_size": world, "split": split, "subset": subset,
                    "seed": a.seed, "data_root": str(a.data_root.resolve()),
                    "all_scenes_per_log": not a.one_scene_per_log}
        if any(old.get(k) != v for k, v in expected.items()):
            raise ValueError("Prepared inputs differ from requested stage-3 partition")
    else:
        if prepared.exists():
            prepared.rename(shard / f"prepared.incomplete.{time.time_ns()}")
        run(a.drivor_python, "prepare_navsim.py", "--output", prepared, "--data-root", a.data_root,
            "--split", split, "--subset", subset, "--seed", a.seed, "--rank", rank,
            "--world-size", world, *([] if a.one_scene_per_log else ["--all-scenes"]), "--scenes", a.scenes)
    if read_json(manifest_path)["skipped"]:
        raise ValueError("Missing images would change the scene list; inspect prepared/manifest.json")
    run(a.drivor_python, "stage3_instance/extract_context.py", "--prepared", prepared,
        "--metric-cache", metric_cache, "--output", shard / "context", "--resume")
    run(a.drivor_python, "stage3_instance/plan_items.py", "--prepared", prepared,
        "--context", shard / "context", "--output", shard / "plan", "--resume")
    run(a.qwen_python, "stage3_instance/describe.py", "--prepared", prepared, "--plan", shard / "plan",
        "--output", shard / "attributes", "--resume", "--prompt-file", a.prompt,
        "--device", f"cuda:{local % a.gpus if a.gpus else local}")
    run(a.drivor_python, "stage3_instance/build_dataset.py", "--prepared", prepared, "--plan", shard / "plan",
        "--attributes", shard / "attributes", "--output", shard / "instances", "--render", a.render)
    write_json(shard / "COMPLETE.json", {"rank": rank, "world_size": world, "configuration_hash": fingerprint(config),
                                         "summary": read_json(shard / "instances/summary.json")})
    print(f"[{a.partition} rank {rank}] complete: {shard}", flush=True)


if __name__ == "__main__":
    main()
