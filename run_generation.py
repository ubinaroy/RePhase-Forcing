#!/usr/bin/env python3
"""Generate one benchmark video set from one tracked generation recipe YAML.

Shards the prompt list across GPUs, runs `inference.py` once per GPU, and
publishes completed MP4s atomically into `<output-path>/videos/`. Re-running
the same command resumes and generates only the missing videos.

Tracked recipes under `configs/generation/` contain no machine-dependent paths;
checkpoint, LoRA, Wan assets, prompts, output path, seed, and GPUs are explicit
CLI inputs and are recorded in `<output-path>/generation.resolved.yaml`.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parent
# Leave headroom under the 255-byte filesystem limit for "-<sample>.mp4" and downstream clip suffixes.
STEM_MAX = 240
RECIPE_RUNTIME_KEYS = {
    "checkpoint_key",
    "checkpoint_path",
    "extended_prompt_path",
    "gpus",
    "lora_path",
    "output_path",
    "prompt_path",
    "runtime",
    "seed",
    "staging_root",
    "wan_models_root",
}


def repo_path(value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def parse_gpus(value):
    try:
        gpus = [int(gpu) for gpu in value.split(",") if gpu.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f"gpus must be a comma-separated list of integers, got {value!r}"
        ) from error
    if not gpus:
        raise argparse.ArgumentTypeError("gpus is empty")
    if len(set(gpus)) != len(gpus):
        raise argparse.ArgumentTypeError(f"gpus must be unique, got {gpus}")
    return gpus


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Tracked generation recipe YAML")
    parser.add_argument("--inference-config", "--inference_config", dest="inference_config",
                        help="Override the model/rephase YAML in the recipe")

    parser.add_argument("--checkpoint-path", "--checkpoint_path", dest="checkpoint_path", required=True,
                        help="Generator checkpoint file (.pt)")
    parser.add_argument("--checkpoint-key", "--checkpoint_key", dest="checkpoint_key", default=None,
                        help="Optional state-dict key in --checkpoint-path")
    parser.add_argument("--lora-path", "--lora_path", dest="lora_path", default=None,
                        help="LoRA checkpoint file (.pt), required for LongLive recipes")
    parser.add_argument("--wan-models-root", "--wan_models_root", dest="wan_models_root",
                        default="wan_models/Wan2.1-T2V-1.3B",
                        help="Directory containing Wan2.1-T2V-1.3B assets")

    parser.add_argument("--prompt-path", "--prompt_path", dest="prompt_path", required=True,
                        help="Plain prompt TXT input")
    parser.add_argument("--extended-prompt-path", "--extended_prompt_path", dest="extended_prompt_path",
                        default=None, help="Optional line-aligned extended prompt TXT input")
    parser.add_argument("--output-path", "--output_path", dest="output_path", required=True,
                        help="Run output directory")

    parser.add_argument("--num-output-frames", "--num_output_frames", dest="num_output_frames",
                        type=int, help="Override the latent frame count")
    parser.add_argument("--prompt-limit", "--prompt_limit", dest="prompt_limit",
                        type=int, help="Override how many prompts to use")
    parser.add_argument("--noise", choices=["cpu", "cuda_seeded"], default=None,
                        help="Override the recipe's initial noise mode")

    parser.add_argument("--seed", required=True, type=int, help="Random seed for this run")
    parser.add_argument("--gpus", required=True, type=parse_gpus,
                        help="Comma-separated physical GPU list, for example 0 or 0,1,2")
    parser.add_argument("--dry-run", "--dry_run", dest="dry_run", action="store_true",
                        help="Print the plan and per-GPU commands without generating")
    return parser


def load_config(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    # Keep tracked recipes portable: machine-dependent paths and runtime flags come from CLI.
    config = OmegaConf.load(repo_path(args.config))
    invalid_runtime_keys = sorted(set(config.keys()) & RECIPE_RUNTIME_KEYS)
    if invalid_runtime_keys:
        parser.error(
            f"{args.config} contains runtime-specific keys {invalid_runtime_keys}; "
            "supply them on the command line instead"
        )

    missing_recipe_keys = [
        key for key in ("inference_config", "num_output_frames", "num_samples", "use_ema")
        if config.get(key) is None
    ]
    if missing_recipe_keys:
        parser.error(f"{args.config} is missing recipe keys: {missing_recipe_keys}")

    if config.get("noise") is None:
        config.noise = "cpu"
    # inference.py batches the samples of one prompt into one call; only 1 is verified.
    if config.num_samples != 1:
        parser.error(f"{args.config}: num_samples must be 1, got {config.num_samples}")

    # Explicit CLI overrides for one-off runs.
    for key in ("inference_config", "num_output_frames", "prompt_limit", "noise"):
        value = getattr(args, key)
        if value is not None:
            config[key] = value
    if config.noise not in ("cpu", "cuda_seeded"):
        parser.error(f"noise must be 'cpu' or 'cuda_seeded', got {config.noise!r}")

    inference_cfg_path = repo_path(config.inference_config)
    model_cfg = OmegaConf.load(inference_cfg_path)
    if model_cfg.get("adapter") is not None and not args.lora_path:
        parser.error(
            f"{config.inference_config} defines a LoRA `adapter` (LongLive); pass --lora-path"
        )

    output = repo_path(args.output_path)
    config.inference_config = str(inference_cfg_path)
    config.runtime = OmegaConf.create({
        "checkpoint_path": str(repo_path(args.checkpoint_path)),
        "checkpoint_key": args.checkpoint_key,
        "lora_path": str(repo_path(args.lora_path)) if args.lora_path else None,
        "wan_models_root": str(repo_path(args.wan_models_root)),
        "prompt_path": str(repo_path(args.prompt_path)),
        "extended_prompt_path": (
            str(repo_path(args.extended_prompt_path))
            if args.extended_prompt_path else None
        ),
        "output_path": str(output),
        "gpus": args.gpus,
        "seed": args.seed,
    })
    return config, args.dry_run


def read_prompt_file(path, limit):
    with open(path, encoding="utf-8") as handle:
        prompts = [line.strip() for line in handle]
    prompts = [prompt for prompt in prompts if prompt]
    return prompts[:limit] if limit else prompts


def load_prompts(config):
    """The plain prompt list, plus the line-aligned extended list or None."""
    limit = config.get("prompt_limit")
    prompts = read_prompt_file(config.runtime.prompt_path, limit)
    extended_path = config.runtime.get("extended_prompt_path")
    if not extended_path:
        return prompts, None
    extended = read_prompt_file(extended_path, limit)
    if len(extended) != len(prompts):
        sys.exit(f"prompt lists differ in length: {len(prompts)} vs {len(extended)}")
    return prompts, extended


def build_plan(prompts, num_samples):
    """One entry per video to produce, in prompt-major order.

    `name` uses the sanitized prompt prefix plus a unique `-N` suffix (VBench-compatible,
    and tie-breaking prompts that share their first STEM_MAX characters).
    """
    plan, counters = [], {}
    for prompt_index, prompt in enumerate(prompts):
        stem = re.sub(r"[/\x00]", "_", prompt[:STEM_MAX]).strip() or "prompt"
        for sample in range(num_samples):
            nth = counters.get(stem, 0)
            counters[stem] = nth + 1
            plan.append({
                "prompt_index": prompt_index,
                "sample": sample,
                "prompt": prompt,
                "name": f"{stem}-{nth}.mp4",
            })
    return plan


def shard_paths(log_dir, gpu):
    prefix = f"gpu{gpu}"
    return (
        log_dir / f"{prefix}.prompts.txt",
        log_dir / f"{prefix}.prompts_extended.txt",
        log_dir / f"{prefix}.output_names.json",
    )


def shard_command(config, videos, prompt_path, extended_prompt_path, output_names_path):
    command = [
        sys.executable, "-u", str(ROOT / "inference.py"),
        "--config_path", str(config.inference_config),
        "--checkpoint_path", str(config.runtime.checkpoint_path),
        "--wan_models_root", str(config.runtime.wan_models_root),
        "--data_path", str(prompt_path),
        "--output_folder", str(videos),
        "--output_names_path", str(output_names_path),
        "--num_output_frames", str(config.num_output_frames),
        "--num_samples", str(config.num_samples),
        "--seed", str(config.runtime.seed),
        "--noise", str(config.noise),
    ]
    if config.runtime.get("checkpoint_key"):
        command += ["--checkpoint_key", str(config.runtime.checkpoint_key)]
    if config.runtime.get("lora_path"):
        command += ["--lora_path", str(config.runtime.lora_path)]
    if extended_prompt_path is not None:
        command += ["--extended_prompt_path", str(extended_prompt_path)]
    if config.use_ema:
        command.append("--use_ema")
    return command


def launch(config, gpu, indices, prompts, extended, name_of, videos, log_dir):
    """Start inference.py on one GPU for the given prompt indices."""
    prompt_path, extended_path, output_names_path = shard_paths(log_dir, gpu)

    # Materialize per-GPU prompt & output-name shard files so inference.py stays stateless.
    prompt_path.write_text(
        "".join(f"{prompts[index]}\n" for index in indices), encoding="utf-8"
    )
    if extended is not None:
        extended_path.write_text(
            "".join(f"{extended[index]}\n" for index in indices), encoding="utf-8"
        )
    else:
        extended_path = None

    output_names_path.write_text(
        json.dumps(
            [
                [name_of[(index, sample)] for sample in range(config.num_samples)]
                for index in indices
            ],
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    # Pin this worker to one physical GPU and append to its log so retries preserve history.
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    log = (log_dir / f"gpu{gpu}.log").open("a")
    log.write(f"\n===== attempt on {len(indices)} prompts =====\n")
    log.flush()
    print(f"  gpu {gpu}: {len(indices)} prompts -> {log.name}", flush=True)
    process = subprocess.Popen(
        shard_command(config, videos, prompt_path, extended_path, output_names_path),
        cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
    )
    return process, log


def write_run_records(config, output, videos, plan):
    """Create the run directory and record what this run produces and how."""
    videos.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config, output / "generation.resolved.yaml", resolve=True)
    with (output / "videos.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["video_id", "prompt_index", "sample", "prompt"])
        for row in plan:
            writer.writerow([row["name"], row["prompt_index"], row["sample"], row["prompt"]])


def main(argv=None):
    config, dry_run = load_config(argv)
    prompts, extended = load_prompts(config)
    plan = build_plan(prompts, config.num_samples)

    output = Path(config.runtime.output_path)
    videos = output / "videos"

    # Skip prompts already published in videos/ (resumable), then shard the remainder round-robin.
    name_of = {(row["prompt_index"], row["sample"]): row["name"] for row in plan}
    todo = sorted({
        row["prompt_index"] for row in plan
        if not (videos / row["name"]).exists()
    })

    gpus = list(config.runtime.gpus)
    shards = [(gpu, todo[offset::len(gpus)]) for offset, gpu in enumerate(gpus)]
    shards = [(gpu, indices) for gpu, indices in shards if indices]

    print(
        f"{config.inference_config}\n"
        f"{len(prompts)} prompts, {len(prompts) - len(todo)} already generated, {len(todo)} to go"
    )

    log_dir = output / "logs"
    if dry_run:
        for gpu, indices in shards:
            prompt_path, extended_path, output_names_path = shard_paths(log_dir, gpu)
            print(f"\n  gpu {gpu}: {len(indices)} prompts")
            print("   ", " ".join(
                shard_command(
                    config, videos, prompt_path,
                    extended_path if extended is not None else None,
                    output_names_path,
                )
            ))
        if plan:
            print(f"\n  first video would be: {videos / plan[0]['name']}")
        return

    if not todo:
        return

    write_run_records(config, output, videos, plan)
    log_dir.mkdir(exist_ok=True)

    running = []
    for gpu, indices in shards:
        process, log = launch(config, gpu, indices, prompts, extended, name_of, videos, log_dir)
        running.append((gpu, process, log))

    failed = []
    for gpu, process, log in running:
        if process.wait() != 0:
            failed.append(gpu)
        log.close()

    if failed:
        sys.exit(
            f"inference.py failed on GPU(s) {failed}; see {log_dir}. "
            "Re-run the same command to resume."
        )

    generated = len(todo) * config.num_samples
    print(f"Generated {generated} videos into {videos}")


if __name__ == "__main__":
    main()
