"""CPU-only guards for portable generation & profiling recipes and runtime CLI."""
from pathlib import Path
import sys

from omegaconf import OmegaConf
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import run_generation
import run_profiling


def write_yaml(path, text):
    path.write_text(text, encoding="utf-8")
    return path


def test_tracked_recipes_contain_no_runtime_keys_and_valid_model_configs():
    gen_recipes = sorted((ROOT / "configs/generation").glob("*.yaml"))
    prof_recipes = sorted((ROOT / "configs/profiling").glob("*.yaml"))
    assert len(gen_recipes) == 7
    assert len(prof_recipes) == 2

    for path in gen_recipes + prof_recipes:
        cfg = OmegaConf.load(path)
        bad = sorted(set(cfg.keys()) & run_generation.RECIPE_RUNTIME_KEYS)
        assert not bad, f"{path.name} contains runtime keys: {bad}"
        model_cfg_path = run_generation.repo_path(cfg.inference_config)
        assert model_cfg_path.is_file(), f"missing inference_config {cfg.inference_config} in {path.name}"
        model_cfg = OmegaConf.load(model_cfg_path)
        assert model_cfg.model_kwargs.is_ds_only is True


def test_generation_cli_separates_runtime_from_recipe(tmp_path):
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("first prompt\nsecond prompt\n", encoding="utf-8")
    output = tmp_path / "runs" / "sf60"
    ckpt = tmp_path / "self_forcing_dmd.pt"

    config, dry_run = run_generation.load_config([
        "--config", str(ROOT / "configs/generation/self_forcing_rephase_moviegen128_60s.yaml"),
        "--checkpoint-path", str(ckpt),
        "--wan-models-root", str(ROOT / "wan_models/Wan2.1-T2V-1.3B"),
        "--prompt-path", str(prompts),
        "--output-path", str(output),
        "--seed", "1356145",
        "--gpus", "0,1",
        "--dry-run",
    ])
    assert dry_run is True
    assert config.num_output_frames == 252
    assert config.use_ema is True
    assert config.noise == "cpu"
    assert list(config.runtime.gpus) == [0, 1]
    assert config.runtime.seed == 1356145

    cmd = run_generation.shard_command(
        config, output / "videos", tmp_path / "gpu0.prompts.txt", None, tmp_path / "gpu0.output_names.json"
    )
    assert "--wan_models_root" in cmd
    assert "--output_names_path" in cmd
    assert "--use_ema" in cmd
    assert "--noise" in cmd and "cpu" in cmd


def test_generation_rejects_runtime_keys_in_recipe_and_missing_longlive_lora(tmp_path):
    bad_recipe = write_yaml(
        tmp_path / "bad.yaml",
        "inference_config: configs/rephase/rephase_S10_W21.yaml\n"
        "num_output_frames: 252\nnum_samples: 1\nuse_ema: true\n"
        "checkpoint_path: checkpoints/self_forcing_dmd.pt\n",
    )
    with pytest.raises(SystemExit):
        run_generation.load_config([
            "--config", str(bad_recipe),
            "--checkpoint-path", str(tmp_path / "c.pt"),
            "--prompt-path", str(tmp_path / "p.txt"),
            "--output-path", str(tmp_path / "o"),
            "--seed", "1", "--gpus", "0",
        ])

    # num_samples != 1 must be rejected.
    bad_samples = write_yaml(
        tmp_path / "bad_samples.yaml",
        "inference_config: configs/rephase/rephase_S10_W21.yaml\n"
        "num_output_frames: 252\nnum_samples: 2\nuse_ema: true\n",
    )
    with pytest.raises(SystemExit):
        run_generation.load_config([
            "--config", str(bad_samples),
            "--checkpoint-path", str(tmp_path / "c.pt"),
            "--prompt-path", str(tmp_path / "p.txt"),
            "--output-path", str(tmp_path / "o"),
            "--seed", "1", "--gpus", "0",
        ])

    # LongLive recipe requires --lora-path.
    with pytest.raises(SystemExit):
        run_generation.load_config([
            "--config", str(ROOT / "configs/generation/longlive_rephase_moviegen128_240s.yaml"),
            "--checkpoint-path", str(tmp_path / "longlive_base.pt"),
            "--prompt-path", str(tmp_path / "p.txt"),
            "--output-path", str(tmp_path / "o"),
            "--seed", "1", "--gpus", "0",
        ])

    cfg, _ = run_generation.load_config([
        "--config", str(ROOT / "configs/generation/longlive_rephase_moviegen128_240s.yaml"),
        "--checkpoint-path", str(tmp_path / "longlive_base.pt"),
        "--lora-path", str(tmp_path / "lora.pt"),
        "--prompt-path", str(tmp_path / "p.txt"),
        "--output-path", str(tmp_path / "o"),
        "--seed", "1", "--gpus", "0",
    ])
    assert cfg.noise == "cuda_seeded" and cfg.use_ema is False and cfg.num_output_frames == 963


def test_generation_build_plan_breaks_prefix_ties_and_sanitizes_slashes():
    prompts = ["a/b prompt", "a/b prompt", "another prompt"]
    plan = run_generation.build_plan(prompts, num_samples=1)
    names = [row["name"] for row in plan]
    assert names == ["a_b prompt-0.mp4", "a_b prompt-1.mp4", "another prompt-0.mp4"]


def test_profiling_cli_guards_and_select_from(tmp_path):
    # W=33 (> 30) and W=20 (not divisible by 3) must be rejected at load_config time.
    for bad_w in ("33", "20"):
        with pytest.raises(SystemExit):
            run_profiling.load_config([
                "--config", str(ROOT / "configs/profiling/self_forcing_S10_W21.yaml"),
                "--window", bad_w,
                "--checkpoint-path", str(tmp_path / "c.pt"),
                "--prompt-path", str(tmp_path / "p.txt"),
                "--output-path", str(tmp_path / "o"),
                "--seed", "1", "--gpus", "0",
            ])

    # --select-from cannot be combined with GPU/checkpoint runtime flags.
    with pytest.raises(SystemExit):
        run_profiling.load_config([
            "--config", str(ROOT / "configs/profiling/self_forcing_S10_W21.yaml"),
            "--select-from", str(tmp_path / "prev"),
            "--output-path", str(tmp_path / "out"),
            "--gpus", "0",
        ])

    # Valid offline --select-from succeeds without GPU/checkpoint/prompt flags.
    cfg, args = run_profiling.load_config([
        "--config", str(ROOT / "configs/profiling/self_forcing_S10_W21.yaml"),
        "--select-from", str(tmp_path / "prev"),
        "--output-path", str(tmp_path / "out"),
        "--tau", "0.25",
    ])
    assert args.select_from is not None and cfg.tau == 0.25

    # Valid probing config builds worker command cleanly.
    cfg_p, args_p = run_profiling.load_config([
        "--config", str(ROOT / "configs/profiling/longlive_S10_W21.yaml"),
        "--checkpoint-path", str(tmp_path / "longlive_base.pt"),
        "--lora-path", str(tmp_path / "lora.pt"),
        "--prompt-path", str(tmp_path / "p.txt"),
        "--output-path", str(tmp_path / "out_ll"),
        "--seed", "1356145", "--gpus", "0,1", "--dry-run",
    ])
    wcmd = run_profiling.worker_command(cfg_p, args_p, [0, 2, 4])
    assert "--lora-path" in wcmd and "--_worker-indices" in wcmd


def test_profiling_exports_ready_to_use_model_config(tmp_path):
    import numpy as np

    resp_dir = tmp_path / "prev" / "responses"
    resp_dir.mkdir(parents=True)
    # Give band 3 and band 4 clear positive recency-weighted response for S=10, W=21.
    delta = np.zeros((22, 10), dtype=np.float64)
    delta[3, :] = 0.3
    delta[4, :] = 0.5
    np.save(resp_dir / "prompt_0000.npy", delta)

    out_dir = tmp_path / "selected"
    run_profiling.main([
        "--config", str(ROOT / "configs/profiling/longlive_S10_W21.yaml"),
        "--select-from", str(tmp_path / "prev"),
        "--output-path", str(out_dir),
    ])
    exported = out_dir / "rephase_S10_W21.yaml"
    assert exported.is_file()
    cfg = OmegaConf.load(exported)
    assert cfg.model_kwargs.is_ds_only is True
    assert cfg.model_kwargs.sink_size == 10 and cfg.model_kwargs.local_attn_size == 21
    assert list(cfg.model_kwargs.sink_rephase_pairs) == [3, 4]
    assert cfg.adapter.rank == 256  # LongLive LoRA section preserved

