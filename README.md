<div align="center">

# RePhase Forcing

### Training-Free Long Video Generation via Temporal RoPE Rephasing

<p>
  Taiquan Chen<sup>*</sup> · Chunshi Wang<sup>*</sup> · Yawei Luo<sup>&dagger;</sup><br>
  Zhejiang University &nbsp; (<sup>*</sup> equal contribution, <sup>&dagger;</sup> corresponding author)
</p>

<h3><a href="https://arxiv.org/abs/2612.15158">Paper (arXiv)</a> &nbsp;|&nbsp; <a href="https://ubinaroy.tech/RePhase-Forcing/">Project Page</a></h3>

</div>

---

RePhase Forcing is a training-free method for minute-scale autoregressive video generation.
Enlarged attention-sink KV caches (Deep Sink) retain the opening frames in a fixed-size cache,
but at the RoPE distance where they are encoded, those sink frames receive little attention.
RePhase Forcing rotates the cached sink keys in a small set of temporal RoPE bands at read time so that,
in those bands, the sink behaves as if it sat immediately before the current chunk—leaving all other bands,
spatial RoPE, values, and the KV cache itself unchanged.
The rephased bands are selected once per cache layout via an offline attention profiling pass without
decoding videos.

### Highlights

- **Training-free & cache-preserving**: read-time temporal RoPE rotation on cached sink keys only; zero extra parameters, zero cache mutation, and negligible overhead.
- **Layout-adaptive band profiling**: selects the active temporal RoPE bands `J` once per `(S, W)` layout directly from single-band attention responses, without generating videos.
- **Multi-backbone support**: verified on three Wan2.1-T2V-1.3B autoregressive backbones—**Self Forcing**, **Causal Forcing**, and **LongLive**—for 60 s and 240 s generation.

---

## Requirements & Installation

We ran the paper experiments with PyTorch 2.5.1 (CUDA 12.4), `flash-attn` 2.8.3, `diffusers` 0.31.0, and `peft`
0.17.1 on 24 GB+ Linux GPUs, and verified the release code on PyTorch 2.8.0 (CUDA 12.8).
With incremental CPU-offloaded VAE decoding, a 240 s rollout (963 latent / 3849 RGB frames) peaks at
26.1 GiB VRAM when T5 stays on GPU (`low_memory=False`, or ~14.5 GiB reserved with T5 DynamicSwap on
<40 GB GPUs) and ~57.5 GiB host RAM (64 GB system RAM recommended for 240 s).

```bash
conda create -n rephase python=3.10 -y
conda activate rephase
pip install -r requirements.txt
pip install flash-attn --no-build-isolation
bash scripts/download_checkpoints.sh
```

Run commands from the repository root.
`scripts/download_checkpoints.sh` downloads `Wan2.1-T2V-1.3B` into `wan_models/Wan2.1-T2V-1.3B` and the three
backbone checkpoints into `checkpoints/` (expected sha256 checksums for the base VAE/T5/config and all three
backbones are recorded in the script). If your Wan2.1 assets live elsewhere, pass
`--wan-models-root /path/to/Wan2.1-T2V-1.3B`.

> Note: this repository covers generation and band profiling only; the training and demo code of the upstream
> Self Forcing / Deep Forcing codebases is not included.

## Generation

Use `run_generation.sh` (or `python run_generation.py`) with a recipe under `configs/generation/`.
Tracked recipes contain **no machine-dependent paths**; checkpoint, LoRA, Wan asset directory, prompts,
output path, seed, and GPUs are explicit CLI inputs and are recorded in `<output-path>/generation.resolved.yaml`.
Pass `--dry-run` first to inspect the plan and per-GPU commands; re-running the same command resumes and
generates only missing videos (completed MP4s are published atomically via `.partial/`).

### Self Forcing (60 s, main table)

```bash
./run_generation.sh \
  --config configs/generation/self_forcing_rephase_moviegen128_60s.yaml \
  --checkpoint-path checkpoints/self_forcing_dmd.pt \
  --prompt-path prompts/MovieGenVideoBench.txt \
  --extended-prompt-path prompts/MovieGenVideoBench_extended.txt \
  --output-path output/generations/self_forcing_rephase_60s \
  --seed 1356145 --gpus 0,1
```

### Causal Forcing (60 s)

Swap `--config` to `configs/generation/causal_forcing_rephase_moviegen128_60s.yaml` and `--checkpoint-path`
to `checkpoints/causal_forcing_chunkwise.pt`.

### LongLive (60 s or 240 s)

Pass `--lora-path` alongside the base generator checkpoint:

```bash
./run_generation.sh \
  --config configs/generation/longlive_rephase_moviegen128_240s.yaml \
  --checkpoint-path checkpoints/longlive/longlive_base.pt \
  --lora-path checkpoints/longlive/lora.pt \
  --prompt-path prompts/MovieGenVideoBench.txt \
  --extended-prompt-path prompts/MovieGenVideoBench_extended.txt \
  --output-path output/generations/longlive_rephase_240s \
  --seed 1356145 --gpus 0,1
```

### Available Generation Recipes (`configs/generation/`)

| Recipe | Model config | Frames | `use_ema` | `noise` |
| --- | --- | --- | --- | --- |
| `self_forcing_rephase_moviegen128_60s.yaml` | `rephase_S10_W21.yaml` | 252 (~60 s) | `true` | `cpu` |
| `self_forcing_rephase_moviegen128_240s.yaml` | `rephase_S10_W21.yaml` | 963 (~240 s) | `true` | `cpu` |
| `self_forcing_deepsink_moviegen128_60s.yaml` | `deepsink_S10_W21.yaml` | 252 (~60 s) | `true` | `cpu` |
| `causal_forcing_rephase_moviegen128_60s.yaml` | `rephase_S10_W21.yaml` | 252 (~60 s) | `false` | `cpu` |
| `causal_forcing_rephase_moviegen128_240s.yaml` | `rephase_S10_W21.yaml` | 963 (~240 s) | `false` | `cpu` |
| `longlive_rephase_moviegen128_60s.yaml` | `rephase_S10_W21_longlive.yaml` | 252 (~60 s) | `false` | `cpu` |
| `longlive_rephase_moviegen128_240s.yaml` | `rephase_S10_W21_longlive.yaml` | 963 (~240 s) | `false` | `cuda_seeded` |

One-off overrides (`--inference-config`, `--num-output-frames`, `--prompt-limit`, `--noise`) are accepted on
the CLI and recorded in `generation.resolved.yaml`. For example, to test the `S=3, W=21` layout-transfer preset
on 4 prompts, pass `--inference-config configs/rephase/rephase_S3_W21.yaml --prompt-limit 4`.

**Benchmark & reproducibility note**: the paper evaluates the first 128 prompts of
`prompts/MovieGenVideoBench.txt` (with extended prompts), one video per prompt, seed `1356145`.
`--noise cpu` draws initial noise on CPU in float32 (independent of GPU model) and resets the RNG before each
video so every video matches a fresh single-prompt run; the 240 s LongLive recipe uses `--noise cuda_seeded`.
Exact video reproduction still requires the same software and hardware stack (PyTorch 2.5.1 on RTX 4090);
another GPU architecture or PyTorch version produces a different sample for the same prompt.

### Single-Process Inference

For a single prompt file without multi-GPU orchestration (e.g. debugging):

```bash
python inference.py \
  --config_path configs/rephase/rephase_S10_W21.yaml \
  --checkpoint_path checkpoints/self_forcing_dmd.pt --use_ema \
  --wan_models_root wan_models/Wan2.1-T2V-1.3B \
  --data_path prompts/example_prompt.txt \
  --num_output_frames 252 --seed 1356145 --output_folder output/single
```

## Band Profiling

The selected bands `J` depend on the cache layout `(S, W)`. To profile a layout or backbone from scratch:

```bash
./run_profiling.sh \
  --config configs/profiling/self_forcing_S10_W21.yaml \
  --checkpoint-path checkpoints/self_forcing_dmd.pt \
  --prompt-path prompts/MovieGenVideoBench.txt \
  --extended-prompt-path prompts/MovieGenVideoBench_extended.txt \
  --output-path output/profiling/self_forcing_S10_W21 \
  --seed 1356145 --gpus 0,1
```

For LongLive, pass `--config configs/profiling/longlive_S10_W21.yaml` with `--checkpoint-path` and
`--lora-path`. To profile another `(S, W)` layout without creating a new YAML, override `--sink-size` and
`--window` on the CLI (requires `2 <= S <= W - 3`, `W % 3 == 0`, and `W <= 30`).

The probe rolls out plain Deep Sink on the first 32 prompts and, at chunks `10, 30, 55, 81` and denoising
calls `0–3`, measures the full-softmax sink-frame attention share shift `Delta(j, s)` when one band `j` is
rephased to `d = 1` (all layers and heads, 16 fixed spatial queries per query frame). It scores each candidate
band `C = {j : S <= pi / omega_j <= W}` by `g(j) = sum_s s * Delta(j, s) / sum_s s` and keeps
`J = {j in C : g(j) > 0 and g(j) >= tau * max g}` with `tau = 0.2`. No video is decoded.

Per-prompt responses are saved under `<output-path>/responses/prompt_XXXX.npy`, alongside `selection.json`
and a ready-to-use `<output-path>/rephase_S<S>_W<W>.yaml` model config that can be passed directly to
`run_generation.sh --inference-config`. You can also re-select offline with another `tau` on CPU:

```bash
./run_profiling.sh \
  --config configs/profiling/self_forcing_S10_W21.yaml \
  --select-from output/profiling/self_forcing_S10_W21 \
  --output-path output/profiling/self_forcing_S10_W21_tau030 \
  --tau 0.30
```

[`profiling/paper_band_scores_self_forcing.csv`](profiling/paper_band_scores_self_forcing.csv) lists the
scores `g(j)` and selected sets of all 15 Self Forcing layouts reported in the paper.

## Core Method Options

| Option (`model_kwargs`) | Paper | Main config (`configs/rephase/rephase_S10_W21.yaml`) |
| --- | --- | --- |
| `is_ds_only` | Deep Sink only (no PC) | `true` |
| `sink_size` | sink frames `S` | `10` |
| `local_attn_size` | window `W` (latent frames) | `21` |
| `sink_rephase_pairs` | selected bands `J` | `[3, 4]` |
| `sink_rephase_distance` | target distance `d` | `1` |
| `sink_rephase_steps` | denoising calls that rephase | `[0, 1, 2, 3]` |

Code defaults are `sink_size: 0`, `local_attn_size: -1`, and `sink_rephase_pairs: []` (plain Deep Sink with no
rephasing). RePhase Forcing supports text-to-video with `independent_first_frame: false` and `W` divisible by
`num_frame_per_block` (3); image-to-video and video extension (`initial_latent`) are not supported.

## Repository Layout & Tests

| Path | Description |
| --- | --- |
| `wan/modules/causal_model_DS.py` | Core method: `_rope_sink_rephase` and read-time rephasing in `CausalWanSelfAttention.forward` |
| `configs/rephase/` | Model & cache layouts—one flat YAML per `(S, W, J)` setting (`rephase_S10_W21.yaml`, `deepsink_S10_W21.yaml`, LongLive LoRA, layout-transfer presets) |
| `configs/generation/` | Portable generation recipes (model config, prompt limit, frame count, EMA, noise mode) |
| `configs/profiling/` | Portable band-profiling recipes (model config, `(S, W)`, probe chunks/calls, spatial queries, `tau`) |
| `run_generation.sh`, `run_generation.py` | Multi-GPU sharded, resumable video generation with atomic `.partial/` publishing |
| `run_profiling.sh`, `run_profiling.py` | Multi-GPU sharded, resumable temporal-RoPE band profiling (Stage 1 of Algorithm 1) |
| `inference.py` | Single-process generation worker invoked by `run_generation.py` |
| `profiling/paper_band_scores_self_forcing.csv` | Band scores `g(j)` and selected sets for all 15 Self Forcing layouts in the paper |
| `tests/test_rephase.py`, `tests/test_runtime_cli.py` | CPU-only unit tests (rotation, forward schedule/cache integrity, profiling selection, CLI guards) |
| `output/` | Ignored run outputs: `videos/`, `videos.csv`, `*.resolved.yaml`, `responses/`, `selection.json`, `logs/` |

Run the CPU-only unit tests:

```bash
python -m pytest tests/ -v
```

## Acknowledgements

This codebase builds upon open-source implementations and pretrained checkpoints from
[Wan2.1](https://github.com/Wan-Video/Wan2.1),
[Self Forcing](https://github.com/guandeh17/Self-Forcing),
[Deep Forcing](https://github.com/cvlab-kaist/DeepForcing),
[Causal Forcing](https://github.com/thu-ml/Causal-Forcing), and
[LongLive](https://github.com/NVlabs/LongLive).
We thank their authors for releasing their code and models.

## License

This repository is released under the [Apache License 2.0](LICENSE) (see also [NOTICE](NOTICE)).
Model checkpoints are not included and remain subject to their respective licenses.

## Citation

If you find this work useful for your research, please consider citing:

```bibtex
@article{chen2026rephase,
  title   = {RePhase Forcing: Training-Free Long Video Generation via Temporal RoPE Rephasing},
  author  = {Chen, Taiquan and Wang, Chunshi and Luo, Yawei},
  journal = {arXiv preprint arXiv:2612.15158},
  year    = {2026}
}
```
