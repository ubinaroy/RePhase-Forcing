# RePhase Forcing: Training-Free Long Video Generation via Temporal RoPE Rephasing

Taiquan Chen\*, Chunshi Wang\*, Yawei Luo — Zhejiang University  (\* equal contribution)

[Paper (arXiv)](ARXIV_URL_TBD)

RePhase Forcing is a training-free change to the Deep Sink KV cache of autoregressive video diffusion models.
Deep Sink keeps the opening frames (the sink) in a fixed-size cache, but keeping them in the cache does not
mean the model reads them: at the distance where Deep Sink encodes them, they receive little attention.
RePhase Forcing rotates the cached sink keys in a few temporal RoPE bands at read time, so that in these bands
the sink behaves as if it sat just before the current chunk, while all other bands, the spatial RoPE, the
values, and the cache itself are unchanged. The bands are chosen once per cache layout by an offline attention
profiling pass, without generating videos.

This repository adds RePhase Forcing to the [Deep Forcing](https://github.com/cvlab-kaist/DeepForcing) code
base and runs it on three backbones built on Wan2.1-T2V-1.3B: Self Forcing, Causal Forcing, and LongLive.

## Layout

| Path | Holds |
| --- | --- |
| `wan/modules/causal_model_DS.py` | core method: `_rope_sink_rephase` and its read-time call in `CausalWanSelfAttention.forward` |
| `configs/rephase/` | model & cache conditions — one flat YAML per `(S, W, J)` layout (`rephase_S10_W21.yaml`, `deepsink_S10_W21.yaml`, LongLive LoRA, layout-transfer presets) |
| `configs/generation/` | reproducible generation recipes: model config, prompt limit, frame count, sample count, EMA choice, and noise mode |
| `configs/profiling/` | reproducible band-profiling recipes: model config, `(S, W)`, probed chunks/calls, spatial query sample, and `tau` |
| `run_generation.sh`, `run_generation.py` | generate one video set, sharded across GPUs, resumable, with atomic `.partial/` publishing |
| `run_profiling.sh`, `run_profiling.py` | offline temporal-RoPE band profiling (Stage 1 of Algorithm 1), sharded across GPUs, resumable |
| `inference.py` | single-process generation worker; `run_generation.py` calls it once per GPU |
| `profiling/paper_band_scores_self_forcing.csv` | band scores `g(j)` and selected sets of all 15 Self Forcing layouts reported in the paper |
| `tests/test_rephase.py`, `tests/test_runtime_cli.py` | CPU-only unit tests (rotation, forward schedule/cache integrity, profiling selection, runtime-CLI guards) |
| `output/` | ignored run state: `videos/`, `videos.csv`, `generation.resolved.yaml` (or `responses/`, `selection.json`, `profiling.resolved.yaml`), and per-GPU `logs/` |

Tracked YAMLs under `configs/generation/` and `configs/profiling/` deliberately contain **no server-dependent
paths**. They describe the experiment protocol only; checkpoint, LoRA, Wan asset directory, prompt files,
output path, random seed, and GPU list are explicit CLI inputs (runtime keys inside tracked YAMLs are rejected
instead of silently overriding the CLI). Every run records its fully resolved recipe and runtime inputs in
`<output-path>/generation.resolved.yaml` or `<output-path>/profiling.resolved.yaml`.

The shell wrappers (`run_generation.sh`, `run_profiling.sh`) are thin pass-throughs to the active Python
environment and supply no hidden defaults. Other files inherited from upstream Deep Forcing (`train.py`,
`trainer/`, `model/`, `demo.py`, `DS_*.sh`, `configs/self_forcing_dmd/`, etc.) are left untouched for clean
diff inspection; see [NOTICE](NOTICE) for the full file list. `requirements.txt` covers generation and band
profiling only; the inherited training and demo code needs the upstream Deep Forcing requirements.

## Core method options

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

## Setup

```bash
conda create -n rephase python=3.10 -y
conda activate rephase
pip install -r requirements.txt
pip install flash-attn --no-build-isolation
bash scripts/download_checkpoints.sh
```

Run commands from the repository root (no `setup.py develop` needed). `scripts/download_checkpoints.sh` fetches
Wan2.1-T2V-1.3B into `wan_models/Wan2.1-T2V-1.3B` and the three backbones into `checkpoints/` (expected sha256
hashes for the base VAE/T5/config and all three backbones are listed in the script). If your Wan2.1 assets live
elsewhere on the server, pass `--wan-models-root /path/to/Wan2.1-T2V-1.3B`.

We ran the paper experiments with PyTorch 2.5.1 (CUDA 12.4), flash-attn 2.8.3, diffusers 0.31.0, and peft
0.17.1 on 24 GB and larger GPUs, and re-verified the release code on PyTorch 2.8.0 (CUDA 12.8). With
incremental CPU-offloaded VAE decoding, a 240 s rollout (963 latent / 3849 RGB frames) peaks at 26.1 GiB VRAM
when T5 stays resident on GPU (`low_memory=False`, or ~14.5 GiB reserved with T5 DynamicSwap enabled on
<40 GB GPUs) and ~57.5 GiB host RAM (64 GB system RAM recommended for 240 s).

## Generation

Use `run_generation.sh` (or `python run_generation.py`) with a recipe from `configs/generation/`. Pass
`--dry-run` first to inspect the plan and per-GPU commands; re-running the same command resumes and generates
only missing videos.

**Self Forcing (60 s, main table):**

```bash
./run_generation.sh \
  --config configs/generation/self_forcing_rephase_moviegen128_60s.yaml \
  --checkpoint-path checkpoints/self_forcing_dmd.pt \
  --prompt-path prompts/MovieGenVideoBench.txt \
  --extended-prompt-path prompts/MovieGenVideoBench_extended.txt \
  --output-path output/generations/self_forcing_rephase_60s \
  --seed 1356145 --gpus 0,1
```

**Causal Forcing (60 s):** swap `--config` to `configs/generation/causal_forcing_rephase_moviegen128_60s.yaml`
and `--checkpoint-path` to `checkpoints/causal_forcing_chunkwise.pt`.

**LongLive (60 s or 240 s):** pass `--lora-path` alongside the base generator checkpoint:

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

**Available generation recipes (`configs/generation/`):**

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
the CLI and recorded in `generation.resolved.yaml`. For example, to test the `S=3, W=21` layout transfer config
on 4 prompts, pass `--inference-config configs/rephase/rephase_S3_W21.yaml --prompt-limit 4`.

**Benchmark & reproducibility note**: the paper evaluates the first 128 prompts of
`prompts/MovieGenVideoBench.txt` (with extended prompts), one video per prompt, seed `1356145`. `--noise cpu`
draws initial noise on CPU in float32 (independent of GPU model) and resets the RNG before each video, so each
video matches a fresh single-prompt process; the 240 s LongLive recipe uses `--noise cuda_seeded`. Exact video
reproduction still requires the same software and hardware stack (PyTorch 2.5.1 on RTX 4090); another GPU
architecture or PyTorch version yields a different sample of the same prompt.

## Band profiling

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
`--lora-path`. To profile another `(S, W)` layout without creating a new file, override `--sink-size` and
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

## Single-process entry point

For a single prompt file without orchestration (e.g. debugging):

```bash
python inference.py \
  --config_path configs/rephase/rephase_S10_W21.yaml \
  --checkpoint_path checkpoints/self_forcing_dmd.pt --use_ema \
  --wan_models_root wan_models/Wan2.1-T2V-1.3B \
  --data_path prompts/MovieGenVideoBench_txt/line_0000.txt \
  --num_output_frames 252 --seed 1356145 --output_folder output/single
```

## Differences from upstream Deep Forcing

Compared to `cvlab-kaist/DeepForcing` (`ea9961a`):
* `inference.py` defaults to `--noise cpu` with a per-video random-state reset (upstream draws CUDA bfloat16
  noise with an advancing RNG across prompts) and publishes completed videos atomically via `.partial/`.
* `pipeline/causal_inference.py` and `pipeline/causal_diffusion_inference.py` reset Deep Sink's RoPE base
  position between videos and accept `wan_models_root`.
* `utils/wan_wrapper.py` decodes VAE frames incrementally to CPU so 240 s videos fit on 24 GB GPUs.
* Upstream `DS_inference.sh` and `DS_PC_inference.sh` remain unmodified for reference (they stay CLI-compatible
  and inherit `inference.py`'s `--noise cpu` default).

## Tests

```bash
python -m pytest tests/ -v   # CPU only: rotation, forward schedule/cache integrity, profiling selection, runtime-CLI guards
```

## Acknowledgements

This code is built on [Deep Forcing](https://github.com/cvlab-kaist/DeepForcing),
[Self Forcing](https://github.com/guandeh17/Self-Forcing), and [Wan2.1](https://github.com/Wan-Video/Wan2.1),
and uses the checkpoints of [Self Forcing](https://huggingface.co/gdhe17/Self-Forcing),
[Causal Forcing](https://huggingface.co/zhuhz22/Causal-Forcing), and
[LongLive](https://huggingface.co/Efficient-Large-Model/LongLive-1.3B). We thank their authors for releasing
them.

## License

Apache License 2.0, as the Deep Forcing code it builds on (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).
The model weights are not included and keep their own licenses.

## Citation

```bibtex
@article{chen2026rephase,
  title   = {RePhase Forcing: Training-Free Long Video Generation via Temporal RoPE Rephasing},
  author  = {Chen, Taiquan and Wang, Chunshi and Luo, Yawei},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```
