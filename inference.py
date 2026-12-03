# Modified by the RePhase Forcing authors (2026): --wan-models-root, --output-names-path (with atomic
# .partial/ publishing), --checkpoint_key, --lora_path (LongLive), --noise, optional --is_ds_only override,
# per-video random state reset, distributed device/seed fixes, and low-RAM uint8 video export.
import argparse
import json
import os
from pathlib import Path

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parent


def build_parser():
    p = argparse.ArgumentParser(
        description="Single-process inference worker (for multi-GPU sharded/resumable runs, use run_generation.py)."
    )
    p.add_argument("--config_path", "--config-path", dest="config_path", type=str, required=True,
                   help="Path to the model config YAML (e.g. configs/rephase/rephase_S10_W21.yaml)")
    p.add_argument("--checkpoint_path", "--checkpoint-path", dest="checkpoint_path", type=str, default=None,
                   help="Path to the generator checkpoint file (.pt)")
    p.add_argument("--wan-models-root", "--wan_models_root", dest="wan_models_root", type=str,
                   default=str(ROOT / "wan_models" / "Wan2.1-T2V-1.3B"),
                   help="Directory containing Wan2.1-T2V-1.3B assets")

    p.add_argument("--data_path", "--data-path", dest="data_path", type=str, required=True,
                   help="Path to the prompt TXT file or I2V dataset directory")
    p.add_argument("--extended_prompt_path", "--extended-prompt-path", dest="extended_prompt_path",
                   type=str, default=None, help="Optional line-aligned extended prompt TXT file")
    p.add_argument("--output_folder", "--output-folder", dest="output_folder", type=str, required=True,
                   help="Output folder for generated MP4 videos")
    p.add_argument("--output-names-path", "--output_names_path", dest="output_names_path", type=str, default=None,
                   help="Optional JSON filename matrix aligned to input prompts and samples")

    p.add_argument("--num_output_frames", "--num-output-frames", dest="num_output_frames", type=int, default=126,
                   help="Number of latent frames to generate (252 ≈ 60 s, 963 ≈ 240 s at 16 fps)")
    p.add_argument("--i2v", action="store_true", help="Perform image-to-video (text-to-video by default)")
    p.add_argument("--use_ema", "--use-ema", dest="use_ema", action="store_true",
                   help="Load generator_ema weights instead of generator")
    p.add_argument("--seed", type=int, default=1356145, help="Random seed")
    p.add_argument("--num_samples", "--num-samples", dest="num_samples", type=int, default=1,
                   help="Number of samples to generate per prompt")
    p.add_argument("--save_with_index", "--save-with-index", dest="save_with_index", action="store_true",
                   help="Save videos using {idx}-{sample}_{model}.mp4 instead of prompt prefix")

    p.add_argument("--is_ds_only", "--is-ds-only", dest="is_ds_only", default=None, type=int,
                   help="Override model_kwargs.is_ds_only (1=Deep Sink only, 0=DS+PC); "
                        "if omitted, uses the config value (default: 0)")
    p.add_argument("--Budget", type=int, default=16, help="Budget for PC")
    p.add_argument("--Recent", type=int, default=4, help="Recent for PC")

    # --- RePhase Forcing additions ---
    p.add_argument("--checkpoint_key", "--checkpoint-key", dest="checkpoint_key", type=str, default=None,
                   help="State-dict key of the generator in --checkpoint_path "
                        "(default: 'generator_ema' with --use_ema, else 'generator')")
    p.add_argument("--lora_path", "--lora-path", dest="lora_path", type=str, default=None,
                   help="LoRA weights loaded on top of the generator (LongLive); "
                        "the LoRA shape comes from `adapter` in the model config")
    p.add_argument("--noise", type=str, default="cpu", choices=["cpu", "cuda_seeded"],
                   help="Initial noise. cpu: float32 draw on CPU, every video from the same post-init RNG "
                        "state; cuda_seeded: set_seed(seed) then bfloat16 draw on GPU for every video. "
                        "The paper uses cpu, except the 240 s LongLive runs (cuda_seeded).")
    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    wan_models_root = str(Path(args.wan_models_root).expanduser().resolve())

    import torch
    import torch.distributed as dist
    from torch.utils.data import DataLoader, SequentialSampler
    from torch.utils.data.distributed import DistributedSampler
    from torchvision import transforms
    from torchvision.io import write_video
    from tqdm import tqdm

    from demo_utils.memory import DynamicSwapInstaller, get_cuda_free_memory_gb
    from pipeline import CausalDiffusionInferencePipeline, CausalInferencePipeline
    from utils.dataset import TextDataset, TextImagePairDataset
    from utils.misc import set_seed

    # Initialize distributed inference
    if "LOCAL_RANK" in os.environ:
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda")
        local_rank = 0
    set_seed(args.seed)

    print(f"Free VRAM {get_cuda_free_memory_gb(device):.2f} GB")
    low_memory = get_cuda_free_memory_gb(device) < 40
    torch.set_grad_enabled(False)

    config = OmegaConf.merge(
        OmegaConf.load(ROOT / "configs/default_config.yaml"),
        OmegaConf.load(args.config_path),
    )
    if not hasattr(config, "model_kwargs") or config.model_kwargs is None:
        config.model_kwargs = OmegaConf.create({})

    # Only override is_ds_only when explicitly passed so YAML configs keep their own setting.
    if args.is_ds_only is not None:
        config.model_kwargs["is_ds_only"] = bool(args.is_ds_only)
    elif "is_ds_only" not in config.model_kwargs:
        config.model_kwargs["is_ds_only"] = False
    config.model_kwargs["budget"] = int(args.Budget)
    config.model_kwargs["recent"] = int(args.Recent)

    # Initialize pipeline
    if hasattr(config, "denoising_step_list"):
        pipeline = CausalInferencePipeline(config, device=device, wan_models_root=wan_models_root)
    else:
        pipeline = CausalDiffusionInferencePipeline(config, device=device, wan_models_root=wan_models_root)

    if args.checkpoint_path:
        state_dict = torch.load(args.checkpoint_path, map_location="cpu")
        key = args.checkpoint_key or ("generator" if not args.use_ema else "generator_ema")
        # LongLive stores its generator with FSDP wrapper prefixes
        generator_state = {k.replace("_fsdp_wrapped_module.", ""): v for k, v in state_dict[key].items()}
        pipeline.generator.load_state_dict(generator_state)
        del state_dict, generator_state

    if args.lora_path:
        import peft
        from utils.lora_utils import configure_lora_for_model
        assert hasattr(config, "adapter"), "--lora_path needs an `adapter` section in the config"
        pipeline.generator.model = configure_lora_for_model(
            pipeline.generator.model, "generator", config.adapter, is_main_process=(local_rank == 0)
        )
        lora_state = torch.load(args.lora_path, map_location="cpu")
        result = peft.set_peft_model_state_dict(pipeline.generator.model, lora_state.get("generator_lora", lora_state))
        assert not result.unexpected_keys and not [k for k in result.missing_keys if "lora_" in k], str(result)
        del lora_state

    pipeline = pipeline.to(dtype=torch.bfloat16)
    if low_memory:
        DynamicSwapInstaller.install_model(pipeline.text_encoder, device=device)
    else:
        pipeline.text_encoder.to(device=device)
    pipeline.generator.to(device=device)
    pipeline.vae.to(device=device)

    # Create dataset
    if args.i2v:
        assert not dist.is_initialized(), "I2V does not support distributed inference yet"
        transform = transforms.Compose([
            transforms.Resize((480, 832)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])
        dataset = TextImagePairDataset(args.data_path, transform=transform)
    else:
        dataset = TextDataset(prompt_path=args.data_path, extended_prompt_path=args.extended_prompt_path)
    num_prompts = len(dataset)
    print(f"Number of prompts: {num_prompts}")

    # Optional explicit filenames supplied by run_generation.py for resumable sharded runs.
    output_names = None
    if args.output_names_path:
        output_names = json.loads(Path(args.output_names_path).read_text(encoding="utf-8"))
        if len(output_names) != num_prompts or any(len(row) != args.num_samples for row in output_names):
            parser.error(
                f"--output-names-path shape mismatch: expected {num_prompts}x{args.num_samples}"
            )

    if dist.is_initialized():
        sampler = DistributedSampler(dataset, shuffle=False, drop_last=True)
    else:
        sampler = SequentialSampler(dataset)
    dataloader = DataLoader(dataset, batch_size=1, sampler=sampler, num_workers=0, drop_last=False)

    if local_rank == 0:
        os.makedirs(args.output_folder, exist_ok=True)
    if dist.is_initialized():
        dist.barrier()

    def draw_noise(frames):
        shape = [args.num_samples, frames, 16, 60, 104]
        if args.noise == "cuda_seeded":
            set_seed(args.seed)
            return torch.randn(shape, device=device, dtype=torch.bfloat16)
        # torch.randn on CUDA depends on the GPU model; a CPU draw gives every machine the same noise.
        return torch.randn(shape, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)

    # Capture the post-init RNG state (set_seed runs before model/LoRA init, matching the upstream script
    # and the paper's frozen code so every video gets the exact initial noise of a fresh process).
    rng_state = None
    for _, batch_data in tqdm(enumerate(dataloader), total=len(dataloader), disable=(local_rank != 0)):
        if rng_state is None:
            rng_state = torch.get_rng_state(), torch.cuda.get_rng_state()
        else:
            torch.set_rng_state(rng_state[0])
            torch.cuda.set_rng_state(rng_state[1])

        batch = batch_data[0] if isinstance(batch_data, list) else batch_data
        idx = batch["idx"].item()

        if args.i2v:
            prompt = batch["prompts"][0]
            prompts = [prompt] * args.num_samples
            image = batch["image"].squeeze(0).unsqueeze(0).unsqueeze(2).to(device=device, dtype=torch.bfloat16)
            initial_latent = pipeline.vae.encode_to_latent(image).to(device=device, dtype=torch.bfloat16)
            initial_latent = initial_latent.repeat(args.num_samples, 1, 1, 1, 1)
            sampled_noise = draw_noise(args.num_output_frames - 1)
        else:
            prompt = batch["prompts"][0]
            extended_prompt = batch["extended_prompts"][0] if "extended_prompts" in batch else None
            prompts = [extended_prompt if extended_prompt is not None else prompt] * args.num_samples
            initial_latent = None
            sampled_noise = draw_noise(args.num_output_frames)

        video = pipeline.inference(
            noise=sampled_noise,
            text_prompts=prompts,
            return_latents=False,
            initial_latent=initial_latent,
            low_memory=low_memory,
        )

        # Scale in-place on CPU and convert to uint8 before writing to keep 240 s RAM usage low.
        video = video.cpu().mul_(255).to(torch.uint8)
        pipeline.vae.model.clear_cache()

        if idx < num_prompts:
            model_tag = "ema" if args.use_ema else "regular"
            partial_dir = os.path.join(args.output_folder, ".partial")
            os.makedirs(partial_dir, exist_ok=True)
            for sample in range(args.num_samples):
                if output_names is not None:
                    filename = output_names[idx][sample]
                elif args.save_with_index:
                    filename = f"{idx}-{sample}_{model_tag}.mp4"
                else:
                    filename = f"{prompt[:100]}-{sample}.mp4"

                # Write to .partial/ first so interrupted runs never leave half-written MP4s.
                output_path = os.path.join(args.output_folder, filename)
                partial_path = os.path.join(partial_dir, f"{os.getpid()}_{filename}")
                write_video(partial_path, video[sample].permute(0, 2, 3, 1), fps=16)
                os.replace(partial_path, output_path)


if __name__ == "__main__":
    main()
