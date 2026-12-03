#!/bin/bash
# Download the base model and the three backbones used in the paper (none of them is redistributed here).
# Expected sha256 (Hugging Face LFS oid) in the comments.
set -e
mkdir -p checkpoints

# Wan2.1-T2V-1.3B (text encoder, VAE, base DiT config):
#   Wan2.1_VAE.pth                  38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981
#   models_t5_umt5-xxl-enc-bf16.pth 7cace0da2b446bbbbc57d031ab6cf163a3d59b366da94e5afe36745b746fd81d
#   config.json                     ab37994c43740513f94b3ba6233a784035a67b43c8cde83c8f31aa90468c67ce
huggingface-cli download Wan-AI/Wan2.1-T2V-1.3B --local-dir wan_models/Wan2.1-T2V-1.3B

# Self Forcing (DMD)                                    a0413986d9734e02c09504e1520f5697ba6df731bb2f0f35577485e9cc8f56a3
huggingface-cli download gdhe17/Self-Forcing checkpoints/self_forcing_dmd.pt --local-dir .

# Causal Forcing (chunkwise)                            cf75ee5cc6f4e2e336c59c973f5544655d8f0aa481761efe6de1b9cb2eb0cd9d
huggingface-cli download zhuhz22/Causal-Forcing chunkwise/causal_forcing.pt --local-dir checkpoints/causal_forcing_tmp
mv checkpoints/causal_forcing_tmp/chunkwise/causal_forcing.pt checkpoints/causal_forcing_chunkwise.pt
rm -rf checkpoints/causal_forcing_tmp

# LongLive (base generator + LoRA)                      10a2aa8fcf89c77d9033f4c117405412a690e289625766619d293f0c5a208ee7 / c4e43b87d62d4b0614b496773639f1ab170a7ee486dc23407901e9d3a5ebc07a
huggingface-cli download Efficient-Large-Model/LongLive-1.3B models/longlive_base.pt models/lora.pt --local-dir checkpoints/longlive_tmp
mkdir -p checkpoints/longlive
mv checkpoints/longlive_tmp/models/longlive_base.pt checkpoints/longlive_tmp/models/lora.pt checkpoints/longlive/
rm -rf checkpoints/longlive_tmp
