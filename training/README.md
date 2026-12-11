# MOHSEN VIDEO AI — From-Scratch Research Starter

This folder contains a **small educational text-conditioned video diffusion model** whose weights are initialized randomly and trained from your own captioned video dataset. It does not download or wrap Wan, Sora, Stable Video Diffusion, or another pretrained video generator.

> Reality check: this is a research prototype, not a production-quality video model. A tiny model trained on a small dataset will produce low-resolution, short, often incoherent clips. Training a useful general-purpose video generator from scratch requires a large, licensed dataset and substantial multi-GPU compute. Free cloud GPUs are limited and not guaranteed.

## First target

- Text-to-video only
- 8 frames per clip
- 64 × 64 RGB training resolution
- Small 3D-convolution denoiser with timestep + byte-token caption conditioning
- DDPM noise-prediction objective
- MP4 sampling output

The first goal is to verify that the full data → training → checkpoint → sampling pipeline works. Improve resolution, temporal length, model capacity, and text encoder only after the baseline is stable.

## Repository layout

- `model.py`: randomly initialized text-conditioned 3D denoiser
- `dataset.py`: reads captioned clips from JSONL
- `train.py`: DDPM training loop and checkpointing
- `sample.py`: generates a short MP4 from a prompt
- `config.yaml`: starter settings

## Cloud setup

Use a GPU notebook or VM with Python 3.10/3.11 and a CUDA-enabled PyTorch build. A GPU with 16 GB VRAM is a more comfortable starting point; 8 GB may require smaller batches and gradient accumulation. CPU-only execution is useful for checking imports and data, but is not practical for training.

1. Clone this repository and enter `training/`.
2. Install the requirements. Install the PyTorch build matching the cloud machine's CUDA version if the default wheel is not suitable.
3. Prepare a legally usable dataset of short clips with accurate captions.
4. Create `data/train.jsonl` and `data/val.jsonl` as described below.
5. Run `python train.py --config config.yaml`.
6. Generate a sample with `python sample.py --checkpoint checkpoints/latest.pt --prompt "A red ball bouncing on a table"`.

## Dataset format

Each line in the JSONL index is one JSON object:

```json
{"video": "clips/000001.mp4", "caption": "A red ball bouncing on a wooden table"}
```

Paths are resolved relative to the JSONL file's parent directory. Keep clips short, use captions that describe visible content and motion, and ensure you have permission to use every clip. Split by source/video before creating train and validation indexes to avoid leakage.

## Important limitations

- The byte-level text embedding is deliberately simple; it is not a capable pretrained language model.
- The model operates directly on tiny RGB clips rather than a compressed video latent space. This keeps the code understandable but is inefficient.
- No pretrained weights are loaded. Random initialization means meaningful output must be learned from the dataset.
- The starter omits distributed training, robust evaluation, dataset deduplication, safety filtering, and production serving.
- The sample script uses a basic DDPM sampler. Expect slow generation and weak results until the model has been trained sufficiently.

## Next milestones

1. Validate data decoding and overfit a tiny set (for example, 8–32 clips).
2. Confirm training loss decreases and generated clips become less noisy.
3. Add a proper video VAE and a stronger text encoder trained from scratch or legally licensed for the intended use.
4. Scale to a spatiotemporal transformer / DiT, mixed precision, gradient checkpointing, and multi-GPU training.
5. Add evaluation, content filters, inference API, queueing, and a web demo.

Do not describe the model as trained or production-ready until it has actually completed training and passed evaluation.
