import argparse
from pathlib import Path

import imageio.v2 as imageio
import torch
import yaml

from model import TextVideoDenoiser, encode_caption


@torch.no_grad()
def generate(model, prompt, config, device, sampling_steps=100):
    model.eval()
    dcfg = config["data"]
    steps = config["diffusion"]["train_timesteps"]
    betas = torch.linspace(1e-4, 0.02, steps, device=device)
    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)

    video = torch.randn(
        1, 3, dcfg["frames"], dcfg["height"], dcfg["width"], device=device
    )
    tokens = encode_caption(prompt, dcfg["text_length"]).unsqueeze(0).to(device)
    # DDIM sampling supports fewer steps without pretending skipped steps are adjacent.
    times = torch.linspace(steps - 1, 0, max(2, sampling_steps), device=device).long().unique_consecutive()

    for index, t in enumerate(times):
        timestep = torch.full((1,), int(t.item()), device=device, dtype=torch.long)
        alpha_bar = alpha_bars[t]
        predicted_noise = model(video, timestep, tokens)
        predicted_clean = (video - torch.sqrt(1.0 - alpha_bar) * predicted_noise) / torch.sqrt(alpha_bar)
        if index + 1 < len(times):
            previous_t = times[index + 1]
            previous_alpha_bar = alpha_bars[previous_t]
            video = torch.sqrt(previous_alpha_bar) * predicted_clean + torch.sqrt(1.0 - previous_alpha_bar) * predicted_noise
        else:
            video = predicted_clean

    video = ((video.clamp(-1, 1) + 1) * 127.5).byte()
    return video[0].permute(1, 2, 3, 0).cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output", default="generated.mp4")
    parser.add_argument("--steps", type=int, default=100)
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = TextVideoDenoiser(**config["model"]).to(device)
    model.load_state_dict(checkpoint["model"])
    frames = generate(model, args.prompt, config, device, args.steps)
    imageio.mimwrite(args.output, list(frames), fps=4, codec="libx264")
    print(f"Saved video: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
