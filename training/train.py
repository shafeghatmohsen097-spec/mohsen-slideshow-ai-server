import argparse
import random
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import CaptionedVideoDataset
from model import TextVideoDenoiser


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    set_seed(config.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("WARNING: CUDA GPU not found. CPU training will be extremely slow.")

    dcfg, mcfg, tcfg = config["data"], config["model"], config["training"]
    train_set = CaptionedVideoDataset(
        dcfg["train_index"], dcfg["frames"], dcfg["height"], dcfg["width"], dcfg["text_length"]
    )
    loader = DataLoader(
        train_set, batch_size=tcfg["batch_size"], shuffle=True,
        num_workers=tcfg["num_workers"], pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    model = TextVideoDenoiser(**mcfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=tcfg["learning_rate"], weight_decay=tcfg["weight_decay"]
    )

    steps = config["diffusion"]["train_timesteps"]
    betas = torch.linspace(1e-4, 0.02, steps, device=device)
    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and tcfg["mixed_precision"]))
    accumulation = max(1, int(tcfg["gradient_accumulation"]))
    checkpoint_dir = Path(tcfg["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, tcfg["epochs"] + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running = 0.0
        progress = tqdm(loader, desc=f"Epoch {epoch}/{tcfg['epochs']}")
        for step, batch in enumerate(progress, 1):
            clean = batch["video"].to(device, non_blocking=True)
            tokens = batch["tokens"].to(device, non_blocking=True)
            timestep = torch.randint(0, steps, (clean.shape[0],), device=device)
            noise = torch.randn_like(clean)
            a_bar = alpha_bars[timestep].view(-1, 1, 1, 1, 1)
            noisy = a_bar.sqrt() * clean + (1.0 - a_bar).sqrt() * noise

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=(device.type == "cuda" and tcfg["mixed_precision"]),
            ):
                predicted_noise = model(noisy, timestep, tokens)
                loss = F.mse_loss(predicted_noise.float(), noise.float()) / accumulation

            scaler.scale(loss).backward()
            if step % accumulation == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            running += loss.item() * accumulation
            progress.set_postfix(loss=f"{running / step:.4f}")

        if len(loader) % accumulation:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": config,
        }
        torch.save(state, checkpoint_dir / "latest.pt")
        if epoch % tcfg["save_every_epochs"] == 0:
            torch.save(state, checkpoint_dir / f"epoch-{epoch:04d}.pt")

    print(f"Training finished. Checkpoints: {checkpoint_dir.resolve()}")


if __name__ == "__main__":
    main()
