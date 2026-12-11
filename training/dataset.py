import json
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset
from torchvision.io import read_video
import torch.nn.functional as F

from model import encode_caption


class CaptionedVideoDataset(Dataset):
    def __init__(
        self,
        index_path: str,
        frames: int = 8,
        height: int = 64,
        width: int = 64,
        text_length: int = 128,
    ):
        self.index_path = Path(index_path).resolve()
        self.root = self.index_path.parent
        self.frames = frames
        self.height = height
        self.width = width
        self.text_length = text_length
        self.items = []
        with self.index_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                item = json.loads(line)
                if "video" not in item or "caption" not in item:
                    raise ValueError(f"Missing video/caption at {self.index_path}:{line_number}")
                self.items.append(item)
        if not self.items:
            raise ValueError(f"No examples found in {self.index_path}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        item = self.items[index]
        video_path = (self.root / item["video"]).resolve()
        if not video_path.exists():
            raise FileNotFoundError(video_path)

        video, _, info = read_video(str(video_path), pts_unit="sec", output_format="THWC")
        if video.numel() == 0:
            raise RuntimeError(f"Could not decode video: {video_path}")
        video = video.float() / 255.0
        total = video.shape[0]

        if total >= self.frames:
            start = random.randint(0, total - self.frames)
            indices = torch.linspace(start, start + self.frames - 1, self.frames).long()
        else:
            indices = torch.linspace(0, total - 1, self.frames).long()
        video = video[indices].permute(0, 3, 1, 2)[:,:3]
        video = F.interpolate(video, size=(self.height, self.width), mode="bilinear", align_corners=False)
        video = video.permute(1, 0, 2, 3).contiguous()
        video = video * 2.0 - 1.0

        tokens = encode_caption(str(item["caption"]), self.text_length)
        return {"video": video, "tokens": tokens}
