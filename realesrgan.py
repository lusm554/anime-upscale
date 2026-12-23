#!/usr/bin/env python3
# Install uv: brew install uv (macOS) or https://docs.astral.sh/uv/
# From the repository root: uv sync --locked --extra neural
# curl -fL -O https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth
# uv run --locked --extra neural realesrgan.py input.avi neural.mkv --subs input.ass
"""Stream square-pixel CFR video through Real-ESRGAN AnimeVideo v3."""

import hashlib
import io
from pathlib import Path
import subprocess

import av
import numpy as np
from PIL import Image
import torch
from torch import nn

import lanczos

_CHECKSUM = 'b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d'


def load_model(path: Path) -> nn.Module:
    """Load the official 16-block SRVGG checkpoint on CPU."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != _CHECKSUM:
        raise ValueError('Unexpected checkpoint. Download AnimeVideo v3 again.')
    state = torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)
    weights = state.get('params_ema', state.get('params', state))
    layers = [nn.Conv2d(3, 64, 3, padding=1), nn.PReLU(64)]
    for _ in range(16):
        layers.extend([nn.Conv2d(64, 64, 3, padding=1), nn.PReLU(64)])
    layers.extend([nn.Conv2d(64, 48, 3, padding=1), nn.PixelShuffle(4)])
    model = nn.Sequential(*layers)
    model.load_state_dict({k.removeprefix('body.'): v
                           for k, v in weights.items()})
    return model.eval().to(memory_format=torch.channels_last)


@torch.inference_mode()
def upscale(model: nn.Module, rgb: np.ndarray, width: int) -> Image.Image:
    """Restore the 4x residual over the input and resize to 720 lines."""
    tensor = torch.from_numpy(rgb).float().permute(2, 0, 1)[None] / 255
    base = nn.functional.interpolate(tensor, scale_factor=4, mode='nearest')
    result = (model(tensor) + base).clamp(0, 1).mul(255).round().byte()
    pixels = result[0].permute(1, 2, 0).numpy()
    return Image.fromarray(pixels).resize((width, 720), Image.Resampling.LANCZOS)


def main() -> None:
    """Decode one frame at a time and send restored RGB to FFmpeg."""
    cli = lanczos.parser()
    cli.add_argument('--weights', type=Path,
                     default=Path('realesr-animevideov3.pth'))
    args = cli.parse_args()
    model = load_model(args.weights)
    with av.open(str(args.source.resolve())) as media:
        video = media.streams.video[0]
        if video.sample_aspect_ratio not in (None, 1) or not video.average_rate:
            cli.error('Expected square pixels and a known constant frame rate.')
        width = 2 * round(360 * video.width / video.height)
        cmd = lanczos.command(args, (width, video.average_rate))
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            for frame in media.decode(video=0):
                rgb = frame.to_ndarray(format='rgb24')
                encoder.stdin.write(upscale(model, rgb, width).tobytes())
        if encoder.returncode:
            raise subprocess.CalledProcessError(encoder.returncode, cmd)


if __name__ == '__main__':
    main()
