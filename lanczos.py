#!/usr/bin/env python3
# Python 3.11: brew install python@3.11  (macOS)
# python3.11 -m venv .venv && source .venv/bin/activate
# python -m pip install imageio-ffmpeg==0.8.2
# python lanczos.py input.avi lanczos.mkv --subs input.ass
"""Upscale video to 720 lines and copy audio and subtitle tracks."""

import argparse
from pathlib import Path
import subprocess

import imageio_ffmpeg


def parser() -> argparse.ArgumentParser:
    """Build shared options for the two MKV encoders."""
    cli = argparse.ArgumentParser()
    cli.add_argument('source', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('--subs', type=Path, help='Additional ASS or SRT file')
    return cli


def command(args: argparse.Namespace, raw: tuple = ()) -> list[str]:
    """Build a no-overwrite FFmpeg command, optionally reading RGB on stdin."""
    if args.output.suffix.lower() != '.mkv' or args.output.exists():
        raise ValueError('Choose a new .mkv output path.')
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-n',
           '-loglevel', 'warning', '-stats', '-i', str(args.source.resolve())]
    if args.subs:
        cmd.extend(['-i', str(args.subs.resolve())])
    if raw:
        width, rate = raw
        cmd.extend(['-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s',
                    f'{width}x720', '-framerate', str(rate), '-i', 'pipe:0',
                    '-map', '2:v' if args.subs else '1:v'])
    else:
        cmd.extend(['-map', '0:v:0', '-vf', 'scale=-2:720:flags=lanczos'])
    cmd.extend(['-map', '0:a?', '-map', '0:s?'])
    if args.subs:
        cmd.extend(['-map', '1:s:0'])
    return cmd + ['-c:v', 'libx264', '-crf', '16', '-preset', 'medium',
                  '-pix_fmt', 'yuv420p', '-c:a', 'copy', '-c:s', 'copy',
                  '-disposition:s', '0', str(args.output.resolve())]


if __name__ == '__main__':
    subprocess.run(command(parser().parse_args()), check=True)
