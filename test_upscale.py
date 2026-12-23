"""Small deterministic media tests without episode files."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import av
import imageio_ffmpeg


class VideoTest(unittest.TestCase):

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.source = Path(folder.name) / 'test clip.mkv'
        self.output = self.source.with_name('result.mkv')
        self.subs = self.source.with_suffix('.srt')
        self.subs.write_text('1\n00:00:00,000 --> 00:00:00,100\nTest\n')
        subprocess.run([
            imageio_ffmpeg.get_ffmpeg_exe(), '-loglevel', 'error',
            '-f', 'lavfi', '-i', 'color=white:s=160x120:r=24:d=0.125',
            '-f', 'lavfi', '-i', 'sine=duration=0.125',
            '-map', '0:v', '-map', '1:a', '-map', '1:a',
            '-c:v', 'libx264', '-c:a', 'pcm_s16le', str(self.source),
        ], check=True)

    def check_video(self, script, *extra):
        subprocess.run([sys.executable, script, self.source, self.output,
                        '--subs', self.subs, *extra], check=True)
        with av.open(str(self.output)) as media:
            self.assertEqual(len(media.streams.audio), 2)
            self.assertEqual(len(media.streams.subtitles), 1)
            frames = list(media.decode(video=0))
            self.assertEqual(len(frames), 3)
            self.assertEqual((frames[0].width, frames[0].height), (960, 720))
            self.assertGreater(frames[0].to_ndarray(format='rgb24').mean(), 235)

    def test_lanczos(self):
        self.check_video('lanczos.py')

    @unittest.skipUnless(os.getenv('ANIME_WEIGHTS'), 'Set ANIME_WEIGHTS')
    def test_neural(self):
        self.check_video('realesrgan.py', '--weights', os.environ['ANIME_WEIGHTS'])
