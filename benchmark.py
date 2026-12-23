"""Benchmark the ten RGB inputs on Apple Silicon. See BENCHMARK.md."""

import argparse
import hashlib
import json
from pathlib import Path
import resource
import threading
import time

import av
import numpy as np
from PIL import Image

_HASHES = {
    'apisr.pth': '3b0d2b3a3c0461ac17d00f4f32240666fb832b738ea5a48449b1acf07fbb07e5',
    'jan.onnx': 'ded46591ddfaeb22b3daaf84ad7b36838335aa3efca66acfa36177ce4ab21eb5',
}


def lanczos(rgb):
    """Use FFmpeg's swscale in RGB without any video encoding."""
    frame = av.VideoFrame.from_ndarray(rgb, format='rgb24')
    return frame.reformat(960, 720, interpolation='LANCZOS').to_ndarray()


def neural(method, folder):
    """Prepare a single FP16 MPS predictor and count its parameters."""
    import torch
    from torch.nn import functional as fn

    from realesrgan import load_model

    torch.set_num_threads(2)
    if method == 'esr':
        model = load_model(folder / 'anime.pth').to('mps', dtype=torch.float16)
        count = sum(p.numel() for p in model.parameters())

        def predict(x):
            return model(x) + fn.interpolate(x, scale_factor=4)
    else:
        path = folder / ('jan.onnx' if method == 'jan' else 'apisr.pth')
        if hashlib.sha256(path.read_bytes()).hexdigest() != _HASHES[path.name]:
            raise ValueError('Unexpected weights')
        if method == 'jan':
            import onnx
            graph = onnx.load(path, load_external_data=False).graph
            params = {v.name: torch.from_numpy(onnx.numpy_helper.to_array(v).copy())
                      for v in graph.initializer if v.name != 'val_22'}
        else:
            params = torch.load(path, map_location='cpu',
                                weights_only=True)['model_state_dict']
        count = sum(p.numel() for p in params.values())
        weights = {k: v.to('mps', dtype=torch.float16) for k, v in params.items()}

        def conv(x, name):
            return fn.conv2d(x, weights[name + '.weight'],
                             weights[name + '.bias'], padding=1)

        def compact(x):
            y = x
            for i in range(17):
                y = fn.prelu(conv(y, f'body.{2*i}'), weights[f'val_{5+i}'].flatten())
            return fn.pixel_shuffle(conv(y, 'body.34'), 2) + fn.interpolate(x, scale_factor=2)

        def rrdb(x):
            # APISR RRDB uses nested residuals at two different depths.
            stem = conv(fn.pixel_unshuffle(x, 2), 'conv_first')
            y = stem
            for block in range(6):
                skip = y
                for dense in range(1, 4):
                    prefix = f'body.{block}.rdb{dense}.conv'
                    features = y
                    for i in range(1, 5):
                        extra = fn.leaky_relu(conv(features, prefix + str(i)), 0.2)
                        features = torch.cat([features, extra], dim=1)
                    y = y + 0.2 * conv(features, prefix + '5')
                y = skip + 0.2 * y
            y = stem + conv(y, 'conv_body')
            for name in ['conv_up1', 'conv_up2']:
                y = fn.leaky_relu(conv(fn.interpolate(y, scale_factor=2), name), 0.2)
            return conv(fn.leaky_relu(conv(y, 'conv_hr'), 0.2), 'conv_last')

        predict = compact if method == 'jan' else rrdb

    @torch.inference_mode()
    def transform(rgb):
        x = torch.from_numpy(rgb).to('mps', dtype=torch.float16)
        y = predict(x.permute(2, 0, 1)[None] / 255)
        pixels = y[0].permute(1, 2, 0).clamp(0, 1).mul(255).round().byte()
        result = pixels.contiguous().cpu().numpy()
        return np.asarray(Image.fromarray(result).resize((960, 720), Image.Resampling.LANCZOS))

    return transform, count


def main():
    """Time serial, synchronized RGB-to-RGB calls in one fresh process."""
    parser = argparse.ArgumentParser()
    parser.add_argument('method', choices=['lanczos', 'esr', 'jan', 'apisr'])
    parser.add_argument('weights', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    frames = [np.array(Image.open(f'frames/480-{i:02}.png').convert('RGB'))
              for i in range(1, 11)]
    if args.method == 'lanczos':
        run, count = lanczos, 0
    else:
        run, count = neural(args.method, args.weights)
    for rgb in frames:
        run(rgb)
    samples = []
    for _ in range(5):
        for rgb in frames:
            cpu = time.process_time_ns()
            start = time.perf_counter_ns()
            output = run(rgb)
            elapsed = time.perf_counter_ns() - start
            cpu = time.process_time_ns() - cpu
            assert output.shape == (720, 960, 3)
            samples.append([elapsed / 1e6, cpu / 1e6])
    # Sample live tensor memory in a separate pass to avoid timing the sampler.
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_tensor = 0
    driver = 0
    if count:
        import torch
        driver = torch.mps.driver_allocated_memory()
        stop = threading.Event()

        def sample():
            nonlocal peak_tensor
            while not stop.is_set():
                peak_tensor = max(peak_tensor, torch.mps.current_allocated_memory())
                stop.wait(0.001)

        worker = threading.Thread(target=sample)
        worker.start()
        try:
            for rgb in frames:
                run(rgb)
        finally:
            stop.set()
            worker.join()
    stats = dict(method=args.method, parameters=count, driver_bytes=driver,
                 rss_bytes=rss, peak_tensor_bytes=peak_tensor,
                 wall_cpu_ms=samples)
    (args.output / (args.method + '.json')).write_text(json.dumps(stats, indent=2) + '\n')
    for i, rgb in enumerate(frames, 1):
        Image.fromarray(run(rgb)).save(args.output / f'{args.method}-{i:02}.png')
    print(args.method, count, np.mean(samples, axis=0), driver, stats['rss_bytes'])


if __name__ == '__main__':
    main()
