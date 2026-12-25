"""Measure H14 and Core ML compute-unit settings through final RGB8."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image
import torch

from lab import candidate
from lab import d24a_model
from lab import h12
from lab import quality
from lab import verify


ROOT = Path(__file__).resolve().parents[1]
ORDERS = ('HNAG', 'NGHA', 'GANH', 'AHGN')
MODES = ('H', *d24a_model.MODES)
FRAMES = tuple(range(1, 11))
OUTPUT_RGB_SHAPE = (720, 960, 3)
BASE_SHA = 'c8f2bba80ad14cf7e9348e93c9d35efb81e0ce62'


def _hash(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def _image(prefix, frame):
    with Image.open(ROOT / 'frames' / f'{prefix}-{frame:02d}.png') as image:
        return np.array(image.convert('RGB'))


def _finish_components():
    return (candidate._FINISH + candidate._RESIZE,
            candidate._table(2560, 960), candidate._table(1920, 720))


def _body(weights):
    return candidate.load_model(weights / 'anime.pth').to('mps', dtype=torch.float16)[:-1]


def pack_input(rgb, levels):
    """Pack RGB8 as contiguous NCHW using the H14 FP16 normalization LUT."""
    verify._check_frame(rgb, (480, 640, 3))
    return levels[np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])]


def pack_residual(residual):
    """Convert Core ML's output to packed NHWC FP16 bits for Metal."""
    if (residual.shape != d24a_model.OUTPUT_SHAPE
            or residual.dtype not in (np.float16, np.float32)):
        raise ValueError('Expected a 1x48x480x640 floating-point residual')
    return np.ascontiguousarray(residual.transpose(0, 2, 3, 1), dtype=np.float16)


def _audit_residual(raw, packed):
    restored = packed.transpose(0, 3, 1, 2)
    if not np.isfinite(restored).all() or not np.array_equal(raw, restored):
        raise ValueError('Core ML output is nonfinite or not representable as FP16')
    return dict(raw_shape=list(raw.shape), raw_dtype=str(raw.dtype),
                raw_strides=tuple(raw.strides), packed_shape=list(packed.shape),
                packed_strides=tuple(packed.strides), packed_dtype=str(packed.dtype),
                finite=True, fp16_roundtrip=True)


class Predictor:
    """Run one synchronous full-frame predictor with per-stage wall times."""

    def __init__(self, mode, weights, compiled):
        torch.set_num_threads(2)
        self.mode = mode
        if mode == 'H':
            self.h14 = candidate.build(weights, 'h14')
        else:
            from coremltools.models import CompiledMLModel

            self.model = CompiledMLModel(str(compiled),
                                         compute_units=d24a_model.compute_units(mode))
            self.levels = h12.normalization_levels()
            shader, horizontal, vertical = _finish_components()
            self.finish = h12._load_bridge().Frame(
                [], [], [], shader + h12._NORMALIZE, self.levels.view(np.uint16),
                horizontal, vertical, False, False, False).finish

    def run(self, rgb, *, audit=False):
        """Return CPU RGB8, times and optional untimed interface validation."""
        start = time.perf_counter_ns()
        if self.mode == 'H':
            output = self.h14(rgb)
            end = time.perf_counter_ns()
            return output, {'total': (end - start) / 1e6}, None

        features = {'rgb': pack_input(rgb, self.levels)}
        before_predict = time.perf_counter_ns()
        predictions = self.model.predict(features)
        after_predict = time.perf_counter_ns()
        raw = predictions['residual']
        packed = pack_residual(raw)
        output = self.finish(rgb, packed.view(np.uint16))
        end = time.perf_counter_ns()
        intervals = dict(total=(end - start) / 1e6, before_predict=(before_predict - start) / 1e6,
                         predict=(after_predict - before_predict) / 1e6,
                         after_predict=(end - after_predict) / 1e6)
        checks = _audit_residual(raw, packed) if audit else None
        if checks is not None:
            source = features['rgb']
            checks.update(input_shape=tuple(source.shape), input_strides=tuple(source.strides),
                          input_dtype=str(source.dtype))
        return output, intervals, checks


def _load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _write_json(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')


def _load_frames():
    return [_image('480', frame) for frame in FRAMES]


def load(mode, weights, compiled, repeats, frame):
    """Run the requested load for tracing without writing a report."""
    predictor = Predictor(mode, weights, compiled)
    rgb = _image('480', frame)
    for _ in range(repeats):
        predictor.run(rgb)


def _worker(mode, weights, compiled, output_json, probe_path):
    predictor = Predictor(mode, weights, compiled)
    frames = _load_frames()
    references = [_image('ai', frame) for frame in FRAMES]
    reference_probe = np.load(probe_path, allow_pickle=False)
    checks = []
    timing = []
    outputs = {}
    row_errors = {}
    for index, rgb in enumerate(frames, 1):
        output, _, audit = predictor.run(rgb, audit=True)
        verify._check_frame(output, OUTPUT_RGB_SHAPE)
        if audit is not None:
            checks.append(dict(frame=index, **audit))
    for iteration in range(1, 6):
        for frame, rgb, reference in zip(FRAMES, frames, references, strict=True):
            source = rgb.copy()
            output, ms, _ = predictor.run(source)
            verify._check_frame(output, OUTPUT_RGB_SHAPE)
            if not np.array_equal(source, rgb):
                raise ValueError(f'{mode} modified input {frame}')
            digest = _hash(output)
            outputs.setdefault(frame, set()).add(digest)
            if (frame, digest) not in row_errors:
                row_errors[frame, digest] = quality.difference(output, reference)
            timing.append(dict(iteration=iteration, frame=frame, ms=ms, sha256=digest))

    source = frames[0].copy()
    verify._change_input(source, False)
    actual, _, probe_layout = predictor.run(source, audit=True)
    verify._check_frame(actual, OUTPUT_RGB_SHAPE)
    probe = dict(sha256=_hash(actual), **quality.difference(actual, reference_probe))
    if probe['sha256'] in outputs[1]:
        raise ValueError('The changed input produced the same RGB8 as the original')
    first_again, _, _ = predictor.run(frames[0])
    stable = all(len(digests) == 1 for digests in outputs.values())
    stable &= _hash(first_again) in outputs[1]
    errors = {frame: {digest: row_errors[frame, digest] for digest in sorted(digests)}
              for frame, digests in outputs.items()}
    max_error = max(probe['max_error'], *(error['max_error'] for error in row_errors.values()))
    _write_json(output_json, dict(mode=mode, quality=quality.classify(max_error),
                                 max_error=max_error, stable=stable, frames=errors,
                                 probe=probe, timing=timing,
                                 checked_layouts=checks, probe_layout=probe_layout))



def _command_output(*args):
    return subprocess.check_output(args, text=True).strip()


def _summary(rows):
    result = {}
    if rows:
        for interval in rows[0]['ms']:
            samples = [row['ms'][interval] for row in rows]
            result[interval] = dict(mean=statistics.fmean(samples),
                                    p95=float(np.percentile(samples, 95, method='linear')))
    return result


def summarize(runs):
    """Compute block and pooled contrasts and flag missing or unstable data."""
    complete = [run for run in runs if run['status'] == 'complete']
    stats = {}
    for mode in MODES:
        selected = [run for run in complete if run['mode'] == mode]
        rows = [row for run in selected for row in run['timing']]
        hashes = {}
        for row in rows:
            hashes.setdefault(row['frame'], set()).add(row['sha256'])
        probes = {run['probe']['sha256'] for run in selected}
        stable = (all(run['stable'] for run in selected)
                  and all(len(values) == 1 for values in hashes.values())
                  and len(probes) == 1) if selected else None
        worst = max((run['max_error'] for run in selected), default=None)
        stats[mode] = dict(calls=len(rows), blocks=len(selected), stable=stable, max_error=worst,
                           quality=quality.classify(worst) if worst is not None else None,
                           ms=_summary(rows))

    pairs = ('NH', 'GH', 'AH', 'AG', 'AN', 'NG')

    def differences(values):
        return {pair: values[pair[0]] - values[pair[1]]
                if all(mode in values for mode in pair) else None for pair in pairs}

    blocks = []
    for block, order in enumerate(ORDERS, 1):
        means = {run['mode']: _summary(run['timing'])['total']['mean']
                 for run in complete if run['block'] == block}
        blocks.append(dict(block=block, order=order, mean_ms=means, delta_ms=differences(means)))
    pooled = differences({mode: row['ms']['total']['mean'] for mode, row in stats.items()
                          if row['calls']})
    return dict(methods=stats, blocks=blocks, pooled_delta_ms=pooled,
                complete=len(complete) == len(ORDERS) * len(MODES))


def _preflight(weights, compiled, directory):
    import coremltools as ct

    torch.set_num_threads(2)
    body = _body(weights)
    layers = d24a_model.parameters(body)
    parameters = d24a_model.fingerprint(layers)
    stored = compiled.parent / 'parameters.json'
    if stored.exists() and _load_json(stored) != parameters:
        raise ValueError('Prepared model used different parameters')

    shader, horizontal, vertical = _finish_components()
    executor = h12.build_frame(body, shader, horizontal, vertical, return_executor=True)
    levels = h12.normalization_levels()
    finish = h12._load_bridge().Frame(
        [], [], [], shader + h12._NORMALIZE, levels.view(np.uint16),
        horizontal, vertical, False, False, False).finish
    frame4 = _image('480', 4)
    stock = candidate.build(weights, 'h14')(frame4)
    control, residual = executor.capture(frame4)
    if not np.isfinite(residual.view(np.float16)).all():
        raise ValueError('Nonfinite H14 residual')
    # Exercise the same NCHW-to-NHWC adapter on the captured H14 network output.
    nchw = residual.view(np.float16).transpose(0, 3, 1, 2).copy()
    external = finish(frame4, pack_residual(nchw).view(np.uint16))
    if not (np.array_equal(stock, control) and np.array_equal(stock, external)):
        raise ValueError('H14 residual stitching differs from the stock H14 output')
    control_checks = dict(frame=4, stock_sha256=_hash(stock), capture_rgb_sha256=_hash(control),
                          external_rgb_sha256=_hash(external), finite=True,
                          residual_sha256=_hash(residual), residual_shape=list(residual.shape),
                          residual_dtype='float16', difference=quality.difference(external, stock))

    exact = candidate.build(weights, 'h8')
    probe = _image('480', 1)
    first = exact(probe)
    if not np.array_equal(first, _image('ai', 1)):
        raise ValueError('H8 differs from the PNG reference')
    verify._change_input(probe, False)
    exact_probe = exact(probe)
    verify._check_frame(exact_probe, OUTPUT_RGB_SHAPE)
    if np.array_equal(first, exact_probe):
        raise ValueError('H8 output did not change for the probe')
    np.save(directory / 'probe.npy', exact_probe)
    plans = {mode: d24a_model.compute_plan(compiled, mode) for mode in d24a_model.MODES}
    environment = dict(macos=platform.mac_ver()[0], arch=platform.machine(),
                       chip=_command_output('sysctl', '-n', 'machdep.cpu.brand_string'),
                       python=platform.python_version(), torch=str(torch.__version__),
                       numpy=np.__version__, coremltools=ct.__version__,
                       metal_sdk=_command_output('xcrun', '--show-sdk-version'))
    return dict(checks=control_checks, parameters=parameters, plans=plans,
                environment=environment, h8_probe_sha256=_hash(exact_probe),
                weights_sha256=hashlib.sha256((weights / 'anime.pth').read_bytes()).hexdigest())


def measure(weights, compiled):
    """Run the four Latin-square blocks, preserving failed and skipped slots."""
    started = time.monotonic()
    measures = []
    stop = set()
    with tempfile.TemporaryDirectory(prefix='anime-d24a-') as working:
        directory = Path(working)
        preflight = _preflight(weights, compiled, directory)
        print('H14 stitch and Core ML plans verified', flush=True)
        for block, order in enumerate(ORDERS, 1):
            for position, mode in enumerate(order, 1):
                row = dict(block=block, order=order, position=position, mode=mode)
                if mode in stop:
                    measures.append(dict(row, status='skipped_slow_first_block'))
                    continue
                output = directory / f'{block}-{mode}.json'
                cmd = [sys.executable, '-m', 'lab.d24a', 'worker', mode, str(weights),
                       str(compiled), str(output), str(directory / 'probe.npy')]
                start = time.time_ns()
                try:
                    job = subprocess.run(cmd, cwd=ROOT, check=False, timeout=120)
                except subprocess.TimeoutExpired:
                    row['status'] = 'timeout'
                else:
                    if job.returncode == 0:
                        row.update(_load_json(output), status='complete')
                        mean = _summary(row['timing'])['total']['mean']
                        if block == 1 and mean > 250:
                            stop.add(mode)
                    else:
                        row.update(status='error', returncode=job.returncode)
                row.update(started_ns=start, ended_ns=time.time_ns())
                measures.append(row)
                message = row['status']
                if message == 'complete':
                    message += f' {mean:.3f} ms, max RGB {row["max_error"]}'
                print(f'{block}/4 {mode} {message}', flush=True)
    return dict(method='D24A', schema_version=1, base_sha=BASE_SHA,
                source_sha=_command_output('git', 'rev-parse', 'HEAD'),
                orders=ORDERS, warmups=10, repeats=5, timeout_s=120, slow_mean_ms=250,
                graph_input_shape=d24a_model.INPUT_SHAPE, graph_output_shape=d24a_model.OUTPUT_SHAPE,
                graph_dtype='float16', torch_threads=2, runs=measures,
                **preflight, summary=summarize(measures), elapsed_s=time.monotonic() - started)

def main():
    """Expose preparation, isolated workers, diagnostics and trace workloads."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('prepare')
    prepare.add_argument('weights', type=Path)
    prepare.add_argument('model_dir', type=Path)
    bench = commands.add_parser('bench')
    bench.add_argument('weights', type=Path)
    bench.add_argument('compiled', type=Path)
    bench.add_argument('output', type=Path)
    for name in ('load', 'worker'):
        command = commands.add_parser(name)
        command.add_argument('mode', choices=MODES)
        command.add_argument('weights', type=Path)
        command.add_argument('compiled', type=Path)
        if name == 'load':
            command.add_argument('--repeats', type=int, required=True)
            command.add_argument('--frame', type=int, choices=FRAMES, default=4)
        else:
            command.add_argument('output', type=Path)
            command.add_argument('probe', type=Path)
    args = parser.parse_args()
    if args.command == 'load':
        if args.repeats < 1:
            parser.error('--repeats must be positive')
        load(args.mode, args.weights, args.compiled, args.repeats, args.frame)
    elif args.command == 'worker':
        _worker(args.mode, args.weights, args.compiled, args.output, args.probe)
    elif args.command == 'bench':
        if args.output.exists():
            parser.error('Choose a new report path')
        _write_json(args.output, measure(args.weights, args.compiled))
    elif args.command == 'prepare':
        layers = d24a_model.parameters(_body(args.weights))
        d24a_model.prepare(layers, args.model_dir / 'model.mlpackage',
                           args.model_dir / 'model.mlmodelc')
        _write_json(args.model_dir / 'parameters.json', d24a_model.fingerprint(layers))


if __name__ == '__main__':
    main()
