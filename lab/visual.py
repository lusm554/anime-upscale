"""Visually Lossless checks outside the timed frame path."""

import hashlib
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image

import verify

LIMITS = dict(max_error=5, psnr_db=50.0, ssim=0.999, lpips=0.001,
              temporal_rmse=255 * 10 ** (-50 / 20))
STARTS = (0, 372, 744)
LENGTH = 24


def passes(row):
    """Apply all four inclusive limits, treating an exact match as infinite PSNR."""
    psnr = row['psnr_db']
    return (0 <= row['max_error'] <= LIMITS['max_error']
            and ((psnr is None and row['max_error'] == 0)
                 or (psnr is not None and math.isfinite(psnr) and psnr >= LIMITS['psnr_db']))
            and LIMITS['ssim'] <= row['ssim'] <= 1
            and 0 <= row['lpips'] <= LIMITS['lpips'])


def temporal_rmse(previous, current):
    """RMS of the temporal difference of signed RGB errors, in 8-bit levels."""
    change = current.astype(np.float64) - previous
    return float(np.sqrt(np.mean(change * change)))


def accepted(report):
    """Recompute the gate, including video coverage. Never trust a saved flag."""
    frames = report['frames']
    video = report['video']
    if (report['limits'] != LIMITS or [r['frame'] for r in frames] != list(range(1, 11))
            or not all(passes(r) for r in [*frames, report['probe']])
            or [r['frame'] for r in video] != [s + i for s in STARTS for i in range(LENGTH)]):
        return False
    for row in video:
        if not passes(row):
            return False
        if row['frame'] not in STARTS and not 0 <= row['temporal_rmse'] <= LIMITS['temporal_rmse']:
            return False
    return True


def check_run(report, run):
    """Bind a timing run to the previously scored ten frames and changed input."""
    if (not accepted(report) or report['method'] != run['method']
            or [row['sha256'] for row in report['frames']] != run['sha256']
            or report['probe']['sha256'] != run['probe_sha256']):
        raise ValueError('Timing outputs differ from qualified Visually Lossless outputs')


def _metrics():
    import lpips
    from skimage.metrics import structural_similarity
    import torch

    # The pinned wheel stores legacy PyTorch calibration weights. Read only
    # the five raw float arrays after verifying the exact layout by digest.
    raw = (Path(lpips.__file__).parent / 'weights/v0.1/alex.pth').read_bytes()
    expected = 'df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0'
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError('Unexpected LPIPS v0.1 AlexNet calibration file')
    net = lpips.LPIPS(net='alex', version='0.1', pretrained=False, verbose=False).eval().cpu()
    with torch.no_grad():
        for layer, offset in zip(net.lins, (4721, 1369, 2145, 3689, 4985), strict=True):
            weight = layer.model[1].weight
            values = np.frombuffer(raw, '<f4', count=weight.numel(), offset=offset)
            weight.copy_(torch.from_numpy(values.copy()).reshape_as(weight))

    def tensor(rgb):
        return torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 127.5 - 1

    @torch.inference_mode()
    def score(output, expected):
        error = output.astype(np.int16) - expected.astype(np.int16)
        mse = float(np.mean(np.square(error, dtype=np.float64)))
        similarity = structural_similarity(output, expected, channel_axis=2, data_range=255,
                                           gaussian_weights=True, sigma=1.5,
                                           use_sample_covariance=False)
        distance = net(tensor(output), tensor(expected)).item()
        return dict(sha256=hashlib.sha256(output.tobytes()).hexdigest(),
                    reference_sha256=hashlib.sha256(expected.tobytes()).hexdigest(),
                    max_error=int(np.abs(error).max()),
                    psnr_db=10 * math.log10(255**2 / mse) if mse else None,
                    ssim=float(similarity), lpips=distance), error

    return score


def _video(path):
    import av

    with av.open(str(path)) as source:
        for index, frame in enumerate(source.decode(video=0)):
            if not any(start <= index < start + LENGTH for start in STARTS):
                continue
            if (frame.width, frame.height) != (1920, 1920):
                raise ValueError('Unexpected comparison video layout')
            # player.js orig: bottom left 640x480.
            yield index, frame.to_ndarray(format='rgb24')[1440:1920, :640].copy()


def _predict(run, rgb):
    work = rgb.copy()
    output = run(work)
    verify._check_frame(output, (720, 960, 3))
    if not np.array_equal(work, rgb):
        raise ValueError('Input modified')
    return output.copy()


def evaluate(repo: Path, weights: Path, method: str):
    """Check all stills and the changed probe, then video for surviving methods."""
    sys.path.insert(0, str(repo.resolve()))
    import candidate

    def image(name):
        with Image.open(repo / 'frames' / name) as source:
            return np.array(source.convert('RGB'))

    run = candidate.build(weights, method)
    exact = candidate.build(weights, 'h8')
    score = _metrics()
    rows = []
    for i in range(1, 11):
        rgb = image(f'480-{i:02}.png')
        row, _ = score(_predict(run, rgb), image(f'ai-{i:02}.png'))
        rows.append(dict(frame=i, **row))
    changed = image('480-01.png')
    verify._change_input(changed, False)
    probe, _ = score(_predict(run, changed), _predict(exact, changed))
    if (probe['sha256'] == rows[0]['sha256']
            or hashlib.sha256(_predict(run, image('480-01.png')).tobytes()).hexdigest()
            != rows[0]['sha256']):
        raise ValueError('Input change or restoration failed')
    video = []
    report = dict(method=method, limits=LIMITS, frames=rows, probe=probe, video=video,
                  lpips_model='alex-v0.1', ssim_window='RGB Gaussian sigma=1.5 population')
    if all(passes(row) for row in [*rows, probe]):
        previous = None
        for index, rgb in _video(repo / 'media' / 'compare.mp4'):
            row, error = score(_predict(run, rgb), _predict(exact, rgb))
            change = None if index in STARTS else temporal_rmse(previous, error)
            video.append(dict(frame=index, temporal_rmse=change, **row))
            previous = error
        if len(video) != LENGTH * len(STARTS):
            raise ValueError('Incomplete clip')
    report['accepted'] = accepted(report)
    return report


if __name__ == '__main__':
    import argparse
    import json

    import gpu_queue

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights', type=Path)
    parser.add_argument('method')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new report path')
    with gpu_queue.reserve():
        result = evaluate(Path(__file__).resolve().parents[1], args.weights, args.method)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(args.method, result['accepted'], len(result['video']))
