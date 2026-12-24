"""Check FP16 convolution variants against H2 on the grid frame."""

import json
from pathlib import Path
import sys
from unittest import mock

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as fn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import candidate


def _diff(a, b):
    return int(np.count_nonzero(a.cpu().numpy() != b.cpu().numpy()))


@torch.inference_mode()
def main(weights: Path):
    """Probe each bias on baseline activations, then pad the first convolution."""
    torch.set_num_threads(2)
    rgb = np.array(Image.open(ROOT / 'frames/480-04.png').convert('RGB'))
    model = candidate.load_model(weights / 'anime.pth')
    with mock.patch.object(candidate, 'load_model', return_value=model):
        run = candidate.build(weights, 'gpu')
    reference = run(rgb)
    x = torch.from_numpy(rgb).to('mps', dtype=torch.float16).permute(2, 0, 1)[None] / 255
    bias_diff = []
    for i in range(0, 34, 2):
        conv = model[i]
        baseline = conv(x)
        separate = fn.conv2d(x, conv.weight, padding=1) + conv.bias.view(1, 64, 1, 1)
        bias_diff.append(_diff(baseline, separate))
        x = model[i + 1](baseline)

    padding = {}
    for channels in (4, 8, 16):
        def extend(tensor):
            padded = fn.pad(tensor, (0, 0, 0, 0, 0, channels - 3))
            return padded.contiguous(memory_format=torch.channels_last)

        def replace(conv, inputs, output):
            alt = fn.conv2d(extend(inputs[0]), extend(conv.weight), conv.bias, padding=1)
            padding[channels] = {'conv_diff': _diff(output, alt)}
            return alt

        handle = model[0].register_forward_hook(replace)
        try:
            padding[channels]['rgb_bytes'] = int(np.count_nonzero(run(rgb) != reference))
        finally:
            handle.remove()
    result = dict(frame=4, torch=torch.__version__, separate_bias_diff=bias_diff,
                  padded_channels=padding)
    path = ROOT / 'lab/results/03/probe.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + '\n')
    print(result)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
