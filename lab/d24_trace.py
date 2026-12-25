"""Summarize only the model's inference events from local D24A xctrace exports."""

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET


def intervals(path, device):
    """Resolve XML reference cells and discard unrelated hardware activity."""
    tree = ET.parse(path)
    references = {item.get('id'): item for item in tree.iter() if item.get('id')}

    def resolve(item):
        return references[item.get('ref')] if item.get('ref') else item

    result = []
    for row in tree.findall('.//row'):
        def label(tag):
            item = row.find(tag)
            return '' if item is None else resolve(item).get('fmt', '')

        name = label('formatted-label')
        if device == 'ane':
            if name != 'model_main__Op0_AneInference Prediction':
                continue
        elif device == 'gpu':
            if (not name.startswith('model_main__Op0_MpsGraphInference')
                    or not label('process').lower().startswith('python (')
                    or label('gpu-channel-name') != 'Compute' or label('gpu-state') != 'Active'):
                continue
        else:
            raise ValueError(device)
        start = int(resolve(row.find('start-time')).text)
        duration = int(resolve(row.find('duration')).text)
        if start < 0 or duration < 0:
            raise ValueError('Invalid interval')
        result.append((start, start + duration))
    return sorted(result)


def union_ns(spans):
    """Count overlapping instrument intervals only once."""
    total = end = 0
    for start, stop in sorted(spans):
        total += max(0, stop - max(end, start))
        end = max(end, stop)
    return total


def summarize(folder, name):
    """Report active event counts and durations including the ten warmups."""
    ane = intervals(folder / f'{name}-ane-hw-intervals.xml', 'ane')
    gpu = intervals(folder / f'{name}-metal.xml', 'gpu')
    if not ane and not gpu:
        raise ValueError('No model events found')
    return dict(ane_predictions=len(ane), ane_durations_ns=[b - a for a, b in ane],
                ane_union_ns=union_ns(ane), gpu_compute_intervals=len(gpu),
                gpu_compute_union_ns=union_ns(gpu))


def main():
    """Summarize three traces taken with d24_energy --cycles 5."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    names = {'N': 'anime-ne', 'G': 'anime-G', 'A': 'anime-A'}
    data = {mode: summarize(args.directory, name) for mode, name in names.items()}
    with args.output.open('x') as stream:
        json.dump(dict(calls_per_mode=60, warmups_included=10, modes=data), stream, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    main()
