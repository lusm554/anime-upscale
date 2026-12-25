"""Check D24A filtering, interval arithmetic and counter failures."""

from pathlib import Path
import tempfile
import unittest
from unittest import mock

from lab import d24_energy
from lab import d24_trace


class TraceTest(unittest.TestCase):

    def test_ane_only_counts_model_predictions_and_resolves_refs(self):
        xml = """<node>
        <row><start-time>1</start-time><duration>4</duration>
        <formatted-label fmt="model_main__Op0_AneInference Load: cached"/></row>
        <row><start-time>10</start-time><duration id="2">3</duration>
        <formatted-label id="3" fmt="model_main__Op0_AneInference Prediction"/></row>
        <row><start-time>12</start-time><duration ref="2"/>
        <formatted-label ref="3"/></row></node>"""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'events.xml'
            path.write_text(xml)
            spans = d24_trace.intervals(path, 'ane')
        self.assertEqual(spans, [(10, 13), (12, 15)])
        self.assertEqual(d24_trace.union_ns(spans), 5)
        self.assertEqual(d24_trace.union_ns([]), 0)

    def test_gpu_requires_label_process_and_active_compute(self):
        row = """<row><start-time>4</start-time><duration>5</duration>
        <gpu-channel-name fmt="Compute"/><gpu-state fmt="Active"/>
        <process fmt="python (1)"/>
        <formatted-label fmt="model_main__Op0_MpsGraphInference++:Compute"/></row>"""
        rows = [row, row.replace('python', 'other'), row.replace('Active', 'Idle'),
                row.replace('Compute', 'Render'), row.replace('Op0', 'Other')]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'events.xml'
            path.write_text('<node>' + ''.join(rows) + '</node>')
            self.assertEqual(d24_trace.intervals(path, 'gpu'), [(4, 9)])

    def test_energy_distinguishes_zero_from_unavailable(self):
        lib = mock.Mock()
        lib.ReadMillijoules.side_effect = [0, 0, -1]
        with mock.patch.object(d24_energy.time, 'perf_counter', side_effect=[0.0, 1.0]):
            self.assertEqual(d24_energy._sample(lib, lambda: None)['millijoules'], 0)
        with self.assertRaises(RuntimeError):
            d24_energy._sample(lib, lambda: None)
