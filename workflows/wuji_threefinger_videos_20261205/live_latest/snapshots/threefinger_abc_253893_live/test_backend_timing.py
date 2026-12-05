import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import sim_backend

class BackendTimingTests(unittest.TestCase):
    def test_finish_timing_survives_isaac_argument_replacement(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(sys, 'argv', ['simulator.py', '--motion_pkl', 'scene.pkl']):
                sim_backend._dump(Path(directory))
            report=json.loads((Path(directory)/'backend_timing.json').read_text())
            self.assertIn('categories', report)
            self.assertIn('stdin_idle_s', report)
