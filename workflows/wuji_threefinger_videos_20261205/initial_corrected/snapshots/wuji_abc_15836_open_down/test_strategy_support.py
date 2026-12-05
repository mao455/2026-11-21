"""Contact support reports preserve selected source digit identities."""
import unittest
from types import SimpleNamespace
import numpy as np
from scipy.spatial import cKDTree
import trimesh
from strategy import _S3_VOLUME


class SurfaceSupportTests(unittest.TestCase):
    def test_two_and_three_contacts_report_their_selected_digit(self):
        for fingers in [('index', 'thumb'), ('finger4', 'finger2', 'finger5')]:
            with self.subTest(fingers=fingers):
                mesh = trimesh.creation.box([.002] * 3)
                robot = SimpleNamespace(
                    selected_patches=[dict(finger=f, surface_link=f) for f in fingers],
                    surfaces={f: mesh for f in fingers},
                    fk=lambda q: {f: np.eye(4) for f in fingers})
                volume = _S3_VOLUME.__new__(_S3_VOLUME)
                volume.robot = robot
                volume.boundary = np.asarray(mesh.vertices) + [.003, 0., 0.]
                volume.tree = cKDTree(volume.boundary)
                rows = volume.support(np.zeros(6))
                self.assertEqual([r['digit'] for r in rows], list(fingers))
                self.assertTrue(all(np.isfinite(r['gap_m']) for r in rows))


if __name__ == '__main__':
    unittest.main()
