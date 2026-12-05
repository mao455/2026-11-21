"""Regression: dispatch preserves convex acceleration and actual concave holes."""
import unittest
from unittest.mock import patch
import numpy as np
import trimesh
import geometry
import convex_geometry
from object_geometry import make_audit, collision_approximation
from nonconvex_object_audit import ConcaveAudit


class AuditDispatchTests(unittest.TestCase):
    def test_convex_paths_and_concave_hole_with_acceleration(self):
        from geometry_acceleration import install
        pose = np.array([0., 0., .03, 1., 0., 0., 0.])
        hand = {'hand': trimesh.creation.box([.002, .002, .006])}
        objects = [trimesh.creation.box([.02] * 3),
                   trimesh.creation.cylinder(radius=.01, height=.02),
                   trimesh.creation.annulus(r_min=.004, r_max=.009, height=.004)]
        self.assertEqual([collision_approximation(obj) for obj in objects],
                         ['convexHull', 'convexHull', 'convexDecomposition'])
        audits = [make_audit(hand, obj) for obj in objects]
        self.assertIsInstance(audits[0], convex_geometry.Audit)
        self.assertIsInstance(audits[1], convex_geometry.Audit)
        self.assertIsInstance(audits[2], ConcaveAudit)
        expected = [audit.check({'hand': pose}, pose)['passed'] for audit in audits]
        self.assertEqual(expected, [False, False, True])
        with patch.object(convex_geometry.Audit, 'check', convex_geometry.Audit.check), \
             patch.object(geometry.Audit, 'check', geometry.Audit.check):
            stats = install(verify=True)
            for audit, passed in zip(audits, expected):
                self.assertEqual(audit.check({'hand': pose}, pose)['passed'], passed)
            self.assertEqual(stats['mismatches'], 0)
            wall = pose.copy(); wall[0] = .006
            self.assertFalse(audits[2].check({'hand': wall}, pose)['passed'])

    def test_small_cavity_is_not_hidden_by_absolute_volume_tolerance(self):
        obj = trimesh.creation.annulus(r_min=.0006, r_max=.004, height=.004)
        hand = {'hand': trimesh.creation.box([.0002] * 3)}
        audit = make_audit(hand, obj)
        self.assertIsInstance(audit, ConcaveAudit)
        self.assertEqual(collision_approximation(obj), 'convexDecomposition')
        pose = np.array([0., 0., .03, 1., 0., 0., 0.])
        self.assertTrue(audit.check({'hand': pose}, pose)['passed'])

    def test_invalid_solid_is_not_repaired_or_convexified(self):
        obj = trimesh.creation.box([.02] * 3); obj.invert()
        with self.assertRaisesRegex(ValueError, 'watertight oriented positive-volume'):
            make_audit({'hand': obj}, obj)


if __name__ == '__main__':
    unittest.main()
