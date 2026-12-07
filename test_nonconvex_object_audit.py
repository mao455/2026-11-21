"""CPU geometry regressions for the independent nonconvex measured-state audit."""
from __future__ import annotations

import hashlib
from pathlib import Path
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

import nonconvex_object_audit as implementation
from nonconvex_object_audit import ConcaveAudit, SolidDistance


def pose(x=0., y=0., z=.03):
    return np.array([x, y, z, 1., 0., 0., 0.])


def transformed_pose(transform, value):
    original = np.eye(4)
    original[:3, :3] = Rotation.from_quat(value[[4, 5, 6, 3]]).as_matrix()
    original[:3, 3] = value[:3]
    result = transform @ original
    quaternion = Rotation.from_matrix(result[:3, :3]).as_quat()
    return np.r_[result[:3, 3], quaternion[[3, 0, 1, 2]]]


class NonconvexObjectAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.box = trimesh.creation.box(extents=[.02] * 3)
        cls.hand = trimesh.creation.box(extents=[.01] * 3)

    def box_audit(self, hand=None):
        return ConcaveAudit({'hand': self.hand if hand is None else hand}, self.box)

    def test_hole_stays_empty_and_ring_wall_is_solid(self):
        annulus = trimesh.creation.annulus(r_min=.004, r_max=.009, height=.004, sections=32)
        hand = trimesh.creation.box(extents=[.002, .002, .006])
        audit = ConcaveAudit({'hand': hand}, annulus)
        depths = audit.distance([[0., 0., 0.], [.006, 0., 0.]])
        self.assertLess(depths[0], 0.)
        self.assertGreater(depths[1], .001)
        self.assertTrue(audit.check({'hand': pose()}, pose())['passed'])
        wall = audit.check({'hand': pose(x=.006)}, pose())
        self.assertFalse(wall['passed'])
        self.assertEqual(wall['hand_object_intrusion_links'], ['hand'])

    def test_contact_tolerance_allows_point_two_mm_but_rejects_point_five_one(self):
        audit = self.box_audit()
        tolerated = audit.check({'hand': pose(x=.0148)}, pose())
        penetrating = audit.check({'hand': pose(x=.01449)}, pose())
        self.assertTrue(tolerated['passed'])
        self.assertFalse(penetrating['passed'])
        self.assertEqual(tolerated['tolerance_m'], .0005)
        self.assertEqual(penetrating['hand_object_intrusion_links'], ['hand'])

    def test_hand_wholly_inside_object_is_rejected(self):
        audit = self.box_audit(trimesh.creation.box(extents=[.005] * 3))
        result = audit.check({'hand': pose()}, pose())
        self.assertFalse(result['passed'])
        self.assertEqual(result['hand_object_intrusion_links'], ['hand'])

    def test_object_wholly_inside_closed_hand_is_rejected(self):
        audit = self.box_audit(trimesh.creation.box(extents=[.04] * 3))
        result = audit.check({'hand': pose()}, pose())
        self.assertFalse(result['passed'])
        self.assertEqual(result['hand_object_intrusion_links'], ['hand'])
        self.assertIn('hand', audit.audit.hand_distances)

    def test_crossing_triangle_is_rejected_even_with_every_vertex_outside(self):
        hand = trimesh.Trimesh(vertices=[[-.03, -.03, 0.], [.03, -.03, 0.], [0., .03, 0.]],
                               faces=[[0, 1, 2]], process=False)
        audit = self.box_audit(hand)
        self.assertTrue((audit.distance(hand.vertices) < 0.).all())
        result = audit.check({'hand': pose()}, pose())
        self.assertFalse(result['passed'])
        self.assertEqual(result['hand_object_intrusion_links'], ['hand'])

    def test_common_rigid_transform_preserves_hand_object_decision(self):
        audit = self.box_audit()
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_euler('xyz', [.3, -.2, .7]).as_matrix()
        transform[:3, 3] = [.2, -.1, .3]
        for x in [.0148, .01449]:
            with self.subTest(x=x):
                original = audit.check({'hand': pose(x=x)}, pose())
                changed = audit.check({'hand': transformed_pose(transform, pose(x=x))},
                                      transformed_pose(transform, pose()))
                self.assertEqual(original['passed'], changed['passed'])
                self.assertEqual(original['hand_object_intrusion_links'],
                                 changed['hand_object_intrusion_links'])

    def test_hand_and_object_table_rules_retain_half_mm_tolerance(self):
        audit = self.box_audit()
        for intrusion, expected in [(.0004, True), (.0006, False)]:
            with self.subTest(body='hand', intrusion=intrusion):
                result = audit.check({'hand': pose(x=.05, z=.005-intrusion)}, pose())
                self.assertEqual(result['passed'], expected)
                self.assertAlmostEqual(result['hand_table_min_z'], -intrusion)
                self.assertEqual(result['hand_object_intrusion_links'], [])
            with self.subTest(body='object', intrusion=intrusion):
                result = audit.check({'hand': pose(x=.05)}, pose(z=.01-intrusion))
                self.assertEqual(result['passed'], expected)
                self.assertAlmostEqual(result['object_min_z'], -intrusion)
                self.assertEqual(result['hand_object_intrusion_links'], [])

    def test_thin_solid_without_reference_witness_fails_at_construction(self):
        # The reference's fixed 1 mm inward offsets land only 0.2 mm from
        # the opposite face, below the required 0.5 mm witness interior depth.
        thin = trimesh.creation.box(extents=[.0012] * 3)
        with self.assertRaisesRegex(ValueError, 'No verified interior containment witness'):
            ConcaveAudit({'hand': self.hand}, thin)

    def test_open_inverted_and_multiple_connected_solids_are_rejected(self):
        opened = self.box.copy()
        opened.update_faces(np.arange(len(opened.faces)-1))
        inverted = self.box.copy()
        inverted.invert()
        second = self.box.copy()
        second.apply_translation([.04, 0., 0.])
        disconnected = trimesh.util.concatenate([self.box, second])
        for obj in [opened, inverted]:
            with self.subTest(kind='invalid solid'), self.assertRaisesRegex(ValueError, 'watertight oriented positive-volume'):
                ConcaveAudit({'hand': self.hand}, obj)
        with self.assertRaisesRegex(ValueError, 'one connected'):
            ConcaveAudit({'hand': self.hand}, disconnected)

    def test_invalid_tolerance_pose_and_missing_body_fail_closed(self):
        for tolerance in [0., -.0001, .0006, float('nan'), float('inf'), True]:
            with self.subTest(tolerance=tolerance), self.assertRaisesRegex(ValueError, 'tolerance'):
                ConcaveAudit({'hand': self.hand}, self.box, tolerance=tolerance)
        audit = self.box_audit()
        with self.assertRaisesRegex(ValueError, 'Missing measured body pose'):
            audit.check({}, pose())
        with self.assertRaisesRegex(ValueError, 'finite'):
            audit.check({'hand': pose(x=float('nan'))}, pose())
        with self.assertRaisesRegex(ValueError, 'nonzero quaternion'):
            audit.check({'hand': pose()}, np.zeros(7))

    def test_owned_geometry_prevents_stale_bvh_after_caller_mutation(self):
        obj, hand = self.box.copy(), self.hand.copy()
        audit = ConcaveAudit({'hand': hand}, obj)
        obj.apply_translation([10., 0., 0.])
        hand.apply_translation([10., 0., 0.])
        self.assertFalse(audit.check({'hand': pose()}, pose())['passed'])
        self.assertAlmostEqual(float(audit.object_mesh.bounds.mean(0)[0]), 0.)

    def test_reference_block_remains_verbatim(self):
        raw = Path(implementation.__file__).read_text()
        block = raw.split('# BEGIN verbatim reference kernel and classes.\n', 1)[1]
        block = block.split('# END verbatim reference kernel and classes.', 1)[0]
        # The final newline separates the copied block from the end marker.
        self.assertEqual(hashlib.sha256(block[:-1].encode()).hexdigest(),
                         implementation.COPIED_SOURCE_SHA256)

    def test_native_dagger_object_remains_nonconvex_and_auditable(self):
        # Optional integration regression when run inside the full FingerEye
        # workspace; the copied package does not depend on the external object.
        parents = Path(__file__).resolve().parents
        path = (parents[4] / 'FingerEyeLab/assets/objects/manifest_native_obj/abc_268985_native.obj'
                if len(parents) > 4 else None)
        if path is None or not path.exists():
            self.skipTest('Original DAgger object is not included in this package location')
        obj = trimesh.load_mesh(path, process=True)
        audit = ConcaveAudit({'hand': trimesh.creation.box(extents=[.001] * 3)}, obj)
        self.assertGreater((obj.convex_hull.volume-obj.volume)/obj.convex_hull.volume, .4)
        self.assertGreater(len(audit.audit.witnesses), 0)
        self.assertTrue(audit.check({'hand': pose(x=.1)}, pose())['passed'])
        candidates = obj.triangles_center-obj.face_normals*.001
        inside = candidates[int(np.argmax(audit.distance(candidates)))]
        result = audit.check({'hand': pose(*inside[:2], z=float(inside[2]+.03))}, pose())
        self.assertFalse(result['passed'])


if __name__ == '__main__':
    unittest.main()
