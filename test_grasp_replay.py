"""Focused replay invariants, plus independent checks against saved physics rows."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from grasp_replay import (DEFAULT_MANIFEST, bottom_heights, first_lift_frame,
                          joint_indices, load_catalog)


class ReplayTests(unittest.TestCase):
    def test_first_frame_requires_both_lift_and_clearance(self):
        poses = np.zeros((5, 7)); poses[:, 3] = 1
        poses[:, 2] = [.003, .01299, .013, .014, .015]
        initial = [0, 0, .003, 1, 0, 0, 0]
        # Lift alone is insufficient; touching the tabletop is insufficient.
        self.assertEqual(first_lift_frame(poses, initial, [0, .01, 0, .001, .002], 0), 3)
        self.assertIsNone(first_lift_frame(poses, initial, [-1]*5, 0))

    def test_named_mapping_does_not_assume_urdf_order(self):
        self.assertEqual(joint_indices(['finger', 'base_x'], ['base_x', 'finger']).tolist(), [1, 0])
        with self.assertRaises(ValueError):
            joint_indices(['finger', 'finger'], ['base_x', 'finger'])
        with self.assertRaises(ValueError):
            joint_indices(['finger'], ['base_x', 'finger'])

    def test_bottom_tracks_rotation_and_translation(self):
        vertices = np.array([[0, 0, 0], [0, 0, 2], [1, 0, 0], [0, 1, 0]])
        poses = np.zeros((2, 7)); poses[:, 2] = 4
        poses[0, 3:] = [1, 0, 0, 0]
        poses[1, 3:] = Rotation.from_euler('x', np.pi).as_quat()[[3,0,1,2]]
        np.testing.assert_allclose(bottom_heights(vertices, poses), [4, 2])

    def test_missing_success_is_reported_without_rescoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'collection.json'
            p.write_text(json.dumps({'successes': [
                {'success': True, 'name': 'missing_run', 'hand':'wuji',
                 'object_id':'abc_missing', 'episode':'missing'},
                {'success':False, 'name':'failure', 'hand':'wuji',
                 'object_id':'abc_fail', 'episode':'missing'}]}))
            entries, episodes, missing = load_catalog(p)
            self.assertEqual(len(entries), 1)
            self.assertEqual(episodes, [])
            self.assertEqual(missing[0]['object_id'], 'abc_missing')
            self.assertIn('TRAJECTORY_MISSING', missing[0]['reason'])

    def test_real_default_frames_against_independent_steps(self):
        if not DEFAULT_MANIFEST.exists():
            self.skipTest('Local experiment collection unavailable')
        entries, episodes, missing = load_catalog(DEFAULT_MANIFEST)
        self.assertEqual(len(entries), len(episodes))
        self.assertEqual(missing, [])
        for ep in episodes:
            with self.subTest(episode=ep.entry['name']):
                i = ep.default_frame
                self.assertIsNotNone(i)
                pose = ep.data['object_pose']
                initial = ep.data['scene']['initial_object_pose']
                table = ep.data['scene']['robot_description']['table_z']
                self.assertGreaterEqual(pose[i, 2]-initial[2], .010)
                self.assertGreater(ep.bottom_z[i], table)
                self.assertFalse(np.any((pose[:i,2]-initial[2] >= .010) & (ep.bottom_z[:i] > table)))
                # Compare saved simulator rows, not data derived by the viewer.
                wanted = {int(ep.data['step'][j]):j for j in [0, i-1, i, len(pose)-1]}
                checked = []
                with (ep.path/'steps.jsonl').open() as stream:
                    for line in stream:
                        row = json.loads(line)
                        if row['step'] in wanted:
                            j = wanted[row['step']]
                            np.testing.assert_array_equal(ep.data['actual_q'][j], row['actual_q'])
                            np.testing.assert_array_equal(pose[j], row['object_pose'])
                            self.assertAlmostEqual(ep.bottom_z[j], row['penetration']['object_min_z'], places=9)
                            checked.append(j)
                self.assertEqual(len(checked), 4)


if __name__ == '__main__':
    unittest.main()
