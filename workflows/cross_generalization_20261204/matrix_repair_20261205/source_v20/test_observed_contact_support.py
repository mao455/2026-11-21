"""A convex collision envelope must not invent a contact across a notch."""
import unittest
import numpy as np
from contact_intent import ObservedContactSupport

class ContactSupportTests(unittest.TestCase):
    def setUp(self):
        # Two disconnected occupied arms. Their convex hull fills the gap.
        self.points=np.array([[x,y,z] for x in [-.01,.01] for y in [-.001,0.,.001] for z in [.003,.004,.005]])
    def test_convex_bridge_is_rejected(self):
        model=ObservedContactSupport(dict(rgb_occupied_points=self.points))
        report=model.report([[0.,0.,.004]])
        self.assertFalse(report['passed'])
        self.assertAlmostEqual(report['distance_m'][0],.0095)
    def test_observed_voxel_face_is_supported(self):
        model=ObservedContactSupport(dict(rgb_occupied_points=self.points))
        self.assertTrue(model.report([[.0105,0.,.004]])['passed'])
        np.testing.assert_allclose(model.offsets([[.011,0.,.004]]),[[.0005,0.,0.]])
    def test_scene_translation_preserves_support(self):
        shift=np.array([.15,-.1,.2]);query=np.array([[0.,0.,.004],[.0105,0.,.004]])
        a=ObservedContactSupport(dict(rgb_occupied_points=self.points))
        b=ObservedContactSupport(dict(rgb_occupied_points=self.points+shift))
        np.testing.assert_allclose(a.offsets(query),b.offsets(query+shift),atol=1e-12)
    def test_absent_voxels_are_explicitly_unavailable(self):
        self.assertFalse(ObservedContactSupport().report([[0.,0.,0.]])['available'])
    def test_invalid_occupied_cloud_refused(self):
        with self.assertRaises(ValueError):ObservedContactSupport(dict(rgb_occupied_points=[]))

class SupportedStartTests(unittest.TestCase):
    def test_plane_start_moves_out_of_convex_gap(self):
        from contact_regions import supported_surface_starts
        points=np.array([[x,y,z]for x in [-.01,.01]for y in [-.003,.003]for z in [.002,.006]])
        cloud=np.concatenate([points+[a,b,c]for a in [-.0005,.0005]for b in [-.0005,.0005]for c in [-.0005,.0005]])
        info=dict(collision_points=cloud,rgb_occupied_points=points)
        result=supported_surface_starts(info,[[0.,.0035,.004]],[[0.,1.,0.]])
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result[0,1],.0035)
        self.assertTrue(ObservedContactSupport(info).report(result)['passed'])
    def test_rotating_registered_voxel_frame_preserves_distance(self):
        from scipy.spatial.transform import Rotation
        points=np.array([[.01,0.,.004]]);query=np.array([[.011,.0003,.004]])
        rot=Rotation.from_euler('xyz',[.3,.5,.7]).as_matrix();pose=np.eye(4);pose[:3,:3]=rot
        a=ObservedContactSupport(dict(rgb_occupied_points=points))
        b=ObservedContactSupport(dict(rgb_occupied_points=points@rot.T,rgb_pose_matrix=pose))
        np.testing.assert_allclose(a.offsets(query)@rot.T,b.offsets(query@rot.T),atol=1e-12)
