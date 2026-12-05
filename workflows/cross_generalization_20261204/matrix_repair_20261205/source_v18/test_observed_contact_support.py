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
