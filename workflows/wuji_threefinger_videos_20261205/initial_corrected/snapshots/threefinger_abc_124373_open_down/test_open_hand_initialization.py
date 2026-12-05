import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from open_hand_initialization import downward_rotation

class InitialOrientationTests(unittest.TestCase):
    def test_all_source_axis_conventions_face_down(self):
        for axis in ([1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[0.,0.,-1.],[.29,-.288,.913],[-.07,-.21,.97]):
            axis=np.array(axis);axis/=np.linalg.norm(axis)
            rotation=downward_rotation(axis)
            np.testing.assert_allclose(rotation@axis,[0,0,-1],atol=1e-12)
            np.testing.assert_allclose(rotation.T@rotation,np.eye(3),atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(rotation),1.)
    def test_zyx_coordinates_preserve_the_physical_rotation(self):
        for axis in ([.075,-.0005,.997],[.29,-.288,.913],[-.07,-.21,.97]):
            rotation=downward_rotation(axis)
            angles=Rotation.from_matrix(rotation).as_euler('ZYX')
            np.testing.assert_allclose(Rotation.from_euler('ZYX',angles).as_matrix(),rotation,atol=1e-12)
    def test_degenerate_axis_fails_closed(self):
        for axis in ([0,0,0],[0,np.nan,1],[1,2]):
            with self.assertRaises(ValueError):downward_rotation(axis)
