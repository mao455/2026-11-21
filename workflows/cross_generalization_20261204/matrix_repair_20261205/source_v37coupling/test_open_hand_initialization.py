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


class ResetMetadataTests(unittest.TestCase):
    def description(self):
        return dict(initial_q=[0.,.2],joint_names=['a','b'],joint_limits=[[-1,1],[0,1]],
            task_frame=dict(forward_axis_in_palm=[0,0,1],source='URDF'),
            initialization=dict(version='urdf_open_down_v1',source='URDF',opening_goal={}))
    def test_complete_static_description_is_valid(self):
        from observation_guard import validate_initial_posture_description
        validate_initial_posture_description(self.description())
    def test_limits_and_task_frame_are_checked(self):
        from observation_guard import validate_initial_posture_description
        for field,value in [('initial_q',[0,2]),('initial_q',[0,float('nan')]),
                ('task_frame',dict(forward_axis_in_palm=[0,0,2],source='URDF'))]:
            d=self.description();d[field]=value
            with self.assertRaises(AssertionError):validate_initial_posture_description(d)
    def test_partial_declaration_is_rejected(self):
        from observation_guard import validate_initial_posture_description
        d=self.description();del d['task_frame']
        with self.assertRaises(AssertionError):validate_initial_posture_description(d)
