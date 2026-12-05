"""Initial and parallax observation paths must use the same physical floor."""
import unittest
from types import SimpleNamespace
import numpy as np
from strategy import observation_path_clearance, observation_direction_information


class ObservationClearanceTests(unittest.TestCase):
    def check(self, heights):
        robot = SimpleNamespace(fk=lambda q: q,
                                vertices=lambda q: np.array([[0., 0., q[0]]]))
        return observation_path_clearance(robot,
            [(np.array([height]), 6, 'observe_parallax') for height in heights], .04565)

    def test_roundoff_at_the_safe_floor_does_not_cancel_all_views(self):
        self.assertTrue(self.check([.04564999999999994])['passed'])

    def test_physical_clearance_violation_is_still_rejected(self):
        self.assertFalse(self.check([.04565-1e-6])['passed'])

    def test_all_intermediate_nodes_are_checked(self):
        self.assertFalse(self.check([.06, .04, .06])['passed'])

    def test_nonfinite_height_fails_closed(self):
        self.assertFalse(self.check([np.nan])['passed'])
        self.assertFalse(self.check([.06, np.nan, .06])['passed'])


class ObservationDirectionTests(unittest.TestCase):
    def test_camera_count_cannot_replace_angular_diversity(self):
        parallel=np.tile([1.,0.,0.],(30,1))
        self.assertAlmostEqual(observation_direction_information(parallel,[0,0,0]),0.)
        self.assertGreater(observation_direction_information([[1,0,0],[0,1,0]],[0,0,0]),.49)

    def test_opposite_collinear_views_still_leave_depth_ambiguous(self):
        self.assertAlmostEqual(observation_direction_information([[1,0,0],[-1,0,0]],[0,0,0]),0.)

    def test_information_is_invariant_to_world_frame(self):
        from scipy.spatial.transform import Rotation
        centers=np.array([[1.,0,0],[0,1,0],[0,0,1]])
        rot=Rotation.from_rotvec([.3,-.7,.2]).as_matrix();shift=np.array([7.,2.,-3.])
        self.assertAlmostEqual(observation_direction_information(centers,[0,0,0]),
            observation_direction_information(centers@rot.T+shift,shift))


if __name__ == '__main__':
    unittest.main()
