import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import strategy as s

class WristBranchTests(unittest.TestCase):
    def fixture(self):
        robot=SimpleNamespace(base_indices=np.arange(6),lo=np.full(7,-np.pi),hi=np.full(7,np.pi))
        q=np.array([0.,0.,.2,-1.316,.507,-3.10,.4])
        start=np.array([0.,0.,.3,3.128,.075,3.141,.2])
        return robot,q,start
    def test_equivalent_pose_avoids_nearly_full_turn(self):
        robot,q,start=self.fixture();alt=s.shorter_equivalent_wrist(robot,q,start)
        self.assertIsNotNone(alt)
        np.testing.assert_allclose(s.Rotation.from_euler('ZYX',alt[3:6]).as_matrix(),s.Rotation.from_euler('ZYX',q[3:6]).as_matrix(),atol=1e-12)
        self.assertLess(max(abs(alt[3:6]-start[3:6])),max(abs(q[3:6]-start[3:6]))/2)
        np.testing.assert_array_equal(alt[[0,1,2,6]],q[[0,1,2,6]])
        self.assertTrue(np.all(alt>=robot.lo)&np.all(alt<=robot.hi))
    def test_short_original_is_preserved(self):
        robot,q,start=self.fixture()
        self.assertIsNone(s.shorter_equivalent_wrist(robot,q,q+.01))
    def test_joint_limits_can_forbid_equivalent_branch(self):
        robot,q,start=self.fixture();robot.hi[4]=1.5
        self.assertIsNone(s.shorter_equivalent_wrist(robot,q,start))
    def test_failed_alternate_route_falls_back_to_original(self):
        robot,q,start=self.fixture();meta={'q':q.tolist()};checker=SimpleNamespace(check=lambda q:{'passed':True})
        fallback={'q':q,'meta':meta}
        with patch.object(s,'_s12_complete_candidate_pose',side_effect=[None,fallback])as build:
            self.assertIs(s._s12_complete_candidate(robot,checker,start,q,None,meta,False),fallback)
            np.testing.assert_array_equal(build.call_args.args[3],q)
        self.assertNotIn('wrist_coordinate_choice',meta)
    def test_explicit_local_prefix_keeps_its_endpoint(self):
        robot,q,start=self.fixture();meta={};prefix=[(q,24,'descend')]
        with patch.object(s,'_s12_complete_candidate_pose',return_value={})as build:
            s._s12_complete_candidate(robot,None,start,q,None,meta,False,command_prefix=prefix)
            self.assertEqual(build.call_count,1)
            np.testing.assert_array_equal(build.call_args.args[3],q)
            self.assertIs(build.call_args.kwargs['command_prefix'],prefix)
