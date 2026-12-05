"""Reachability failure at one step size is not the end of available motion."""
import unittest
import numpy as np
from closure_task import solve_bounded_probe
from test_task_space_closure import SliderHand

class BacktrackingTests(unittest.TestCase):
    def solve(self, limit, current, proposed, gear=1.):
        robot=SliderHand(gear);points,inward=robot.tips([0,0,0])[:2];calls=[]
        def ik(robot,q,goals):
            amount=np.sum((goals-points)*inward,axis=1);calls.append(amount.copy())
            return np.r_[0.,np.minimum(amount,limit)/gear]
        result=solve_bounded_probe(robot,np.zeros(3),points,inward,
            np.broadcast_to(current,(2,)),np.broadcast_to(proposed,(2,)),ik)
        return result,calls

    def test_saturated_full_request_keeps_smaller_real_progress(self):
        (q,amount,report),calls=self.solve(.00268,.0025,.00285)
        np.testing.assert_allclose(amount,[.002675]*2)
        self.assertEqual(len(calls),2);self.assertTrue(report['passed'])
        self.assertEqual(report['probe_fraction'],.5)
        self.assertLess(max(report['target_error_m']),1e-10)

    def test_valid_original_proposal_is_unchanged(self):
        (q,amount,report),calls=self.solve(.01,.0025,.00285)
        self.assertEqual(len(calls),1);self.assertEqual(report['probe_fraction'],1.)
        np.testing.assert_allclose(amount,[.00285]*2)

    def test_saturation_cannot_fake_additional_motion_within_error_band(self):
        (_,_,report),calls=self.solve(.0025,.0025,.00285)
        self.assertFalse(report['passed']);self.assertFalse(report['meaningful_progress'])
        self.assertEqual(len(calls),3)

    def test_gearing_does_not_change_physical_probe(self):
        results=[self.solve(.00268,.0025,.00285,gear)[0] for gear in [1.,.02,3.]]
        for _,amount,report in results:
            np.testing.assert_allclose(amount,[.002675]*2)
            self.assertTrue(report['passed'])

    def test_hold_does_not_become_a_motion(self):
        (_,amount,report),calls=self.solve(.01,.0025,.0025)
        self.assertEqual(len(calls),1);np.testing.assert_allclose(amount,[.0025]*2)

    def test_refuses_nonfinite_and_reversed_probe(self):
        for proposed in [np.nan,.002]:
            with self.assertRaises(ValueError):self.solve(.01,.0025,proposed)

if __name__=='__main__':unittest.main()
