"""Approach failures must not consume high-palm search or alter contact q."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import strategy as s


def fixture(block_descent=False):
    closed=np.zeros(7);closed[2]=.1;closed[6]=.3
    initial=closed.copy();initial[2]=.35
    def check(q,object_check=True):
        margin=.001+10*(q[2]-.1)-max(0.,q[6]-.3)
        return dict(passed=bool(margin>=.00065 and not (block_descent and q[2]<.112)),
                    table_clearance_m=float(margin),self_collisions=[],object_collisions=[])
    checker=SimpleNamespace(check=check,motion_check=check,diagnose=check)
    robot=SimpleNamespace(ik_checker=checker,base_indices=np.arange(6),
        all_finger_indices=np.array([6]),unused_finger_indices=np.array([6]),
        lo=np.full(7,-2.),hi=np.full(7,2.),names=[str(i) for i in range(7)])
    def clear(robot,q):
        q=q.copy();q[6]=.45;return q
    def route(robot,checker,start,goal,**kwargs):
        return [start[6:].copy(),goal[6:].copy()],dict(reason='direct_path')
    return robot,closed,initial,clear,route


class ApproachPreflightTests(unittest.TestCase):
    def run_approach(self,blocked):
        robot,closed,initial,clear,route=fixture(blocked)
        with patch.object(s,'close_ik',side_effect=lambda r,q,p:q.copy()), \
             patch.object(s,'pregrasp_open_ik',side_effect=lambda r,q,p:q.copy()), \
             patch.object(s,'clear_unused_digits',side_effect=clear), \
             patch('joint_path.plan_finger_rrt_connect',side_effect=route) as rrt:
            acts=s._S3_APPROACH(robot,closed,np.zeros((1,3)),np.zeros((1,3)),initial)
        return robot,closed,initial,acts,rrt

    def test_coupled_approach_returns_to_verified_idle_posture(self):
        robot,closed,initial,acts,rrt=self.run_approach(False)
        self.assertTrue(any(a.get('selected') for a in robot.approach_search))
        self.assertTrue(s._s12_path_gate(robot,robot.ik_checker,initial,acts)['passed'])
        np.testing.assert_allclose(acts[-1][0],closed)
        self.assertEqual(rrt.call_count,1)

    def test_impossible_descent_is_rejected_before_rrt(self):
        robot,closed,initial,acts,rrt=self.run_approach(True)
        rrt.assert_not_called()
        suffixes=[a['approach_suffix'] for a in robot.approach_search if 'approach_suffix' in a]
        self.assertEqual(len(suffixes),6)
        self.assertTrue(all(not a['passed'] for a in suffixes))
        self.assertFalse(any(a.get('selected') for a in robot.approach_search))


if __name__=='__main__':unittest.main()
