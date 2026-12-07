"""Local repair uses its actual command bridge and retains every admission gate."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import strategy as s


class LocalCandidateTests(unittest.TestCase):
    def setUp(self):
        self.initial=np.zeros(7)
        self.q=np.array([.002,0.,0.,0.,0.,0.,.01])
        self.robot=SimpleNamespace(tips=lambda q:(np.array([q[:3]]),None),
            lo=np.full(7,-1.),hi=np.full(7,1.),names=list('abcdefg'))
        self.checker=SimpleNamespace(check=lambda q,object_check=True:
            dict(passed=bool(q[1]>=0),table_clearance_m=.01,
                 self_collisions=[],object_collisions=[]))
        self.prefix=[(self.q.copy(),120,'descend')]
        self.meta={}

    def complete(self,prefix=None,retime=False):
        return s._s12_complete_candidate(self.robot,self.checker,self.initial,
            self.q,np.zeros((1,3)),self.meta,retime,command_prefix=prefix)

    def test_local_bridge_skips_global_planning_and_previews_its_endpoint(self):
        with patch.object(s,'stage3_approach',side_effect=AssertionError('global route')), \
             patch.object(s,'_s5_servo_preview',return_value=([],dict(passed=True,min_table_clearance_m=.01))) as preview:
            candidate=self.complete(self.prefix)
        self.assertTrue(candidate['meta']['feasibility_passed'])
        self.assertEqual(candidate['meta']['path_audit']['checked_nodes'],1)
        np.testing.assert_array_equal(preview.call_args.args[2],self.prefix[-1][0])
        self.assertIn('command_plan_sha256',candidate['meta'])

    def test_normal_candidate_still_plans_global_route(self):
        with patch.object(s,'stage3_approach',return_value=self.prefix) as plan, \
             patch.object(s,'_s5_servo_preview',return_value=([],dict(passed=True,min_table_clearance_m=.01))):
            self.assertIsNotNone(self.complete())
        plan.assert_called_once()

    def test_local_bridge_rejects_interior_collision_joint_limit_and_velocity(self):
        for gate,index,value,steps in [('clearance_collision',1,-.01,120),
                ('joint_limits',6,1.1,1200),('commanded_velocity',0,.1,1)]:
            with self.subTest(gate=gate):
                middle=self.q.copy();middle[index]=value
                prefix=[(middle,steps,'descend'),self.prefix[-1]]
                with patch.object(s,'_s5_servo_preview') as preview:
                    self.assertIsNone(self.complete(prefix))
                preview.assert_not_called()
                self.assertEqual(self.meta['path_audit']['first_rejection']['gate'],gate)

    def test_local_bridge_rejects_invalid_servo_close_or_lift(self):
        with patch.object(s,'_s5_servo_preview',return_value=([],dict(passed=False,first_rejection='idle_collision'))):
            self.assertIsNone(self.complete(self.prefix))
        self.assertEqual(self.meta['first_rejection'],'servo_close_lift')

    def test_coupled_prefix_keeps_observation_standoff_and_checked_close_route(self):
        from test_approach_preflight import fixture
        robot,q,initial,clear,_=fixture(False)
        robot.tips=lambda q:(np.array([q[:3]]),None)
        with patch.object(s,'close_ik',side_effect=lambda r,q,p:q.copy()), \
             patch.object(s,'pregrasp_open_ik',side_effect=lambda r,q,p:q.copy()), \
             patch.object(s,'clear_unused_digits',side_effect=clear), \
             patch.object(s,'stage3_approach',side_effect=AssertionError('global route')), \
             patch.object(s,'_s5_servo_preview',return_value=([],dict(passed=True,min_table_clearance_m=.001))):
            prefix=s._s5_local_approach_prefix(robot,initial,q,np.zeros((1,3)),np.zeros((1,3)),.003,.03)
            candidate=s._s12_complete_candidate(robot,robot.ik_checker,initial,q,np.zeros((1,3)),{},True,command_prefix=prefix)
        self.assertIsNotNone(candidate)
        self.assertAlmostEqual(candidate['prefix'][-1][0][2],q[2]+.03)
        self.assertTrue(candidate['close_route'])
        np.testing.assert_allclose(candidate['close_route'][-1][0],q)
        self.assertEqual(candidate['meta']['path_audit']['checked_nodes'],len(candidate['prefix'])+len(candidate['close_route']))

    def test_empty_or_filtered_prefix_is_refused(self):
        for prefix in [[],[(self.q,6,'close')],[(self.initial,6,'descend')]]:
            with self.subTest(prefix=prefix),patch.object(s,'_s5_servo_preview') as preview:
                self.assertIsNone(self.complete(prefix,retime=True))
                preview.assert_not_called()
                self.assertEqual(self.meta['first_rejection'],'empty_approach')


if __name__=='__main__':unittest.main()
