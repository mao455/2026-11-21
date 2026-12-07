"""Retiming preserves endpoints and every existing path rejection."""
import unittest
from unittest.mock import patch
import numpy as np
import strategy as s

class ConnectionTests(unittest.TestCase):
    def run_connection(self, check, steps=6):
        target=np.ones(6)*.01
        with patch.object(s,'_s5_close_path_audit',side_effect=check):
            node,report=s._s5_close_connection(None,None,np.zeros(6),np.zeros(6),
                (target,steps,'s5_preload_adjust'),idle_links={'idle'})
        np.testing.assert_array_equal(node[0],target)
        return node,report

    def test_measured_lag_retains_endpoint_and_velocity_limits(self):
        durations=[]
        def check(robot,checker,actual,last,nodes,**kw):
            n=nodes[0][1];durations.append(n)
            self.assertEqual(kw['idle_links'],{'idle'})
            return dict(passed=n>=12,first_rejection=None if n>=12 else {'gate':'commanded_velocity','connection':'measured'})
        node,report=self.run_connection(check)
        self.assertEqual(durations,[6,12]);self.assertEqual(node[1],12)
        self.assertTrue(report['retimed'])

    def test_valid_original_duration_is_preserved(self):
        node,report=self.run_connection(lambda *a,**k:dict(passed=True,first_rejection=None))
        self.assertEqual(node[1],6);self.assertFalse(report['retimed'])

    def test_geometry_cannot_be_retimed_away(self):
        for gate in ['clearance_collision','unused_RGB_object_collision','unused_joint_changes_selected_pad']:
            with self.subTest(gate=gate):
                calls=[]
                def check(*a,**k):
                    calls.append(True);return dict(passed=False,first_rejection={'gate':gate})
                _,report=self.run_connection(check)
                self.assertFalse(report['passed']);self.assertEqual(len(calls),1)

    def test_retry_remains_bounded(self):
        durations=[]
        def check(*a,**k):
            durations.append(a[4][0][1]);return dict(passed=False,first_rejection={'gate':'dispatch_velocity','connection':'measured'})
        _,report=self.run_connection(check)
        self.assertEqual(durations,[6,12,18,24]);self.assertFalse(report['passed'])


    def test_incremental_preflight_reuses_bounded_measured_connection(self):
        from types import SimpleNamespace
        robot=SimpleNamespace(lo=np.full(7,-10.),hi=np.full(7,10.),
            names=[str(i) for i in range(7)],unused_finger_indices=np.array([],int))
        checker=SimpleNamespace(check=lambda q,object_check=True:
            dict(passed=True,table_clearance_m=.01,object_collisions=[]))
        last=np.zeros(7);last[3]=-3.03076029
        target=last.copy();target[6]=.01
        with patch.object(s,'_s5_unused_links',return_value=set()):
            for phase in ['s5_preload_adjust','s5_close']:
                for yaw,steps in [(-3.03076029,6),(-3.10326029,12),(-3.11037612,12)]:
                    with self.subTest(phase=phase,yaw=yaw):
                        actual=last.copy();actual[3]=yaw
                        nodes,report=s._s5_incremental_close_plan(robot,checker,actual,last,target,phase=phase)
                        self.assertTrue(report['passed']);self.assertEqual(nodes[0][1],steps)
                        self.assertTrue(all(n==6 for _,n,_ in nodes[1:]))
                        np.testing.assert_array_equal(nodes[-1][0],target)
                        self.assertEqual(report['total_physics_steps']-report['original_physics_steps'],steps-6)
                        self.assertTrue(s._s5_close_path_audit(robot,checker,actual,last,nodes)['passed'])

    def test_command_jump_is_not_retimed(self):
        durations=[]
        def check(*a,**kw):
            durations.append(a[4][0][1])
            return dict(passed=False,first_rejection=dict(gate='dispatch_velocity',connection='command',node=0))
        _,report=self.run_connection(check)
        self.assertFalse(report['passed']);self.assertEqual(durations,[6])

    def test_retimed_first_node_does_not_hide_later_collision(self):
        from types import SimpleNamespace
        robot=SimpleNamespace(lo=np.full(7,-10.),hi=np.full(7,10.),
            names=[str(i) for i in range(7)],unused_finger_indices=np.array([],int))
        def check(q,object_check=True):
            return dict(passed=bool(q[6]<.009),table_clearance_m=.01,object_collisions=[])
        checker=SimpleNamespace(check=check);last=np.zeros(7);last[3]=-3.03076029
        actual=last.copy();actual[3]=-3.11037612;target=last.copy();target[6]=.01
        with patch.object(s,'_s5_unused_links',return_value=set()):
            _,report=s._s5_incremental_close_plan(robot,checker,actual,last,target,phase='s5_close')
        self.assertFalse(report['passed'])
        self.assertEqual(report['first_rejection']['gate'],'clearance_collision')

    def test_real_connection_keeps_24_step_bound(self):
        from types import SimpleNamespace
        robot=SimpleNamespace(lo=np.full(7,-10.),hi=np.full(7,10.),names=[str(i)for i in range(7)])
        checker=SimpleNamespace(check=lambda q,object_check=True:dict(passed=True,table_clearance_m=.01,object_collisions=[]))
        last=np.zeros(7);actual=last.copy();actual[3]=-.4
        node,report=s._s5_close_connection(robot,checker,actual,last,(last,6,'s5_close'))
        self.assertFalse(report['passed']);self.assertEqual(node[1],6)

if __name__=='__main__':unittest.main()
