"""Command continuity and unchanged-setpoint recovery preserve speed guards."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import strategy as s

class ApproachTrackingTests(unittest.TestCase):
    def state(self,actual=0.,last=0.):
        r=SimpleNamespace(lo=np.full(6,-5.),hi=np.full(6,5.),names=list('xyzabc'))
        checker=SimpleNamespace(check=lambda q,**kw:dict(passed=True,table_clearance_m=.1))
        a=np.zeros(6);a[3]=actual;b=np.zeros(6);b[3]=last
        return dict(robot=r,checker=checker,last=b,obs=dict(actual_q=a.tolist(),actual_qvel=np.zeros(6).tolist(),step=1800),ctx=SimpleNamespace(note=lambda t:None))
    def test_fresh_measured_plan_cannot_jump_from_previous_command(self):
        state=self.state(actual=-.08);q=np.array(state['obs']['actual_q'])
        with patch.object(s,'s5_step') as send:
            audit=s.s5_approach_edge(state,q,6,'raise')
        self.assertFalse(audit['passed']);send.assert_not_called()
    def test_actual_pass_cannot_bypass_stricter_dispatch_limit(self):
        state=self.state(actual=.071);q=np.array(state['obs']['actual_q'])
        audit=s.s5_approach_edge(state,q,6,'raise')
        self.assertFalse(audit['passed']);self.assertEqual(audit['first_rejection']['joint_threshold_rad_s'],1.4)
    def test_moving_axis_tracking_recovers_with_original_bounded_hold(self):
        state=self.state(actual=-.08);q=state['last'].copy();q[3]=.01;sent=[]
        def advance(st,target,n,phase,**kw):
            np.testing.assert_array_equal(target,state['last']);sent.append(n)
            st['obs']['actual_q']=(np.array(target)-np.array([0,0,0,.01,0,0])).tolist()
            st['obs']['step']+=n
        with patch.object(s,'s5_step',side_effect=advance):audit=s.s5_approach_edge(state,q,6,'raise')
        self.assertTrue(audit['passed']);self.assertEqual(sent,[6]);self.assertEqual(state['obs']['step'],1806)
    def test_wait_remains_bounded_when_physical_tracking_does_not_recover(self):
        state=self.state(actual=-.08);sent=[];q=state['last'].copy();q[3]=.01
        def advance(st,target,n,phase,**kw):sent.append(n);st['obs']['step']+=n
        with patch.object(s,'s5_step',side_effect=advance):audit=s.s5_approach_edge(state,q,6,'raise')
        self.assertFalse(audit['passed']);self.assertEqual(sum(sent),24)
    def test_measured_guard_exception_remains_terminal_during_hold(self):
        state=self.state(actual=-.08);q=state['last'].copy();q[3]=.01
        with patch.object(s,'s5_step',side_effect=RuntimeError('measured joint instability')):
            with self.assertRaisesRegex(RuntimeError,'instability'):s.s5_approach_edge(state,q,6,'raise')
    def test_geometry_refusal_never_waits(self):
        state=self.state(actual=-.08)
        refused=dict(passed=False,first_rejection=dict(gate='clearance_collision'))
        with patch.object(s,'_s12_path_gate',return_value=refused),patch.object(s,'s5_step') as send:
            audit=s.s5_approach_edge(state,state['last'],6,'raise')
        self.assertFalse(audit['passed']);send.assert_not_called()

    def test_same_target_is_zero_command_speed_without_fabricated_wait(self):
        state=self.state(actual=-.08)
        with patch.object(s,'s5_step') as send:
            audit=s.s5_approach_edge(state,state['last'],6,'raise')
        self.assertTrue(audit['passed']);send.assert_not_called()
        self.assertEqual(state['obs']['step'],1800)

    def test_raising_does_not_turn_held_wrist_servo_error_into_command_rate(self):
        state=self.state(actual=-3.1202750205993652,last=-3.0307602882385254)
        state['obs']['actual_qvel'][3]=.007293178234249353
        q=state['last'].copy();q[2]=.0002
        original=s._s12_path_gate(state['robot'],state['checker'],np.array(state['obs']['actual_q']),[(q,6,'raise')])
        self.assertEqual(original['first_rejection']['gate'],'commanded_velocity')
        with patch.object(s,'s5_step') as send:
            audit=s.s5_approach_edge(state,q,6,'raise')
        self.assertTrue(audit['passed']);send.assert_not_called()
        self.assertEqual(state['obs']['actual_q'][3],-3.1202750205993652)

    def test_held_wrist_still_uses_measured_geometry(self):
        state=self.state(actual=-.08)
        state['checker'].check=lambda q,**kw:dict(passed=bool(q[3]>-.04),table_clearance_m=.1)
        q=state['last'].copy();q[2]=.0002
        with patch.object(s,'s5_step') as send:
            audit=s.s5_approach_edge(state,q,6,'raise')
        self.assertFalse(audit['passed']);send.assert_not_called()
        self.assertNotEqual(audit['first_rejection']['gate'],'commanded_velocity')

    def test_even_tiny_wrist_command_change_keeps_measured_rate_guard(self):
        state=self.state(actual=-.08);q=state['last'].copy();q[3]=1e-10
        def advance(st,target,n,phase,**kw):st['obs']['step']+=n
        with patch.object(s,'s5_step',side_effect=advance):
            audit=s.s5_approach_edge(state,q,6,'raise')
        self.assertFalse(audit['passed']);self.assertEqual(state['obs']['step'],1824)


    def test_approach_connects_previous_command_with_checked_smooth_timing(self):
        state=self.state(actual=-.071);target=np.asarray(state['obs']['actual_q'])
        state['robot'].tips=lambda q:(np.zeros((2,3)),None,None,None)
        state['c']=dict(prefix=[(target,6,'raise')],points=np.zeros((2,3)),
            q=target,inward=np.array([[1.,0.,0.],[-1.,0.,0.]]),close_route=[],
            meta=dict(contact_fingers=['renamed_a','renamed_b'],hand_contact_regions=[0,0]))
        self.assertFalse(s.s5_approach_edge(state,target,6,'raise')['passed'])
        sent=[]
        def advance(st,q,n,phase,**kw):
            rate=np.abs(np.asarray(q)-st['last'])/(n/120.)
            self.assertLessEqual(rate[:3].max(),.14)
            self.assertLessEqual(rate[3:].max(),1.4)
            sent.append((np.asarray(q).copy(),n))
            st['last']=np.asarray(q).copy();st['obs']['actual_q']=np.asarray(q).tolist();st['obs']['step']+=n
        with patch.object(s,'s5_step',side_effect=advance):self.assertTrue(s.s5_approach(state))
        self.assertGreater(len(sent),1)
        np.testing.assert_allclose(sent[-1][0],target)
        self.assertEqual(state['obs']['step'],1800+sum(n for _,n in sent))

    def test_approach_connection_geometry_failure_dispatches_nothing(self):
        state=self.state(actual=-.071);target=np.asarray(state['obs']['actual_q'])
        state['c']=dict(prefix=[(target,6,'raise')],meta={})
        state['checker'].check=lambda q,**kw:dict(passed=not(-.05<float(q[3])<-.02),table_clearance_m=.1)
        with patch.object(s,'s5_step')as send:self.assertFalse(s.s5_approach(state))
        send.assert_not_called();self.assertEqual(state['obs']['step'],1800)

if __name__=='__main__':unittest.main()
