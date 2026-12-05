import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from closure_task import tangent_tracking_proposal, solve_bounded_task_correction

class TangentTrackingTests(unittest.TestCase):
    def setUp(self):
        self.points=np.array([[0.,-.02,.006],[0.,.02,.006]])
        self.inward=np.array([[0.,1.,0.],[0.,-1.,0.]])
    def propose(self, measured, commanded=None, stable=(True,True)):
        return tangent_tracking_proposal(self.points,self.points if commanded is None else commanded,
            measured,self.inward,[.003,.003],[.0015,.0015],stable)
    def test_normal_resistance_alone_never_adds_squeeze(self):
        target,report=self.propose(self.points-self.inward*.002)
        np.testing.assert_array_equal(target,self.points)
        self.assertFalse(any(report['active']))
    def test_tangential_drift_gets_bounded_orthogonal_correction(self):
        measured=self.points-self.inward*.001;measured[0,2]+=.0016
        target,report=self.propose(measured)
        self.assertTrue(report['active'][0]);self.assertFalse(report['active'][1])
        self.assertAlmostEqual(target[0,2],self.points[0,2]-.00035)
        np.testing.assert_allclose(report['normal_squeeze_added_m'],[0.,0.],atol=1e-12)
    def test_unsettled_and_tracking_band_drift_do_not_drive(self):
        measured=self.points.copy();measured[:,2]+=[.0016,.0002]
        target,report=self.propose(measured,stable=(False,True))
        np.testing.assert_array_equal(target,self.points)
        self.assertFalse(any(report['active']))
    def test_total_correction_is_bounded_from_original_task(self):
        command=self.points.copy();command[:,2]-=.00145
        measured=command.copy();measured[:,2]+=.003
        target,report=self.propose(measured,commanded=command)
        np.testing.assert_allclose(target[:,2],self.points[:,2]-.0015,atol=1e-12)
        target2,report2=self.propose(measured,commanded=target)
        np.testing.assert_allclose(target2,target,atol=1e-12)
        self.assertFalse(any(report2['active']))
    def test_rigid_frame_and_contact_permutation_invariance(self):
        measured=self.points.copy();measured[:,2]+=[.0016,.001]
        target,_=self.propose(measured)
        R=Rotation.from_euler('xyz',[.3,.7,.4]).as_matrix();shift=np.array([.1,-.2,.3])
        transform=lambda p:(p@R.T+shift)[::-1]
        transformed,_=tangent_tracking_proposal(transform(self.points),transform(self.points),
            transform(measured),(self.inward@R.T)[::-1],.003,.0015,[True,True])
        np.testing.assert_allclose(transformed,transform(target),atol=1e-12)
    def test_constant_loaded_deflection_converges_to_original_task(self):
        command=self.points.copy()
        disturbance=np.array([[.0001,0.,.0007],[0.,0.,-.0004]])
        for _ in range(8):
            measured=command+disturbance
            command,report=self.propose(measured,commanded=command)
        np.testing.assert_allclose(command+disturbance,self.points,atol=.0003)
        final=command.copy()
        again,report=self.propose(command+disturbance,commanded=command)
        np.testing.assert_array_equal(again,final)
        self.assertFalse(any(report['active']))
    def test_already_compensated_loaded_position_does_not_integrate_again(self):
        command=self.points.copy();command[:,2]-=.001
        target,report=self.propose(self.points.copy(),commanded=command)
        np.testing.assert_array_equal(target,command)
        self.assertFalse(any(report['active']))
    def test_invalid_inputs_refused(self):
        with self.assertRaises(ValueError):tangent_tracking_proposal(self.points,self.points,
            self.points,np.zeros_like(self.points),.003,.0015,[True,True])

class CartesianCorrectionTests(unittest.TestCase):
    class Robot:
        def tips(self,q):return np.asarray(q),None,None,None
    def test_exact_full_request_preserved(self):
        p=np.zeros((2,3));t=p.copy();t[0,2]=.00035
        q,r=solve_bounded_task_correction(self.Robot(),p,p,t,lambda robot,ref,goal:goal)
        np.testing.assert_array_equal(q,t);self.assertEqual(r['fraction'],1.)
    def test_large_refusal_backtracks_without_relaxing_tolerance(self):
        p=np.zeros((2,3));t=p.copy();t[0,2]=.00035
        def solve(robot,ref,goal):
            return np.zeros_like(goal) if goal[0,2]>.0002 else goal
        q,r=solve_bounded_task_correction(self.Robot(),p,p,t,solve)
        self.assertTrue(r['passed']);self.assertEqual(r['fraction'],.5)
        self.assertEqual(r['target_tolerance_m'],.0001)
    def test_saturated_solver_cannot_manufacture_progress(self):
        p=np.zeros((2,3));t=p.copy();t[0,2]=.00035
        q,r=solve_bounded_task_correction(self.Robot(),p,p,t,lambda robot,ref,goal:p)
        self.assertIsNone(q);self.assertFalse(r['passed'])


class DispatchGateTests(unittest.TestCase):
    def test_invalid_full_path_never_sends_tangent_command(self):
        import time
        from unittest.mock import patch
        import strategy as s
        class Robot:
            palm_link='palm'
            unused_finger_indices=np.array([],int)
            selected_patches=[{'support_radius_m':.003}]*2
            def tips(self,q):return np.asarray(q).reshape(2,3),None,None,{'palm':np.eye(4)}
        class Context:
            def __init__(self):self.notes=[]
            def note(self,text):self.notes.append(text)
        q=np.array([0.,-.02,.006,0.,.02,.006]);actual=q.copy();actual[2]+=.0016
        state=dict(robot=Robot(),ctx=Context(),checker=object(),last=q,started=time.monotonic(),
            obs=dict(step=100,actual_q=actual),servo_samples=[],
            c=dict(q=q,points=q.reshape(2,3),inward=np.array([[0,1,0],[0,-1,0]]),
                meta=dict(contact_regions=[{'position_uncertainty_m':.0015}]*2)))
        with patch.object(s,'pad_hold_stability',return_value=dict(available=True,stable=[True,True])), \
             patch.object(s,'solve_bounded_task_correction',return_value=(q.copy(),dict(passed=True))), \
             patch.object(s,'_s5_incremental_close_plan',return_value=([],dict(passed=False))), \
             patch.object(s,'s5_step') as dispatch:
            s._s5_correct_tangential_tracking(state,{},set())
            dispatch.assert_not_called()
        np.testing.assert_array_equal(state['last'],q)

if __name__=='__main__':unittest.main()
