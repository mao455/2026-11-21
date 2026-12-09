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



class ContinuousCorrectionTests(unittest.TestCase):
    class Hand:
        def __init__(self):
            self.base_indices=np.arange(6);self.active_finger_indices=np.array([],int)
            self.unused_finger_indices=np.array([],int);self.palm_link='palm'
            self.lo=np.full(6,-1.);self.hi=np.full(6,1.)
            self.selected_patches=[dict(support_radius_m=.0005)]*2
            self.points=np.array([[-.02,0.,.006],[.02,0.,.006]])
            self.normals=np.array([[1.,0.,0.],[-1.,0.,0.]])
        def tips(self,q):
            q=np.asarray(q);pose=np.eye(4)
            pose[:3,:3]=Rotation.from_euler('xyz',q[3:6]).as_matrix();pose[:3,3]=q[:3]
            return self.points@pose[:3,:3].T+q[:3],self.normals@pose[:3,:3].T,None,{'palm':pose}
        def grasp_posture(self,q):return dict(passed=True)

    def test_repeated_real_solves_keep_total_palm_bounds_at_original_candidate(self):
        import strategy as s
        robot=self.Hand();original=np.zeros(6);current=original.copy()
        initial=robot.tips(original)[0]
        for distance in (.0003,.0006,.0009,.0012,.0015):
            targets=initial+[0.,distance,0.]
            solved=s.solve_close_ik(robot,original,targets,continuous_from=current)
            self.assertLessEqual(np.linalg.norm(robot.tips(solved)[0]-targets,axis=1).max(),.0001)
            limit=s.closure_translation_limit(robot,original,targets)
            self.assertLessEqual(abs(solved[:3]-original[:3]).max(),limit+1e-8)
            angle=s.closure_rotation_limit(robot,original,targets)
            turn=Rotation.from_matrix(robot.tips(solved)[3]['palm'][:3,:3]).magnitude()
            self.assertLessEqual(turn,angle+1e-8)
            current=solved
        self.assertLessEqual(abs(current[:3]).max(),.0015+1e-8)
        np.testing.assert_array_equal(original,np.zeros(6))

    def test_continuity_uses_original_bounds_and_current_local_references(self):
        import strategy as s
        from unittest.mock import patch
        robot=self.Hand();original=np.zeros(6);current=np.zeros(6);current[1]=.0004
        targets=robot.tips(original)[0]+[0.,.0005,0.]
        result=current.copy();result[1]=.0005
        with patch.object(s,'_solve_close_ik_bounded',return_value=result) as solve:
            q=s.solve_close_ik(robot,original,targets,continuous_from=current)
        np.testing.assert_array_equal(q,result)
        np.testing.assert_array_equal(solve.call_args.args[1],original)
        for name in ('seed','normal_reference','movement_reference'):
            np.testing.assert_array_equal(solve.call_args.kwargs[name],current)
        self.assertAlmostEqual(solve.call_args.kwargs['translation_limit'],.0005)
        self.assertAlmostEqual(solve.call_args.kwargs['rotation_limit'],np.arctan2(.0005,.04))
        self.assertGreaterEqual(solve.call_count,1)

    def test_total_translation_or_physical_rotation_refusal_cannot_make_progress(self):
        import strategy as s
        from unittest.mock import patch
        robot=self.Hand();original=np.zeros(6);current=original.copy()
        points=robot.tips(current)[0];targets=points+[0.,.00035,0.]
        for bad in (np.array([0.,.0008,0.,0.,0.,0.]),np.array([0.,.00035,0.,.02,0.,0.])):
            # Keep Cartesian accuracy isolated so this tests the total-pose gate.
            real_tips=robot.tips
            def tips(q):
                values=list(real_tips(q))
                if np.array_equal(q,bad):values[0]=targets.copy()
                return tuple(values)
            with patch.object(robot,'tips',side_effect=tips), \
                 patch.object(s,'_solve_close_ik_bounded',return_value=bad):
                q,report=solve_bounded_task_correction(robot,original,points,targets,
                    lambda r,ref,t:s.solve_close_ik(r,ref,t,continuous_from=current))
            self.assertIsNone(q);self.assertFalse(report['passed'])

    def test_continuous_geometry_and_posture_refusals_do_not_fall_back_to_other_branch(self):
        import strategy as s
        from types import SimpleNamespace
        from unittest.mock import patch
        for geometry,posture in ((False,True),(True,False)):
            robot=self.Hand();current=np.zeros(6);targets=robot.tips(current)[0]+[0.,.00035,0.]
            candidate=current.copy();candidate[1]=.00035
            robot.ik_checker=SimpleNamespace(check=lambda *a,**kw:dict(passed=geometry))
            robot.grasp_posture=lambda q:dict(passed=posture)
            with patch.object(s,'_solve_close_ik_bounded',return_value=candidate) as solve:
                solved=s.solve_close_ik(robot,current,targets,continuous_from=current)
            np.testing.assert_array_equal(solved,current);self.assertGreaterEqual(solve.call_count,1)

    def test_default_solver_and_cache_do_not_receive_continuity_arguments(self):
        import strategy as s
        from unittest.mock import patch
        robot=self.Hand();q=np.zeros(6);targets=robot.tips(q)[0]
        with patch.object(s,'_solve_close_ik_bounded',return_value=q) as solve:
            np.testing.assert_array_equal(s.solve_close_ik(robot,q,targets),q)
        self.assertNotIn('normal_reference',solve.call_args.kwargs)
        self.assertNotIn('movement_reference',solve.call_args.kwargs)

    def test_continuity_does_not_reuse_a_different_current_command(self):
        import strategy as s
        from unittest.mock import patch
        robot=self.Hand();q=np.zeros(6);targets=robot.tips(q)[0]
        first=q.copy();second=q.copy();second[1]=.0001
        with patch.object(s,'solve_close_ik',side_effect=[first,second]) as solve:
            np.testing.assert_array_equal(s.close_ik(robot,q,targets,continuous_from=first),first)
            np.testing.assert_array_equal(s.close_ik(robot,q,targets,continuous_from=second),second)
        self.assertEqual(solve.call_count,2)



class ContinuousSelectorTests(unittest.TestCase):
    def fixture(self):
        from types import SimpleNamespace
        points=np.array([[-.02,0.,.006],[.02,0.,.006]])
        target=points+[0.,.00035,0.]
        current=np.zeros(8);ordinary=current.copy();ordinary[6:]=[.05,.01]
        corrected=current.copy();corrected[6:]=[.01,.002]
        def tips(q):
            normals=np.array([[np.cos(q[7]),np.sin(q[7]),0.],[-np.cos(q[7]),-np.sin(q[7]),0.]])
            return (points if np.array_equal(q,current) else target),normals,None,{'palm':np.eye(4)}
        robot=SimpleNamespace(tips=tips,base_indices=np.arange(6),active_finger_indices=np.array([6,7]),
            selected_patches=[dict(support_radius_m=.0005)]*2,palm_link='palm',
            lo=np.full(8,-1.),hi=np.full(8,1.),grasp_posture=lambda q:dict(passed=True))
        return robot,current,ordinary,corrected,target
    def select(self,robot,current,ordinary,corrected,targets):
        import strategy as s
        from unittest.mock import patch
        implementation=s.solve_close_ik
        with patch.object(s,'solve_close_ik',return_value=ordinary), \
             patch.object(s,'_solve_close_ik_bounded',return_value=corrected):
            return implementation(robot,current,targets,deadline=float('inf'),continuous_from=current)
    def test_both_improvements_replace_original(self):
        robot,c,a,b,t=self.fixture();np.testing.assert_array_equal(self.select(robot,c,a,b,t),b)
    def test_motion_regression_keeps_original_even_with_better_normals(self):
        robot,c,a,b,t=self.fixture();b[6]=.08
        np.testing.assert_array_equal(self.select(robot,c,a,b,t),a)
    def test_normal_regression_keeps_original_even_with_less_motion(self):
        robot,c,a,b,t=self.fixture();b[7]=.02
        np.testing.assert_array_equal(self.select(robot,c,a,b,t),a)
    def test_tie_preserves_original(self):
        robot,c,a,b,t=self.fixture();np.testing.assert_array_equal(self.select(robot,c,a,a.copy(),t),a)
    def test_urdf_joint_ranges_determine_normalized_motion(self):
        robot,c,a,b,t=self.fixture();a[6:]=[.02,.01];b[6:]=[.03,.002]
        # Raw norm worsens, but normalized physical travel improves because
        # the first joint's available range is larger than the second's.
        robot.lo[6:]=[-1.,-.05];robot.hi[6:]=[1.,.05]
        np.testing.assert_array_equal(self.select(robot,c,a,b,t),b)
    def test_invalid_ordinary_can_use_valid_continuous_without_dominance(self):
        robot,c,a,b,t=self.fixture();a[:]=0.
        np.testing.assert_array_equal(self.select(robot,c,a,b,t),b)
    def test_optional_attempt_timeout_returns_original_and_shares_deadline(self):
        import strategy as s
        from unittest.mock import patch
        robot,c,a,b,t=self.fixture();implementation=s.solve_close_ik
        with patch.object(s,'solve_close_ik',return_value=a) as ordinary, \
             patch.object(s,'_solve_close_ik_bounded',side_effect=TimeoutError) as continuous, \
             patch.object(s.time,'process_time',return_value=10.):
            q=implementation(robot,c,t,deadline=11.,continuous_from=c)
        np.testing.assert_array_equal(q,a)
        self.assertEqual(ordinary.call_args.kwargs['deadline'],11.)
        self.assertEqual(continuous.call_args.kwargs['deadline'],11.)
    def test_original_timeout_stops_without_an_extra_basin(self):
        import strategy as s
        from unittest.mock import patch
        robot,c,a,b,t=self.fixture();implementation=s.solve_close_ik
        with patch.object(s,'solve_close_ik',side_effect=TimeoutError), \
             patch.object(s,'_solve_close_ik_bounded') as continuous:
            q=implementation(robot,c,t,deadline=11.,continuous_from=c)
        np.testing.assert_array_equal(q,c);continuous.assert_not_called()

    def test_expired_deadline_never_starts_extra_basin(self):
        import strategy as s
        from unittest.mock import patch
        robot,c,a,b,t=self.fixture();implementation=s.solve_close_ik
        with patch.object(s,'solve_close_ik',return_value=a), \
             patch.object(s,'_solve_close_ik_bounded') as continuous, \
             patch.object(s.time,'process_time',return_value=11.):
            q=implementation(robot,c,t,deadline=11.,continuous_from=c)
        np.testing.assert_array_equal(q,a);continuous.assert_not_called()

if __name__=='__main__':unittest.main()


class SameDurationHoldInterventionTests(unittest.TestCase):
    def run_case(self, path_ok=True, hold_ok=True, retime=False):
        import strategy as s
        from unittest.mock import patch
        from contextlib import ExitStack
        from types import SimpleNamespace
        import time
        points=np.array([[0.,-.02,.01],[0.,.02,.01]])
        command=points.ravel().copy();actual=command.copy();actual[[2,5]]+=.0016
        def tips(q):
            return np.asarray(q).reshape(2,3),np.array([[0.,1.,0.],[0.,-1.,0.]]),None,{'palm':np.eye(4)}
        robot=SimpleNamespace(tips=tips,palm_link='palm',selected_patches=[dict(support_radius_m=.003)]*2)
        candidate=dict(q=command,points=points,inward=np.array([[0.,1.,0.],[0.,-1.,0.]]),
            meta=dict(contact_regions=[dict(position_uncertainty_m=.0015)]*2))
        state=dict(robot=robot,c=candidate,checker=object(),obs=dict(actual_q=actual,step=100),
            last=command.copy(),started=time.monotonic(),ctx=object())
        sent=[];notes=[]
        def step(state,q,count,phase):
            sent.append((np.asarray(q).copy(),count,phase));state['last']=np.asarray(q).copy();state['obs']['step']+=count
        def connection(robot,checker,measured,last,node,**kw):
            q,count,phase=node
            if np.array_equal(q,command):
                return (q,count+6 if retime else count,phase),dict(passed=hold_ok)
            return node,dict(passed=True)
        with ExitStack() as stack:
            stack.enter_context(patch.object(s,'pad_hold_stability',side_effect=[dict(available=True,stable=[True,True]),dict(available=False)]))
            stack.enter_context(patch.object(s,'_s5_close_reference',return_value=command))
            stack.enter_context(patch.object(s,'close_ik',side_effect=lambda robot,ref,targets,**kw:targets.ravel()))
            stack.enter_context(patch.object(s,'_s5_incremental_close_plan',side_effect=lambda robot,checker,actual,old,target,**kw: ([(target,24,'s5_close'),(target,24,'s5_close')],dict(passed=path_ok))))
            stack.enter_context(patch.object(s,'_s5_close_connection',side_effect=connection))
            stack.enter_context(patch.object(s,'capture_preload_snapshot',return_value={}))
            stack.enter_context(patch.object(s,'s5_static',return_value={}))
            stack.enter_context(patch.object(s,'s5_step',side_effect=step))
            stack.enter_context(patch.object(s,'s5_move',side_effect=step))
            stack.enter_context(patch.object(s,'s5_note',side_effect=lambda ctx,name,data:notes.append((name,data))))
            stack.enter_context(patch.object(s,'compare_preload',return_value=dict(motor=dict(fingers={}))))
            stack.enter_context(patch.object(s,'_s5_task_motor',return_value=None))
            stack.enter_context(patch.object(s,'s11_motor_snapshot',return_value={}))
            s._s5_correct_tangential_tracking(state,None,set())
        return command,actual,sent,notes

    def test_intervention_keeps_last_command_and_original_node_duration(self):
        command,actual,sent,notes=self.run_case()
        self.assertEqual([row[1] for row in sent],[24,24,60])
        for q,_,_ in sent:
            np.testing.assert_array_equal(q,command)
            self.assertFalse(np.array_equal(q,actual))
        self.assertEqual(sum(name=='s5_tangent_hold_control'for name,_ in notes),2)

    def test_original_fullpath_rejection_remains_effective(self):
        self.assertFalse(self.run_case(path_ok=False)[2])

    def test_actual_to_hold_guard_still_refuses_dispatch(self):
        self.assertFalse(self.run_case(hold_ok=False)[2])

    def test_hold_cannot_change_validated_intervention_duration(self):
        self.assertFalse(self.run_case(retime=True)[2])
