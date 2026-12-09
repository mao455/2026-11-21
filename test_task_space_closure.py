"""Physical task-unit invariance and rejection of fictitious closure reserve."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from motor_feedback import pad_interval_feedback
import strategy as s


class SliderHand:
    # Analytic test mechanism: two independent opposable pads and a free palm.
    # The gear changes joint units while preserving the same pad motion.
    def __init__(self, gear=1.):
        self.gear=gear; self.palm_link='palm'; self.finger_names=('a','b')
        self.selected_patches=[dict(support_radius_m=.001)]*2
    def tips(self,q):
        q=np.asarray(q);palm=np.eye(4);palm[0,3]=q[0]
        p=np.array([[-.01+q[1]*self.gear,0.,0.],[.01-q[2]*self.gear,0.,0.]])
        p[:,0]+=q[0]
        return p,np.array([[1.,0,0],[-1.,0,0]]),None,{'palm':palm}


def observation(q, v=(0,0,0)):
    return dict(actual_q=list(q),actual_qvel=list(v))


class TaskFeedbackTests(unittest.TestCase):
    def test_identical_motion_with_different_joint_units(self):
        reports=[]
        for gear in (1.,.05,2.):
            robot=SliderHand(gear)
            reports.append(pad_interval_feedback(robot,observation([0,0,0]),
                observation([0,.0001/gear,.0002/gear],[0,.001/gear,.001/gear]),
                [0,0,0],[0,.0002/gear,.0002/gear]))
        for report in reports:
            self.assertAlmostEqual(report['fingers']['a']['drive_deficit'],.5)
            self.assertEqual(report['fingers']['a']['evidence_state'],'settled_resistance_proxy')
            self.assertAlmostEqual(report['fingers']['b']['drive_deficit'],0.)
            self.assertAlmostEqual(report['fingers']['a']['pad_speed_m_s'],.001,places=8)

    def test_wrist_compensation_cannot_fake_finger_progress(self):
        report=pad_interval_feedback(SliderHand(),observation([0,0,0]),
            observation([.001,0,0],[.1,0,0]),[0,0,0],[.001,.0003,.0003])
        for row in report['fingers'].values():
            self.assertAlmostEqual(row['drive_deficit'],1.)
            self.assertAlmostEqual(row['pad_speed_m_s'],0.)
            self.assertFalse(row['contact_confirmed'])

    def test_small_or_zero_command_cannot_indicate_resistance(self):
        for delta in (0.,1e-6,4e-5):
            report=pad_interval_feedback(SliderHand(),observation([0,0,0]),
                observation([0,-.0001,-.0001]),[0,0,0],[0,delta,delta])
            self.assertIsNone(report['fingers']['a']['drive_deficit'])

    def test_unsettled_motion_is_lag_not_contact(self):
        report=pad_interval_feedback(SliderHand(),observation([0,0,0]),
            observation([0,0,0],[0,.01,.01]),[0,0,0],[0,.0003,.0003])
        self.assertEqual(report['fingers']['a']['evidence_state'],'suspected_lag')

    def test_already_at_target_is_not_resistance(self):
        report=pad_interval_feedback(SliderHand(),observation([0,.0003,.0003]),
            observation([0,.0003,.0003]),[0,0,0],[0,.0003,.0003])
        self.assertEqual(report['fingers']['a']['evidence_state'],'following_command')
        self.assertAlmostEqual(report['fingers']['a']['pad_tracking_error_m'],0.)

    def test_nonfinite_encoder_fails(self):
        with self.assertRaises(ValueError):
            pad_interval_feedback(SliderHand(),observation([0,0,0]),
                observation([0,np.nan,0]),[0,0,0],[0,.001,.001])


class ClosureReachTests(unittest.TestCase):
    def test_optimizer_return_is_not_achieved_squeeze(self):
        robot=SliderHand();p=robot.tips([0,0,0])[0];n=robot.tips([0,0,0])[1]
        report=s.closure_target_report(robot,[0,.002,.002],p,n,.0075)
        self.assertFalse(report['passed'])
        np.testing.assert_allclose(report['commanded_squeeze_m'],[.002,.002])
        self.assertTrue(s.closure_target_report(robot,[0,.002,.002],p,n,.002)['passed'])

    def test_preview_stops_at_reachable_limit(self):
        robot=SliderHand();robot.unused_finger_indices=np.array([],int)
        robot.base_indices=np.array([0,1,2]);robot.surface_search_start_cpu=0.
        p,n=robot.tips([0,0,0])[:2]
        audit=dict(passed=True,min_table_clearance_m=.001,first_rejection=None,checked_nodes=1,idle_links=[])
        def ik(robot,q,target):
            amount=min(.002,float(target[0,0]-p[0,0]));return np.array([0,amount,amount])
        with patch.object(s,'_s5_initial_close_motion',return_value=([(np.array([0,.0005,.0005]),24,'s5_close')],.0005,audit)), \
             patch.object(s,'_s5_unused_links',return_value=set()), \
             patch.object(s,'close_ik',side_effect=ik), \
             patch.object(s,'_s5_incremental_close_plan',side_effect=lambda r,c,a,l,t,**kw:([(t,24,'s5_close')],audit)), \
             patch.object(s,'_s5_motion_path',side_effect=lambda a,b,n,p:[(b,n,p)]), \
             patch.object(s,'_s12_path_gate',return_value=audit):
            _,result=s._s5_servo_preview(robot,None,np.zeros(3),np.zeros(3),p,n)
        self.assertLessEqual(result['achievable_squeeze_m'],.002)
        self.assertEqual(result['squeeze_stop']['audit']['first_rejection']['gate'],'closure_target_unreachable')


class ProbeBudgetTests(unittest.TestCase):
    def test_small_patch_does_not_truncate_physical_search_distance(self):
        radius=.0002198
        rounds=s.closure_round_budget(.0055,.0005,[radius,.001],18000)
        self.assertGreater(rounds,28)
        self.assertGreaterEqual(.0005+(rounds-2)*radius/3,.0055)

    def test_standard_patch_preserves_original_round_allowance(self):
        self.assertEqual(s.closure_round_budget(.0055,.0005,[.001,.002],18000),28)

    def test_limited_episode_budget_keeps_proof_reserve(self):
        self.assertEqual(s.closure_round_budget(.0075,.0005,[.0001],3000),5)
        self.assertEqual(s.closure_round_budget(.0075,.0005,[.0001],2000),0)

    def test_invalid_patch_refused(self):
        with self.assertRaises(ValueError):s.closure_round_budget(.0055,.0005,[0.],10000)


class FinalLiftTests(unittest.TestCase):
    def run_decision(self, action):
        state=dict(obs={'actual_q':[0.,0.,0.,0.,0.,0.]},
                   robot=SimpleNamespace(base_indices=[0,1,2,3,4,5]))
        calls=[]
        def lift(st,height,hold):
            calls.append(height);st['obs']['actual_q'][2]=height
        def decide(st,phase,**kw):
            return {'action':action if phase=='final' else 'continue_lift'}
        with patch.object(s,'s5_lift',side_effect=lift),patch.object(s,'s5_decide',side_effect=decide), \
             patch.object(s,'s106_active_support'),patch.object(s,'s13_log'), \
             patch.object(s,'_s5_closure_reference_q',return_value=np.zeros(6)):
            s.s13_evaluate(state)
        return calls

    def test_better_visibility_does_not_remove_final_verification(self):
        supported=self.run_decision('stop_supported')
        unknown=self.run_decision('stop_unknown')
        self.assertEqual(supported,unknown)
        self.assertAlmostEqual(supported[-1],.032)

    def test_empty_retry_does_not_receive_an_extra_lift(self):
        calls=self.run_decision('retry')
        self.assertEqual(calls,[.003,.0165,.03])


class GeometryRepresentationTests(unittest.TestCase):
    def test_clearance_is_independent_of_clear_mesh_density(self):
        original=np.array([[0,0,0.0005],[0,0,.02]])
        dense=np.vstack([original,np.tile([0,0,.02],(10000,1))])
        np.testing.assert_allclose(s.table_clearance_residual(original,0),
                                   s.table_clearance_residual(dense,0))
        # A rigid vertical scene/table translation is also just coordinates.
        np.testing.assert_allclose(s.table_clearance_residual(original,0),
            s.table_clearance_residual(original+[0,0,.25],.25))


if __name__=='__main__': unittest.main()

class ProbeScheduleTests(unittest.TestCase):
    def test_unequal_contact_resolution_is_preserved(self):
        delta=s.closure_probe_increment([.0003,.003],1)
        np.testing.assert_allclose(delta,[.0001,.00035])
    def test_first_probe_is_bounded_by_resolution_and_global_step(self):
        np.testing.assert_allclose(s.closure_probe_increment([.0003,.003],0),[.0001,.00025])
    def test_permuting_fingers_only_permutes_increments(self):
        radii=np.array([.0003,.003,.0006])
        np.testing.assert_allclose(s.closure_probe_increment(radii[[2,0,1]],2),s.closure_probe_increment(radii,2)[[2,0,1]])


class ClosureTranslationBoundTests(unittest.TestCase):
    def test_request_travel_not_small_pad_radius_sets_redundant_bound(self):
        from types import SimpleNamespace
        import strategy as s
        points=np.array([[-.01,0.,.005],[.01,0.,.005]])
        robot=SimpleNamespace(selected_patches=[{'support_radius_m':.0005}]*2,
            tips=lambda q:(points,None,None,None))
        targets=points+np.array([[.001,0.,0.],[-.002,0.,0.]])
        self.assertAlmostEqual(s.closure_translation_limit(robot,np.zeros(3),targets),.002)
        robot.selected_patches=[{'support_radius_m':.003}]*2
        self.assertAlmostEqual(s.closure_translation_limit(robot,np.zeros(3),targets),.003)

    def test_failed_correction_cannot_replace_original(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import strategy as s
        reference=np.zeros(2);targets=np.zeros((2,3));original=np.array([1.,0.]);trial=np.array([2.,0.])
        robot=SimpleNamespace(selected_patches=[{'support_radius_m':.0005}]*2,
            tips=lambda q:(np.full((2,3),.002 if q[0]==0 else (.001 if q[0]==1 else .00001)),None,None,None),
            ik_checker=SimpleNamespace(check=lambda *a,**k:dict(passed=False)))
        with patch.object(s,'_solve_close_ik_bounded',side_effect=[original,trial]):
            np.testing.assert_array_equal(s.solve_close_ik(robot,reference,targets),original)

    def test_original_accurate_solution_is_preserved(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import strategy as s
        original=np.array([1.,0.]);robot=SimpleNamespace(tips=lambda q:(np.zeros((2,3)),None,None,None))
        with patch.object(s,'_solve_close_ik_bounded',return_value=original)as solve:
            np.testing.assert_array_equal(s.solve_close_ik(robot,np.zeros(2),np.zeros((2,3))),original)
            self.assertEqual(solve.call_count,1)


class PreviewCapTests(unittest.TestCase):
    def test_preview_uses_same_attempt_cap_as_dispatch(self):
        for attempt in (1,2,3):
            robot=SliderHand();robot.unused_finger_indices=np.array([],int)
            robot.base_indices=np.array([0,1,2]);robot.surface_search_start_cpu=0.
            points,inward=robot.tips([0,0,0])[:2];requests=[]
            audit=dict(passed=True,min_table_clearance_m=.001,first_rejection=None,checked_nodes=1,idle_links=[])
            def ik(robot,q,targets):
                amount=targets[0,0]-points[0,0];requests.append(amount)
                return np.array([0.,amount,amount])
            cap=s.s5_closure_cap(attempt)
            with patch.object(s,'_s5_initial_close_motion',return_value=([(np.array([0,.0005,.0005]),24,'s5_close')],.0005,audit)), \
                 patch.object(s,'_s5_unused_links',return_value=set()), \
                 patch.object(s,'close_ik',side_effect=ik), \
                 patch.object(s,'_s5_incremental_close_plan',side_effect=lambda r,c,a,l,t,**kw:([(t,24,'s5_close')],audit)), \
                 patch.object(s,'_s5_motion_path',side_effect=lambda a,b,n,p:[(b,n,p)]), \
                 patch.object(s,'_s12_path_gate',return_value=audit):
                _,report=s._s5_servo_preview(robot,None,np.zeros(3),np.zeros(3),points,inward,cap=cap)
            self.assertAlmostEqual(report['closure_cap_m'],cap)
            self.assertAlmostEqual(report['achievable_squeeze_m'],cap)
            self.assertLessEqual(max(requests),cap+1e-12)


class ClosureRotationBoundTests(unittest.TestCase):
    def test_bound_is_invariant_to_scale_frame_and_digit_order(self):
        points=np.array([[-.02,0.,.004],[.02,0.,.004]])
        delta=np.array([[.001,0.,0.],[-.002,0.,0.]])
        expected=np.arctan2(.002,.04)
        for scale in (.2,1.,3.):
            for order in ([0,1],[1,0]):
                shifted=(points*scale+[.3,-.2,.5])[order]
                robot=SimpleNamespace(tips=lambda q:(shifted,None,None,None))
                self.assertAlmostEqual(s.closure_rotation_limit(robot,None,shifted+delta[order]*scale),expected)
    def test_coincident_contacts_do_not_allow_unbounded_rotation(self):
        robot=SimpleNamespace(tips=lambda q:(np.zeros((2,3)),None,None,None))
        self.assertEqual(s.closure_rotation_limit(robot,None,np.ones((2,3))),0.)
    def test_zero_travel_preserves_orientation(self):
        robot=SliderHand();p=robot.tips([0,0,0])[0]
        self.assertEqual(s.closure_rotation_limit(robot,[0,0,0],p),0.)


class ClosureTwistGateTests(unittest.TestCase):
    def fixture(self,radius=.0005,geometry=True,posture=True,turn=0.):
        points=np.array([[-.01,0.,.005],[.01,0.,.005]])
        delta=np.array([[.001,0.,0.],[-.002,0.,0.]])
        def tips(q):
            q=np.asarray(q);palm=np.eye(4)
            palm[:3,:3]=s.Rotation.from_euler('z',q[5]).as_matrix()
            return points+delta*q[-1]/2,np.zeros((2,3)),None,{'palm':palm}
        robot=SimpleNamespace(selected_patches=[{'support_radius_m':radius}]*2,
            tips=tips,base_indices=np.arange(6),palm_link='palm',
            ik_checker=SimpleNamespace(check=lambda *a,**kw:{'passed':geometry}),
            grasp_posture=lambda q:{'passed':posture})
        base=np.zeros(7);trial=base.copy();trial[-1]=1.
        coupled=base.copy();coupled[-1]=2.;coupled[5]=turn
        return robot,points+delta,base,trial,coupled
    def test_successful_bounded_twist_retains_original_target_threshold(self):
        robot,targets,base,trial,coupled=self.fixture(turn=.02)
        with patch.object(s,'_solve_close_ik_bounded',side_effect=[base,trial,coupled])as solve:
            np.testing.assert_array_equal(s.solve_close_ik(robot,base,targets),coupled)
            self.assertGreater(solve.call_args.kwargs['rotation_limit'],.02)
    def test_each_twist_gate_is_mandatory(self):
        for kwargs in ({'geometry':False},{'posture':False},{'turn':.3}):
            robot,targets,base,trial,coupled=self.fixture(**kwargs)
            with patch.object(s,'_solve_close_ik_bounded',side_effect=[base,trial,coupled,coupled]):
                np.testing.assert_array_equal(s.solve_close_ik(robot,base,targets),base)
    def test_large_pad_can_need_rotation_without_more_translation(self):
        robot,targets,base,trial,coupled=self.fixture(radius=.003,turn=.02)
        with patch.object(s,'_solve_close_ik_bounded',side_effect=[base,coupled]):
            np.testing.assert_array_equal(s.solve_close_ik(robot,base,targets),coupled)


class WholeHandClosureTests(unittest.TestCase):
    class Hand:
        # Analytic geometry: active flexion raises pads; palm descent is needed
        # to keep their height. An idle digit must retract to clear the table.
        def __init__(self):
            self.base_indices=np.arange(6);self.active_finger_indices=np.array([6,7])
            self.unused_finger_indices=np.array([8]);self.palm_link='palm'
            self.names=[str(i) for i in range(9)]
            self.lo=np.full(9,-1.);self.hi=np.full(9,1.)
            self.selected_patches=[dict(support_radius_m=.003)]*2
            self.ik_checker=self
        def tips(self,q):
            q=np.asarray(q);palm=np.eye(4);palm[:3,3]=q[:3]
            points=np.array([[-.01+.01*q[6],0.,.005+.01*q[6]],
                             [.01-.01*q[7],0.,.005+.01*q[7]]])+q[:3]
            idle=np.eye(4);idle[2,3]=.001+q[2]+.01*q[8]
            return points,np.array([[1.,0.,0.],[-1.,0.,0.]]),None,{'palm':palm,'idle':idle}
        def optimization_clearance(self,poses,object_check=False):
            return np.array([max(.0008-poses['idle'][2,3],0.)])
        def check(self,q,object_check=False):
            height=self.tips(q)[3]['idle'][2,3]
            return dict(passed=bool(height>=.00065),table_clearance_m=float(height),object_collisions=[])

    def test_idle_motion_restores_target_with_same_table_constraint(self):
        robot=self.Hand();q=np.zeros(9)
        targets=robot.tips(q)[0]+[[.002,0,0],[-.002,0,0]]
        fixed=s._solve_close_ik_bounded(robot,q,targets)
        self.assertFalse(robot.check(fixed)['passed'] and
            np.linalg.norm(robot.tips(fixed)[0]-targets,axis=1).max()<=.0001)
        whole=s.solve_close_ik(robot,q,targets)
        self.assertLessEqual(np.linalg.norm(robot.tips(whole)[0]-targets,axis=1).max(),.0001)
        self.assertTrue(robot.check(whole)['passed'])
        self.assertGreater(whole[8],.1)
        np.testing.assert_array_equal(whole[3:6],q[3:6])

    def test_reachable_solution_preserves_idle_joint_and_original_result(self):
        robot=self.Hand();q=np.zeros(9);q[8]=.5
        targets=robot.tips(q)[0]+[[.002,0,0],[-.002,0,0]]
        old=s._solve_close_ik_bounded(robot,q,targets)
        np.testing.assert_array_equal(s.solve_close_ik(robot,q,targets),old)
        self.assertEqual(old[8],q[8])

    def test_whole_hand_endpoint_does_not_exempt_idle_object_collision(self):
        robot=self.Hand();q=np.zeros(9)
        targets=robot.tips(q)[0]+[[.002,0,0],[-.002,0,0]]
        whole=s.solve_close_ik(robot,q,targets)
        check=robot.check
        def obstacle(cur,object_check=True):
            report=check(cur,object_check)
            if object_check and cur[8]>.01:
                report.update(passed=False,object_collisions=['idle'])
            return report
        robot.check=obstacle
        with patch.object(s,'_s5_unused_links',return_value={'idle'}):
            _,report=s._s5_incremental_close_plan(robot,robot,q,q,whole,cpu_deadline=0.)
        self.assertFalse(report['passed'])


class ContinuousNormalRetryTests(unittest.TestCase):
    class Hand:
        def __init__(self):
            self.base_indices=np.arange(6);self.active_finger_indices=np.array([6,7])
            self.unused_finger_indices=np.array([],int);self.palm_link='palm'
            self.lo=np.full(8,-1.);self.hi=np.full(8,1.)
            self.selected_patches=[dict(support_radius_m=.001)]*2
        def tips(self,q):
            from scipy.spatial.transform import Rotation
            q=np.asarray(q);T=np.eye(4);T[:3,:3]=Rotation.from_euler('xyz',q[3:6]).as_matrix();T[:3,3]=q[:3]
            points=np.array([[-.02+q[6],0.,.01],[.02-q[7],0.,.01]])
            normals=np.array([[1.,0.,0.],[-1.,0.,0.]])
            return points@T[:3,:3].T+q[:3],normals@T[:3,:3].T,None,{'palm':T}
        def grasp_posture(self,q):return dict(passed=True)
    def setUp(self):
        self.robot=self.Hand();self.ref=np.zeros(8);self.current=np.array([.001,.002])
        self.command=self.ref.copy();self.command[6:]=self.current
        self.points,self.inward=self.robot.tips(self.ref)[:2]
        self.proposed=self.current+[0.,.0002]
        self.actual=self.command.copy();self.actual[6]-=.0005
    def run_retry(self):
        return s._s5_continuous_close_plan(self.robot,object(),self.actual,self.command,
            self.ref,self.points,self.inward,self.current,self.proposed,
            deadline=s.time.process_time()+10.)
    def test_held_digit_need_not_move_and_actual_state_path_is_required(self):
        self.command[6]+=.00002
        with patch.object(s,'_s5_incremental_close_plan',return_value=([(self.command,6,'test')],dict(passed=True))) as audit:
            nodes,report=self.run_retry()
        self.assertTrue(report['passed']);self.assertTrue(report['meaningful_progress'])
        self.assertLess(max(report['closure_reach']['target_error_m']),.0001)
        self.assertGreaterEqual(report['driven_progress_m'][1],.00005)
        np.testing.assert_array_equal(audit.call_args.args[2],self.actual)
        np.testing.assert_array_equal(audit.call_args.args[3],self.command)
        np.testing.assert_array_equal(self.ref,np.zeros(8))
    def test_accurate_endpoint_does_not_override_failed_path(self):
        with patch.object(s,'_s5_incremental_close_plan',return_value=([],dict(passed=False,first_rejection={'gate':'clearance_collision'}))):
            nodes,report=self.run_retry()
        self.assertFalse(report['passed']);self.assertEqual(nodes,[])
    def test_tracking_tolerance_cannot_manufacture_driven_progress(self):
        self.proposed=self.current+[0.,.00005]
        with patch.object(s,'_solve_close_ik_bounded',return_value=self.command),patch.object(s,'_s5_incremental_close_plan') as path:
            nodes,report=self.run_retry()
        self.assertFalse(report['passed']);self.assertFalse(report['meaningful_progress']);path.assert_not_called()
    def test_total_pose_bound_uses_nominal_not_current_command(self):
        bad=self.command.copy();bad[0]=.005;bad[6]-=.005;bad[7]+=.0052
        with patch.object(s,'_solve_close_ik_bounded',return_value=bad),patch.object(s,'_s5_incremental_close_plan') as path:
            nodes,report=self.run_retry()
        self.assertFalse(report['passed']);self.assertTrue(report['closure_reach']['passed']);path.assert_not_called()
    def test_expired_budget_never_starts_solver_or_path(self):
        with patch.object(s,'_solve_close_ik_bounded') as solve,patch.object(s,'_s5_incremental_close_plan') as path:
            nodes,report=s._s5_continuous_close_plan(self.robot,object(),self.actual,self.command,
                self.ref,self.points,self.inward,self.current,self.proposed,deadline=0.)
        self.assertFalse(report['passed']);solve.assert_not_called();path.assert_not_called()
    def test_solver_timeout_returns_refusal_without_dispatch(self):
        with patch.object(s,'_solve_close_ik_bounded',side_effect=TimeoutError),patch.object(s,'_s5_incremental_close_plan') as path:
            nodes,report=self.run_retry()
        self.assertFalse(report['passed']);path.assert_not_called()
