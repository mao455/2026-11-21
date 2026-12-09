import unittest
from motor_feedback import held_pad_coupling_guard


class CoupledProbeTests(unittest.TestCase):
    def check(self, *, command=1e-7, moved=.00012, error=.001,
              increments=(0.,.0002), seen=(True,False), peer_command=.0002):
        motors={'held':dict(commanded_pad_increment_m=command,
            measured_pad_increment_m=[moved,0.,0.],pad_tracking_error_m=error),
            'probing':dict(commanded_pad_increment_m=peer_command)}
        return held_pad_coupling_guard(motors,['held','probing'],increments,seen)

    def test_displaced_held_digit_stops_the_other_digit(self):
        r=self.check()
        self.assertTrue(r['hold_all'])
        self.assertFalse(r['contact_confirmed'])
        self.assertFalse(r['force_observable'])

    def test_stable_preload_and_actual_requested_motion_are_preserved(self):
        self.assertFalse(self.check(moved=1e-6)['hold_all'])
        self.assertFalse(self.check(command=.0002)['hold_all'])
        self.assertFalse(self.check(error=.0001)['hold_all'])

    def test_no_new_probe_and_no_prior_resistance_are_not_contact_evidence(self):
        self.assertFalse(self.check(increments=(0.,0.))['hold_all'])
        self.assertFalse(self.check(seen=(False,False))['hold_all'])

    def test_stationary_interval_is_not_a_peer_probe(self):
        # Future plans cannot explain drift during the completed all-hold window.
        self.assertFalse(self.check(peer_command=0.)['hold_all'])
        self.assertFalse(self.check(peer_command=.000049)['hold_all'])

    def test_resolved_previous_peer_probe_still_preserves_original_stop(self):
        r=self.check(peer_command=.00005)
        self.assertTrue(r['hold_all'])
        self.assertEqual(r['witnesses'][0]['observed_peer_probes'],['probing'])

    def test_unavailable_or_nonfinite_peer_evidence_is_not_invented(self):
        for value in (None,float('nan'),float('inf')):
            self.assertFalse(self.check(peer_command=value)['hold_all'])

    def test_nonselected_digit_is_not_evidence_for_this_grasp(self):
        motors={'held':dict(commanded_pad_increment_m=0.,
            measured_pad_increment_m=[.0001,0.,0.],pad_tracking_error_m=.001),
            'unselected':dict(commanded_pad_increment_m=.001)}
        r=held_pad_coupling_guard(motors,['held','probing'],[0.,.0002],[True,False])
        self.assertFalse(r['hold_all'])

    def test_missing_evidence_is_not_synthesized(self):
        self.assertFalse(held_pad_coupling_guard({},['a','b'],[0.,.001],[True,False])['hold_all'])




class HeldChainCommandTests(unittest.TestCase):
    def hand(self, shared=True):
        import numpy as np
        from types import SimpleNamespace
        class Hand:
            base_indices=np.arange(6)
            active_finger_indices=np.array([6,7,8])
            unused_finger_indices=np.array([],int)
            lo=np.full(9,-1.); hi=np.full(9,1.)
            selected_patches=[dict(support_radius_m=.001)]*2
            finger_names=('a','b');palm_link='palm'
            description=SimpleNamespace(finger_joint_indices={'a':(6,7),'b':(6,8)})
            def tips(self,q):
                p=np.array([[-.02+q[6]+q[7],0.,.01],[.02-q[6]-q[8],0.,.01]])+q[:3]
                pose=np.eye(4);pose[:3,3]=q[:3]
                return p,np.array([[1.,0.,0.],[-1.,0.,0.]]),None,{'palm':pose}
            def grasp_posture(self,q):return dict(passed=True)
        return Hand()

    def test_real_solver_preserves_held_ancestry_and_shared_actuator(self):
        import numpy as np
        import strategy as s
        from unittest.mock import patch
        robot=self.hand();reference=np.zeros(9);command=reference.copy()
        command[[2,6,7,8]]=[.0001,.0001,.0002,.0001]
        current=np.array([.0003,.0002]);proposed=current+[0.,.0002]
        points=robot.tips(command)[0]-robot.tips(command)[1]*current[:,None]
        def path(r,c,a,old,target,**kw):
            return [(target,24,'s5_close')],dict(passed=True,first_rejection=None)
        with patch.object(s,'_s5_incremental_close_plan',side_effect=path):
            nodes,report,amount,reach=s._s5_held_chain_close_plan(robot,object(),command,
                command,reference,points,robot.tips(command)[1],current,proposed,[True,False])
        self.assertTrue(report['passed']);self.assertTrue(reach['passed'])
        np.testing.assert_array_equal(nodes[-1][0][:8],command[:8])
        self.assertGreater(nodes[-1][0][8],command[8]+.00019)
        self.assertFalse(report['contact_confirmed']);self.assertFalse(report['force_known'])
        self.assertEqual(report['fixed_joint_indices'],list(range(8)))

    def test_frozen_shared_joint_cannot_fabricate_subtolerance_probe(self):
        import numpy as np
        import strategy as s
        from unittest.mock import patch
        robot=self.hand();original_tips=robot.tips
        def orthogonal_tips(q):
            p,n,j,poses=original_tips(q)
            p[1,0]+=q[8];p[1,1]+=q[8]
            return p,n,j,poses
        robot.tips=orthogonal_tips
        q=np.zeros(9);p,n=robot.tips(q)[:2]
        with patch.object(s,'_s5_incremental_close_plan') as path:
            nodes,report,amount,reach=s._s5_held_chain_close_plan(robot,object(),q,q,q,p,n,
                [0.,0.],[0.,.000075],[True,False])
        self.assertFalse(report['passed']);self.assertFalse(report['detail']['meaningful_progress'])
        self.assertTrue(reach['passed'])
        self.assertEqual(nodes,[]);path.assert_not_called()

    def test_previous_endpoint_error_is_not_new_probe_progress(self):
        import numpy as np
        import strategy as s
        from unittest.mock import patch
        robot=self.hand();original_tips=robot.tips
        def orthogonal_tips(q):
            p,n,j,poses=original_tips(q)
            p[1,0]+=q[8];p[1,1]+=q[8]
            return p,n,j,poses
        robot.tips=orthogonal_tips
        q=np.zeros(9);p,n=robot.tips(q)[:2]
        p[1]-=n[1]*.000075
        self.assertTrue(s.closure_target_report(robot,q,p,n,[0.,0.])['passed'])
        with patch.object(s,'_s5_incremental_close_plan') as path:
            nodes,report,amount,reach=s._s5_held_chain_close_plan(robot,object(),q,q,q,p,n,
                [0.,0.],[0.,.000075],[True,False])
        self.assertFalse(report['passed']);self.assertFalse(report['detail']['meaningful_progress'])
        self.assertTrue(reach['passed'])
        self.assertEqual(nodes,[]);path.assert_not_called()

    def test_all_fixed_variables_return_current_without_fabricated_progress(self):
        import numpy as np
        import strategy as s
        robot=self.hand();q=np.zeros(9);current=q.copy();current[7]=.0001
        result=s._solve_close_ik_bounded(robot,q,robot.tips(q)[0]+.001,
            fixed_indices=np.arange(9),fixed_q=current)
        np.testing.assert_array_equal(result,current)

    def test_path_repair_cannot_change_held_chain(self):
        import numpy as np
        import strategy as s
        from unittest.mock import patch
        robot=self.hand();q=np.zeros(9);p,n=robot.tips(q)[:2]
        def changed_path(r,c,a,old,target,**kw):
            bad=target.copy();bad[7]+=.0001
            return [(bad,24,'s5_close')],dict(passed=True,first_rejection=None)
        with patch.object(s,'_s5_incremental_close_plan',side_effect=changed_path):
            _,report,_,_=s._s5_held_chain_close_plan(robot,object(),q,q,q,p,n,
                [0.,0.],[0.,.0002],[True,False])
        self.assertFalse(report['passed']);self.assertEqual(report['first_rejection']['gate'],'held_chain_command_changed')

    def test_original_full_path_refusal_is_retained(self):
        import numpy as np
        import strategy as s
        from unittest.mock import patch
        robot=self.hand();q=np.zeros(9);p,n=robot.tips(q)[:2]
        original=dict(passed=False,first_rejection=dict(gate='unused_RGB_object_collision'))
        with patch.object(s,'_s5_incremental_close_plan',return_value=([],original)):
            _,report,_,_=s._s5_held_chain_close_plan(robot,object(),q,q,q,p,n,
                [0.,0.],[0.,.0002],[True,False])
        self.assertFalse(report['passed']);self.assertEqual(report['first_rejection'],original['first_rejection'])

    def test_deadline_and_no_held_pair_do_not_invoke_solver(self):
        import numpy as np
        import strategy as s
        from unittest.mock import patch
        robot=self.hand();q=np.zeros(9);p,n=robot.tips(q)[:2]
        for held,deadline in (([False,False],540.),([True,False],0.)):
            with patch.object(s,'_solve_close_ik_bounded') as solve:
                _,report,_,_=s._s5_held_chain_close_plan(robot,object(),q,q,q,p,n,
                    [0.,0.],[0.,.0002],held,deadline=deadline)
            self.assertFalse(report['passed']);solve.assert_not_called()


if __name__=='__main__':unittest.main()
