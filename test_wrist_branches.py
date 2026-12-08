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

class LocalWristRebuildTests(unittest.TestCase):
    def run_repair(self, allow_alternate, covered=True):
        from contextlib import ExitStack
        robot,q,initial=WristBranchTests().fixture()
        robot.unused_finger_indices=np.array([],int)
        robot.select_pair=lambda *args:None
        robot.tips=lambda value:(np.array([[0.,-.02,.01],[0.,.02,.01]]),None)
        alternate=s.shorter_equivalent_wrist(robot,q,initial)
        old_meta=dict(candidate_id='recorded',planner_candidate_id='recorded',
            contact_fingers=['a','b'],hand_contact_regions=[0,0],contact_regions=[],
            contact_target_method='precontact_opposition')
        old=dict(q=q.copy(),meta=old_meta)
        state=dict(robot=robot,c=old,obs={'actual_q':initial},last=initial.copy(),
            info={'collision_points':np.array([[0.,0.,0.]])},checker=object(),ctx=None)
        update=dict(updated_normals=[[0.,-1.,0.],[0.,1.,0.]],
                    updated_targets_m=[[0.,-.02,.01],[0.,.02,.01]])
        submitted=[]
        def prefix(robot,start,endpoint,points,inward,opening,rise):
            return [(endpoint.copy(),24,'descend')]
        def complete(robot,checker,start,endpoint,inward,meta,retime,command_prefix):
            np.testing.assert_array_equal(command_prefix[-1][0],endpoint)
            submitted.append(endpoint.copy())
            if not allow_alternate and np.allclose(endpoint,alternate):
                meta['first_rejection']='original_geometry_gate';return None
            meta.update(path_audit={'passed':True},per_finger_error_m=[0.,0.])
            return dict(q=endpoint.copy(),meta=meta,points=robot.tips(endpoint)[0],inward=inward)
        def quality(robot,candidate,info):
            candidate['meta']['closure_coverage']={'all_budgeted':covered}
            return {'recomputed_on_repaired_endpoint':True}
        with ExitStack() as stack:
            replacements=dict(s12_task_quality=quality,s13_legal_start=lambda st:initial.copy(),
                apply_contact_geometry=lambda *args:None,
                solve_target_ik=lambda *args:(q.copy(),{'per_finger_error_m':[0.,0.]}),
                _s12_endpoint_gate=lambda *args:True,
                _s5_motion_path=lambda *args:[],_s5_local_approach_prefix=prefix,
                _s12_complete_candidate=complete,_s12_candidate_identity=lambda *args:None,
                s12_select_contacts=lambda *args:None,s5_note=lambda *args:None,
                ContactIntent=lambda *args:SimpleNamespace(errors=lambda pts:np.zeros(2)))
            for name,value in replacements.items():stack.enter_context(patch.object(s,name,value))
            self.assertEqual(s._s5_local_rgb_repair(state,update),covered)
        return q,alternate,state,submitted
    def test_local_repair_binds_rebuilt_prefix_to_equivalent_endpoint(self):
        q,alternate,state,submitted=self.run_repair(True)
        np.testing.assert_array_equal(state['c']['q'],alternate)
        np.testing.assert_array_equal(state['pending_rgb_command_comparison']['new_solution_q'],alternate)
        self.assertEqual(len(submitted),1)
    def test_local_repair_recomputes_quality_before_binding(self):
        _,_,state,_=self.run_repair(True)
        self.assertTrue(state['c']['meta']['task_quality']['recomputed_on_repaired_endpoint'])
    def test_lost_closure_budget_returns_to_full_comparison(self):
        q,_,state,_=self.run_repair(True,covered=False)
        np.testing.assert_array_equal(state['c']['q'],q)
        self.assertNotIn('pending_rgb_command_comparison',state)
    def test_refused_alternate_keeps_original_checked_fallback(self):
        q,alternate,state,submitted=self.run_repair(False)
        np.testing.assert_array_equal(state['c']['q'],q)
        self.assertTrue(any(np.allclose(value,alternate) for value in submitted))
        self.assertNotIn('wrist_coordinate_choice',state['c']['meta'])
