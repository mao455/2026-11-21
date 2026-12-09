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



class RigidAssemblyRetreatTests(unittest.TestCase):
    def fixture(self, collision='housing', tangent=0.):
        inward=np.array([[-1.,0.,0.],[1.,0.,0.]])
        joints=[('mount','housing',None,None,'fixed',None),
                ('a','mount',None,None,'fixed',None),
                ('a','actuated',None,None,'revolute',0)]
        robot=SimpleNamespace(contact_links=('a','b'),finger_names=('a','b'),
            names=list('abcdef'),lo=np.full(6,-1.),hi=np.full(6,1.),
            description=SimpleNamespace(joints=joints),selected_patches=[{},{}],
            tips=lambda q:(np.asarray(q).reshape(2,3),inward,None,{}),
            vertices=lambda poses:np.array([[0.,0.,.01]]))
        def check(q):
            colliding=np.asarray(q)[0]<.0007
            return dict(passed=not colliding,object_collisions=[collision]if colliding else [],
                        self_collisions=[],table_clearance_m=.01)
        checker=SimpleNamespace(check=check,table_z=0.)
        q=np.zeros(6);q[1]=tangent
        meta=dict(contact_target_method='precontact_opposition',targets=np.zeros((2,3)).tolist(),
            inward=inward.tolist(),first_rejection='endpoint_clearance_collision',endpoint=check(q),
            normal_limit_rad=np.pi/2)
        return robot,checker,q,meta

    def test_fixed_descendants_retreat_with_their_control_point_within_original_gate(self):
        robot,checker,q,meta=self.fixture();reference=np.full(6,.02)
        with patch.object(s,'solve_close_ik',side_effect=lambda r,q,t,**kw:np.asarray(t).ravel()) as solve:
            result,report,passed=s._s5_precontact_clearance_repair(robot,q,meta,checker,q,reference=reference)
        self.assertTrue(passed)
        self.assertLess(result[0],.0008)
        self.assertGreaterEqual(result[0],.0007)
        np.testing.assert_array_equal(result[3:],q[3:])
        for call in solve.call_args_list:np.testing.assert_array_equal(call.args[1],reference)
        np.testing.assert_array_equal(report['targets'],np.zeros((2,3)))
        self.assertEqual(report['local_clearance_repair']['colliding_rigid_assembly_owners'],{'housing':0})
        self.assertTrue(all(gate['passed']for gate in report['feasibility_gates']))

    def test_actuated_children_are_not_part_of_the_selected_rigid_contact_assembly(self):
        robot,checker,q,meta=self.fixture('actuated')
        with patch.object(s,'solve_close_ik') as solve:
            _,_,passed=s._s5_precontact_clearance_repair(robot,q,meta,checker,q)
        self.assertFalse(passed);solve.assert_not_called()

    def test_tangential_error_consumes_the_same_target_error_ball(self):
        robot,checker,q,meta=self.fixture(tangent=.00079)
        with patch.object(s,'solve_close_ik',side_effect=lambda r,q,t,**kw:np.asarray(t).ravel()) as solve:
            _,_,passed=s._s5_precontact_clearance_repair(robot,q,meta,checker,q)
        self.assertFalse(passed)
        for call in solve.call_args_list:self.assertLess(np.linalg.norm(call.args[2][0]),.0008)

    def test_expired_shared_deadline_prevents_another_solve(self):
        robot,checker,q,meta=self.fixture()
        with patch.object(s,'solve_close_ik') as solve:
            _,_,passed=s._s5_precontact_clearance_repair(robot,q,meta,checker,q,deadline=0.)
        self.assertFalse(passed);solve.assert_not_called()


    def test_late_ik_return_is_not_accepted(self):
        robot,checker,q,meta=self.fixture();clock=[0.]
        def late(r,q,t,**kwargs):
            self.assertEqual(kwargs['deadline'],1.)
            clock[0]=2.
            return np.asarray(t).ravel()
        with patch.object(s.time,'process_time',side_effect=lambda:clock[0]), \
             patch.object(s,'solve_close_ik',side_effect=late) as solve:
            result,report,passed=s._s5_precontact_clearance_repair(robot,q,meta,checker,q,deadline=1.)
        self.assertFalse(passed);self.assertEqual(solve.call_count,1)
        np.testing.assert_array_equal(result,q)
        self.assertEqual(report['first_rejection'],'local_ik_deadline')

    def test_retreat_keeps_optimizer_diagnostics_under_previous_solution(self):
        robot,checker,q,meta=self.fixture()
        meta.update(s16_numerics={'q':q.tolist()},cost=5.,nfev=17,
            closure_reserve_preview={'original':True})
        with patch.object(s,'solve_close_ik',side_effect=lambda r,q,t,**kw:np.asarray(t).ravel()):
            result,report,passed=s._s5_precontact_clearance_repair(robot,q,meta,checker,q)
        self.assertTrue(passed);self.assertFalse(np.array_equal(result,q))
        old=report['local_clearance_repair']['previous_optimizer_diagnostics']
        for key in ('s16_numerics','cost','nfev','closure_reserve_preview'):
            self.assertNotIn(key,report);self.assertEqual(old[key],meta[key])
        np.testing.assert_array_equal(report['q'],result)


class ClosureDeadlineAndIdentityTests(unittest.TestCase):
    def test_solver_does_not_start_or_accept_work_after_shared_deadline(self):
        robot=SimpleNamespace();q=np.zeros(6);targets=np.zeros((2,3))
        with patch.object(s.time,'process_time',return_value=2.), \
             patch.object(s,'_solve_close_ik_bounded') as basin:
            with self.assertRaises(TimeoutError):s.solve_close_ik(robot,q,targets,deadline=1.)
            basin.assert_not_called()
        clock=[0.]
        def late(*a,**kw):clock[0]=2.;return q.copy()
        with patch.object(s.time,'process_time',side_effect=lambda:clock[0]), \
             patch.object(s,'_solve_close_ik_bounded',side_effect=late) as basin:
            with self.assertRaises(TimeoutError):s.solve_close_ik(robot,q,targets,deadline=1.)
        self.assertEqual(basin.call_count,1)

    def test_candidate_identity_binds_actual_contact_assignment(self):
        c=dict(q=np.zeros(6),points=np.zeros((2,3)),inward=np.zeros((2,3)),prefix=[],
            meta=dict(contact_fingers=['a','b'],hand_contact_regions=[0,0]))
        first=s._s12_candidate_identity(c)
        c['meta']['contact_fingers']=['b','a']
        second=s._s12_candidate_identity(c)
        self.assertNotEqual(first,second)
        c['meta']['fingers']=['stale','diagnostic']
        self.assertEqual(second,s._s12_candidate_identity(c))



class LocalRGBHeightIntervalTests(unittest.TestCase):
    def fixture(self):
        import copy
        points=np.array([[x,y,z] for x in (-.02,.02) for y in (-.001,0.,.001)
                         for z in (.0045,.0055,.0065,.0075)])
        cloud=np.concatenate([points+[x,y,z] for x in (-.0005,.0005)
                              for y in (-.0005,.0005) for z in (-.0005,.0005)])
        info=dict(collision_points=cloud,rgb_occupied_points=points,rgb_voxel_m=.001,
                  half=np.array([.0205,.0015,.00825]),table_z=0.,rgb_geometry_epoch=7)
        targets=np.array([[-.0208,0.,.0055],[.0208,0.,.0055]])
        normals=np.array([[-1.,0.,0.],[1.,0.,0.]])
        regions=[dict(point_world_m=p.tolist(),outward_normal_world=n.tolist(),
                      position_uncertainty_m=.0015) for p,n in zip(targets,normals)]
        q=np.zeros(7)
        robot=SimpleNamespace(select_pair=lambda *a:None,configure_contacts=lambda *a:None,
            tips=lambda q:(targets,-normals,None,{}),fk=lambda q:{},
            vertices=lambda poses:np.array([[0.,0.,.0004]]),description=SimpleNamespace(),selected_patches=[])
        meta=dict(candidate_id='original',planner_candidate_id='original',height_fraction=1/3,
            contact_target_method='precontact_opposition',contact_fingers=['a','b'],
            hand_contact_regions=[0,1],contact_regions=regions,targets=targets.tolist())
        old=dict(q=q,points=targets,inward=-normals,meta=meta,prefix=[],close_route=[])
        state=dict(robot=robot,c=old,info=info,last=q,obs=dict(actual_q=q,step=0),
                   checker=object(),ctx=None,attempt=1)
        update=dict(updated_targets_m=targets.tolist(),updated_normals=normals.tolist(),
            updated_contact_regions=copy.deepcopy(regions),observed_contact_corridor_available=True)
        return state,update

    def test_original_is_lazy_and_unchanged_when_it_succeeds(self):
        state,update=self.fixture()
        with patch.object(s,'observed_height_fractions',side_effect=AssertionError('unneeded search')):
            self.assertIs(next(s._s5_local_rgb_target_updates(state,update,float('inf'))),update)

    def test_new_height_keeps_assignment_balls_and_public_backing(self):
        state,update=self.fixture()
        with patch.object(s,'observed_height_fractions',return_value=(.4,.6)):
            rows=list(s._s5_local_rgb_target_updates(state,update,float('inf')))
        self.assertEqual(len(rows),2)
        chosen=rows[1];a=chosen['local_height_interval']
        self.assertAlmostEqual(a['height_world_m'],.0066)
        self.assertTrue(np.all(np.array(a['displacement_m'])<=.0015))
        np.testing.assert_allclose(chosen['updated_normals'],update['updated_normals'])
        for row in chosen['updated_contact_regions']:
            self.assertTrue(row['observed_probe_corridor']['passed'])
            self.assertFalse(row['observed_probe_corridor']['contact_confirmed'])
        self.assertEqual(state['c']['meta']['height_fraction'],1/3)

    def test_lost_evidence_or_expired_deadline_prevents_alternatives(self):
        for condition in ('lost','unobserved','expired','nonopposition'):
            with self.subTest(condition=condition):
                state,update=self.fixture();deadline=float('inf')
                if condition=='lost':update['observed_contact_corridor_available']=False
                if condition=='unobserved':state['info'].pop('rgb_occupied_points')
                if condition=='expired':deadline=0.
                if condition=='nonopposition':state['c']['meta']['contact_target_method']='surface'
                with patch.object(s,'observed_height_fractions',side_effect=AssertionError('no permission')):
                    self.assertEqual(list(s._s5_local_rgb_target_updates(state,update,deadline)),[update])

    def test_retreat_is_preserved_and_fresh_interval_is_recomputed(self):
        state,update=self.fixture();retreat=np.array([.0004,.0006])
        state['c']['meta']['approach_retreat_m']=retreat.tolist()
        update['updated_targets_m']=(np.asarray(update['updated_targets_m'])+
            np.asarray(update['updated_normals'])*retreat[:,None]).tolist()
        with patch.object(s,'observed_height_fractions',return_value=(.4,)):
            rows=list(s._s5_local_rgb_target_updates(state,update,float('inf')))
        self.assertEqual(len(rows),2)
        interval=rows[1]['updated_target_interval']
        np.testing.assert_allclose(interval['approach_retreat_m'],retreat)
        np.testing.assert_allclose(interval['targets_m'],rows[1]['updated_targets_m'])
        self.assertTrue(np.all(retreat<=interval['upper_m']))
        state['c']['meta']['approach_retreat_m']=[.01,.01]
        with patch.object(s,'observed_height_fractions',return_value=(.4,)):
            self.assertEqual(len(list(s._s5_local_rgb_target_updates(state,update,float('inf')))),1)

    def repair(self, late=False, covered=True):
        from contextlib import ExitStack
        state,update=self.fixture();clock=[0.];deadlines=[];old=state['c']
        def solve(robot,prior,targets,inward):
            deadlines.append(robot.ik_deadline_ceiling)
            clock[0]+=4. if len(deadlines)==1 or not late else 20.
            q=np.zeros(7);q[0]=len(deadlines)
            return q,dict(targets=np.asarray(targets).tolist(),inward=np.asarray(inward).tolist(),
                          per_finger_error_m=[0.,0.],normal_error_rad=[0.,0.])
        def gate(robot,q,meta,*a):
            if len(deadlines)==1:meta['first_rejection']='per_finger_position';return False
            return True
        def complete(robot,checker,start,q,inward,meta,*a,**kw):
            meta['path_audit']={'passed':True}
            return dict(q=q,points=np.asarray(meta['targets']),inward=inward,meta=meta,
                        prefix=[(q,24,'descend')],close_route=[])
        def quality(robot,candidate,info):
            candidate['meta']['closure_coverage']={'all_budgeted':covered}
            return {'fresh_endpoint':True}
        with ExitStack() as stack:
            replacements=dict(s13_legal_start=lambda st:np.zeros(7),apply_contact_geometry=lambda *a:None,
                solve_target_ik=solve,_s12_endpoint_gate=gate,
                _s5_precontact_clearance_repair=lambda robot,q,meta,*a,**kw:(q,meta,False),
                _s5_motion_path=lambda *a:[],_s5_local_approach_prefix=lambda *a:[],
                shorter_equivalent_wrist=lambda *a:None,_s12_complete_candidate=complete,
                s12_task_quality=quality,s5_note=lambda *a:None,
                s9_frame=lambda *a:0,ContactIntent=lambda *a:SimpleNamespace(errors=lambda pts:np.zeros(2)),
                observed_height_fractions=lambda info:(.4,))
            for name,value in replacements.items():stack.enter_context(patch.object(s,name,value))
            stack.enter_context(patch.object(s.time,'process_time',side_effect=lambda:clock[0]))
            result=s._s5_local_rgb_repair(state,update)
        return result,state,old,deadlines

    def test_failed_original_and_height_retry_share_one_deadline_and_refresh_binding(self):
        result,state,old,deadlines=self.repair()
        self.assertTrue(result);self.assertEqual(deadlines,[18.,18.])
        meta=state['c']['meta'];self.assertAlmostEqual(meta['height_fraction'],.4)
        self.assertEqual(len(meta['local_solution_trials']),2)
        self.assertTrue(meta['task_quality']['fresh_endpoint'])
        self.assertEqual(meta['rgb_contact_geometry_epoch'],7)
        self.assertNotEqual(meta['planner_candidate_id'],old['meta']['planner_candidate_id'])
        self.assertEqual(state['candidate_pool'],[])
        np.testing.assert_allclose(meta['targets'],meta['visual_update']['updated_targets_m'])
        np.testing.assert_allclose(np.array(meta['targets'])[:,2],.0066)
        np.testing.assert_allclose(np.array(old['meta']['targets'])[:,2],.0055)

    def test_late_or_uncovered_alternative_never_replaces_bound_candidate(self):
        for late,covered in ((True,True),(False,False)):
            with self.subTest(late=late,covered=covered):
                result,state,old,deadlines=self.repair(late,covered)
                self.assertFalse(result);self.assertIs(state['c'],old)
                self.assertEqual(deadlines,[18.,18.])
                self.assertNotIn('pending_rgb_command_comparison',state)


if __name__=='__main__':unittest.main()
