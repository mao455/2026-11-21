"""Regression for confusing an approach direction with a hull face normal."""
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
import strategy as s


def wedge():
    cloud=np.array([[-.012,-.008,0],[-.012,.008,0],[.012,-.008,0],
                    [.012,.008,0],[-.012,-.008,.02],[-.012,.008,.02]])
    return dict(collision_points=cloud,center=np.array([0.,0.,.01]),
                half=np.array([.012,.008,.01]),table_z=0.)


class ApproachIntentTests(unittest.TestCase):
    def test_tilted_hull_does_not_force_tilted_precontact_normal(self):
        info=wedge();axis=np.array([1.,0.,0.])
        facets=s._s12_rgb_contact_regions(info,axis,[.4,.4],[0.,0.])
        approach=s._s12_precontact_opposition(info,axis,.4)
        self.assertGreater(abs(facets[1]['outward_normal_world'][2]),.1)
        normals=np.array([r['outward_normal_world']for r in approach])
        np.testing.assert_allclose(normals,[[-1,0,0],[1,0,0]])
        points=np.array([r['point_world_m']for r in approach])
        self.assertGreater(points[1,0],info['collision_points'][:,0].max())
        self.assertLess(points[0,0],info['collision_points'][:,0].min())
        self.assertTrue(all('unobserved' in r['visibility']for r in approach))

    def test_approach_transforms_with_scene_and_table(self):
        info=wedge();rotation=Rotation.from_euler('z',.71).as_matrix()
        shift=np.array([.12,-.08,.025]);axis=np.array([1.,0.,0.])
        expected=s._s12_precontact_opposition(info,axis,.4)
        moved=dict(info,collision_points=info['collision_points']@rotation.T+shift,
                   center=info['center']@rotation.T+shift,table_z=shift[2])
        actual=s._s12_precontact_opposition(moved,rotation@axis,.4)
        np.testing.assert_allclose([r['point_world_m']for r in actual],
            np.array([r['point_world_m']for r in expected])@rotation.T+shift,atol=1e-12)
        np.testing.assert_allclose([r['outward_normal_world']for r in actual],
            np.array([r['outward_normal_world']for r in expected])@rotation.T,atol=1e-12)

    def test_fresh_rgb_keeps_selected_approach_intent(self):
        info=wedge();rows=s._s12_precontact_opposition(info,[1.,0.,0.],.6)
        targets=np.array([r['point_world_m']for r in rows])
        robot=SimpleNamespace(select_pair=lambda *args:None)
        meta=dict(contact_fingers=['digit_a','digit_b'],hand_contact_regions=[0,0],
            targets=targets.tolist(),contact_target_method='precontact_opposition',height_fraction=.6)
        state=dict(robot=robot,c=dict(meta=meta,inward=np.array([[1.,0.,0.],[-1.,0.,0.]])),
            last=np.zeros(8),obs=dict(actual_q=np.zeros(8)),ctx=None)
        moved=dict(info,collision_points=info['collision_points']+np.array([.002,0.,0.]))
        with patch.object(s,'s5_note'):
            update=s._s5_selected_surface_change(state,moved,.002)
        np.testing.assert_allclose(update['updated_targets_m'],targets+np.array([.002,0.,0.]))
        np.testing.assert_allclose(update['updated_normals'],[[-1.,0.,0.],[1.,0.,0.]])
        self.assertTrue(update['material'])

    def test_fusion_ignores_stale_incremental_registration_fields(self):
        info=wedge();rows=s._s12_precontact_opposition(info,[1.,0,0],.4)
        targets=np.array([r['point_world_m'] for r in rows])
        meta=dict(contact_fingers=['a','b'],hand_contact_regions=[0,0],targets=targets,
            contact_target_method='precontact_opposition',height_fraction=.4)
        state=dict(robot=SimpleNamespace(select_pair=lambda *a:None),c=dict(meta=meta,inward=np.array([[1.,0,0],[-1.,0,0]])),last=np.zeros(7),obs=dict(actual_q=np.zeros(7)),ctx=None)
        refined=dict(info,rgb_update_kind='fusion',rgb_incremental_rotation=np.eye(3),
            rgb_pose_matrix=np.eye(4),collision_points=info['collision_points']+[.002,0,0])
        with patch.object(s,'s5_note'):
            update=s._s5_selected_surface_change(state,refined,.002)
        np.testing.assert_allclose(update['updated_targets_m'],targets+[.002,0,0])
        self.assertTrue(update['material'])


    def test_rejected_direct_candidates_retain_both_region_families(self):
        # Exercise producer and fallback consumer together after all direct IK
        # candidates fail. Region changes retain both approach semantics.
        info=wedge();q=np.zeros(8);axis=np.array([1.,0.,0.]);seen=[]
        robot=SimpleNamespace(catalog={'a':{'geometry_class':'legacy_static_contact_surface'},'b':{}},contact_region_indices=(0,0),
            selected_patches=[{'contact_model':{'friction_coefficient':.8}}]*2,
            unused_finger_indices=np.array([],dtype=int),select_pair=lambda *a:None,
            select_regions=lambda *a:None,tips=lambda q:(np.zeros((2,3)),np.zeros((2,3)),None,None))
        state=dict(ctx=SimpleNamespace(robot_description={'contact_mode':'two'}),attempt=1)
        class ReachedFallback(Exception):pass
        def proposal(bank,goals,inward,limit):
            seen.append((goals.copy(),inward.copy()))
            if len(seen)==2:raise ReachedFallback()
            return []
        with ExitStack() as stack:
            bank=stack.enter_context(patch('kinematic_candidates.KinematicCandidateBank'))
            bank.return_value.rank.return_value=(0.,[])
            stack.enter_context(patch('kinematic_candidates.joint_region_proposals',side_effect=proposal))
            stack.enter_context(patch.object(s,'grasp_seed',return_value=q))
            stack.enter_context(patch.object(s,'optimize',side_effect=lambda *a:(q.copy(),{})))
            stack.enter_context(patch.object(s,'_s12_retry_near_contact',side_effect=lambda r,p,g,n,q,m:(q,m)))
            stack.enter_context(patch.object(s,'_s12_endpoint_gate',return_value=False))
            stack.enter_context(patch.object(s,'_s12_retry_target_interval',side_effect=lambda r,p,q,m,*a:(q,m,False)))
            stack.enter_context(patch.object(s,'s5_note'))
            stack.enter_context(patch.object(s.time,'process_time',return_value=1.))
            with self.assertRaises(ReachedFallback):
                s._rank_contact_candidates_search(state,robot,info,q,None,q,[axis],[.4],0.,'test_RGB')
        surface=s._s12_rgb_contact_regions(info,axis,[.4,.4],[0.,0.])
        opposition=s._s12_precontact_opposition(info,axis,.4)
        for row,expected in zip(seen,[opposition,surface]):
            np.testing.assert_allclose(row[0],[r['point_world_m']for r in expected])
            np.testing.assert_allclose(row[1],-np.array([r['outward_normal_world']for r in expected]))


    def test_fresh_rgb_losing_probe_support_requests_replanning(self):
        info=wedge();rows=s._s12_precontact_opposition(info,[1.,0.,0.],.4)
        targets=np.array([r['point_world_m']for r in rows])
        robot=SimpleNamespace(select_pair=lambda *args:None)
        meta=dict(contact_fingers=['a','b'],hand_contact_regions=[0,0],
            targets=targets.tolist(),contact_target_method='precontact_opposition',height_fraction=.4)
        state=dict(robot=robot,c=dict(meta=meta,inward=np.array([[1.,0.,0.],[-1.,0.,0.]])),
            last=np.zeros(8),obs=dict(actual_q=np.zeros(8)),ctx=None)
        missing=dict(info,rgb_occupied_points=np.array([[0.,0.,.008]]))
        with patch.object(s,'s5_note'):
            update=s._s5_selected_surface_change(state,missing,0.)
            self.assertTrue(update['material'])
            self.assertFalse(update['observed_contact_corridor_available'])
            self.assertFalse(s._s5_local_rgb_repair(state,update))


if __name__=='__main__':unittest.main()


class SelectedChordRevalidationTests(unittest.TestCase):
    def test_fresh_ranking_and_upper_hull_change_do_not_move_supported_task(self):
        occupied=np.array([[x,y,.008] for y,width in [(-.008,.009),(.008,.009),(-.005,.007),(0.,.001)] for x in [-width,width]])
        cloud=np.concatenate([occupied+[a,b,c] for a in [-.0005,.0005] for b in [-.0005,.0005] for c in [-.0005,.0005]])
        info=dict(collision_points=cloud,rgb_occupied_points=occupied,rgb_voxel_m=.001,
            center=np.array([0.,0.,.00425]),half=np.array([.0095,.0085,.00425]),table_z=0.,top_z=.0085,axes=np.eye(2))
        targets=np.array([[-.0098,-.005,.008],[.0098,-.005,.008]])
        meta=dict(contact_fingers=['a','b'],hand_contact_regions=[0,0],targets=targets.tolist(),contact_target_method='precontact_opposition',height_fraction=.4)
        state=dict(robot=SimpleNamespace(select_pair=lambda *a:None),c=dict(meta=meta,inward=np.array([[1.,0.,0.],[-1.,0.,0.]])),last=np.zeros(8),obs=dict(actual_q=np.zeros(8)),ctx=None)
        with patch.object(s,'s5_note'):
            report=s._s5_selected_surface_change(state,info,.0005)
        self.assertTrue(report['observed_contact_corridor_available'])
        self.assertFalse(report['material'])
        np.testing.assert_allclose(report['updated_targets_m'],targets,atol=1e-12)

    def test_near_replan_retains_observed_low_height_hypotheses(self):
        info=wedge();info['rgb_occupied_points']=np.array([[0.,0.,.004],[0.,0.,.005],[0.,0.,.006]])
        q=np.zeros(8);state=dict(robot=SimpleNamespace(),info=info,obs={'actual_q':q,'step':0},last=q,checker=None,ctx=None,c={'inward':np.array([[1.,0.,0.],[-1.,0.,0.]])})
        with patch.object(s,'s13_legal_start',return_value=q),patch.object(s,'_s5_motion_path',return_value=[]),patch.object(s,'_s12_path_gate',return_value={'passed':True}),patch.object(s,'s5_note'),patch.object(s,'rank_contact_candidates',return_value=([],[]))as plan:
            s.s5_full_rgb_replan(state)
        heights=plan.call_args.args[7]
        self.assertTrue(any(abs(h*2*info['half'][2]-.0045)<1e-10 for h in heights))


class FreshProbeCoverageTests(unittest.TestCase):
    def test_removed_backing_invalidates_unchanged_convex_target(self):
        for angle in (0.,.73):
            rotation=Rotation.from_euler('z',angle).as_matrix()
            shift=np.array([.12,-.08,.025])
            points=np.array([[-.01,0.,.008],[.01,0.,.008]])@rotation.T+shift
            inward=np.array([[1.,0.,0.],[-1.,0.,0.]])@rotation.T
            robot=SimpleNamespace(select_pair=lambda *a:None,tips=lambda q:(points,None))
            meta=dict(contact_fingers=['a','b'],hand_contact_regions=[0,0],targets=points,
                contact_regions=[{'position_uncertainty_m':.0015}]*2,
                lift_tail_audits={'servo':{'achievable_squeeze_per_contact_m':[.0055,.0055]}},
                closure_coverage={'all_budgeted':True})
            candidate=dict(meta=meta,q=np.zeros(7),points=points,inward=inward)
            state=dict(robot=robot,c=candidate,last=np.zeros(7),obs={'actual_q':np.zeros(7)},ctx=None)
            for removed in (False,True):
                occupied=np.array([[-.009,0.,.008],[.001 if removed else .009,0.,.008]])@rotation.T+shift
                info=dict(rgb_occupied_points=occupied,rgb_voxel_rotation=rotation,rgb_voxel_m=.001)
                with patch.object(s,'s5_note'),patch.object(s,'ContactIntent') as intent:
                    intent.return_value.goals.return_value=points
                    intent.return_value.normals=-inward
                    report=s._s5_selected_surface_change(state,info,.0005)
                self.assertEqual(report['closure_coverage_lost'],removed)
                self.assertEqual(report['material'],removed)
                np.testing.assert_allclose(report['visual_target_change_m'],[0.,0.])
                self.assertEqual(report['updated_closure_coverage']['all_budgeted'],not removed)


    def test_small_registered_motion_rechecks_the_unmoved_command(self):
        points=np.array([[-.01,0.,.008],[.01,0.,.008]])
        inward=np.array([[1.,0.,0.],[-1.,0.,0.]])
        robot=SimpleNamespace(select_pair=lambda *a:None,tips=lambda q:(points,None))
        pose=np.eye(4);pose[0,3]=.0006
        meta=dict(contact_fingers=['a','b'],hand_contact_regions=[0,0],targets=points,
            contact_regions=[{'position_uncertainty_m':.0015}]*2,
            lift_tail_audits={'servo':{'achievable_squeeze_per_contact_m':[.0055,.0055]}},
            closure_coverage={'all_budgeted':True},rgb_contact_geometry_epoch=7,
            rgb_contact_pose=np.eye(4).tolist())
        state=dict(robot=robot,c=dict(meta=meta,q=np.zeros(7),points=points,inward=inward),
            last=np.zeros(7),obs={'actual_q':np.zeros(7)},ctx=None)
        info=dict(rgb_occupied_points=np.array([[-.0058,0.,.008],[.0058,0.,.008]])+pose[:3,3],
            rgb_voxel_m=.001,rgb_voxel_rotation=np.eye(3),rgb_update_kind='registration',
            rgb_geometry_epoch=7,rgb_pose_matrix=pose)
        with patch.object(s,'s5_note'):
            report=s._s5_selected_surface_change(state,info,.0006)
        self.assertTrue(report['closure_coverage_lost'])
        self.assertTrue(report['material'])
        np.testing.assert_allclose(report['visual_target_change_m'],[.0006,.0006])

    def test_missing_current_backing_cannot_preserve_a_prior_certificate(self):
        points=np.array([[-.01,0.,.008],[.01,0.,.008]])
        inward=np.array([[1.,0.,0.],[-1.,0.,0.]])
        robot=SimpleNamespace(select_pair=lambda *a:None,tips=lambda q:(points,None))
        meta=dict(contact_fingers=['a','b'],hand_contact_regions=[0,0],targets=points,
            contact_regions=[{'position_uncertainty_m':.0015}]*2,
            lift_tail_audits={'servo':{'achievable_squeeze_per_contact_m':[.0055,.0055]}},
            closure_coverage={'all_budgeted':True})
        state=dict(robot=robot,c=dict(meta=meta,q=np.zeros(7),points=points,inward=inward),
            last=np.zeros(7),obs={'actual_q':np.zeros(7)},ctx=None)
        with patch.object(s,'s5_note'),patch.object(s,'ContactIntent') as intent:
            intent.return_value.goals.return_value=points
            intent.return_value.normals=-inward
            report=s._s5_selected_surface_change(state,{},0.)
        self.assertIsNone(report['updated_closure_coverage'])
        self.assertTrue(report['closure_coverage_lost'])
        self.assertTrue(report['material'])


class GravityLeverSchedulingTests(unittest.TestCase):
    def test_public_volume_lever_precedes_easy_fk_and_is_scene_equivariant(self):
        for angle in [0.,.73,-1.2]:
            with self.subTest(angle=angle):
                rotation=Rotation.from_euler('z',angle).as_matrix()
                shift=np.array([.12,-.08,.025]);axis=rotation@np.array([1.,0.,0.])
                far=np.array([[-.02,.008,.008],[.02,.008,.008]])@rotation.T+shift
                near=np.array([[0.,-.02,.008],[0.,.02,.008]])@rotation.T+shift
                points=np.array([[0.,0.,.008],[0.,0.,.01]])@rotation.T+shift
                info=dict(center=np.array([.012,.008,.01])@rotation.T+shift,
                    collision_points=far,rgb_occupied_points=points)
                robot=SimpleNamespace(catalog={'renamed_a':{},'renamed_b':{}},
                    contact_region_indices=(0,0),unused_finger_indices=np.array([],int),
                    select_pair=lambda *a:None,select_regions=lambda *a:None,
                    selected_patches=[{'contact_model':{'friction_coefficient':.3}}]*2,
                    tips=lambda q:(far,np.array([axis,-axis]),None,None))
                state=dict(ctx=SimpleNamespace(robot_description={'contact_mode':'two'}),attempt=1)
                seen=[]
                class FirstSolve(Exception):pass
                def contacts(info,direction,height):
                    direction=np.asarray(direction)
                    targets=far if abs(direction@axis)>.5 else near
                    if direction@((targets[1]-targets[0])/np.linalg.norm(targets[1]-targets[0]))<0:targets=targets[::-1]
                    return [dict(point_world_m=p.tolist(),outward_normal_world=n.tolist(),
                        intent_type='precontact_opposition',normal_uncertainty_rad=.15)
                        for p,n in zip(targets,[-direction,direction])]
                def solve(robot,seed,goals,inward):
                    seen.append(goals.copy());raise FirstSolve()
                with ExitStack() as stack:
                    bank=stack.enter_context(patch('kinematic_candidates.KinematicCandidateBank'))
                    bank.return_value.rank.return_value=(0.,[])
                    stack.enter_context(patch.object(s,'_s12_precontact_opposition',side_effect=contacts))
                    stack.enter_context(patch.object(s,'_s12_rgb_contact_regions',side_effect=lambda i,a,h,t:contacts(i,a,h[0])))
                    stack.enter_context(patch.object(s,'grasp_seed',return_value=np.zeros(8)))
                    stack.enter_context(patch.object(s,'optimize',side_effect=solve))
                    stack.enter_context(patch.object(s,'s5_note'))
                    stack.enter_context(patch.object(s.time,'process_time',return_value=1.))
                    with self.assertRaises(FirstSolve):
                        s._rank_contact_candidates_search(state,robot,info,np.zeros(8),None,np.zeros(8),[axis],[.4],0.,'public fixture')
                self.assertEqual(len(seen),1)
                np.testing.assert_allclose(seen[0].mean(0),near.mean(0),atol=1e-12)


class TargetIntervalTests(unittest.TestCase):
    def fixture(self):
        targets=np.array([[-.01,0.,.008],[.01,0.,.008]])
        inward=np.array([[1.,0.,0.],[-1.,0.,0.]])
        info=dict(rgb_occupied_points=np.array([[-.009,0.,.008],[.006,0.,.008]]),rgb_voxel_m=.001)
        return targets,inward,info

    def test_asymmetric_interval_is_rigidly_equivariant_and_does_not_mutate_inputs(self):
        from contact_intent import precontact_target_interval
        targets,inward,info=self.fixture();original=targets.copy()
        result=precontact_target_interval(info,targets,inward,[.0015,.0015],.0055)
        np.testing.assert_allclose(result['upper_m'],[.0015,.0005],atol=1e-12)
        np.testing.assert_allclose(result['approach_retreat_m'],[.00075,.00025],atol=1e-12)
        rotation=Rotation.from_euler('xyz',[.2,-.3,.71]).as_matrix();shift=np.array([.1,-.2,.04])
        moved=dict(info,rgb_occupied_points=info['rgb_occupied_points']@rotation.T+shift,rgb_voxel_rotation=rotation)
        transformed=precontact_target_interval(moved,targets@rotation.T+shift,inward@rotation.T,[.0015,.0015],.0055)
        np.testing.assert_allclose(transformed['targets_m'],np.asarray(result['targets_m'])@rotation.T+shift,atol=1e-12)
        np.testing.assert_array_equal(targets,original)

    def test_missing_backing_or_exhausted_travel_produces_no_interval(self):
        from contact_intent import precontact_target_interval
        targets,inward,info=self.fixture()
        self.assertIsNone(precontact_target_interval({},targets,inward,.0015,.0055))
        self.assertIsNone(precontact_target_interval(dict(info,rgb_occupied_points=np.array([[0.,.01,.008]])),targets,inward,.0015,.0055))
        self.assertIsNone(precontact_target_interval(info,targets,inward,.0015,.001))

    def test_retry_inherits_clock_and_copies_cached_contacts(self):
        import copy
        targets,inward,info=self.fixture();q=np.zeros(8)
        contacts=[dict(point_world_m=p.tolist(),outward_normal_world=(-n).tolist(),position_uncertainty_m=.0015)for p,n in zip(targets,inward)]
        before=copy.deepcopy(contacts)
        meta=dict(contact_target_method='precontact_opposition',targets=targets.tolist(),inward=inward.tolist(),contact_regions=contacts,first_rejection='per_finger_position')
        robot=SimpleNamespace(ik_call_deadline=18.,ik_deadline_ceiling=100.,ik_seed_hints=None,defer_finite_contact=False)
        seen=[]
        def solve(robot,prior,goals,directions):
            seen.append((robot.ik_deadline_ceiling,goals.copy()))
            return q.copy(),dict(targets=goals.tolist(),inward=directions.tolist(),per_finger_error_m=[0.,0.])
        with patch.object(s.time,'process_time',return_value=10.),patch.object(s,'optimize',side_effect=solve),patch.object(s,'_s12_endpoint_gate',return_value=True):
            _,updated,passed=s._s12_retry_target_interval(robot,q,q,meta,info,None,q,40.)
        self.assertTrue(passed);self.assertEqual(seen[0][0],18.)
        self.assertEqual(contacts,before);self.assertIsNot(updated['contact_regions'],contacts)
        self.assertEqual(robot.ik_deadline_ceiling,100.)
        with patch.object(s.time,'process_time',return_value=18.),patch.object(s,'optimize')as solve:
            self.assertFalse(s._s12_retry_target_interval(robot,q,q,meta,info,None,q,40.)[2])
        solve.assert_not_called()

    def test_fusion_preserves_retreat_and_registration_does_not_double_it(self):
        info=wedge();base=s._s12_precontact_opposition(info,[1.,0.,0.],.4)
        targets=np.array([r['point_world_m']for r in base]);inward=np.array([[1.,0.,0.],[-1.,0.,0.]])
        retreat=np.array([.0005,.0003]);targets-=inward*retreat[:,None]
        meta=dict(contact_fingers=['a','b'],hand_contact_regions=[0,0],targets=targets.tolist(),contact_regions=base,contact_target_method='precontact_opposition',height_fraction=.4,approach_retreat_m=retreat.tolist(),rgb_contact_geometry_epoch=1,rgb_contact_pose=np.eye(4).tolist())
        state=dict(robot=SimpleNamespace(select_pair=lambda *a:None),c=dict(meta=meta,inward=inward),last=np.zeros(8),obs=dict(actual_q=np.zeros(8)),ctx=None)
        shift=np.array([.002,0.,0.]);moved=dict(info,rgb_update_kind='fusion',collision_points=info['collision_points']+shift)
        with patch.object(s,'s5_note'):
            update=s._s5_selected_surface_change(state,moved,.002)
        np.testing.assert_allclose(update['updated_targets_m'],targets+shift)
        np.testing.assert_allclose([r['point_world_m']for r in update['updated_contact_regions']],targets+shift)
        rotation=Rotation.from_euler('z',.3).as_matrix();pose=np.eye(4);pose[:3,:3]=rotation;pose[:3,3]=shift
        registered=dict(info,rgb_update_kind='registration',rgb_geometry_epoch=1,rgb_pose_matrix=pose)
        with patch.object(s,'s5_note'):
            update=s._s5_selected_surface_change(state,registered,.002)
        np.testing.assert_allclose(update['updated_targets_m'],targets@rotation.T+shift)
