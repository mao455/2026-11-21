"""RGB shape, pose evidence and bounded stationary retry regressions."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from scipy.ndimage import distance_transform_edt
import strategy as s


class OrthoVolume:
    def __init__(self, hole=.006, shift=0., observed_hole=None):
        axis=np.arange(-.010,.0101,.0005)
        xy=np.stack(np.meshgrid(axis,axis),-1).reshape(-1,2)
        keep=(np.linalg.norm(xy,axis=1)<=.010)&(np.linalg.norm(xy,axis=1)>=hole)
        xy=xy[keep]
        self.points=np.concatenate([np.c_[xy,np.full(len(xy),z)] for z in [.010,.012]])
        self.boundary=self.points.copy()
        yy,xx=np.indices((100,100));r=np.hypot((xx-50)*.0005-shift,(yy-50)*.0005)
        mask=(r<=.0105)&(r>=(hole if observed_hole is None else observed_hole)-.0005)
        frame=dict(mask=mask,reliable=np.ones_like(mask),camera=np.eye(4),
            sdf=distance_transform_edt(~mask)-distance_transform_edt(mask),
            robot_depth=np.full(mask.shape,np.inf))
        self.frame_set={'view_a':frame,'view_b':frame}

    def frames(self,obs):return {},self.frame_set
    def project(self,name,world,camera):
        uv=world[:,:2]/.0005+50
        return uv,np.full(len(uv),.1),np.all((uv>=0)&(uv<100),axis=1)


def register(volume):
    previous=dict(collision_points=volume.points.copy(),center=np.array([0.,0.,.011]),axes=np.eye(2))
    with patch.object(s,'s9_exposure',side_effect=lambda obs:obs):
        return s.register_rgb_rigid(volume,dict(image_state=dict(step=4)),previous)


class RGBRegistrationTests(unittest.TestCase):
    def test_unchanged_notch_is_not_a_background_contradiction(self):
        volume=OrthoVolume();original=volume.points.copy()
        refined,report=register(volume)
        self.assertTrue(report['valid'],report)
        self.assertTrue(report['pose_ambiguous_within_envelope'])
        np.testing.assert_array_equal(volume.points,original)
        np.testing.assert_array_equal(refined['rgb_boundary_points'],original)

    def test_translated_concavity_retains_all_observed_points(self):
        volume=OrthoVolume(shift=.003);original=volume.points.copy()
        refined,report=register(volume)
        self.assertTrue(report['valid'],report)
        self.assertGreater(report['parameters'][0],.001)
        self.assertEqual(volume.points.shape,original.shape)
        np.testing.assert_allclose(np.linalg.norm(volume.points[0]-volume.points,axis=1),
                                   np.linalg.norm(original[0]-original,axis=1),atol=1e-10)
        # Recovery creates a new volume; the carried RGB shape must survive.
        fresh=OrthoVolume(shift=.003);fresh.points=fresh.boundary=None
        with patch.object(s,'s9_exposure',side_effect=lambda obs:obs):
            again,check=s.register_rgb_rigid(fresh,dict(image_state=dict(step=8)),refined)
        self.assertTrue(check['valid']);self.assertEqual(fresh.points.shape,original.shape)

    def test_true_background_contradiction_is_still_rejected(self):
        volume=OrthoVolume(hole=.002,observed_hole=.008)
        original=volume.points.copy();refined,report=register(volume)
        self.assertIsNone(refined);self.assertFalse(report['valid'])
        np.testing.assert_array_equal(volume.points,original)

    def test_convex_shape_and_occluded_background(self):
        self.assertTrue(register(OrthoVolume(hole=0))[1]['valid'])
        volume=OrthoVolume(hole=.002,observed_hole=.008)
        for frame in volume.frame_set.values():frame['robot_depth'][:]=.05
        self.assertTrue(register(volume)[1]['valid'])

    def test_registration_fusion_registration_preserves_reference_but_rebuilds_voxel_axes(self):
        from contact_intent import ObservedContactSupport, observed_opposition_tangent
        volume=OrthoVolume(shift=.003)
        first,report=register(volume)
        # A nonidentity accumulated reference must not orient a new world grid.
        rotation=s.Rotation.from_euler('z',.4).as_matrix()
        first['rgb_pose_matrix'][:3,:3]=rotation
        first.update(rgb_voxel_rotation=rotation,half=np.array([.01,.01,.006]),table_z=0.)
        volume.resolution=.001;volume.points=np.array([[x,y,z] for x in [-.006,.006] for y in [-.002,.002] for z in [.004,.008]])
        volume.boundary=volume.points.copy()
        state=dict(info=first,volume=volume,obs=dict(image_state=dict(step=8)))
        fused,_=s.s5_rgb_envelope(state,dict(valid=True))
        self.assertEqual(fused['rgb_update_kind'],'fusion')
        self.assertNotIn('rgb_incremental_rotation',fused)
        np.testing.assert_array_equal(fused['rgb_pose_matrix'],first['rgb_pose_matrix'])
        np.testing.assert_array_equal(fused['rgb_voxel_rotation'],np.eye(3))
        clean=dict(fused,rgb_pose_matrix=np.eye(4))
        query=np.array([[.0066,.0024,.004]])
        np.testing.assert_allclose(ObservedContactSupport(fused).offsets(query),[[.0001,0,0]],atol=1e-12)
        np.testing.assert_allclose(ObservedContactSupport(fused).ray_entries(query,[[-1,0,0]]),[.0001],atol=1e-12)
        args=([1.,0,0],.004,[-.0065,.0065],.002,.003)
        self.assertEqual(observed_opposition_tangent(fused,*args),observed_opposition_tangent(clean,*args))
        # Register the freshly fused volume; voxel orientation composes from
        # its own frame, while contact references retain the cumulative pose.
        fresh=OrthoVolume(shift=.003)
        fused.update(rgb_occupied_points=fresh.points.copy(),rgb_boundary_points=fresh.points.copy(),collision_points=fresh.points.copy(),center=np.array([0.,0.,.011]))
        with patch.object(s,'s9_exposure',side_effect=lambda obs:obs):
            again,check=s.register_rgb_rigid(fresh,dict(image_state=dict(step=12)),fused)
        self.assertTrue(check['valid'],check)
        np.testing.assert_allclose(again['rgb_voxel_rotation'],again['rgb_incremental_rotation'])
        np.testing.assert_allclose(again['rgb_pose_matrix'][:3,:3],again['rgb_incremental_rotation']@rotation)
        self.assertEqual(again['rgb_geometry_epoch'],8)

    def test_two_registrations_compose_points_normals_and_voxel_frame(self):
        volume=OrthoVolume(shift=.003);first,report=register(volume)
        fresh=OrthoVolume(shift=.004)
        with patch.object(s,'s9_exposure',side_effect=lambda obs:obs):
            second,check=s.register_rgb_rigid(fresh,dict(image_state=dict(step=8)),first)
        self.assertTrue(check['valid'],check)
        np.testing.assert_allclose(second['rgb_voxel_rotation'],second['rgb_incremental_rotation']@first['rgb_voxel_rotation'])
        targets=np.array([[-.01,0,.011],[.01,0,.011]]);inward=np.array([[1.,0,0],[-1.,0,0]])
        meta=dict(targets=targets,contact_fingers=['a','b'],hand_contact_regions=[0,0],rgb_contact_pose=np.eye(4))
        state=dict(robot=SimpleNamespace(select_pair=lambda *a:None),c=dict(meta=meta,inward=inward),ctx=None,last=np.zeros(7),obs=dict(actual_q=np.zeros(7)))
        with patch.object(s,'s5_note'):
            update=s._s5_selected_surface_change(state,second,0.)
        pose=second['rgb_pose_matrix']
        np.testing.assert_allclose(update['updated_targets_m'],targets@pose[:3,:3].T+pose[:3,3])
        np.testing.assert_allclose(update['updated_normals'],-inward@pose[:3,:3].T)
        # A contact intent predating a fusion cannot be transported by pose
        # alone, even if the newest observation is another registration.
        second['rgb_geometry_epoch']=4
        with patch.object(s,'s5_note'),patch.object(s,'ContactIntent') as intent:
            intent.return_value.goals.return_value=targets
            intent.return_value.normals=-inward
            s._s5_selected_surface_change(state,second,0.)
            intent.assert_called_once()


class StationaryRetryTests(unittest.TestCase):
    def run_case(self,*,duplicate=False,moving=False,valid_after=None,unstable=False):
        robot=SimpleNamespace(base_indices=list(range(6)),lo=np.full(7,-1.))
        obs=dict(step=0,actual_q=np.zeros(7),actual_qvel=np.zeros(7),image_state=dict(step=0))
        if unstable:obs['actual_qvel'][0]=1.
        state=dict(robot=robot,obs=obs,hand={},volume=object(),info={},last=np.zeros(7),
                   ctx=None,initial_observation_complete=True)
        calls=[]
        def expose(obs):return dict(step=obs['image_state']['step'],actual_q=obs['actual_q'],actual_qvel=obs['actual_qvel'])
        def registration(*args):
            calls.append(obs['step']);valid=len(calls)==valid_after
            return ({} if valid else None),dict(valid=valid,evidence_signature='same',
                reason=None if valid else 'fresh_pixels_not_explained_by_bounded_rigid_registration')
        def step(state,q,n,*args,**kwargs):
            obs['step']+=n
            if not duplicate:obs['image_state']['step']=obs['step']
            if moving:obs['actual_q'][0]+=.001
        with patch.object(s,'s9_exposure',side_effect=expose), \
             patch.object(s,'stable_joint_response',return_value=(True,0.)), \
             patch.object(s,'register_rgb_rigid',side_effect=registration), \
             patch.object(s,'s5_step',side_effect=step), patch.object(s,'s5_note'):
            result=s.s5_stationary_rgb(state,'test',max_wait_steps=24)
        return result,state,calls

    def test_three_distinct_settled_failures_return_invalid_early(self):
        result,state,calls=self.run_case()
        self.assertIsNone(result);self.assertEqual(calls,[0,6,12])
        self.assertEqual(state['stationary_rgb_state']['retry_stop'],'unchanged_settled_evidence')

    def test_stale_exposure_and_moving_camera_cannot_short_circuit(self):
        for flags in [dict(duplicate=True),dict(moving=True)]:
            result,state,calls=self.run_case(**flags)
            self.assertIsNone(result);self.assertEqual(len(calls),5)
            self.assertEqual(state['stationary_rgb_state']['retry_stop'],'step_budget')

    def test_transient_failure_can_become_valid(self):
        result,state,calls=self.run_case(valid_after=3)
        self.assertTrue(result['valid']);self.assertEqual(len(calls),3)

    def test_joint_instability_remains_terminal(self):
        with self.assertRaisesRegex(RuntimeError,'joint instability'):
            self.run_case(unstable=True)



class SettledFusionOpportunityTests(unittest.TestCase):
    def run_case(self, *, fusion_allowed=True, settle_at=6):
        robot=SimpleNamespace(base_indices=list(range(6)),lo=np.full(7,-1.))
        obs=dict(step=0,actual_q=np.zeros(7),actual_qvel=np.r_[.01,np.zeros(6)],
                 image_state=dict(step=0))
        volume=SimpleNamespace(carve=lambda obs,**kw:dict(valid=True,method='fusion'))
        state=dict(robot=robot,obs=obs,hand={},volume=volume,info={},last=np.zeros(7),
                   ctx=None,initial_observation_complete=True,rgb_static_fusion_floor=.03)
        held=[]
        def advance(state,q,n,*args,**kw):
            held.append(np.asarray(q).copy());obs['step']+=n
            obs['image_state']['step']=obs['step']
            if settle_at is not None and obs['step']>=settle_at:obs['actual_qvel'][:]=0.
        with patch.object(s,'s9_exposure',side_effect=lambda o:dict(step=o['step'],
                actual_q=o['actual_q'],actual_qvel=o['actual_qvel'])), \
             patch.object(s,'stable_joint_response',return_value=(True,0.)), \
             patch.object(s,'_s5_static_rgb_fusion_allowed',return_value=fusion_allowed), \
             patch.object(s,'register_rgb_rigid',return_value=({},dict(valid=True))) as registration, \
             patch.object(volume,'carve',wraps=volume.carve) as carve, \
             patch.object(s,'s5_step',side_effect=advance),patch.object(s,'s5_note'):
            result=s.s5_stationary_rgb(state,'s5_early_rgb_settle',max_wait_steps=24)
        return result,state,held,registration.call_count,carve.call_count

    def test_safe_shape_observation_waits_for_settling_before_fusion(self):
        result,state,held,registered,fused=self.run_case()
        self.assertEqual(result['method'],'fusion');self.assertEqual(state['obs']['step'],6)
        self.assertEqual((registered,fused),(0,1))
        np.testing.assert_array_equal(held,[np.zeros(7)])

    def test_closed_fusion_still_allows_measured_pose_registration(self):
        result,state,held,registered,fused=self.run_case(fusion_allowed=False)
        self.assertTrue(result['valid']);self.assertEqual(state['obs']['step'],0)
        self.assertEqual((registered,fused),(1,0));self.assertFalse(held)

    def test_unsettled_fusion_exhausts_original_budget_without_false_validity(self):
        result,state,held,registered,fused=self.run_case(settle_at=None)
        self.assertIsNone(result);self.assertEqual(state['obs']['step'],24)
        self.assertEqual((registered,fused),(0,0));self.assertEqual(len(held),4)
        self.assertEqual(state['stationary_rgb_state']['retry_stop'],'step_budget')


class StaticFusionTests(unittest.TestCase):
    def state(self):
        robot=SimpleNamespace(fk=lambda q:q,vertices=lambda q:np.array([[0.,0.,q[0]]]))
        return dict(robot=robot,rgb_static_fusion_open=True,rgb_static_fusion_floor=.03,actual_grasps=0)

    def test_high_untouched_object_can_fuse_new_camera_views(self):
        state=self.state()
        self.assertTrue(s._s5_static_rgb_fusion_allowed(state,'s5_early_rgb_settle',dict(actual_q=[.05])))
        self.assertTrue(s._s5_static_rgb_fusion_allowed(state,'s5_near_rgb_settle',dict(actual_q=[.05])))

    def test_descending_into_height_band_permanently_closes_fusion(self):
        state=self.state();s._s5_track_static_fusion_clearance(state,[.029])
        s._s5_track_static_fusion_clearance(state,[.05])
        self.assertFalse(s._s5_static_rgb_fusion_allowed(state,'s5_early_rgb_settle',dict(actual_q=[.05])))

    def test_closure_and_archived_geometry_never_fuse(self):
        for field,value in [('actual_grasps',1),('initial_rgb_geometry_applied','sha')]:
            state=self.state();state[field]=value
            self.assertFalse(s._s5_static_rgb_fusion_allowed(state,'s5_early_rgb_settle',dict(actual_q=[.05])))

    def test_low_but_laterally_clear_hand_can_fuse_before_closure(self):
        state=self.state();state['checker']=SimpleNamespace(object_separated=lambda q,margin:True)
        self.assertTrue(s._s5_static_rgb_fusion_allowed(state,'s5_near_rgb_settle',dict(actual_q=[.01])))

    def test_any_possible_contact_permanently_closes_fusion(self):
        state=self.state();state['checker']=SimpleNamespace(object_separated=lambda q,margin:False)
        s._s5_track_static_fusion_clearance(state,[.01])
        state['checker'].object_separated=lambda q,margin:True
        self.assertFalse(s._s5_static_rgb_fusion_allowed(state,'s5_near_rgb_settle',dict(actual_q=[.05])))

    def test_current_taller_envelope_overrides_initial_height_shortcut(self):
        state=self.state();state['checker']=SimpleNamespace(object_bounds=np.array([[0,0,0],[.1,.1,.06]]),object_separated=lambda q,margin:False)
        self.assertFalse(s._s5_static_rgb_fusion_allowed(state,'s5_near_rgb_settle',dict(actual_q=[.05])))

    def test_visible_mismatch_does_not_become_occluded_prior(self):
        state=dict(stationary_rgb_state=dict(map=dict(reason='fresh_pixels_not_explained_by_bounded_rigid_registration')))
        self.assertIsNone(s.s5_occluded_preclose_prior(state,'near'))


class PublicEnvelopeSeparationTests(unittest.TestCase):
    def checker(self):
        import fcl,itertools
        checker=s.SelfAwareGeometry.__new__(s.SelfAwareGeometry)
        def fk(q):
            pose=np.eye(4);pose[0,3]=q[0];return dict(hand=pose)
        checker.robot=SimpleNamespace(fk=fk);checker.fcl=fcl
        checker.names=['hand'];checker.models=dict(hand=fcl.Box(.01,.01,.01))
        checker.hulls=dict(hand=np.array(list(itertools.product([-.005,.005],repeat=3))))
        checker.object=fcl.CollisionObject(fcl.Box(.01,.01,.01))
        checker.object_bounds=np.array([[-.005]*3,[.005]*3])
        checker.object_planes=np.c_[np.r_[np.eye(3),-np.eye(3)],np.full(6,-.005)]
        return checker

    def test_entire_hand_needs_strict_buffer_including_contact_and_containment(self):
        checker=self.checker()
        self.assertTrue(checker.object_separated([.014],margin=.003))
        for x in [.013,.012,0.]:
            self.assertFalse(checker.object_separated([x],margin=.003))

    def test_nested_triangle_meshes_never_count_as_separated(self):
        import trimesh
        for hand_size,object_size in [(.01,.05),(.05,.01)]:
            with self.subTest(hand_size=hand_size):
                checker=self.checker()
                hand=trimesh.creation.box(extents=[hand_size]*3)
                obj=trimesh.creation.box(extents=[object_size]*3)
                def bvh(mesh):
                    model=checker.fcl.BVHModel();model.beginModel(len(mesh.vertices),len(mesh.faces))
                    model.addSubModel(np.asarray(mesh.vertices),np.asarray(mesh.faces,dtype=np.int32));model.endModel();return model
                checker.models['hand']=bvh(hand);checker.hulls['hand']=np.asarray(hand.vertices)
                checker.object=checker.fcl.CollisionObject(bvh(obj));checker.object_bounds=obj.bounds
                checker.object_planes=s.ConvexHull(obj.vertices).equations
                self.assertFalse(checker.object_separated([0.],margin=.003))

    def test_cached_distance_gate_respects_different_margins(self):
        checker=self.checker()
        self.assertTrue(checker.object_separated([.014],margin=.003))
        self.assertFalse(checker.object_separated([.014],margin=.005))


class LiveCarvingTests(unittest.TestCase):
    def volume(self):
        volume=s._S3_VOLUME.__new__(s._S3_VOLUME)
        axes=[np.arange(-.006,.0061,.001)]*2+[np.arange(.0005,.0106,.001)]
        volume.shape=tuple(len(a) for a in axes);volume.resolution=.001
        volume.grid=np.stack(np.meshgrid(*axes,indexing='ij'),-1).reshape(-1,3)
        projections={'xz':(0,2),'xy':(0,1),'yz':(1,2)}
        frames={};center=np.array([.002,0.,.005])
        yy,xx=np.indices((100,100))
        for name,indices in projections.items():
            c=center[list(indices)]*1000+50
            mask=(abs(xx-c[0])<=2)&(abs(yy-c[1])<=2)
            frames[name]=dict(mask=mask,reliable=np.ones_like(mask),camera=np.eye(4),
                sdf=distance_transform_edt(~mask)-distance_transform_edt(mask),
                robot_depth=np.full(mask.shape,np.inf))
        volume.frames=lambda obs:({},frames)
        volume.project=lambda name,world,camera:(world[:,projections[name]]*1000+50,
             np.full(len(world),.1),np.ones(len(world),dtype=bool))
        return volume,frames

    def test_current_geometry_does_not_require_or_clip_to_old_overhead(self):
        volume,frames=self.volume()
        report=volume.carve(dict(step=4),fuse=True)
        self.assertTrue(report['valid'],report)
        self.assertGreater(volume.points[:,0].max(),.003)
        self.assertAlmostEqual(volume.center[0],.002,places=6)
        self.assertEqual(report['accumulated_camera_count'],3)

    def test_live_background_still_carves_occupied_voxels(self):
        volume,frames=self.volume();report=volume.carve(dict(step=4),fuse=True)
        initial=len(volume.points)
        frame=frames['xy'];frame['mask'][:,53:]=False
        frame['sdf']=distance_transform_edt(~frame['mask'])-distance_transform_edt(frame['mask'])
        report=volume.carve(dict(step=8),fuse=True)
        self.assertTrue(report['valid']);self.assertLess(len(volume.points),initial)

if __name__=='__main__':unittest.main()
