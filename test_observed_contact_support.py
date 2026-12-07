"""A convex collision envelope must not invent a contact across a notch."""
import unittest
import numpy as np
from contact_intent import ObservedContactSupport

class ContactSupportTests(unittest.TestCase):
    def setUp(self):
        # Two disconnected occupied arms. Their convex hull fills the gap.
        self.points=np.array([[x,y,z] for x in [-.01,.01] for y in [-.001,0.,.001] for z in [.003,.004,.005]])
    def test_convex_bridge_is_rejected(self):
        model=ObservedContactSupport(dict(rgb_occupied_points=self.points))
        report=model.report([[0.,0.,.004]])
        self.assertFalse(report['passed'])
        self.assertAlmostEqual(report['distance_m'][0],.0095)
    def test_observed_voxel_face_is_supported(self):
        model=ObservedContactSupport(dict(rgb_occupied_points=self.points))
        self.assertTrue(model.report([[.0105,0.,.004]])['passed'])
        np.testing.assert_allclose(model.offsets([[.011,0.,.004]]),[[.0005,0.,0.]])
    def test_scene_translation_preserves_support(self):
        shift=np.array([.15,-.1,.2]);query=np.array([[0.,0.,.004],[.0105,0.,.004]])
        a=ObservedContactSupport(dict(rgb_occupied_points=self.points))
        b=ObservedContactSupport(dict(rgb_occupied_points=self.points+shift))
        np.testing.assert_allclose(a.offsets(query),b.offsets(query+shift),atol=1e-12)
    def test_absent_voxels_are_explicitly_unavailable(self):
        self.assertFalse(ObservedContactSupport().report([[0.,0.,0.]])['available'])
    def test_invalid_occupied_cloud_refused(self):
        with self.assertRaises(ValueError):ObservedContactSupport(dict(rgb_occupied_points=[]))

class SupportedStartTests(unittest.TestCase):
    def test_plane_start_moves_out_of_convex_gap(self):
        from contact_regions import supported_surface_starts
        points=np.array([[x,y,z]for x in [-.01,.01]for y in [-.003,.003]for z in [.002,.006]])
        cloud=np.concatenate([points+[a,b,c]for a in [-.0005,.0005]for b in [-.0005,.0005]for c in [-.0005,.0005]])
        info=dict(collision_points=cloud,rgb_occupied_points=points)
        result=supported_surface_starts(info,[[0.,.0035,.004]],[[0.,1.,0.]])
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result[0,1],.0035)
        self.assertTrue(ObservedContactSupport(info).report(result)['passed'])
    def test_rotating_registered_voxel_frame_preserves_distance(self):
        from scipy.spatial.transform import Rotation
        points=np.array([[.01,0.,.004]]);query=np.array([[.011,.0003,.004]])
        rot=Rotation.from_euler('xyz',[.3,.5,.7]).as_matrix();pose=np.eye(4);pose[:3,:3]=rot
        a=ObservedContactSupport(dict(rgb_occupied_points=points))
        b=ObservedContactSupport(dict(rgb_occupied_points=points@rot.T,rgb_pose_matrix=pose))
        np.testing.assert_allclose(a.offsets(query)@rot.T,b.offsets(query@rot.T),atol=1e-12)


class HeightHypothesisTests(unittest.TestCase):
    def test_thin_upper_tail_does_not_remove_low_hypotheses(self):
        from contact_intent import observed_height_fractions
        points=np.array([[x,y,z]for x in np.arange(8)*.001 for y in np.arange(8)*.001 for z in [.001,.002,.003,.004,.005,.006]]+[[0.,0.,.02]])
        info=dict(rgb_occupied_points=points,table_z=0.,half=[.01,.01,.01])
        heights=observed_height_fractions(info)
        self.assertTrue(all(h in heights for h in (.85,.6,.4)))
        self.assertLess(heights[0],.4)
        self.assertTrue(any(.0039<h*.02<.0061 for h in heights))
        shift=.137;translated=dict(info,rgb_occupied_points=points+[0,0,shift],table_z=shift)
        np.testing.assert_allclose(heights,observed_height_fractions(translated))

    def test_finite_face_preserves_height_without_shrinking_physical_support(self):
        from contact_intent import ContactIntent
        from types import SimpleNamespace
        points=np.array([[x,y,z]for x in [-.01,.01]for y in [-.02,.02]for z in [0.,.03]])
        robot=SimpleNamespace(selected_patches=[{}])
        info=dict(collision_points=points,position_uncertainty_m=.0015)
        intent=ContactIntent(robot,[[.0103,0.,.006]],[[-1.,0.,0.]],info)
        goal=intent.goals([[.0103,.008,.025]])[0]
        self.assertAlmostEqual(goal[0],.0103)
        self.assertAlmostEqual(goal[1],.008)
        self.assertAlmostEqual(goal[2],.0075)
        self.assertGreater(intent.errors([[.0103,.008,.025]])[0],.017)
        # The search-height slab is not a new physical edge of the object.
        self.assertAlmostEqual(intent.support_radii([[.0103,0.,.006]],[.004])[0],.004)

    def test_horizontal_face_and_finger_permutation(self):
        from contact_intent import ContactIntent
        from types import SimpleNamespace
        cloud=np.array([[x,y,z]for x in [-.01,.01]for y in [-.02,.02]for z in [0.,.03]])
        targets=np.array([[.0103,0.,.006],[-.0103,0.,.006]])
        inward=np.array([[-1.,0.,0.],[1.,0.,0.]])
        robot=SimpleNamespace(selected_patches=[{},{}]);info=dict(collision_points=cloud)
        a=ContactIntent(robot,targets,inward,info);b=ContactIntent(robot,targets[::-1],inward[::-1],info)
        query=targets+[0.,.005,.008]
        np.testing.assert_allclose(a.goals(query),b.goals(query[::-1])[::-1])
        top=ContactIntent(SimpleNamespace(selected_patches=[{}]),[[0.,0.,.0303]],[[0.,0.,-1.]],info)
        np.testing.assert_allclose(top.goals([[.003,.004,.032]]),[[.003,.004,.0303]],atol=1e-10)


class OppositionCorridorTests(unittest.TestCase):
    def info(self):
        # Wide lower crossbar and a narrow middle stem. A global center chord
        # along X misses the wide contact regions by more than the probe cap.
        points=np.array([[x,y,.005]for x in [-.01,.01]for y in [-.008,-.007]]+
                        [[0.,y,.005]for y in np.arange(-.006,.009,.001)])
        return dict(rgb_occupied_points=points,rgb_voxel_m=.001)

    def test_notch_center_moves_to_observed_parallel_chord(self):
        from contact_intent import observed_opposition_tangent
        t,report=observed_opposition_tangent(self.info(),[1.,0.,0.],.005,[-.0105,.0105],0.,.0055)
        self.assertTrue(report['passed'])
        self.assertLessEqual(t,-.0065)
        self.assertLess(max(report['visual_support_travel_m']),.00031)
        self.assertFalse(report['contact_confirmed'])

    def test_backed_legacy_center_is_unchanged(self):
        from contact_intent import observed_opposition_tangent
        info=dict(rgb_occupied_points=np.array([[-.01,0.,.005],[.01,0.,.005]]))
        t,report=observed_opposition_tangent(info,[1.,0.,0.],.005,[-.0105,.0105],0.,.0055)
        self.assertEqual(t,0.)
        self.assertTrue(report['passed'])

    def test_insufficient_probe_travel_is_not_called_supported(self):
        from contact_intent import observed_opposition_tangent
        info=dict(rgb_occupied_points=np.array([[0.,0.,.005]]))
        t,report=observed_opposition_tangent(info,[1.,0.,0.],.005,[-.0105,.0105],0.,.0055)
        self.assertIsNone(t)
        self.assertFalse(report['passed'])

    def test_scene_rotation_translation_and_assignment(self):
        from contact_intent import observed_opposition_tangent
        from scipy.spatial.transform import Rotation
        info=self.info();axis=np.array([1.,0.,0.]);tangent=np.array([0.,1.,0.])
        t,a=observed_opposition_tangent(info,axis,.005,[-.0105,.0105],0.,.0055)
        rot=Rotation.from_euler('z',.63).as_matrix();shift=np.array([.12,-.08,.025]);pose=np.eye(4);pose[:3,:3]=rot
        moved=dict(info,rgb_occupied_points=info['rgb_occupied_points']@rot.T+shift,rgb_pose_matrix=pose)
        dx=shift@(rot@axis);dy=shift@(rot@tangent)
        u,b=observed_opposition_tangent(moved,rot@axis,.005+shift[2],np.array([-.0105,.0105])+dx,dy,.0055)
        self.assertAlmostEqual(u,t+dy)
        np.testing.assert_allclose(a['visual_support_travel_m'],b['visual_support_travel_m'],atol=1e-12)
        v,c=observed_opposition_tangent(info,-axis,.005,[-.0105,.0105],0.,.0055)
        self.assertAlmostEqual(v,-t)
        np.testing.assert_allclose(a['visual_support_travel_m'],c['visual_support_travel_m'][::-1],atol=1e-12)


    def test_alternative_retains_probe_reserve(self):
        from contact_intent import observed_opposition_tangent
        info=dict(rgb_occupied_points=np.array([[x,y,.005] for x,y in
            [(-.006,-.003),(.006,-.003),(-.01,-.008),(.01,-.008)]]))
        t,report=observed_opposition_tangent(info,[1.,0.,0.],.005,[-.0105,.0105],0.,.0055)
        self.assertAlmostEqual(t,-.008)
        self.assertGreater(min(report['remaining_probe_travel_m']),.005)
