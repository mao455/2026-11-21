"""Regression for confusing an approach direction with a hull face normal."""
import unittest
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


if __name__=='__main__':unittest.main()
