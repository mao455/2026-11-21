import copy
import unittest
from types import SimpleNamespace
import numpy as np
from anatomical_grasp import restrict_contact_regions, inter_finger_report
from open_hand_initialization import downward_rotation

class AnatomicalGraspTests(unittest.TestCase):
    def test_inner_patch_filter_rejects_back_and_hinge_side(self):
        for sign in (-1,1):
            row=dict(finger='digit',distal_direction=[0,0,1],contact_model={},regions=[dict(point=[0,0,.01],normal=[sign,0,0],radius_m=.001),dict(point=[0,0,.03],normal=[-sign,0,0],radius_m=.001),dict(point=[0,0,.02],normal=[0,1,0],radius_m=.001)])
            restrict_contact_regions([row],dict(digits=[dict(finger='digit',flexion_side_local=[sign,0,0])]))
            self.assertEqual(len(row['regions']),1)
            self.assertEqual(row['outward_normal'],[sign,0,0])
    def test_missing_inner_surface_fails_closed(self):
        row=dict(finger='d',regions=[dict(normal=[-1,0,0])])
        with self.assertRaises(ValueError):restrict_contact_regions([row],dict(digits=[dict(finger='d',flexion_side_local=[1,0,0])]))
    def robot(self,rotation=np.eye(3)):
        poses={'palm':np.eye(4)};poses['palm'][:3,:3]=rotation
        catalog={}
        for i,point in enumerate(([-.02,-.02,0],[.02,-.02,0],[0,.02,0])):
            link=str(i);poses[link]=np.eye(4);poses[link][:3,3]=rotation@point
            catalog[link]=dict(link=link,point_m=[0,0,0])
        return SimpleNamespace(fk=lambda q:poses,palm_link='palm',palm_forward_axis=np.array([0,0,1]),catalog=catalog)
    def test_exterior_grasp_rejected_even_with_two_opposed_contacts(self):
        robot=self.robot()
        self.assertTrue(inter_finger_report(robot,[],[[-.005,0,0],[.005,0,0]])['passed'])
        self.assertFalse(inter_finger_report(robot,[],[[.025,-.005,0],[.025,.005,0]])['passed'])
    def test_enclosure_is_rigid_frame_invariant(self):
        r=downward_rotation([.4,.2,.8]);targets=np.array([[-.005,0,0],[.005,0,0]])
        self.assertTrue(inter_finger_report(self.robot(r),[],targets@r.T)['passed'])
    def test_palmar_approach_not_finger_extension(self):
        palm=np.array([.9960957074,-.0003170835,.0882793363]);palm/=np.linalg.norm(palm)
        r=downward_rotation(palm)
        np.testing.assert_allclose(r@palm,[0,0,-1],atol=1e-10)
        self.assertLess(abs((r@np.array([0,0,1]))[2]),.1)

if __name__=='__main__':unittest.main()
