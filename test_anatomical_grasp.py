import copy
import unittest
from types import SimpleNamespace
import numpy as np
from anatomical_grasp import describe, unit, restrict_contact_regions, inter_finger_report
from open_hand_initialization import downward_rotation

class AnatomicalGraspTests(unittest.TestCase):
    def test_inner_patch_filter_rejects_back_and_hinge_side(self):
        for sign in (-1,1):
            row=dict(finger='digit',distal_direction=[0,0,1],contact_model={},regions=[dict(point=[0,0,.01],normal=[sign,0,0],radius_m=.001),dict(point=[0,0,.03],normal=[-sign,0,0],radius_m=.001),dict(point=[0,0,.02],normal=[0,1,0],radius_m=.001)])
            restrict_contact_regions([row],dict(digits=[dict(finger='digit',flexion_side_local=[sign,0,0])]))
            self.assertEqual(len(row['regions']),1)
            self.assertEqual(row['outward_normal'],[sign,0,0])
    def test_distal_cap_is_available_for_curled_fingertip_contact(self):
        row=dict(finger='d',distal_direction=[0,0,1],contact_model={},regions=[dict(point=[0,0,.03],normal=[0,0,1],radius_m=.001),dict(point=[0,0,.01],normal=[-1,0,0],radius_m=.001)])
        restrict_contact_regions([row],dict(digits=[dict(finger='d',flexion_side_local=[1,0,0])]))
        self.assertEqual(row['outward_normal'],[0,0,1])

    def test_missing_inner_surface_fails_closed(self):
        row=dict(finger='d',distal_direction=[0,0,1],regions=[dict(normal=[-1,0,0])])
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
    def test_actual_finger_width_bounds_the_enclosed_space(self):
        robot=self.robot()
        # This free-space point is outside the triangle of finger centers,
        # but inside the real envelope of three fingers with 12 mm widths.
        target=[[.013,0,0]]
        self.assertFalse(inter_finger_report(robot,[],target)['passed'])
        vertices=np.array([[x,y,z] for x in (-.006,.006) for y in (-.006,.006) for z in (-.01,.01)])
        robot.meshes=[(name,vertices) for name in robot.catalog]
        self.assertTrue(inter_finger_report(robot,[],target)['passed'])
        self.assertFalse(inter_finger_report(robot,[],[[.04,0,0]])['passed'])

    def test_enclosure_is_rigid_frame_invariant(self):
        r=downward_rotation([.4,.2,.8]);targets=np.array([[-.005,0,0],[.005,0,0]])
        self.assertTrue(inter_finger_report(self.robot(r),[],targets@r.T)['passed'])
    def test_anatomical_axis_survives_rotation_of_world_coordinates(self):
        from scipy.spatial.transform import Rotation
        class Hand:
            joint_names=('a','b','c');base_joint_names=()
            index={'a':0,'b':1,'c':2}
            lower=np.full(3,-.2);upper=np.full(3,1.5)
            def __init__(self,world):
                self.world=world;self.joints=[];self.poses={'palm':world.copy()}
                for i,angle in enumerate((-.3,.05,.22)):
                    origin=np.eye(4);origin[:3,:3]=Rotation.from_euler('z',angle).as_matrix();origin[:3,3]=[0,i*.02,.04]
                    self.joints.append(('palm',str(i),origin,np.array([0.,1.,0.]),'revolute',i))
                    self.poses[str(i)]=world@origin
            def fk(self,q):return self.poses
            def discover_finger_chains(self):
                return [dict(finger=n,joint_names=[n],terminal_link=str(i)) for i,n in enumerate(self.joint_names)],{}
        pads=[dict(finger=n,link=str(i),distal_direction=[0,0,1]) for i,n in enumerate(Hand.joint_names)]
        world=np.eye(4);world[:3,:3]=Rotation.from_euler('xyz',[.4,.8,-.6]).as_matrix();world[:3,3]=[.2,-.1,.3]
        original=describe(Hand(np.eye(4)),'palm',pads)
        rotated=describe(Hand(world),'palm',pads)
        np.testing.assert_allclose(original['forward_axis_in_palm'],rotated['forward_axis_in_palm'],atol=1e-12)
    def test_invalid_anatomical_vectors_fail_closed(self):
        for v in ([0,0,0],[0,np.nan,1],[np.inf,0,0],[0,1]):
            with self.assertRaises(ValueError):unit(v)

    def test_palmar_approach_not_finger_extension(self):
        palm=np.array([.9960957074,-.0003170835,.0882793363]);palm/=np.linalg.norm(palm)
        r=downward_rotation(palm)
        np.testing.assert_allclose(r@palm,[0,0,-1],atol=1e-10)
        self.assertLess(abs((r@np.array([0,0,1]))[2]),.1)

if __name__=='__main__':unittest.main()


class FunctionalCompressionTests(unittest.TestCase):
    def test_dorsal_coverage_cannot_evict_the_supported_distal_default(self):
        regions=[dict(point=[0,i*.0001,.01],normal=[1,0,0],radius_m=.001)
                 for i in range(70)]
        regions += [dict(point=[0,i*.0001,.04],normal=[-1,0,0],radius_m=.002)
                    for i in range(70)]
        frontier=dict(point=[0,0,.03],normal=[.8,0,.6],radius_m=.001)
        regions.append(frontier)
        row=dict(finger='unknown_digit',distal_direction=[0,0,1],contact_model={},regions=regions)
        frame=dict(digits=[dict(finger='unknown_digit',flexion_side_local=[1,0,0])])
        restrict_contact_regions([row],frame)
        self.assertEqual(len(row['regions']),48)
        np.testing.assert_allclose(row['point_m'],frontier['point'])
        self.assertTrue(all(r['anatomical_flexion_cosine']>=.5 for r in row['regions']))
        self.assertEqual(row['anatomical_region_filter']['eligible_count'],71)

    def test_coverage_selection_is_invariant_to_rigid_coordinate_changes(self):
        from scipy.spatial.transform import Rotation
        rng=np.random.default_rng(812)
        points=rng.normal(size=(150,3))*[.012,.003,.04]
        normals=np.c_[np.ones(150),rng.uniform(-.8,.8,(150,2))]
        normals/=np.linalg.norm(normals,axis=1)[:,None]
        regions=[dict(point=p.tolist(),normal=n.tolist(),radius_m=.001,identity=i)
                 for i,(p,n) in enumerate(zip(points,normals))]
        original=dict(finger='digit',distal_direction=[0,0,1],contact_model={},regions=regions)
        frame=dict(digits=[dict(finger='digit',flexion_side_local=[1,0,0])])
        reference=copy.deepcopy(original)
        restrict_contact_regions([reference],frame)
        selected=[r['identity'] for r in reference['regions']]
        for scale in (.5,1.,2.):
            for rotation in Rotation.from_euler('xyz',[[.4,.8,-.6],[-.9,.3,.7]]).as_matrix():
                row=copy.deepcopy(original)
                translation=np.array([.02,-.03,.04])
                row['distal_direction']=(rotation@original['distal_direction']).tolist()
                for region in row['regions']:
                    region['point']=(scale*(rotation@region['point'])+translation).tolist()
                    region['normal']=(rotation@region['normal']).tolist()
                    region['radius_m']*=scale
                transformed=dict(digits=[dict(finger='digit',flexion_side_local=(rotation@[1,0,0]).tolist())])
                restrict_contact_regions([row],transformed)
                self.assertEqual(selected,[r['identity'] for r in row['regions']])
                np.testing.assert_allclose(row['point_m'],scale*(rotation@reference['point_m'])+translation,atol=1e-12)
