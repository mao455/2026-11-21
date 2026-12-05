import unittest
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from nonconvex_object_audit import ConcaveAudit
from concave_acceleration import AcceleratedConcaveAudit

class ConcaveAccelerationTests(unittest.TestCase):
    def setUp(self):
        self.obj=trimesh.creation.annulus(r_min=.004,r_max=.009,height=.004)
        self.hand={'probe':trimesh.creation.box([.002,.002,.006]),
                   'distant':trimesh.creation.icosphere(subdivisions=3,radius=.003)}
        self.reference=ConcaveAudit(self.hand,self.obj)
        self.fast=AcceleratedConcaveAudit(self.hand,self.obj)
        self.pose=np.array([0.,0.,.03,1.,0.,0.,0.])
    def compare(self, hand, obj):
        a=self.reference.check(hand,obj);b=self.fast.check(hand,obj)
        for key in a:
            if key in ('hand_table_min_z','object_min_z'):
                self.assertAlmostEqual(a[key],b[key],places=12)
            else:self.assertEqual(a[key],b[key],key)
        return b
    def test_hole_wall_and_separated_poses(self):
        for x in [0.,.006,.012,.1]:
            hand=self.pose.copy();hand[0]=x
            far=self.pose.copy();far[0]=.15
            self.compare({'probe':hand,'distant':far},self.pose)
    def test_rotated_frames_and_table_threshold(self):
        rng=np.random.default_rng(91)
        for _ in range(12):
            obj=self.pose.copy();obj[3:]=Rotation.random(random_state=rng).as_quat()[[3,0,1,2]]
            hand=self.pose.copy();hand[:3]+=rng.uniform(-.015,.015,3)
            far=self.pose.copy();far[0]=.15
            self.compare({'probe':hand,'distant':far},obj)
        for offset in [-1e-10,0.,1e-10]:
            hand=self.pose.copy();hand[0]=.1;hand[2]=.003-.0005+offset
            far=self.pose.copy();far[0]=.15
            result=self.compare({'probe':hand,'distant':far},self.pose)
            if offset<0:self.assertFalse(result['passed'])
    def test_missing_body_still_fails(self):
        with self.assertRaisesRegex(ValueError,'Missing measured body pose'):
            self.fast.check({'probe':self.pose},self.pose)
    def test_containment_keeps_full_reference_check(self):
        meshes={'enclosure':trimesh.creation.box([.03]*3)}
        ref=ConcaveAudit(meshes,self.obj);fast=AcceleratedConcaveAudit(meshes,self.obj)
        self.assertEqual(ref.check({'enclosure':self.pose},self.pose),
                         fast.check({'enclosure':self.pose},self.pose))
        self.assertFalse(fast.check({'enclosure':self.pose},self.pose)['passed'])
