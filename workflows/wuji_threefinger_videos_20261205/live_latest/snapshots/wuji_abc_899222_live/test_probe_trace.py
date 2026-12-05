import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from trace_probe_coverage import public_voxel_info

class PublicVoxelReplayTests(unittest.TestCase):
    def cloud(self, scale=1.):
        centers=np.array([[0.,0.,.01],[.02,.01,.03]])*scale
        corners=np.array([[x,y,z]for x in [-.0005,.0005]
                          for y in [-.0005,.0005]for z in [-.0005,.0005]])*scale
        return centers,(centers[None]+corners[:,None]).reshape(-1,3)
    def test_legacy_encoding_preserves_metric_frame(self):
        centers,cloud=self.cloud(3.)
        rotation=Rotation.from_euler('xyz',[.2,.4,.6]).as_matrix()
        shift=np.array([.1,.2,-.3])
        info,report=public_voxel_info(dict(collision_points=cloud@rotation.T+shift))
        np.testing.assert_allclose(info['rgb_occupied_points'],centers@rotation.T+shift)
        np.testing.assert_allclose(info['rgb_pose_matrix'][:3,:3],rotation)
        self.assertAlmostEqual(info['rgb_voxel_m'],.003)
        self.assertLess(report['maximum_reconstruction_error_m'],1e-12)
    def test_hull_or_corrupt_corner_is_refused(self):
        _,cloud=self.cloud();cloud[-1,2]+=.0001
        with self.assertRaises(ValueError):public_voxel_info(dict(collision_points=cloud))
        with self.assertRaises(ValueError):public_voxel_info(dict(collision_points=cloud[:-1]))
    def test_recorded_occupancy_is_preserved(self):
        points=np.array([[1.,2.,3.]])
        info,report=public_voxel_info(dict(rgb_occupied_points=points,rgb_voxel_m=.002))
        np.testing.assert_array_equal(info['rgb_occupied_points'],points)
        self.assertEqual(report['source'],'recorded public occupied points')

if __name__=='__main__':unittest.main()
