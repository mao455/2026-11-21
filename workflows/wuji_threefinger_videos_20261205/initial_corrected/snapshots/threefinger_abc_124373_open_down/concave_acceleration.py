"""Private exact support broad phase; all surviving triangles retain the audit.

Linear extrema of a mesh equal extrema of its convex hull vertices. This uses
that identity only to cull disjoint bodies and measure table clearance, never
to fill object cavities or replace the adaptive intrusion/containment tests.
"""
import copy
import numpy as np
from scipy.spatial import ConvexHull, QhullError
from nonconvex_object_audit import ConcaveAudit, _pose_matrix


def support_vertices(mesh):
    vertices=np.asarray(mesh.vertices)
    try:
        return vertices[ConvexHull(vertices).vertices]
    except QhullError:
        return vertices


class AcceleratedConcaveAudit(ConcaveAudit):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.supports={name:support_vertices(mesh) for name,mesh in self.meshes.items()}

    def check(self, body_poses, object_pose):
        obj=_pose_matrix(object_pose, 'Object pose')
        matrices={};near={};table_min=float('inf')
        for name,mesh in self.meshes.items():
            if name not in body_poses:
                raise ValueError('Missing measured body pose for '+str(name))
            transform=_pose_matrix(body_poses[name], 'Body pose '+str(name))
            matrices[name]=transform
            world=self.supports[name]@transform[:3,:3].T+transform[:3,3]
            z=float(world[:,2].min())
            # Preserve the full-vertex arithmetic at the pass/fail boundary.
            if abs(z+self.tolerance)<1e-12:
                z=float((np.asarray(mesh.vertices)@transform[:3,:3].T+transform[:3,3])[:,2].min())
            table_min=min(table_min,z)
            local=(world-obj[:3,3])@obj[:3,:3]
            if (np.any(local.max(0)<self.audit.bounds[0]-1e-12)
                    or np.any(local.min(0)>self.audit.bounds[1]+1e-12)):
                continue
            near[name]=mesh
        # The shallow copy shares the original containment BVH cache. The
        # original adaptive triangle routine performs every remaining check.
        subset=copy.copy(self.audit);subset.meshes=near
        result=subset.check(matrices,obj)
        object_min=float((self.vertices@obj[:3,:3].T+obj[:3,3])[:,2].min())
        result.update(tolerance_m=self.tolerance,hand_table_min_z=table_min,
            object_min_z=object_min,passed=bool(result['passed']
                and table_min>=-self.tolerance and object_min>=-self.tolerance))
        return result
