"""Private CPU audit for one connected, authored nonconvex object solid.

The kernel, SolidDistance and AuthoredMeshAudit below are copied verbatim from
RAX/services/fingereye/pose_optimizer.py. Their winding-number signed distance
preserves concavities and holes; the adaptive triangle audit rejects unresolved
cases. ConcaveAudit adds input restrictions, the existing 0.5 mm maximum contact
tolerance, and the original measured hand/object table rules.

Scope: actual authored collision triangles, not a certification of PhysX cooked
convex hulls. No policy, object state estimator, RAX service, or GPU is involved.
All Warp arrays and launches explicitly use the CPU device.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp


SOURCE_PATH = "RAX/services/fingereye/pose_optimizer.py"
SOURCE_SHA256 = "edc1cf021e26ba8dd20d8044a3b7d9cf7994d789d97357c22ab9d08eb0bca9c5"
COPIED_SOURCE_SHA256 = "7b92d87e2b0836d74b1ad8f3312aaa7706ca0269def68e8311a42d3b252660ee"
MAX_TOLERANCE_M = .0005


# BEGIN verbatim reference kernel and classes.
@wp.kernel
def _signed_distance(mesh_id: wp.uint64, points: wp.array(dtype=wp.vec3), result: wp.array(dtype=float)):
    i = wp.tid()
    query = wp.mesh_query_point_sign_winding_number(mesh_id, points[i], 10.0)
    closest = wp.mesh_eval_position(mesh_id, query.face, query.u, query.v)
    result[i] = -query.sign * wp.length(points[i]-closest)


class SolidDistance:
    """Exact authored nonconvex solid query, positive inside; CPU Warp BVH."""

    def __init__(self, mesh):
        if not mesh.is_watertight or not mesh.is_winding_consistent or mesh.volume <= 0:
            raise ValueError('Signed-distance planning requires a watertight oriented positive-volume object')
        self.bounds = np.asarray(mesh.bounds).copy()
        self.mesh = wp.Mesh(wp.array(np.asarray(mesh.vertices), dtype=wp.vec3, device='cpu'),
                            wp.array(np.asarray(mesh.faces).ravel(), dtype=wp.int32, device='cpu'),
                            support_winding_number=True)

    def __call__(self, points):
        points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
        # Outside the object's AABB cannot be inside the actual solid. Preserve
        # a constant residual size while avoiding thousands of unnecessary queries.
        result = np.full(len(points), -1., dtype=float)
        inside = np.all((points >= self.bounds[0]) & (points <= self.bounds[1]), axis=1)
        if inside.any():
            values = wp.empty(int(inside.sum()), dtype=float, device='cpu')
            wp.launch(_signed_distance, int(inside.sum()), [self.mesh.id,
                wp.array(points[inside], dtype=wp.vec3, device='cpu'), values], device='cpu')
            result[inside] = values.numpy()
        return result

    def exact(self, points):
        """Full signed distances, needed for the triangle Lipschitz bound."""
        points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
        if not len(points):
            return np.empty(0)
        result = wp.empty(len(points), dtype=float, device='cpu')
        wp.launch(_signed_distance, len(points), [self.mesh.id,
            wp.array(points, dtype=wp.vec3, device='cpu'), result], device='cpu')
        return result.numpy().astype(float)


class AuthoredMeshAudit:
    """Reference adaptive authored-triangle audit, independent of fit samples.

    Ambiguous triangles fail closed. This does not certify cooked PhysX hulls;
    execution retains the existing trusted live penetration guard.
    """

    def __init__(self, meshes, object_mesh, distance, *, tolerance=.0005):
        self.meshes, self.distance, self.tolerance = meshes, distance, tolerance
        self.bounds = np.asarray(object_mesh.bounds)
        self.hand_distances = {}
        witnesses = object_mesh.triangles_center-object_mesh.face_normals*.001
        witnesses = witnesses[np.linspace(0, len(witnesses)-1, min(len(witnesses), 64), dtype=int)]
        self.witnesses = witnesses[distance(witnesses) > tolerance]

    def _intrusion(self, triangles):
        maximum = 0.
        for _ in range(16):
            if not len(triangles):
                return False, False, maximum
            if len(triangles) > 1000000:
                return True, True, maximum
            center = triangles.mean(axis=1)
            radius = np.linalg.norm(triangles-center[:, None], axis=2).max(axis=1)
            distance = self.distance.exact(center)
            maximum = max(maximum, float(distance.max()))
            if np.any(distance > self.tolerance+1e-6):
                return True, False, maximum
            unresolved = distance+radius+1e-6 > self.tolerance
            if np.any(unresolved & (radius < 1e-5)):
                return True, True, maximum
            pending = triangles[unresolved]
            if not len(pending):
                return False, False, maximum
            a, b, c = pending[:, 0], pending[:, 1], pending[:, 2]
            ab, bc, ca = (a+b)/2, (b+c)/2, (c+a)/2
            triangles = np.concatenate([np.stack(part, axis=1) for part in
                [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]])
        return bool(len(triangles)), True, maximum

    def check(self, matrices, object_transform):
        hits, unresolved, depths = [], [], {}
        for name, mesh in self.meshes.items():
            matrix = matrices[name]
            world = np.asarray(mesh.vertices) @ matrix[:3, :3].T+matrix[:3, 3]
            local = (world-object_transform[:3, 3]) @ object_transform[:3, :3]
            if np.any(local.max(axis=0) < self.bounds[0]) or np.any(local.min(axis=0) > self.bounds[1]):
                continue
            triangles = local[mesh.faces]
            near = (np.all(triangles.max(axis=1) >= self.bounds[0], axis=1)
                    & np.all(triangles.min(axis=1) <= self.bounds[1], axis=1))
            hit, ambiguous, depth = self._intrusion(triangles[near])
            depths[name] = depth
            if not hit and mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0 and len(self.witnesses):
                if name not in self.hand_distances:
                    self.hand_distances[name] = SolidDistance(mesh)
                witnesses_world = self.witnesses@object_transform[:3, :3].T+object_transform[:3, 3]
                hit = bool((self.hand_distances[name]((witnesses_world-matrix[:3, 3])@matrix[:3, :3]) > 1e-6).any())
            if hit:
                hits.append(name)
            if ambiguous:
                unresolved.append(name)
        return {'passed': not hits, 'hand_object_intrusion_links': hits,
                'conservative_unresolved_links': unresolved, 'max_triangle_interior_depth_per_link_m': depths,
                'scope': 'adaptive authored triangles with containment witnesses; cooked hulls need native execution audit'}

# END verbatim reference kernel and classes.


def _validated_mesh_copy(mesh, name):
    """Own the input geometry so cached BVHs cannot go stale via caller edits."""
    mesh = mesh.copy()
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    if (vertices.ndim != 2 or vertices.shape[1:] != (3,) or not len(vertices)
            or not np.isfinite(vertices).all() or faces.ndim != 2
            or faces.shape[1:] != (3,) or not len(faces)
            or not np.issubdtype(faces.dtype, np.integer)
            or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError(name + ' requires finite, nonempty triangle geometry')
    return mesh


def _pose_matrix(pose, name):
    """Convert a measured xyz+wxyz pose, with the existing quaternion order."""
    pose = np.asarray(pose, dtype=float)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError(name + ' requires seven finite xyz+wxyz values')
    if np.linalg.norm(pose[3:]) < 1e-10:
        raise ValueError(name + ' requires a nonzero quaternion')
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
    transform[:3, 3] = pose[:3]
    return transform


class ConcaveAudit:
    """Measured-pose adapter retaining the existing round8 audit result schema.

    Require one connected, watertight, consistently oriented positive-volume
    object and at least one verified interior containment witness. In particular,
    solids too thin for the reference 1 mm witness offset fail at construction;
    an empty witness set must never silently disable containment checks.
    """

    def __init__(self, meshes, object_mesh, *, tolerance=MAX_TOLERANCE_M):
        if (isinstance(tolerance, (bool, np.bool_)) or not np.isscalar(tolerance)
                or not np.isfinite(tolerance) or not 0 < tolerance <= MAX_TOLERANCE_M):
            raise ValueError('Audit tolerance must be positive and at most 0.5 mm')
        self.tolerance = float(tolerance)
        if not meshes:
            raise ValueError('Audit requires at least one authored hand collision mesh')
        self.meshes = {name: _validated_mesh_copy(mesh, 'Hand mesh ' + str(name))
                       for name, mesh in meshes.items()}
        self.object_mesh = _validated_mesh_copy(object_mesh, 'Object mesh')
        if (not self.object_mesh.is_watertight or not self.object_mesh.is_winding_consistent
                or not np.isfinite(self.object_mesh.volume) or self.object_mesh.volume <= 0):
            raise ValueError('Audit requires a watertight oriented positive-volume object')
        if len(self.object_mesh.split(only_watertight=False)) != 1:
            raise ValueError('Audit requires one connected object solid')
        self.distance = SolidDistance(self.object_mesh)
        self.audit = AuthoredMeshAudit(self.meshes, self.object_mesh, self.distance,
                                       tolerance=self.tolerance)
        if not len(self.audit.witnesses):
            raise ValueError('No verified interior containment witness; audit fails closed')
        self.vertices = np.asarray(self.object_mesh.vertices)

    def check(self, body_poses, object_pose):
        object_transform = _pose_matrix(object_pose, 'Object pose')
        matrices = {}
        table_min = float('inf')
        for name, mesh in self.meshes.items():
            if name not in body_poses:
                raise ValueError('Missing measured body pose for ' + str(name))
            transform = _pose_matrix(body_poses[name], 'Body pose ' + str(name))
            matrices[name] = transform
            world = np.asarray(mesh.vertices) @ transform[:3, :3].T + transform[:3, 3]
            table_min = min(table_min, float(world[:, 2].min()))
        object_world = self.vertices @ object_transform[:3, :3].T + object_transform[:3, 3]
        object_min = float(object_world[:, 2].min())
        result = self.audit.check(matrices, object_transform)
        result.update({'tolerance_m': self.tolerance, 'hand_table_min_z': table_min,
                       'object_min_z': object_min,
                       'passed': bool(result['passed'] and table_min >= -self.tolerance
                                      and object_min >= -self.tolerance)})
        return result
