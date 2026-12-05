"""Private authored-solid audit dispatch; never exposed to the policy.

Convex objects retain the original accelerated audit. Concave objects use the
validated master winding-number/triangle audit without filling their cavities.
"""
import numpy as np
from scipy.spatial import ConvexHull
from convex_geometry import Audit as ConvexAudit


def collision_approximation(object_mesh):
    if (not object_mesh.is_watertight or not object_mesh.is_winding_consistent
            or not np.isfinite(object_mesh.volume) or object_mesh.volume <= 0):
        raise ValueError('Audit requires a watertight oriented positive-volume object')
    hull = ConvexHull(object_mesh.vertices)
    if np.isclose(hull.volume, object_mesh.volume, rtol=1e-5, atol=0.):
        return 'convexHull'
    return 'convexDecomposition'


def make_audit(meshes, object_mesh):
    if collision_approximation(object_mesh) == 'convexHull':
        return ConvexAudit(meshes, object_mesh)
    from concave_acceleration import AcceleratedConcaveAudit
    return AcceleratedConcaveAudit(meshes, object_mesh)
