"""Finite observed contact regions shared by IK and endpoint admission.

Only the public RGB envelope and static contact footprint enter this model.
A tangential offset inside a face is a change of contact center, not a miss.
Normal separation and distance beyond a finite supported edge remain errors.
"""
import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from contact_regions import finite_support_region


def observed_height_fractions(info, legacy=(.85, .6, .4)):
    """Add volume quantiles; a thin upper extrusion must not set every height.

    These remain hypotheses, not measured surfaces. Preserve legacy proposals
    and the existing 4 mm approach floor; exact whole-hand gates still decide.
    """
    points = info.get('rgb_occupied_points')
    if points is None:
        return tuple(legacy)
    points = np.asarray(points, float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError('Invalid observed RGB occupied points')
    table = float(info['table_z'])
    height = 2 * float(info['half'][2])
    if height <= 0:
        raise ValueError('Positive observed envelope height required')
    side=np.asarray(info.get('rgb_side_supported_points',np.empty((0,3))),float)
    if side.ndim!=2 or side.shape[1]!=3 or not np.isfinite(side).all():
        raise ValueError('Invalid side-supported RGB points')
    preferred=side if len(side) else points
    result = []
    for z in np.quantile(preferred[:, 2], [.5, .25, .75]):
        fraction = max(.004, float(z) - table) / height
        if not any(abs(fraction - old) * height < .0005-1e-12 for old in result):
            result.append(fraction)
    for fraction in legacy:
        if not any(abs(fraction-old)*height<.0005-1e-12 for old in result):result.append(fraction)
    return tuple(result)


def observed_opposition_tangent(info, axis, z, bounds, tangent_center, probe_cap):
    """Keep approach stand-off bounds but choose a locally backed closing line.

    Both bounded inward rays must intersect the union of observed voxel boxes.
    This checks visual backing, not true geometry or physical contact. A global
    convex-hull center line can otherwise run through the middle of a notch.
    """
    points=info.get('rgb_occupied_points')
    if points is None:
        return float(tangent_center), dict(available=False,contact_confirmed=False)
    points=np.asarray(points,float)
    if points.ndim!=2 or points.shape[1]!=3 or not len(points) or not np.isfinite(points).all():
        raise ValueError('Invalid observed RGB occupied points')
    axis=np.asarray(axis,float);tangent=np.cross([0.,0.,1.],axis)
    voxel=float(info.get('rgb_voxel_m',.001));half=.5*voxel
    rotation=np.asarray(info.get('rgb_voxel_rotation',np.asarray(info.get('rgb_pose_matrix',np.eye(4)))[:3,:3]),float)
    z_half=half*np.sum(abs(rotation[2]))
    section=points[abs(points[:,2]-float(z))<=z_half+1e-12]
    report=dict(available=True,passed=False,probe_cap_m=float(probe_cap),
        voxel_m=voxel,contact_confirmed=False,
        source='bounded rays intersect public occupied voxel boxes; no convex filling or contact measurement')
    if not len(section):
        return None,dict(report,reason='no_observed_support_at_proposed_height')
    local=section@rotation
    def ray_entry(origin,direction):
        direction=direction@rotation;delta=local-origin@rotation
        parallel=abs(direction)<1e-12
        eligible=np.all(abs(delta[:,parallel])<=half+1e-12,axis=1)
        left=(delta[:,~parallel]-half)/direction[~parallel]
        right=(delta[:,~parallel]+half)/direction[~parallel]
        near=np.minimum(left,right).max(1);far=np.maximum(left,right).min(1)
        eligible &= (near<=far+1e-12)&(far>=0.)
        return float(max(0.,near[eligible].min())) if eligible.any() else float('inf')
    projected=section@tangent
    candidates=np.unique(np.r_[tangent_center,
        tangent_center+np.round((projected-tangent_center)/voxel)*voxel])
    choices=[]
    for t in candidates:
        middle=axis*(bounds[0]+bounds[1])/2+tangent*t+np.array([0.,0.,z])
        opening=(bounds[1]-bounds[0])/2+.0003
        gaps=np.array([ray_entry(middle-axis*opening,axis),
                       ray_entry(middle+axis*opening,-axis)])
        if np.max(gaps)<=probe_cap:
            choices.append((abs(float(t)-tangent_center),float(np.max(gaps)),float(t),gaps))
    if not choices:
        return None,dict(report,reason='no_bilateral_visual_support_within_probe_budget')
    original=[row for row in choices if row[0]<1e-10]
    # Preserve a backed legacy approach. When that line is empty, maximize
    # the remaining bilateral probe travel instead of spending the whole
    # allowance merely reaching the first visually supported alternative.
    _,_,chosen,gaps=(original[0] if original else
        min(choices,key=lambda r:(round(r[1],10),round(r[0],10))))
    return chosen,dict(report,passed=True,tangent_shift_m=chosen-tangent_center,
        visual_support_travel_m=gaps.tolist(),remaining_probe_travel_m=(probe_cap-gaps).tolist(),
        selection='retained_supported_center' if original else 'maximum_bilateral_probe_reserve')


def precontact_target_interval(info, targets, inward, uncertainty, cap):
    """Outward task freedom limited by public backing and existing probe travel.

    The midpoint maximizes distance to the interval ends. This is only a
    necessary travel bound; actual FK closure coverage remains decisive.
    """
    targets=np.asarray(targets,float);inward=np.asarray(inward,float)
    uncertainty=np.broadcast_to(np.asarray(uncertainty,float),(len(targets),))
    entry=ObservedContactSupport(info).ray_entries(targets,inward)
    if entry is None or not np.isfinite(entry).all():return None
    upper=np.minimum(uncertainty,np.maximum(0.,float(cap)-entry-uncertainty))
    if not np.any(upper>0.):return None
    retreat=upper/2
    return dict(base_targets_m=targets.tolist(),entry_m=entry.tolist(),
        upper_m=upper.tolist(),approach_retreat_m=retreat.tolist(),
        targets_m=(targets-inward*retreat[:,None]).tolist(),
        uncertainty_m=uncertainty.tolist(),probe_cap_m=float(cap),
        source='public occupied-voxel ray entry and original closure cap; actual FK coverage still required')


def clip_facet_height(vertices, height, uncertainty):
    """Intersect an ordered convex facet with a world-height hypothesis slab."""
    polygon = np.asarray(vertices, float)
    for sign in (-1., 1.):
        output = []
        bound = sign * float(height) + float(uncertainty)
        if not len(polygon):
            break
        for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
            da, db = sign * a[2] - bound, sign * b[2] - bound
            if da <= 1e-12:
                output.append(a)
            if (da < -1e-12 and db > 1e-12) or (db < -1e-12 and da > 1e-12):
                output.append(a + (b-a) * da / (da-db))
        polygon = np.asarray(output, float).reshape(-1, 3)
    return polygon


class ObservedContactSupport:
    """Distance to the union of observed RGB voxels, never to their convex hull.

    A collision envelope may bridge empty space. A contact target must also
    have local visual support. This is a necessary perception check, not a
    contact measurement; the usual bounded physical probe remains necessary.
    """
    def __init__(self, info=None):
        info = info or {}
        points = info.get('rgb_occupied_points')
        self.points = None if points is None else np.asarray(points, float)
        self.half = .5 * float(info.get('rgb_voxel_m', .001))
        self.axes = np.asarray(info.get('rgb_voxel_rotation', np.asarray(info.get('rgb_pose_matrix', np.eye(4)))[:3,:3]), float)
        if not np.allclose(self.axes.T @ self.axes, np.eye(3), atol=1e-7):
            raise ValueError('RGB voxel frame must be orthonormal')
        if self.points is not None:
            if self.points.ndim != 2 or self.points.shape[1] != 3 or not len(self.points) or not np.isfinite(self.points).all():
                raise ValueError('Invalid observed RGB occupied points')
            self.points = self.points @ self.axes
            self.tree = cKDTree(self.points)

    def ray_entries(self, points, directions):
        """First metric entry into individual observed voxels along each ray.

        This is visual backing only. A convex bridge or an occluded interval
        is not filled in, and a missing observation has no entry estimate.
        """
        if self.points is None:
            return None
        points, directions = np.asarray(points, float), np.asarray(directions, float)
        if (points.shape != directions.shape or points.ndim != 2 or points.shape[1] != 3
                or not np.isfinite(np.r_[points, directions]).all()):
            raise ValueError('Expected finite point/direction triples')
        lengths = np.linalg.norm(directions, axis=1)
        if np.any(lengths <= 1e-12):
            raise ValueError('A visual probe ray needs a nonzero direction')
        directions = directions/lengths[:, None]
        result = []
        for point, direction in zip(points @ self.axes, directions @ self.axes):
            delta = self.points-point
            parallel = abs(direction) < 1e-12
            eligible = np.all(abs(delta[:, parallel]) <= self.half+1e-12, axis=1)
            a = (delta[:, ~parallel]-self.half)/direction[~parallel]
            b = (delta[:, ~parallel]+self.half)/direction[~parallel]
            near, far = np.minimum(a, b).max(1), np.maximum(a, b).min(1)
            eligible &= (near <= far+1e-12) & (far >= 0.)
            result.append(max(0., float(near[eligible].min())) if eligible.any() else np.inf)
        return np.asarray(result)

    def offsets(self, points):
        points = np.asarray(points, float)
        if self.points is None:
            return np.zeros_like(points)
        points = points @ self.axes
        _, indices = self.tree.query(points, k=min(8, len(self.points)))
        if indices.ndim == 1: indices = indices[:, None]
        displacement = points[:, None, :] - self.points[indices]
        offset = np.sign(displacement) * np.maximum(abs(displacement)-self.half, 0.)
        best = np.argmin(np.sum(offset**2, axis=2), axis=1)
        return offset[np.arange(len(points)), best] @ self.axes.T

    def report(self, points):
        distances = np.linalg.norm(self.offsets(points), axis=1)
        return dict(available=self.points is not None, passed=bool(np.all(distances < .0008)),
            distance_m=distances.tolist(), threshold_m=.0008, voxel_m=2*self.half,
            source='union of public RGB occupied voxels; no convex filling of holes',
            contact_confirmed=False)


class ContactIntent:
    def __init__(self, robot, targets, inward, info=None):
        self.support=ObservedContactSupport(info)
        self.targets=np.asarray(targets,float)
        self.inward=np.asarray(inward,float)
        self.regions=[]
        self.support_regions=[]
        self.normals=[]
        self.height_uncertainty_m=float((info or {}).get("position_uncertainty_m",.0015))
        cloud=None if info is None else np.asarray(info['collision_points'],float)
        hull=None
        if cloud is not None:
            cached=getattr(robot,'_contact_intent_hull_cache',None)
            if cached is not None and cached[0] is info['collision_points']:hull=cached[1]
            else:
                hull=ConvexHull(cloud)
                robot._contact_intent_hull_cache=(info['collision_points'],hull)
            cloud=cloud[hull.vertices]
        for target,normal,patch in zip(self.targets,-self.inward,robot.selected_patches):
            region=None
            support_region=None
            if hull is not None:
                plane=hull.equations[np.argmax(hull.equations[:,:3]@normal)]
                vertices=np.unique(np.round(cloud[abs(cloud@plane[:3]+plane[3])<2e-7],10),axis=0)
                if len(vertices)>=3:
                    try:
                        # Edge and partial-footprint contacts are physically valid.
                        # Static footprint size belongs to quality/load scoring;
                        # eroding the observed face would forbid those contacts.
                        # Stand-off is on the same observed facet used by surface IK.
                        vertices=vertices+normal*.0003
                        origin=vertices.mean(0)
                        if len(vertices)>2:
                            _,_,basis=np.linalg.svd(vertices-origin,full_matrices=False)
                            basis=basis[:2];xy=(vertices-origin)@basis.T
                            boundary=ConvexHull(xy)
                            support_region=(origin,basis,xy[boundary.vertices],boundary.equations)
                            vertices=clip_facet_height(vertices[boundary.vertices],
                                target[2],self.height_uncertainty_m)
                            if len(vertices)>=3:
                                xy=(vertices-origin)@basis.T
                                boundary=ConvexHull(xy)
                                region=(origin,basis,xy[boundary.vertices],boundary.equations)
                    except (ValueError,RuntimeError):pass
            self.regions.append(region)
            self.support_regions.append(support_region)
            self.normals.append(normal if region is None else plane[:3].copy())

    def goals(self, points):
        output=[]
        for point,target,region in zip(points,self.targets,self.regions):
            if region is None:output.append(target);continue
            origin,basis,polygon,planes=region
            xy=(point-origin)@basis.T
            if np.max(planes[:,:2]@xy+planes[:,2])>0:
                a=polygon;b=np.roll(polygon,-1,axis=0);edge=b-a
                t=np.clip(np.sum((xy-a)*edge,axis=1)/np.sum(edge*edge,axis=1),0,1)
                candidates=a+t[:,None]*edge
                xy=candidates[np.argmin(np.sum((candidates-xy)**2,axis=1))]
            output.append(origin+xy@basis)
        return np.asarray(output)

    def height_error(self, points):
        # Proposal height is an observed-region hypothesis, not a free axis on
        # an incompletely observed tall extrusion. Other heights remain normal
        # candidate proposals. Horizontal motion on a wide face stays free.
        return np.maximum(abs(np.asarray(points)[:,2]-self.targets[:,2])-self.height_uncertainty_m,0.)

    def errors(self, points):
        return np.linalg.norm(np.asarray(points)-self.goals(points),axis=1)

    def residual(self, points):
        return (np.asarray(points)-self.goals(points)).ravel()*1500

    def report(self, points):
        goals=self.goals(points)
        offset=np.asarray(points)-goals
        normal=np.asarray(self.normals)
        signed=np.sum(offset*normal,axis=1)
        tangential=offset-signed[:,None]*normal
        return dict(targets=goals.tolist(),per_finger_error_m=self.errors(points).tolist(),
            rgb_contact_support=self.support.report(np.asarray(points)+self.inward*.0003),
            normal_gap_m=signed.tolist(),tangential_outside_region_m=np.linalg.norm(tangential,axis=1).tolist(),
            selected_facet_normals=normal.tolist(),
            finite_region_contacts=[r is not None for r in self.regions],height_search_uncertainty_m=self.height_uncertainty_m,height_offset_diagnostic_m=self.height_error(points).tolist(),
            tangential_center_shift_m=np.linalg.norm(goals-self.targets,axis=1).tolist(),
            source='public RGB facet within proposed height uncertainty; nearest finite contact point plus 0.3mm stand-off; static footprint size is a load-quality assumption',
            normal_chord_weight=2.5,position_weight_per_m=1500.,position_limit_m=.0008,normal_limit_rad=.5)

    def support_radii(self, points, maximum):
        radii=[]
        for point,region,cap in zip(self.goals(points),self.support_regions,maximum):
            if region is None:radii.append(0.);continue
            origin,basis,polygon,planes=region
            distance=-(planes[:,:2]@((point-origin)@basis.T)+planes[:,2])
            radii.append(max(0.,min(float(cap),float(distance.min()))))
        return np.asarray(radii)
