from pathlib import Path
P=Path('/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
p=P/'contact_intent.py';s=p.read_text();s=s.replace('from scipy.spatial import ConvexHull','from scipy.spatial import ConvexHull, cKDTree')
insert='''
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
        if self.points is not None:
            if self.points.ndim != 2 or self.points.shape[1] != 3 or not len(self.points) or not np.isfinite(self.points).all():
                raise ValueError('Invalid observed RGB occupied points')
            self.tree = cKDTree(self.points)

    def offsets(self, points):
        points = np.asarray(points, float)
        if self.points is None:
            return np.zeros_like(points)
        _, indices = self.tree.query(points, k=min(8, len(self.points)))
        if indices.ndim == 1: indices = indices[:, None]
        displacement = points[:, None, :] - self.points[indices]
        offset = np.sign(displacement) * np.maximum(abs(displacement)-self.half, 0.)
        best = np.argmin(np.sum(offset**2, axis=2), axis=1)
        return offset[np.arange(len(points)), best]

    def report(self, points):
        distances = np.linalg.norm(self.offsets(points), axis=1)
        return dict(available=self.points is not None, passed=bool(np.all(distances < .0008)),
            distance_m=distances.tolist(), threshold_m=.0008, voxel_m=2*self.half,
            source='union of public RGB occupied voxels; no convex filling of holes',
            contact_confirmed=False)

'''
s=s.replace('\n\nclass ContactIntent:', '\n'+insert+'\nclass ContactIntent:')
s=s.replace('self.targets=np.asarray(targets,float)','self.support=ObservedContactSupport(info)\n        self.targets=np.asarray(targets,float)')
s=s.replace("return dict(targets=goals.tolist(),per_finger_error_m=self.errors(points).tolist(),", "return dict(targets=goals.tolist(),per_finger_error_m=self.errors(points).tolist(),\n            rgb_contact_support=self.support.report(np.asarray(points)+self.inward*.0003),")
p.write_text(s)
p=P/'strategy.py';s=p.read_text();s=s.replace('from contact_intent import ContactIntent\n','from contact_intent import ContactIntent, ObservedContactSupport\n',1)
s=s.replace('cloud=np.asarray(info[\'collision_points\']);hull=ConvexHull(cloud)\n    vertices=[];', "cloud=np.asarray(info['collision_points']);hull=ConvexHull(cloud)\n    support=ObservedContactSupport(info)\n    vertices=[];",1)
s=s.replace('return np.r_[delta.ravel()*(12000 if normal_priority else 1500)*np.sqrt(2/len(inward)),', 'return np.r_[delta.ravel()*(12000 if normal_priority else 1500)*np.sqrt(2/len(inward)),\n                support.offsets(p+inward*.0003).ravel()*3000*np.sqrt(2/len(inward)),',1)
s=s.replace('meta=dict(hand_contact_points_local_m=hand_points(fit.x).tolist(),','meta=dict(rgb_contact_support=support.report(p+inward*.0003),\n            hand_contact_points_local_m=hand_points(fit.x).tolist(),',1)
s=s.replace('return np.r_[position*np.sqrt(2/len(targets)),','return np.r_[position*np.sqrt(2/len(targets)),\n                intent.support.offsets(p+inward*.0003).ravel()*3000*np.sqrt(2/len(targets)),',1)
s=s.replace("gate('public_contact_patch_bounds',", "support=meta.get('rgb_contact_support',meta.get('contact_intent',{}).get('rgb_contact_support'))\n    if support is not None:\n        gate('observed_RGB_contact_support',support['passed'],dict(report=support))\n    gate('public_contact_patch_bounds',",1)
s=s.replace("rgb_occupied_points=points.copy(),rgb_boundary_points=np.asarray(s['volume'].boundary).copy(),", "rgb_occupied_points=points.copy(),rgb_boundary_points=np.asarray(s['volume'].boundary).copy(),\n        rgb_voxel_m=float(s['volume'].resolution),")
s=s.replace('if independent_views >= 2:break','if independent_views >= 4:break')
s=s.replace("resistant=motor.get('evidence_state')=='settled_resistance_proxy'", "resistant=(motor.get('evidence_state')=='settled_resistance_proxy'\n                    and motor.get('commanded_pad_increment_m',0.)>=.00005)")
s=s.replace('and (last_increment[k]>.0001 or np.isfinite(contact_at[k]))', 'and (last_increment[k]>0. or np.isfinite(contact_at[k]))')
s=s.replace('if resistant and last_increment[k] > 0.0001 and np.isnan(contact_at[k]):','if resistant and np.isnan(contact_at[k]):')
p.write_text(s)
