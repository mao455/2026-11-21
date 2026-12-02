
from motor_feedback import interval_feedback, surface_interval_feedback, ClosureTravel
from surface_repair import supported_pair_alternatives
import copy
"""Shared H/S v2 two/three-finger strategy: call main(ctx) through run_grasp.py.

Shared planning source retained from the physically tested v11 controller.
No controller concatenation or runtime algorithm overlays. Static hand paths are
replaced by the existing worker sandbox using ctx.robot_description.
See README.md for the public input contract and verified execution command.
"""
from pathlib import Path
import json
import xml.etree.ElementTree as ET
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.ndimage import label
import trimesh
from trimesh.ray.ray_pyembree import RayMeshIntersector
import cv2
import time
from scipy.ndimage import distance_transform_edt, binary_erosion, map_coordinates
from scipy.spatial import cKDTree
from scipy.optimize import minimize_scalar
from scipy.spatial import ConvexHull, HalfspaceIntersection
from scipy.optimize import linprog
from scipy.ndimage import label as _s3_label
import functools as _s6_functools
from dataclasses import dataclass
from hand_description import PadCalibration, HandDescription
from contact_regions import generate_contact_sets, sort_task_candidates, force_support_possible, region_surface_schedule, finite_support_region, interleave_surface_families, rgb_facet_height_bounds, necessary_table_witnesses, rank_region_tuples, ordered_surface_planes, prioritize_surface_hint, source_domain_corrected_rank

from contact_intent import ContactIntent

def color_reliability(rgb):
    """Photometric validity only; dark/clipped pixels cannot certify free space."""
    rgb = np.asarray(rgb, dtype=np.uint8)
    value = rgb.max(axis=-1)
    white_clipped = (value >= 254) & (rgb.min(axis=-1) >= 245)
    return (value > 8) & ~white_clipped

def color_foreground(rgb, hue=None, initial=False):
    """One H/S foreground rule for initial cue, mapping, retry and lift proof."""
    rgb = np.asarray(rgb, dtype=np.uint8)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    reliable = color_reliability(rgb)
    foreground = (hsv[..., 1] > (65 if hue is None else 60)) & reliable
    if hue is not None:
        delta = abs(hsv[..., 0].astype(float) - hue)
        foreground &= np.minimum(delta, 180 - delta) < 12
    return foreground

def color_projection_known(frame, uv):
    """Sample trustworthy image domain; unknown pixels give no positive/negative vote."""
    if 'reliable' not in frame:
        return np.ones(len(uv), dtype=bool)
    return map_coordinates(frame['reliable'].astype(np.uint8), uv[:, ::-1].T, order=0, mode='constant', cval=0).astype(bool)
CAMERAS = ()
STAGE3_RELEASE_TICKET = None
S6_UPDATE_MM = 0.0008
S5_AXIS = 'auto'
S5_CAP = 0.0045
S5_RGB_SDF_ALLOWANCE_PX = -0.75
S5_RGB_CONTACT_STANDOFF_M = 0.0003
STAGE3_ATTEMPT = 1
_S6_IK_CACHE = {}

class _PlanningComparisonComplete(BaseException):
    """Leave unfinished search without relabelling it as geometric refusal."""


def _remember_verified_candidate(robot,candidate):
    guard=getattr(robot,'_planning_comparison',None)
    meta=candidate['meta']
    if not guard or not guard.get('active') or not meta.get('feasibility_passed') or 'task_quality' not in meta:return
    key=s99_candidate_key(candidate)
    if key not in guard['choices']:guard['choices'][key]=copy.deepcopy(candidate)
    if guard['first_verified_cpu_s'] is None:
        now=time.process_time();guard['first_verified_cpu_s']=now
        guard['deadline_cpu_s']=min(now+120.,525.)


def planning_progress(robot,stage):
    """Keep the existing RPC watchdog alive during bounded CPU planning."""
    guard=getattr(robot,'_planning_comparison',None)
    if guard and guard.get('active') and guard['choices'] and time.process_time()>=guard['deadline_cpu_s']:
        guard['stopped_stage']=stage
        raise _PlanningComparisonComplete()
    callback=getattr(robot,'planning_note',None)
    now=time.monotonic()
    if callback is not None and now-getattr(robot,'_progress_wall_s',0.)>=15.:
        robot._progress_wall_s=now
        callback('planning_progress',dict(stage=stage,process_cpu_s=time.process_time(),
            observations_requested=False,physics_steps_requested=0))


class Robot:
    """Planning geometry and actuation use the runner's single hand model."""
    def __init__(self, urdf=None):
        data=_ACTIVE_DESCRIPTION
        self.urdf_path=data['urdf_path']
        self.names=tuple(data['joint_names']);self.palm_link=data['palm_link']
        self.description=HandDescription(self.urdf_path,joint_names=self.names,
            cameras=data['fingereye_calibration'],base_joint_names=data['base_joint_names'])
        self.joints=self.description.joints
        self.lo=self.description.lower.copy();self.hi=self.description.upper.copy()
        self.base_indices=np.array([self.description.index[n] for n in data['base_joint_names']],int)
        self.all_finger_indices=np.array([i for i,n in enumerate(self.names) if n not in data['base_joint_names']],int)
        self.catalog={row['finger']:row for row in data['pads']}
        self.palm_forward_axis=np.asarray(data['task_frame']['forward_axis_in_palm']) if data.get('task_frame') else self.description.forward_axis_in_palm(self.palm_link,data['pads'])
        neutral=self.description.fk(np.zeros(len(self.names)))[self.palm_link][:3,:3]@self.palm_forward_axis
        self.upright_reference=Rotation.align_vectors([[0.,0.,-1.]],[neutral])[0].as_matrix()
        if len(self.catalog)<2:
            raise RuntimeError('Selected URDF has fewer than two mesh-supported contact patches: '+str(list(self.catalog)))
        self.surfaces={};self.meshes=[]
        for entry in self.description.collision_meshes:
            mesh=trimesh.load(entry['path'],force='mesh',process=True)
            mesh.apply_scale(entry['scale']);mesh.apply_transform(entry['origin'])
            name=entry['link']
            self.surfaces[name]=trimesh.util.concatenate([self.surfaces[name],mesh]) if name in self.surfaces else mesh
        for name,mesh in self.surfaces.items():
            vertices=np.unique(np.asarray(mesh.vertices),axis=0)
            try:vertices=vertices[ConvexHull(vertices).vertices]
            except Exception:pass
            self.meshes.append((name,vertices))
        self.select_pair(tuple(self.catalog)[:2])

    def select_pair(self,pair,region_indices=None):
        self.finger_names=tuple(pair)
        rows=[self.catalog[name] for name in pair]
        self.contact_links=tuple(r['link'] for r in rows)
        self.contact_points=np.array([r['point_m'] for r in rows])
        self.contact_normals=np.array([r['outward_normal'] for r in rows])
        self.contact_distals=np.array([r['distal_direction'] for r in rows])
        self.active_finger_indices=np.array(sorted({self.description.index[n] for r in rows for n in r['joint_names']}),int)
        self.unused_finger_indices=np.array(sorted(set(self.all_finger_indices)-set(self.active_finger_indices)),int)
        self.patch_options=[[dict(r,point=np.array(r['point']),normal=np.array(r['normal'])) for r in row['regions']] for row in rows]
        default=[int(np.argmin([np.linalg.norm(r['point']-row['point_m']) for r in options])) for row,options in zip(rows,self.patch_options)]
        self.select_regions(default if region_indices is None else region_indices)

    def select_regions(self,indices):
        self.contact_region_indices=tuple(indices)
        selected=[options[i] for options,i in zip(self.patch_options,indices)]
        self.selected_patches=[dict(finger=name,link=link,surface_link=r.get('surface_link',self.catalog[name].get('surface_link',link)),point_m=np.asarray(r['point']).tolist(),outward_normal=np.asarray(r['normal']).tolist(),support_radius_m=float(r.get('radius_m',self.catalog[name]['support_radius_m'])),source=r.get('source',self.catalog[name].get('source')),geometry_class=r.get('geometry_class',self.catalog[name].get('geometry_class')),contact_model=self.catalog[name]['contact_model']) for name,link,r in zip(self.finger_names,self.contact_links,selected)]
        self.contact_points=np.array([r['point'] for r in selected])
        self.contact_normals=np.array([r['normal'] for r in selected])
        self.description.pads=tuple(PadCalibration(name,link,tuple(point),tuple(normal),tuple(self.catalog[name]['joint_names']),self.catalog[name]['support_radius_m'],self.catalog[name]['contact_model']) for name,link,point,normal in zip(self.finger_names,self.contact_links,self.contact_points,self.contact_normals))

    def pad_hull_distance_bounds(self):
        """Cache rotation-invariant pad distance bounds in actual FK link frames."""
        cache=self.__dict__.setdefault('_pad_hull_distance_cache',{})
        meshes=dict(self.meshes);result=[]
        for link,point in zip(self.contact_links,self.contact_points):
            point=np.asarray(point,float);key=(link,tuple(point))
            if key not in cache:
                bound=None
                try:
                    vertices=np.asarray(meshes[link],float);hull=ConvexHull(vertices)
                    if np.max(hull.equations[:,:3]@point+hull.equations[:,3])<=0:
                        bound=1e-10
                    else:
                        mesh=trimesh.Trimesh(vertices=vertices,faces=hull.simplices,process=False)
                        _,distance,_=trimesh.proximity.closest_point_naive(mesh,point[None])
                        bound=float(distance[0])+1e-10
                    if not np.isfinite(bound):bound=None
                except Exception:
                    # Missing/degenerate static geometry never causes pruning.
                    bound=None
                cache[key]=bound
            result.append(cache[key])
        return result

    def configure_contacts(self,count):
        if count not in (2,3) or len(self.finger_names)!=count:
            raise ValueError('Contact count must match selected two or three declared digits')

    def grasp_posture(self, q, poses=None, measured=False):
        poses=self.fk(q) if poses is None else poses
        forward=poses[self.palm_link][:3,:3]@self.palm_forward_axis
        angle=float(np.arccos(np.clip(-forward[2],-1.,1.)))
        # Measured q gets one control interval at the settled wrist bound.
        # This is a shared control assumption, not a physical calibration.
        allowance=.05/20 if measured else 0.
        return dict(passed=angle<=np.pi/4+allowance+1e-9,forward_world=forward.tolist(),
            angle_from_down_rad=angle,maximum_angle_rad=float(np.pi/4),
            measured_tracking_allowance_rad=allowance,
            source='task: broadly vertical from above; 45deg interpretation; axis from all neutral finger roots and pads; measured allowance: .05rad/s settled wrist bound /20Hz control')

    def decode_upright(self, x):
        q=np.asarray(x,float).copy();yaw,u,v=q[self.base_indices[3:]]
        swing=np.array([u,v,0.])*(np.pi/4)/np.sqrt(1.+u*u+v*v)
        rotation=Rotation.from_rotvec(swing).as_matrix()@Rotation.from_euler('z',yaw).as_matrix()@self.upright_reference
        q[self.base_indices[3:]]=Rotation.from_matrix(rotation).as_euler('ZYX')
        return q

    def encode_upright(self, q):
        x=np.asarray(q,float).copy()
        relative=Rotation.from_euler('ZYX',x[self.base_indices[3:]]).as_matrix()@self.upright_reference.T
        down=np.array([0.,0.,-1.]);forward=relative@down
        theta=float(np.arccos(np.clip(down@forward,-1.,1.)))
        axis=np.cross(down,forward);length=np.linalg.norm(axis)
        axis=axis/length if length>1e-9 else np.array([1.,0.,0.])
        original_swing=Rotation.from_rotvec(axis*theta).as_matrix()
        yaw=Rotation.from_matrix(original_swing.T@relative).as_euler('ZYX')[0]
        theta=min(theta,np.pi/4-.005)
        uv=axis[:2]*theta/np.sqrt((np.pi/4)**2-theta**2)
        x[self.base_indices[3:]]=[yaw,*uv]
        return x

    def upright_bounds(self):
        lower=self.lo+1e-6;upper=self.hi-1e-6
        lower[self.base_indices[3:]]=[-np.pi,-np.inf,-np.inf]
        upper[self.base_indices[3:]]=[np.pi,np.inf,np.inf]
        return lower,upper

    def fk(self,q):
        return self.description.fk(q)

    def tips(self,q):
        planning_progress(self,"contact_FK")
        poses=self.fk(q)
        points=np.array([poses[n][:3,:3]@p+poses[n][:3,3] for n,p in zip(self.contact_links,self.contact_points)])
        normals=np.array([poses[n][:3,:3]@p for n,p in zip(self.contact_links,self.contact_normals)])
        distal=np.array([poses[n][:3,:3]@p for n,p in zip(self.contact_links,self.contact_distals)])
        return points,normals,distal,poses

    def vertices(self,poses):
        return np.concatenate([v@poses[n][:3,:3].T+poses[n][:3,3] for n,v in self.meshes])

def _S3_ESTIMATE(observation):
    info = _R13_ESTIMATE(observation)
    cam = observation['initial_overhead']
    rgb = np.load(cam['rgb_path']).astype(float) / 255
    mask = color_foreground(np.uint8(np.rint(rgb * 255)), initial=True)
    yy, xx = np.indices(mask.shape)
    mask &= (abs(xx - mask.shape[1] / 2) < mask.shape[1] * 0.25) & (abs(yy - mask.shape[0] / 2) < mask.shape[0] * 0.3)
    components, count = label(mask)
    pixels = max([np.argwhere(components == k) for k in range(1, count + 1)], key=len)
    uv = pixels[:, [1, 0]].astype(float) + 0.5
    K = np.asarray(cam['intrinsics'])
    pose = np.asarray(cam['camera_pose_world'])
    rot = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
    rays = np.c_[(uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(uv))] @ rot.T
    xy = (pose[:3] + rays * (-pose[2] / rays[:, 2])[:, None])[:, :2]
    xy = xy[ConvexHull(xy).vertices]
    pix = info['pixel_m'] * 0.5
    xy = np.concatenate([xy + [a, b] for a in [-pix, pix] for b in [-pix, pix]])
    xy = xy[ConvexHull(xy).vertices]
    info['collision_points'] = np.r_[np.c_[xy, np.zeros(len(xy))], np.c_[xy, np.full(len(xy), info['top_z'])]]
    return info

class _S3_VOLUME:

    def __init__(self, robot, calibration, info, resolution=0.0005):
        self.robot, self.calibration, self.info = (robot, calibration, info)
        self.resolution = resolution
        # Link-local visual meshes/BVHs are static for this Robot.
        if not hasattr(robot, '_robot_visibility'):
            robot._robot_visibility = RobotVisibility(robot.urdf_path)
        self.visibility = robot._robot_visibility
        color = np.uint8(np.asarray(info['color']) * 255).reshape(1, 1, 3)
        self.hue = float(cv2.cvtColor(color, cv2.COLOR_RGB2HSV)[0, 0, 0])
        self.lookups, self.rays = ({}, {})
        sizes = {(int(c['width']), int(c['height'])) for c in calibration.values()}
        if len(sizes) != 1 or any(min(size) <= 0 for size in sizes):
            raise ValueError('RGB volume requires one declared positive camera resolution')
        # Keep the native image pixels: the SDF tolerance is one rendered pixel.
        # Downsampling changed its optical angle and inflated the observed hull.
        self.size = sizes.pop()
        for name, c in calibration.items():
            rho = np.linspace(0, np.hypot(c['fisheye_nominal_width'], c['fisheye_nominal_height']), 4096)
            theta = np.polynomial.polynomial.polyval(rho, c['fisheye_polynomial'])
            valid = np.r_[True, np.diff(theta) > 0]
            self.lookups[name] = (theta[valid], rho[valid])
            yy, xx = np.indices((self.size[1], self.size[0]))
            xy = np.c_[(xx.ravel() + 0.5) * c['fisheye_nominal_width'] / self.size[0] - c['fisheye_optical_centre_x'], (yy.ravel() + 0.5) * c['fisheye_nominal_height'] / self.size[1] - c['fisheye_optical_centre_y']]
            radius = np.linalg.norm(xy, axis=1)
            angle = np.polynomial.polynomial.polyval(radius, c['fisheye_polynomial'])
            self.rays[name] = np.c_[np.sin(angle)[:, None] * xy / np.maximum(radius[:, None], 1e-10), -np.cos(angle)]
            self.rays[name][:, 1] *= -1
        radius = max(info['half'][:2]) + 0.008
        self.lower = np.r_[np.asarray(info['center'])[:2] - radius, info['table_z'] + 0.0005]
        self.axes = [np.arange(self.lower[j], self.lower[j] + 2 * radius + resolution / 2, resolution) for j in range(2)]
        self.axes.append(np.arange(self.lower[2], info['table_z'] + 0.045, resolution))
        self.shape = tuple((len(a) for a in self.axes))
        self.grid = np.stack(np.meshgrid(*self.axes, indexing='ij'), -1).reshape(-1, 3)
        self.points = None
        self.boundary = None
        self.reference_points = None
        self.state = None
        self.started = False
        self.last_frames = None

    def project(self, name, world, camera):
        c = self.calibration[name]
        local = (world - camera[:3, 3]) @ camera[:3, :3]
        radius = np.linalg.norm(local[:, :2], axis=1)
        angle = np.arctan2(radius, -local[:, 2])
        rho = np.interp(angle, *self.lookups[name])
        uv = local[:, :2] / np.maximum(radius[:, None], 1e-12) * rho[:, None]
        uv[:, 1] *= -1
        uv += [c['fisheye_optical_centre_x'], c['fisheye_optical_centre_y']]
        uv *= [self.size[0] / c['fisheye_nominal_width'], self.size[1] / c['fisheye_nominal_height']]
        valid = (angle < np.deg2rad(c['fisheye_max_fov'] / 2)) & (uv[:, 0] >= 0) & (uv[:, 0] < self.size[0]) & (uv[:, 1] >= 0) & (uv[:, 1] < self.size[1])
        return (uv - 0.5, np.linalg.norm(local, axis=1), valid)

    def frames(self, obs, include_empty=False):
        obs = s9_exposure(obs)
        poses = self.robot.fk(np.asarray(obs['actual_q']))
        cameras, frames = ({}, {})
        for name, f in obs['fingereye'].items():
            rgb = np.load(f['rgb_path'], allow_pickle=False)
            rgb = cv2.resize(rgb, self.size, interpolation=cv2.INTER_AREA)
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
            d = abs(hsv[:, :, 0].astype(float) - self.hue)
            mask = color_foreground(rgb, self.hue).astype('uint8')
            count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
            if count < 2 or max(stats[1:, 4]) < 5:
                if not include_empty:
                    continue
                # An empty object silhouette can still exclude occupancy on
                # reliable, unoccluded rays. Keep unknown and hand masks below.
                mask = np.zeros_like(mask, dtype=bool)
            else:
                mask = labels == 1 + np.argmax(stats[1:, 4])
            camera = poses[self.calibration[name]['camera_link']]
            cameras[name] = (camera, self.rays[name])
            sdf = distance_transform_edt(~mask) - distance_transform_edt(mask)
            frames[name] = {'rgb': rgb, 'hsv': hsv, 'exposure_step': int(obs['step']), 'mask': mask, 'reliable': color_reliability(rgb), 'sdf': sdf, 'camera': camera}
        depths = self.visibility.depth(poses, cameras)
        for name, frame in frames.items():
            frame['robot_depth'] = depths[name].reshape(self.size[::-1])
        return (poses, frames)

    def carve(self, obs, fuse=False):
        start = time.perf_counter()
        poses, frames = self.frames(obs)
        support = np.zeros(len(self.grid), dtype=int)
        free = np.zeros(len(self.grid), dtype=int)
        for name, frame in frames.items():
            uv, dist, valid = self.project(name, self.grid, frame['camera'])
            sdf = map_coordinates(frame['sdf'], uv[:, ::-1].T, order=1, mode='constant', cval=100.0)
            depth = map_coordinates(frame['robot_depth'], uv[:, ::-1].T, order=0, mode='constant', cval=0.0)
            visible = valid & (dist < depth - 0.0005) & color_projection_known(frame, uv)
            support += visible & (sdf <= S5_RGB_SDF_ALLOWANCE_PX)
            free += visible & (sdf > S5_RGB_SDF_ALLOWANCE_PX)
        top = obs['initial_overhead']
        rgb = np.load(top['rgb_path'], allow_pickle=False)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        delta = abs(hsv[:, :, 0].astype(float) - self.hue)
        mask = color_foreground(rgb, self.hue)
        sdf_top = distance_transform_edt(~mask) - distance_transform_edt(mask)
        pose = np.asarray(top['camera_pose_world'])
        R = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
        local = (self.grid - pose[:3]) @ R
        K = np.asarray(top['intrinsics'])
        uv = local[:, :2] / np.maximum(local[:, 2:3], 1e-09) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]] - 0.5
        overhead = map_coordinates(sdf_top, uv[:, ::-1].T, order=1, mode='constant', cval=100.0) <= 0.5
        keep = (support >= 2) & (free == 0) & overhead
        single_center = self.grid[keep].mean(0) if keep.any() else None
        if fuse:
            if not hasattr(self, 'map_support'):
                self.map_support = np.zeros(len(keep), dtype=bool)
                self.map_free = np.zeros(len(keep), dtype=bool)
                self.map_frames = 0
                self.map_cameras = set()
            self.map_support |= support >= 2
            self.map_free |= free > 0
            self.map_frames += 1
            self.map_cameras.update(frames)
            keep = self.map_support & ~self.map_free & overhead
        photometric_report = None
        if fuse:
            from rgb_surface import retain_frames, fuse_evidence
            retain_frames(self, frames, obs['step'])
            # The first pass supplies the outer volume. The second pass uses
            # the same raw pixels, never a rendered model or asset geometry.
            if keep.sum() >= 25:
                self.points = self.grid[keep]
                refined, photometric_report = fuse_evidence(self, self.points, mode=getattr(self, 'photometric_mode', 'C'))
                if len(refined) >= 25:
                    retained = set(map(tuple, np.round(refined, 9)))
                    ids = np.flatnonzero(keep)
                    keep[ids] = [tuple(np.round(p, 9)) in retained for p in self.grid[ids]]
        volume = keep.reshape(self.shape)
        points = self.grid[keep]
        report = {'method': 'occlusion_aware_rgb_visual_hull', 'step': obs['step'], 'usable_views': len(frames), 'voxel_m': self.resolution, 'occupied_voxels': int(keep.sum()), 'unknown_voxels': int(((support < 2) & (free == 0) & overhead).sum()), 'fused_frames': getattr(self, 'map_frames', 1), 'single_frame_center_world_m': None if single_center is None else single_center.tolist(), 'valid': False, 'compute_s': time.perf_counter() - start}
        if len(points) < 25:
            report['reason'] = 'insufficient_multiview_support'
            return report
        boundary = volume & ~binary_erosion(volume)
        truncated = bool(volume[:, :, -1].any() or volume[0].any() or volume[-1].any() or volume[:, 0].any() or volume[:, -1].any())
        self.points, self.boundary = (points, self.grid[boundary.ravel()])
        self.tree = cKDTree(self.boundary)
        self.center = points.mean(0)
        self.last_frames = frames
        camera_count=len(self.map_cameras) if fuse else len(frames)
        report.update(valid=bool(not truncated and camera_count>=3 and frames), accumulated_camera_count=camera_count,
            fusion_assumption='static object before closure; per-exposure measured q; clear history at closure' if fuse else None,
            truncated=truncated, center_world_m=self.center.tolist(), bounds_world_m=[points.min(0).tolist(), points.max(0).tolist()], volume_mm3=float(len(points) * (1000 * self.resolution) ** 3), compute_s=time.perf_counter() - start)
        if photometric_report is not None:
            report['photometric_surface'] = photometric_report
        self.last_report = report
        return report

    def reset_fusion(self):
        """A closure can move the object; previous world-frame votes expire."""
        for name in ('map_support','map_free','map_frames','map_cameras','photometric_frames','photometric_count','photometric_points','photometric_evidence'):
            self.__dict__.pop(name,None)

    def support(self, q):
        """Closest full component3 surface to RGB boundary, never contact truth."""
        poses = self.robot.fk(q)
        answers = []
        for patch in self.robot.selected_patches:
            name = patch['surface_link']
            mesh = self.robot.surfaces[name]
            if not hasattr(self, 'surface_samples'):
                self.surface_samples = {}
            if name not in self.surface_samples:
                import trimesh
                tri = np.asarray(mesh.triangles)
                pts = np.concatenate([tri[:, 0] * a + tri[:, 1] * b + tri[:, 2] * (1 - a - b) for a, b in ((0, 0), (1, 0), (0, 1), (0.5, 0.5), (0.5, 0), (0, 0.5), (1 / 3, 1 / 3))])
                self.surface_samples[name] = np.unique(np.round(pts, 7), axis=0)
            local = self.surface_samples[name]
            pose = poses[name]
            world = local @ pose[:3, :3].T + pose[:3, 3]
            distances, ids = self.tree.query(world)
            minimum = float(distances.min())
            near = distances <= minimum + 0.0003
            weights = np.exp(-(distances[near] - minimum) / 0.00015)
            p = np.average(world[near], axis=0, weights=weights)
            target = np.average(self.boundary[ids[near]], axis=0, weights=weights)
            answers.append({'digit': digit, 'shell_point_world_m': p.tolist(), 'volume_point_world_m': target.tolist(), 'gap_m': minimum, 'shell_point_local_m': (pose[:3, :3].T @ (p - pose[:3, 3])).tolist(), 'near_samples': int(near.sum())})
        return answers

    def begin_lift(self):
        self.started = True
        self.reference_points = None

    def update(self, obs):
        """Track a frozen coarse point volume by multiview contour registration.

        Both directions of image distance prevent shrink-to-interior solutions.
        Robot-occluded model points are unknown, not background violations.
        """
        started = time.perf_counter()
        poses, frames = self.frames(obs)
        palm = poses[self.robot.palm_link]
        result = {'valid': False, 'views': {n: {'visible': True, 'pixels': int(f['mask'].sum())} for n, f in frames.items()}, 'usable_views': len(frames), 'method': 'rgb_point_volume_registration', 'relative_center_m': None, 'translation_uncertainty_m': None, 'orientation_palm_rotvec': None}
        if self.points is None or len(frames) < 3:
            return result
        if self.reference_points is None:
            points = self.points[::max(1, len(self.points) // 2200)]
            self.reference_points = points - self.center
            self.state = np.r_[palm[:3, :3].T @ (self.center - palm[:3, 3]), Rotation.from_matrix(palm[:3, :3].T).as_rotvec()]
        base = self.state.copy()
        masks = {}
        for name, f in frames.items():
            pixels = np.argwhere(f['mask'])[:, ::-1].astype(float)
            masks[name] = pixels[::max(1, len(pixels) // 80)][:80]

        def residual(x):
            pp = self.reference_points @ Rotation.from_rotvec(x[3:]).as_matrix().T + x[:3]
            world = pp @ palm[:3, :3].T + palm[:3, 3]
            residuals = []
            for name, f in frames.items():
                uv, dist, valid = self.project(name, world, f['camera'])
                depth = map_coordinates(f['robot_depth'], uv[:, ::-1].T, order=0, mode='constant', cval=0.0)
                visible = valid & (dist <= depth + 0.0005)
                sdf = map_coordinates(f['sdf'], uv[:, ::-1].T, order=1, mode='constant', cval=15.0)
                residuals.append(np.where(visible, np.maximum(0, sdf), 0) / np.sqrt(len(uv)))
                if visible.sum() >= 3:
                    distances, _ = cKDTree(uv[visible]).query(masks[name])
                    residuals.append(distances / np.sqrt(len(distances)))
                else:
                    residuals.append(np.full(len(masks[name]), 15.0 / np.sqrt(len(masks[name]))))
            return np.concatenate(residuals)
        lo = base - [0.012, 0.012, 0.012, 0.4, 0.4, 0.4]
        hi = base + [0.012, 0.012, 0.012, 0.4, 0.4, 0.4]
        fit = least_squares(residual, base, bounds=(lo, hi), diff_step=0.001, x_scale=[0.01, 0.01, 0.01, 0.2, 0.2, 0.2], max_nfev=18, loss='soft_l1', f_scale=0.3)
        error = float(np.linalg.norm(residual(fit.x)) / np.sqrt(len(frames)))
        self.state = fit.x
        translation_jac = fit.jac[:, :3]
        rotation_jac = fit.jac[:, 3:]
        marginal = translation_jac - rotation_jac @ np.linalg.lstsq(rotation_jac, translation_jac, rcond=1e-08)[0]
        eigen = np.linalg.eigvalsh(marginal.T @ marginal)
        uncertainty = 1.0 / np.sqrt(max(eigen[0], 1e-12))
        result.update(valid=bool(error < 3.0 and uncertainty < 0.006), relative_center_m=fit.x[:3].tolist(), orientation_palm_rotvec=fit.x[3:].tolist(), translation_uncertainty_m=float(uncertainty), image_distance_px=error, minimum_information=float(eigen[0]), compute_s=time.perf_counter() - started)
        return result

def initial_hue(rgb):
    hsv = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2HSV)
    h, w = hsv.shape[:2]
    mask = color_foreground(rgb)
    yy, xx = np.indices((h, w))
    mask &= (abs(xx - w / 2) < w * 0.25) & (abs(yy - h / 2) < h * 0.3)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if n < 2:
        raise ValueError('No initial color foreground')
    k = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return float(np.median(hsv[:, :, 0][labels == k]))

def _s3_steps(delta, minimum=120, translation=0.06, joint=0.8):
    delta = np.abs(np.asarray(delta))
    seconds = 1.875 * max(float(delta[:3].max()) / translation, float(delta[3:].max()) / joint)
    return int(max(minimum, np.ceil(seconds * 120 / 24) * 24))

def stable_joint_response(actual_qvel, hand, threshold_rad_s=0.06):
    """V6 settling predicate parameterized by semantic finger groups, not slices."""
    indices = sorted({i for group in hand.finger_joint_indices.values() for i in group})
    if not indices:
        raise ValueError('No calibrated active finger group')
    velocity = np.asarray(actual_qvel, dtype=float)
    if velocity.shape != (len(hand.joint_names),):
        raise ValueError('Joint velocity does not match hand descriptor')
    maximum = float(np.max(np.abs(velocity[indices])))
    return (maximum < threshold_rad_s, maximum)

def smooth_segment(start, end, steps, phase):
    assert steps % 6 == 0
    return [[(start + (end - start) * (10 * t ** 3 - 15 * t ** 4 + 6 * t ** 5)).tolist(), 6, phase] for t in np.arange(1, steps // 6 + 1) / (steps // 6)]


def grasp_seed(robot, prior, targets, inward, fraction=None, normal_weight=12.0):
    """Vertical-palm planar Procrustes seed using the same IK contact weights."""
    q=np.asarray(prior,float).copy();q[robot.base_indices]=0.
    if fraction is not None:
        ids=robot.active_finger_indices
        q[ids]=robot.lo[ids]+fraction*(robot.hi[ids]-robot.lo[ids])
    p,n,_,_=robot.tips(q)
    reference=robot.upright_reference;source=n@reference.T;destination=np.asarray(inward)
    # Translation is optimized independently; centered positions and normals
    # contribute their squared residual weights to the same planar rotation.
    source_p=(p-p.mean(0))@reference.T
    destination_p=np.asarray(targets)-np.mean(targets,axis=0)
    cosine=(1500.**2*np.sum(source_p[:,:2]*destination_p[:,:2])+
        normal_weight**2*np.sum(source[:,:2]*destination[:,:2]))
    sine=(1500.**2*np.sum(source_p[:,0]*destination_p[:,1]-source_p[:,1]*destination_p[:,0])+
        normal_weight**2*np.sum(source[:,0]*destination[:,1]-source[:,1]*destination[:,0]))
    rotation=Rotation.from_euler('z',np.arctan2(sine,cosine)).as_matrix()@reference
    q[robot.base_indices[3:]]=Rotation.from_matrix(rotation).as_euler('ZYX')
    q[robot.base_indices[:3]]=np.mean(targets,axis=0)-rotation@p.mean(0)
    return np.clip(q,robot.lo+2e-6,robot.hi-2e-6)


def surface_ik_seeds(robot, prior, targets, inward, normal_weight=12.0):
    """Keep measured articulation, then rank starts by contact and table cost.

    The same position/normal weights choose starts for two or three contacts.
    Match the surface solver's worst full-mesh table-clearance residual, so
    clear mesh vertices cannot dilute a buried remote link. This is a seed cost;
    the unchanged surface solver and complete collision/path checks still bind.
    """
    if getattr(robot,'ik_seed_hints',None):
        hints=robot.ik_seed_hints
        return hints,dict(source='whole-hand FK/table/coarse body ranking; exact meshes remain endpoint/path gates',selected=[dict(source='FK proposal',rank=i)for i in range(len(hints))])
    from scipy.stats import qmc
    prior=np.asarray(prior,float);targets=np.asarray(targets,float);inward=np.asarray(inward,float)
    # Canonical names keep deterministic Sobol coordinates attached to the
    # same joints when the runner declares another command-vector order.
    active=sorted(robot.active_finger_indices,key=lambda i:robot.names[i])
    spans=robot.hi[active]-robot.lo[active]
    if not np.all(np.isfinite(spans)) or np.any(spans<=0):
        raise ValueError('Surface seed search requires finite positive active joint ranges')
    def candidate(q,source,fraction=None,sobol_index=None):
        q=grasp_seed(robot,q,targets,inward,fraction,normal_weight)
        p,n,_,poses=robot.tips(q)
        # Same contact-count-normalized position/normal objective as the solver.
        score=float((np.sum((p-targets)**2)*1500.**2+
            np.sum((n-inward)**2)*normal_weight**2)/len(inward))
        checker=getattr(robot,'ik_checker',None)
        table_cost=0.;table_clearance=None
        if checker is not None:
            vertices=robot.vertices(poses)
            clearance=vertices[:,2]-checker.table_z
            residual=np.atleast_1d(min(float(clearance.min()-.001),0.)*5000)
            # scipy least_squares reports half the squared residual norm.
            # Position/normal score above already includes this same factor.
            table_cost=float(.5*np.sum(residual**2))
            table_clearance=float(clearance.min())
        detail=dict(source=source,initial_position_normal_cost=score,
            initial_table_cost=table_cost,initial_contact_table_cost=score+table_cost,
            initial_table_clearance_m=table_clearance,
            active_joint_names=[robot.names[i] for i in active],
            active_limit_fractions=((q[active]-robot.lo[active])/spans).tolist())
        if fraction is not None:detail['uniform_fraction']=fraction
        if sobol_index is not None:detail['sobol_index']=sobol_index
        return dict(q=q,detail=detail)
    measured=candidate(prior,'measured_articulation_with_joint_position_normal_yaw')
    pool=[candidate(prior,'original_uniform_fraction',fraction=f)for f in (.4,.7)]
    for index,fractions in enumerate(qmc.Sobol(len(active),scramble=False).random_base2(7)):
        q=prior.copy();q[active]=robot.lo[active]+fractions*spans
        pool.append(candidate(q,'independent_limit_sobol128',sobol_index=index))
    pool.sort(key=lambda row:row['detail']['initial_contact_table_cost'])
    chosen=[measured]
    for row in pool:
        if any(np.allclose(row['q'],old['q'],rtol=0.,atol=1e-10)for old in chosen):
            continue
        chosen.append(row)
        if len(chosen)==3:break
    audit=dict(pool_count_including_measured=1+len(pool),
        original_uniform_candidates=[row['detail'] for row in pool if row['detail']['source']=='original_uniform_fraction'],
        selected_count=len(chosen),maximum_optimizer_seed_count=3,
        selected=[row['detail'] for row in chosen],
        scope='same contact and worst full-mesh soft table cost as surface solver; independent of mesh density/link count; no seed rejected; measured first; original collision, support and full-path checks unchanged')
    return [row['q']for row in chosen],audit


class PadSurfaceError(ValueError):
    """Static patch has no stated source surface; continue other regions."""

@dataclass(frozen=True)
class EngagementSurface:
    link: str
    role: str
    points: np.ndarray


def voxel_surface_representatives(points, spacing_m=.001, origin=None):
    """One original source sample nearest each occupied local voxel center."""
    points=np.asarray(points,float).reshape(-1,3)
    if not len(points):return points.copy()
    if not np.isfinite(spacing_m)or spacing_m<=0:raise ValueError('positive sample spacing required')
    origin=points.min(0)if origin is None else np.asarray(origin,float)
    keys=np.floor((points-origin)/spacing_m).astype(np.int64)
    error=np.sum((points-(origin+(keys+.5)*spacing_m))**2,axis=1)
    order=np.lexsort((error,keys[:,2],keys[:,1],keys[:,0]))
    keep=np.r_[True,np.any(keys[order][1:]!=keys[order][:-1],axis=1)]
    return points[order[keep]].copy()


def worst_normalized_lead(records):
    """No sum over fingers or mesh vertices, no dilution by an easy contact."""
    values=[r['normalized_lead']for r in records]
    return None if not values or any(v is None for v in values)else float(max(values))


def convex_support_lead(surfaces, patch_points_local, patch, poses,
                        hull_equations, supported_radius_m=None):
    """Continuous piecewise-linear phi over fixed real source samples.

    phi is max unit RGB plane signed distance. It has the convex interior's
    correct zero level but is not exact Euclidean outside distance, first-touch
    time, pressure support or finite-pad bearing. No finite-prism point masking.
    """
    eq=np.asarray(hull_equations,float)
    lengths=np.linalg.norm(eq[:,:3],axis=1)
    if np.any(lengths<=0):raise ValueError('RGB hull planes require valid normals')
    eq=eq/lengths[:,None]
    radius=float(patch['support_radius_m']if supported_radius_m is None else supported_radius_m)
    if radius<=0:raise ValueError('positive described supported radius required')
    def values(local,link):
        local=np.asarray(local,float).reshape(-1,3);T=np.asarray(poses[link]);world=local@T[:3,:3].T+T[:3,3]
        planes=world@eq[:,:3].T+eq[:,3]
        return local,world,planes.max(axis=1),planes.argmax(axis=1)
    local,world,pv,pi=values(patch_points_local,patch['link'])
    result=dict(status='available',patch_sample_count=len(pv),supported_radius_m=radius,metric='max unit signed RGB hull plane distance; continuous fixed sample surrogate')
    if not len(pv):
        result.update(status='no_static_source_patch_samples',pad_gap_m=None,body_gap_m=None,lead_m=None,normalized_lead=None,witness=None)
        return result
    k=int(np.argmin(pv));body=dict(gap=float(pv[k]),local=local[k],world=world[k],plane=int(pi[k]),link=patch['link'],role='declared_patch')
    for surface in surfaces:
        sl,sw,sv,si=values(surface.points,surface.link)
        if len(sv):
            k=int(np.argmin(sv))
            if float(sv[k])<body['gap']:
                body=dict(gap=float(sv[k]),local=sl[k],world=sw[k],plane=int(si[k]),link=surface.link,role=surface.role)
    gap=float(np.min(pv));lead=max(0.,gap-body['gap']);k=int(np.argmin(pv))
    result.update(pad_gap_m=gap,pad_gap_range_m=[float(pv.min()),float(pv.max())],body_gap_m=body['gap'],lead_m=lead,normalized_lead=lead/radius,witness=dict(link=body['link'],role=body['role'],local_m=body['local'].tolist(),world_m=body['world'].tolist(),active_RGB_plane=body['plane']),patch_first_world_m=world[k].tolist(),patch_active_RGB_plane=int(pi[k]))
    return result


def seven_barycentric_source_samples(triangles):
    """Same seven on-triangle sites as existing S3Volume.support."""
    tri=np.asarray(triangles,float).reshape(-1,3,3)
    if not len(tri):return np.empty((0,3))
    return np.concatenate([tri[:,0]*a+tri[:,1]*b+tri[:,2]*(1-a-b)
        for a,b in ((0,0),(1,0),(0,1),(.5,.5),(.5,0),(0,.5),(1/3,1/3))])


def prepare_own_terminal_surfaces(robot, spacing_m=.001):
    """Cache real body samples and source-ray samples inside the static patch.

    The declared patch stays in contact-link coordinates. Its surface_link may
    be that link or a fixed descendant. Neutral FK supplies the static relative
    transform; source-ray hits are transformed back into contact-link frame.
    Partial source coverage is recorded and retained, without a new coverage
    gate. No source hits is unavailable static geometry, never a zero-cost
    certificate. Source meshes are already loaded; no asset is changed.
    """
    cache=robot.__dict__.setdefault('_pad_engagement_source_cache',{})
    samples=cache.setdefault('samples',{});patches=cache.setdefault('patches',{})
    coverage=cache.setdefault('coverage',{})
    children={}
    for parent,child,origin,axis,kind,index in robot.description.joints:
        if kind=='fixed':children.setdefault(parent,[]).append(child)
    neutral=cache.get('neutral_fk')
    if neutral is None:
        neutral=robot.description.fk(np.clip(np.zeros(len(robot.description.joint_names)),
            robot.description.lower,robot.description.upper))
        cache['neutral_fk']=neutral
    camera_links=set()
    for row in getattr(robot.description,'cameras',{}).values():
        if isinstance(row,dict):
            for field in ('camera_link','mechanical_camera_link'):
                if row.get(field):camera_links.add(row[field])
    camera_links.update(getattr(robot.description,'camera_mount_candidates',()))
    result=[]
    for patch in robot.selected_patches:
        terminal=patch['link'];surface_link=patch.get('surface_link',terminal)
        links=[];queue=[terminal]
        while queue:
            link=queue.pop(0)
            if link in links:continue
            links.append(link);queue.extend(children.get(link,()))
        if surface_link not in links:
            raise PadSurfaceError('Pad surface_link must be the contact link or its fixed descendant: '+terminal+' -> '+surface_link)
        if surface_link not in robot.surfaces:
            raise PadSurfaceError('Pad surface_link has no original collision mesh: '+surface_link)
        pk=(terminal,surface_link,tuple(patch['point_m']),tuple(patch['outward_normal']),float(patch['support_radius_m']))
        if pk not in patches:
            point=np.asarray(patch['point_m'],float)
            normal=np.asarray(patch['outward_normal'],float);normal=normal/np.linalg.norm(normal)
            radius=float(patch['support_radius_m'])
            if not np.isfinite(radius)or radius<=0:
                raise PadSurfaceError('Pad source rays require a finite positive declared radius')
            axis=np.eye(3)[np.argmin(abs(normal))];u=np.cross(normal,axis);u/=np.linalg.norm(u);v=np.cross(normal,u)
            angles=np.arange(12)*np.pi/6
            disc=np.vstack([point,point+radius*(np.cos(angles)[:,None]*u+np.sin(angles)[:,None]*v)])
            relative=np.linalg.inv(neutral[terminal])@neutral[surface_link]
            rotation=relative[:3,:3];translation=relative[:3,3]
            source=robot.surfaces[surface_link]
            vertices=np.asarray(source.vertices)@rotation.T+translation
            # Begin beyond the source component. The closest hit to the
            # declared disc site realizes this patch; a remote front shell
            # remains a competing body surface rather than becoming the pad.
            reach=float(np.max(np.abs((vertices-point)@normal)))+2*radius+1e-6
            origins_contact=disc+normal*reach
            origins=(origins_contact-translation)@rotation
            directions=np.tile((-normal)@rotation,(13,1))
            positions,ray_ids,_=source.ray.intersects_location(origins,directions,multiple_hits=True)
            points=[];missing=[]
            for ray in range(13):
                ids=np.flatnonzero(ray_ids==ray)
                if not len(ids):missing.append(ray);continue
                site=(disc[ray]-translation)@rotation
                choice=ids[np.argmin(np.linalg.norm(positions[ids]-site,axis=1))]
                points.append(positions[choice]@rotation.T+translation)
            if not points:
                raise PadSurfaceError('Declared pad has no original source-mesh ray coverage: '+terminal+' / '+surface_link)
            patches[pk]=np.asarray(points,float)
            delta=patches[pk]-point
            coverage[pk]=dict(ray_count=13,source_hit_count=len(points),missing_ray_indices=missing,
                declared_plane_offset_range_m=[float((delta@normal).min()),float((delta@normal).max())],
                source_link=surface_link,scope='source realization of the unchanged declared patch; partial coverage is not a rejection or material calibration')
        patch_samples=patches[pk]
        owned=[]
        for link in links:
            if link not in robot.surfaces:continue
            key=(link,float(spacing_m))
            if key not in samples:
                raw=seven_barycentric_source_samples(robot.surfaces[link].triangles)
                origin=raw.min(0)if len(raw)else np.zeros(3)
                samples[key]=voxel_surface_representatives(raw,spacing_m,origin)
            reduced=samples[key]
            if link==terminal:
                # Keep every ray hit; do not voxel-reduce the thirteen-patch
                # footprint or silently lose explicit calibrated surfaces.
                reduced=np.concatenate([reduced,patch_samples])
            role='terminal_body'if link==terminal else ('camera_component'if link in camera_links else 'fixed_body_component')
            owned.append(EngagementSurface(link,role,reduced))
        if terminal not in robot.surfaces:
            owned.insert(0,EngagementSurface(terminal,'declared_patch_source_only',patch_samples.copy()))
        result.append((owned,patch_samples,dict(patch,source_sampling=coverage[pk])))
    return result


def prepared_engagement(prepared,poses,hull_equations,supported_radii=None):
    rows=[]
    for index,(surfaces,points,patch)in enumerate(prepared):
        radius=None if supported_radii is None else supported_radii[index]
        rows.append(convex_support_lead(surfaces,points,patch,poses,hull_equations,radius))
        rows[-1]['source_sampling']=patch.get('source_sampling')
    return dict(per_contact=rows,worst_normalized_lead=worst_normalized_lead(rows),scope='soft geometry guide; fixed source samples/full current public RGB hull; not contact or force certificate')


def apply_contact_geometry(robot, meta):
    """Bind the optimized source-face centers to every later FK and command."""
    local=meta.get('hand_contact_points_local_m')
    if local is None:return
    fingers=meta.get('contact_fingers',meta.get('fingers'))
    regions=meta.get('hand_contact_regions')
    if fingers is None or regions is None:raise ValueError('Contact centers require named fingers and static region IDs')
    robot.select_pair(fingers,regions)
    local=np.asarray(local,float)
    cells=meta['hand_contact_cells_local_m']
    if local.shape!=robot.contact_points.shape or len(cells)!=len(local) or not np.isfinite(local).all():
        raise ValueError('Contact-center shape must match selected digits')
    for point,cell in zip(local,cells):
        cell=np.asarray(cell,float)
        if len(cell)==1:
            valid=np.linalg.norm(point-cell[0])<=1e-8
        else:
            center=cell.mean(0);_,_,basis=np.linalg.svd(cell-center,full_matrices=False)
            xy=(cell-center)@basis[:2].T;hull=ConvexHull(xy)
            valid=(abs((point-center)@basis[2])<=1e-8 and
                np.max(hull.equations[:,:2]@((point-center)@basis[:2].T)+hull.equations[:,2])<=1e-8)
        if not valid:raise ValueError('Optimized contact center left its static source-face cell')
    robot.contact_points=local.copy()
    robot.selected_patches=[dict(patch,point_m=point.tolist(),
        contact_center_source='shared optimization inside unchanged-radius original source-face cell')
        for patch,point in zip(robot.selected_patches,local)]
    robot.description.pads=tuple(PadCalibration(name,link,tuple(point),tuple(normal),
        tuple(robot.catalog[name]['joint_names']),patch['support_radius_m'],patch['contact_model'])
        for name,link,point,normal,patch in zip(robot.finger_names,robot.contact_links,
            local,robot.contact_normals,robot.selected_patches))


def ranked_hand_cells(domain, original):
    """Try the cell containing the static frame first, then nearest other cells."""
    cells=[np.asarray(cell,float) for cell in domain.get('cells_local_m',[])]
    if not cells:return [np.asarray(original,float)[None,:]]
    def rank(cell):
        center=cell.mean(0);_,_,basis=np.linalg.svd(cell-center,full_matrices=False)
        xy=(cell-center)@basis[:2].T;point=(original-center)@basis[:2].T
        hull=ConvexHull(xy);inside=np.max(hull.equations[:,:2]@point+hull.equations[:,2])<=1e-10
        vertices=xy[hull.vertices]
        distances=[]
        for a,b in zip(vertices,np.roll(vertices,-1,axis=0)):
            closest=a+np.clip(np.dot(point-a,b-a)/np.dot(b-a,b-a),0.,1.)*(b-a)
            distances.append(np.linalg.norm(point-closest))
        return (not inside,0. if inside else min(distances),-hull.volume)
    return sorted(cells,key=rank)


def solve_surface_ik(robot, prior, targets, inward, info, normal_weight=12.0):
    """Joint/contact optimization on finite RGB facets, including independent heights.

    Each pad's object point is a convex combination of the vertices of its
    selected observed-envelope facet. It remains on that finite facet for all
    iterates; no object mesh/pose/contact force is available here.
    """
    import copy
    try:from contact_regions import planar_contact_cells
    except ImportError:from contact_regions import planar_contact_cells
    prior=np.asarray(prior,float);inward=np.asarray(inward,float)
    cloud=np.asarray(info['collision_points']);hull=ConvexHull(cloud)
    vertices=[];facets=[];inradii=[];supported_radii=[];weights=[];support_halfspaces=[]
    for target,normal,patch in zip(targets,-inward,robot.selected_patches):
        from observed_surface import local_facet
        local=local_facet(info,target,normal)
        plane=hull.equations[np.argmax(hull.equations[:,:3]@normal)] if local is None else np.r_[local[1],-local[1]@local[0][0]]
        on=cloud[abs(cloud@plane[:3]+plane[3])<2e-7] if local is None else local[0]
        on=np.unique(np.round(on,10),axis=0)
        if len(on)<3:raise ValueError('RGB facet has fewer than three surface vertices')
        center=on.mean(0);_,_,basis=np.linalg.svd(on-center,full_matrices=False)
        on=on[ConvexHull((on-center)@basis[:2].T).vertices]
        facets.append(on)
        on,inradius,radius=finite_support_region(on,patch['support_radius_m'])
        vertices.append(on);inradii.append(inradius);supported_radii.append(radius)
        # Original facet edge planes, inset by the actual finite support radius.
        # Tangential planes ignore normal standoff; their values are metres.
        edge_planes=ConvexHull((facets[-1]-center)@basis[:2].T).equations
        edge_normals=edge_planes[:,:2]@basis[:2]
        support_halfspaces.append((edge_normals,edge_planes[:,2]-edge_normals@center+radius))
        # Keep the finite patch inside the facet, including at solver limits.
        distance=np.sum((on-(np.asarray(target)-normal*.0003))**2,axis=1)
        weights.extend((-distance/max(float(np.ptp(on,axis=0)@np.ptp(on,axis=0)),1e-8)*3).tolist())
    split=np.cumsum([0]+[len(v) for v in vertices]);dof=len(prior)
    engagement_samples=prepare_own_terminal_surfaces(robot)
    original_local=robot.contact_points.copy()
    hand_domains=[planar_contact_cells(robot,patch) for patch in robot.selected_patches]
    qlo,qhi=robot.upright_bounds()
    def points(x):
        output=[]
        for i,face in enumerate(vertices):
            logits=x[dof+split[i]:dof+split[i+1]];w=np.exp(logits-logits.max());w/=w.sum()
            output.append(w@face-inward[i]*.0003)
        return np.asarray(output)
    def actual_support_margins(p):
        # One worst-edge margin per contact avoids dependence on polygon edges.
        return np.asarray([-np.max(normals@point+offset)
            for point,(normals,offset) in zip(p,support_halfspaces)])
    attempts=[];solutions=[];best=None;started=time.perf_counter()
    seeds,seed_search=surface_ik_seeds(robot,prior,targets,inward,normal_weight)
    for number,seed in enumerate(seeds):
        # Each finger independently chooses the safe source cell nearest its
        # target in this actual FK seed. Preserve holes/disconnected source areas.
        seed_poses=robot.fk(seed)
        local_queries=[seed_poses[link][:3,:3].T@(target-seed_poses[link][:3,3])
            for link,target in zip(robot.contact_links,targets)]
        hand_cells=[ranked_hand_cells(domain,query)[0] if domain['cells_local_m'] else original[None,:]
            for domain,query,original in zip(hand_domains,local_queries,original_local)]
        hand_split=np.cumsum([0]+[0 if len(cell)==1 else len(cell) for cell in hand_cells])
        hand_weights=[]
        for cell,query in zip(hand_cells,local_queries):
            if len(cell)>1:
                distance=np.sum((cell-query)**2,axis=1)
                hand_weights.extend((-distance/max(float(np.ptp(cell,axis=0)@np.ptp(cell,axis=0)),1e-8)*3).tolist())
        total_weights=len(weights)+len(hand_weights)
        lower=np.r_[qlo,np.full(total_weights,-12.)]
        upper=np.r_[qhi,np.full(total_weights,12.)]
        def hand_points(x):
            output=[];start=dof+len(weights)
            for i,cell in enumerate(hand_cells):
                if len(cell)==1:output.append(cell[0]);continue
                logits=x[start+hand_split[i]:start+hand_split[i+1]]
                w=np.exp(logits-logits.max());w/=w.sum();output.append(w@cell)
            return np.asarray(output)
        def kinematics(x):
            q=robot.decode_upright(x[:dof]);_,n,_,poses=robot.tips(q)
            p=np.array([poses[link][:3,:3]@local+poses[link][:3,3]
                for link,local in zip(robot.contact_links,hand_points(x))])
            return q,p,n,poses
        def engagement_at(x,poses):
            delta=hand_points(x)-original_local
            moved=[(surfaces,samples+change,dict(patch,point_m=point.tolist()))
                for (surfaces,samples,patch),change,point in zip(engagement_samples,delta,hand_points(x))]
            return prepared_engagement(moved,poses,hull.equations,supported_radii)
        x0=np.clip(np.r_[robot.encode_upright(seed),weights,hand_weights],lower+1e-7,upper-1e-7)
        def residual(x,collision=False,normal_priority=False):
            q,p,n,poses=kinematics(x);verts=robot.vertices(poses)
            rotation=Rotation.from_euler('ZYX',q[3:6]).as_matrix()@Rotation.from_euler('ZYX',seed[3:6]).as_matrix().T
            clearance=(robot.ik_checker.optimization_clearance(poses)*3000 if collision else
                np.atleast_1d(min(float(verts[:,2].min()-robot.ik_checker.table_z-.001),0.)*5000))
            engagement=engagement_at(x,poses)
            delta=p-points(x)
            if normal_priority:
                # Within 0.6mm of the optimized finite-face point, spend effort on alignment.
                length=np.linalg.norm(delta,axis=1)
                delta=delta*np.maximum(0.,1-.0006/np.maximum(length,1e-12))[:,None]
            return np.r_[delta.ravel()*(12000 if normal_priority else 1500)*np.sqrt(2/len(inward)),
                (n-inward).ravel()*normal_weight*np.sqrt(2/len(inward)),
                np.maximum(-actual_support_margins(p),0.)/np.maximum(supported_radii,1e-12)*normal_weight*np.sqrt(2/len(inward)),clearance,
                Rotation.from_matrix(rotation).as_rotvec()*.25,
                (q[robot.all_finger_indices]-seed[robot.all_finger_indices])*.08*np.sqrt(6/len(robot.all_finger_indices)),
                (x[dof:]-x0[dof:])*.0001,
                engagement['worst_normalized_lead']*normal_weight]
        fit=least_squares(residual,x0,bounds=(lower,upper),x_scale=np.r_[[.01]*3,[.3]*(dof-3),np.ones(total_weights)],
            max_nfev=90,ftol=1e-7,xtol=1e-7,gtol=1e-7)
        q,p,n,poses=kinematics(fit.x);goals=points(fit.x)
        errors=np.linalg.norm(p-goals,axis=1);angles=np.arccos(np.clip(np.sum(n*inward,axis=1),-1,1))
        geometry_cost=float(fit.cost);geometry_nfev=int(fit.nfev);refined=False
        geometry_optimality=None if fit.get('optimality') is None else float(fit.optimality);geometry_status=int(fit.status)
        if hasattr(robot,'planning_note'):robot.planning_note('cross_ik_geometry',dict(fingers=list(robot.finger_names),regions=list(robot.contact_region_indices),seed=number,error_m=float(errors.max()),normal_error_rad=angles.tolist(),wall_s=time.perf_counter()-started))
        clearance=robot.ik_checker.check(q)
        if errors.max()<.002 and angles.max()<.7 and not clearance['passed']:
            fit=least_squares(lambda x:residual(x,True),fit.x,bounds=(lower,upper),
                x_scale=np.r_[[.01]*3,[.3]*(dof-3),np.ones(total_weights)],diff_step=1e-4,max_nfev=45,
                ftol=1e-7,xtol=1e-7,gtol=1e-7)
            q,p,n,poses=kinematics(fit.x);goals=points(fit.x)
            errors=np.linalg.norm(p-goals,axis=1);angles=np.arccos(np.clip(np.sum(n*inward,axis=1),-1,1));refined=True
            clearance=robot.ik_checker.check(q)
        polish_kept=False
        # Feasibility is established first. Preserve that feasible solution if a
        # bounded normal-first refinement encounters a collision or loses support.
        support_before=actual_support_margins(p)
        if (errors.max()<.0008 and angles.max()<.5 and clearance['passed']
                and np.min(support_before)>=-1e-7):
            aligned=least_squares(lambda x:residual(x,True,True),fit.x,bounds=(lower,upper),
                x_scale=np.r_[[.01]*3,[.3]*(dof-3),np.ones(total_weights)],max_nfev=18,
                ftol=1e-6,xtol=1e-6,gtol=1e-6)
            aq,ap,an,aposes=kinematics(aligned.x)
            ae=np.linalg.norm(ap-points(aligned.x),axis=1)
            aa=np.arccos(np.clip(np.sum(an*inward,axis=1),-1,1))
            am=actual_support_margins(ap)
            ac=robot.ik_checker.check(aq)
            if (ae.max()<.0008 and aa.max()<.5 and ac['passed']
                    and np.min(am)>=-1e-7 and robot.grasp_posture(aq,aposes)['passed']
                    and float(robot.vertices(aposes)[:,2].min()-robot.ik_checker.table_z)>=.00065
                    and (aa.max(),-am.min(),ae.max())<(angles.max(),-support_before.min(),errors.max())):
                fit=aligned;q,p,n,poses=aq,ap,an,aposes;goals=points(fit.x)
                errors,angles,clearance=ae,aa,ac;polish_kept=True
        table=float(robot.vertices(poses)[:,2].min()-robot.ik_checker.table_z)
        contact=bool(errors.max()<.0008 and angles.max()<.5 and table>=.00065)
        feasible=bool(contact and clearance['passed'] and robot.grasp_posture(q,poses)['passed'] and np.all(q>=robot.lo) and np.all(q<=robot.hi))
        engagement=engagement_at(fit.x,poses)
        engagement.update(weight=normal_weight,squared_residual=float((normal_weight*engagement['worst_normalized_lead'])**2),
            source_spacing_m=.001,patch_sampling='original source ray hits translated on certified source plane for dynamic centers; unchanged rays for fixed centers; final center reraycast separately',
            body_sampling='seven barycentric source-triangle sites, original representatives of 1mm local voxels',
            normalization='one worst normalized lead across selected contacts; no sum over fingers or mesh points',
            scope='selected terminal and fixed descendants only; soft RGB geometry surrogate, not physical contact or gate')
        meta=dict(hand_contact_points_local_m=hand_points(fit.x).tolist(),
            hand_contact_regions=list(robot.contact_region_indices),
            hand_contact_cells_local_m=[cell.tolist() for cell in hand_cells],
            hand_contact_domain_status=[domain['status'] for domain in hand_domains],
            hand_contact_normals_local=robot.contact_normals.tolist(),
            hand_contact_radius_m=[patch['support_radius_m'] for patch in robot.selected_patches],
            hand_contact_source_links=[patch['surface_link'] for patch in robot.selected_patches],
            hand_contact_cell_choice=[next((i for i,cell in enumerate(domain['cells_local_m']) if np.array_equal(cell,chosen)),None) for domain,chosen in zip(hand_domains,hand_cells)],
            hand_contact_center_shift_m=np.linalg.norm(hand_points(fit.x)-original_local,axis=1).tolist(),
            hand_contact_domain_source='original static source triangles, declared radius unchanged, conservative inset cells; no object truth/native contacts',
            pad_engagement_objective=engagement,seed=number,seed_provenance=seed_search['selected'][number],seed_search=seed_search,normal_weight=normal_weight,cost=float(fit.cost),nfev=geometry_nfev+(int(fit.nfev) if refined else 0),
            solver_success=bool(fit.success),solver_termination=str(fit.message),solver_status=int(fit.status),error_m=float(errors.max()),per_finger_error_m=errors.tolist(),
            fingers=list(robot.finger_names),normal_error_rad=angles.tolist(),table_clearance_m=table,
            q=q.tolist(),targets=goals.tolist(),inward=inward.tolist(),joint_count=dof,wall_s=time.perf_counter()-started,
            task_posture=robot.grasp_posture(q,poses),geometry_cost=geometry_cost,geometry_nfev=geometry_nfev,collision_refined=refined,
            geometry_optimality=geometry_optimality,geometry_status=geometry_status,
            table_objective=dict(aggregation='single worst full-mesh clearance; independent of vertex/link/finger count',margin_m=.001,residual_weight=5000),
            objective_phase='source_mesh_refinement' if refined else 'contact_geometry',source_clearance=clearance,
            solver_prior=seed.tolist(),seed_source='measured articulation first; FK-ranked original uniform and independent Sobol128 articulations; task-weighted joint position/normal yaw',
            contact_parameterization='independent convex weights on radius-inset public RGB facets',
            surface_points_world_m=(goals+inward*.0003).tolist(),contact_facet_vertices_world_m=[v.tolist() for v in facets],
            contact_center_regions_world_m=[v.tolist() for v in vertices],contact_facet_inradius_m=inradii,
            contact_supported_radius_m=supported_radii,
            actual_fk_support_violation_m=np.maximum(-actual_support_margins(p),0.).tolist(),
            actual_fk_support_margin_m=actual_support_margins(p).tolist(),
            actual_fk_support_squared_residual=((np.maximum(-actual_support_margins(p),0.)/np.maximum(supported_radii,1e-12)*normal_weight*np.sqrt(2/len(inward)))**2).tolist(),
            actual_fk_support_objective=dict(scale='violation / supported pad radius',
                weight=normal_weight,contact_count_normalization=float(np.sqrt(2/len(inward))),
                source='finite RGB facet edge planes and static mesh-supported pad radius; soft objective, not contact evidence',
                s16_decomposition='s16_numerics.reconstructed_scipy_cost excludes this support term; its per-finger squared residual is reported separately in actual_fk_support_squared_residual'),
            finger_regularizer_normalization=float(np.sqrt(6/len(robot.all_finger_indices))))
        attempts.append(dict(seed=number,feasible=feasible,contact_feasible=contact,error_m=meta['error_m'],normal_error_rad=angles.tolist(),source_clearance=clearance))
        meta['normal_priority_polish_kept']=polish_kept
        meta['solution_order']='all hard constraints; worst FK normal angle; worst finite-face support margin; point error'
        meta['final_fk_normal_dot']=np.sum(n*inward,axis=1).tolist()
        score=(not feasible,not contact,float(angles.max()),-float(actual_support_margins(p).min()),float(errors.max()),float(fit.cost))
        if best is None or score<best[0]:best=(score,q.copy(),copy.deepcopy(meta))
        if feasible:solutions.append(dict(q=q.tolist(),meta=copy.deepcopy(meta)))
        # Keep distinct endpoint solutions for full-path refusal. The common
        # CPU slice remains binding even if no seed reaches the contact manifold.
        if number and time.process_time()-getattr(robot,'surface_search_start_cpu',time.process_time())>=getattr(robot,'candidate_cpu_budget_s',25.):break
    meta=best[2];meta['seed_attempts']=attempts;meta['alternative_ik_solutions']=solutions
    apply_contact_geometry(robot,meta)
    meta["final_bound_pad_engagement"]=prepared_engagement(prepare_own_terminal_surfaces(robot),robot.fk(best[1]),hull.equations,supported_radii)
    return best[1],meta

def solve_target_ik(robot, prior, targets, inward, normal_weight=2.5, seed_index=0):
    """The same bounded geometry search for every declared hand DOF."""
    if getattr(robot,'ik_surface_info',None) is not None:
        return solve_surface_ik(robot,prior,targets,inward,robot.ik_surface_info,12.)
    prior=np.asarray(prior,float);targets=np.asarray(targets);inward=np.asarray(inward)
    if prior.shape!=robot.lo.shape:raise ValueError('IK prior must follow declared joint order')
    started=time.perf_counter();lo,hi=robot.upright_bounds()
    robot.ik_call_deadline=time.process_time()+18.
    finger_scale=np.sqrt(6/max(1,len(robot.all_finger_indices)))
    if getattr(robot,'ik_seed_hints',None):
        seeds=robot.ik_seed_hints
        seed_search=dict(source='shared whole-hand FK, table and coarse-body ranked proposal bank; exact endpoint/path checks remain',selected=[dict(source='FK proposal',rank=i)for i in range(len(seeds))])
    else:
        seeds=[]
        if np.max(np.linalg.norm(robot.tips(prior)[0]-targets,axis=1))<.01:
            seeds.append(np.clip(prior,robot.lo+1e-7,robot.hi-1e-7))
        seeds.extend(grasp_seed(robot,prior,targets,inward,f,12.) for f in (None,.15,.4,.7))
        seed_search=dict(source='measured articulation and selected-digit limit fractions; unused digits measured',selected=[dict(rank=i)for i in range(len(seeds))])
    try:from contact_intent import ContactIntent
    except ImportError:from contact_intent import ContactIntent
    intent=ContactIntent(robot,targets,inward,getattr(robot,'ik_contact_info',None))
    attempts=[];best=None
    for number,seed in enumerate(seeds):
        phase="preferred_center"
        def residual(x, collision=False, preferred=None):
            preferred=(phase=="preferred_center") if preferred is None else preferred
            q=robot.decode_upright(x)
            p,n,_,poses=robot.tips(q);verts=robot.vertices(poses)
            rotation=Rotation.from_euler('ZYX',q[3:6]).as_matrix()@Rotation.from_euler('ZYX',seed[3:6]).as_matrix().T
            clearance=(robot.ik_checker.optimization_clearance(poses)*3000 if collision else
                np.atleast_1d(min(float(verts[:,2].min()-robot.ik_checker.table_z-.001),0.)*5000))
            position=(p-targets).ravel()*1500 if preferred else intent.residual(p)
            weight=12. if preferred else normal_weight
            return np.r_[position*np.sqrt(2/len(targets)),
                (n-inward).ravel()*weight*np.sqrt(2/len(targets)),clearance,
                Rotation.from_matrix(rotation).as_rotvec()*.25,
                (q[robot.all_finger_indices]-seed[robot.all_finger_indices])*.08*finger_scale]
        fit=_slice_least_squares(robot,lambda x:residual(x,preferred=True),np.clip(robot.encode_upright(seed),lo+1e-7,hi-1e-7),bounds=(lo,hi),x_scale=np.r_[[.01]*3,[.3]*(len(seed)-3)],
            max_nfev=120,ftol=1e-7,xtol=1e-7,gtol=1e-7)
        q=robot.decode_upright(fit.x);p,n,_,poses=robot.tips(q)
        errors=(np.linalg.norm(p-targets,axis=1) if phase=="preferred_center" else intent.errors(p));angles=np.arccos(np.clip(np.sum(n*inward,axis=1),-1,1))
        source_clearance=robot.ik_checker.check(q)
        preferred_center=dict(cost=float(fit.cost),error_m=errors.tolist(),normal_error_rad=angles.tolist(),nfev=int(fit.nfev))
        finite_refined=False
        geometry_cost=float(fit.cost);geometry_nfev=int(fit.nfev);collision_refined=False
        # A source-mesh intersection is a discontinuous objective far from a
        # grasp. First reach the contact manifold, then refine nearby collisions.
        if errors.max()<.002 and angles.max()<.7 and not source_clearance['passed']:
            escape_seed=q.copy()
            fit=_slice_least_squares(robot,lambda x:residual(x,True),robot.encode_upright(q),bounds=(lo,hi),
                x_scale=np.r_[[.01]*3,[.3]*(len(seed)-3)],diff_step=1e-4,
                max_nfev=60,ftol=1e-7,xtol=1e-7,gtol=1e-7)
            q=robot.decode_upright(fit.x);p,n,_,poses=robot.tips(q)
            errors=(np.linalg.norm(p-targets,axis=1) if phase=="preferred_center" else intent.errors(p));angles=np.arccos(np.clip(np.sum(n*inward,axis=1),-1,1))
            source_clearance=robot.ik_checker.check(q);collision_refined=True
            if not source_clearance['passed']:
                # Keep established feasible solves. A zero-depth triangle
                # contact gets a changing escape objective only on refusal.
                robot.ik_checker.escape_collisions=True
                try:
                    fit=_slice_least_squares(robot,lambda x:residual(x,True),robot.encode_upright(escape_seed),bounds=(lo,hi),
                        x_scale=np.r_[[.01]*3,[.3]*(len(seed)-3)],diff_step=1e-4,
                        max_nfev=60,ftol=1e-7,xtol=1e-7,gtol=1e-7)
                finally:robot.ik_checker.escape_collisions=False
                q=robot.decode_upright(fit.x);p,n,_,poses=robot.tips(q)
                errors=(np.linalg.norm(p-targets,axis=1) if phase=="preferred_center" else intent.errors(p));angles=np.arccos(np.clip(np.sum(n*inward,axis=1),-1,1))
                source_clearance=robot.ik_checker.check(q)
        if not getattr(robot,'defer_finite_contact',False) and not (errors.max()<.0008 and angles.max()<.5 and source_clearance['passed']):
            phase='finite_region'
            fit=_slice_least_squares(robot,residual,fit.x,bounds=(lo,hi),x_scale=np.r_[[.01]*3,[.3]*(len(seed)-3)],max_nfev=90,ftol=1e-7,xtol=1e-7,gtol=1e-7)
            q=robot.decode_upright(fit.x);p,n,_,poses=robot.tips(q)
            errors=(np.linalg.norm(p-targets,axis=1) if phase=="preferred_center" else intent.errors(p));angles=np.arccos(np.clip(np.sum(n*inward,axis=1),-1,1))
            source_clearance=robot.ik_checker.check(q);finite_refined=True
            if errors.max()<.002 and angles.max()<.7 and not source_clearance['passed']:
                robot.ik_checker.escape_collisions=True
                try:
                    fit=_slice_least_squares(robot,lambda x:residual(x,True),fit.x,bounds=(lo,hi),x_scale=np.r_[[.01]*3,[.3]*(len(seed)-3)],diff_step=1e-4,max_nfev=60,ftol=1e-7,xtol=1e-7,gtol=1e-7)
                finally:robot.ik_checker.escape_collisions=False
                q=robot.decode_upright(fit.x);p,n,_,poses=robot.tips(q)
                errors=(np.linalg.norm(p-targets,axis=1) if phase=="preferred_center" else intent.errors(p));angles=np.arccos(np.clip(np.sum(n*inward,axis=1),-1,1));source_clearance=robot.ik_checker.check(q)
        correction=None
        if not getattr(robot,'defer_finite_contact',False) and .0008<=errors.max()<.002 and angles.max()<.5 and source_clearance['passed']:
            trial=close_ik(robot,q,intent.goals(p))
            tp,tn,_,tposes=robot.tips(trial);te=intent.errors(tp)
            ta=np.arccos(np.clip(np.sum(tn*inward,axis=1),-1,1))
            tc=robot.ik_checker.check(trial)
            accepted=bool(te.max()<.0008 and ta.max()<.5 and tc['passed'] and robot.grasp_posture(trial,tposes)['passed'])
            correction=dict(accepted=accepted,before_error_m=errors.tolist(),after_error_m=te.tolist(),normal_error_rad=ta.tolist(),geometry=tc,
                source='bounded close IK with actual joint limits, fixed palm attitude, support-radius-limited translation and full source-mesh check; no error tolerance change')
            if accepted:q,p,n,poses,errors,angles,source_clearance=trial,tp,tn,tposes,te,ta,tc
        clearance=float(robot.vertices(poses)[:,2].min()-robot.ik_checker.table_z)
        contact_feasible=bool(errors.max()<.0008 and angles.max()<.5 and clearance>=.00065)
        feasible=bool(contact_feasible and source_clearance['passed'] and robot.grasp_posture(q,poses)['passed'] and np.all(q>=robot.lo) and np.all(q<=robot.hi))
        meta=dict(seed=number,normal_weight=(12. if phase=="preferred_center" else normal_weight),contact_objective_phase=phase,preferred_center=preferred_center,finite_region_refined=finite_refined,seed_search=seed_search,contact_correction=correction,
            cost=float(fit.cost),nfev=geometry_nfev+(int(fit.nfev) if collision_refined else 0),solver_success=bool(fit.success),solver_termination=str(fit.message),solver_status=int(fit.status),error_m=float(errors.max()),
            per_finger_error_m=errors.tolist(),fingers=list(robot.finger_names),normal_error_rad=angles.tolist(),
            table_clearance_m=clearance,wall_s=time.perf_counter()-started,q=q.tolist(),targets=(targets if phase=="preferred_center" else intent.goals(p)).tolist(),original_target_centers=targets.tolist(),
            inward=inward.tolist(),contact_intent=intent.report(p),joint_count=len(q),finger_regularizer_normalization=finger_scale,
            geometry_cost=geometry_cost,geometry_nfev=geometry_nfev,collision_refined=collision_refined,
            objective_phase='bounded_contact_correction' if correction and correction['accepted'] else ('source_mesh_refinement' if collision_refined else 'contact_geometry'),
            task_posture=robot.grasp_posture(q,poses),source_clearance=source_clearance,
            seed_source='current measured joint state and limit-normalized geometry search',solver_prior=seed.tolist())
        attempts.append(dict(seed=number,feasible=feasible,contact_feasible=contact_feasible,error_m=meta['error_m'],normal_error_rad=angles.tolist(),table_clearance_m=clearance,cost=meta['cost'],collision_refined=collision_refined,source_clearance=source_clearance))
        reserve_ok=True
        if feasible:
            preview=close_ik(robot,q,p+inward*.0005)
            reserve=robot.ik_checker.check(preview,object_check=False)
            meta['closure_reserve_preview']=dict(squeeze_m=.0005,geometry=reserve,scope='initial closure preview; full checked closure with backtracking is decisive')
            reserve_ok=bool(reserve['passed'])
        score=(not(feasible and reserve_ok),not feasible,not contact_feasible,
            max(0.,.00065-clearance),float(angles.max()),float(errors.max()),float(fit.cost))
        if best is None or score<best[0]:best=(score,q.copy(),meta)
        if feasible and reserve_ok:break
        if time.process_time()>=robot.ik_call_deadline:break
    meta=best[2];meta['seed_attempts']=attempts
    return best[1],meta

def _s3_attitude_delta(first, second):
    a = Rotation.from_euler('ZYX', np.asarray(first)).as_matrix()
    b = Rotation.from_euler('ZYX', np.asarray(second)).as_matrix()
    return float((Rotation.from_matrix(a).inv() * Rotation.from_matrix(b)).magnitude())

def stage3_approach(robot, q, points, inward, initial=None):
    acts = _S3_APPROACH(robot, q, points, inward, initial)
    if STAGE3_ATTEMPT == 1:
        return acts
    return _s3_retime_approach(acts, initial)


def vector(node, key, default='0 0 0'):
    return np.fromstring(node.get(key, default), sep=' ')

def origin(node):
    t = np.eye(4)
    if node is not None:
        t[:3, :3] = Rotation.from_euler('xyz', vector(node, 'rpy')).as_matrix()
        t[:3, 3] = vector(node, 'xyz')
    return t

def _R13_ESTIMATE(observation):
    """RGB tabletop homography. Height is an explicit uncertain shape prior."""
    cam = observation['initial_overhead']
    rgb = np.load(cam['rgb_path']).astype(float) / 255
    saturation = rgb.max(-1) - rgb.min(-1)
    mask = color_foreground(np.uint8(np.rint(rgb * 255)), initial=True)
    yy, xx = np.indices(mask.shape)
    mask &= (abs(xx - mask.shape[1] / 2) < mask.shape[1] * 0.25) & (abs(yy - mask.shape[0] / 2) < mask.shape[0] * 0.3)
    components, count = label(mask)
    parts = []
    for k in range(1, count + 1):
        pixels = np.argwhere(components == k)
        if len(pixels) >= 8:
            parts.append(pixels)
    if not parts:
        raise RuntimeError('No confident RGB foreground in initial overhead')
    pixels = max(parts, key=len)
    uv = pixels[:, [1, 0]].astype(float) + 0.5
    K = np.asarray(cam['intrinsics'])
    pose = np.asarray(cam['camera_pose_world'])
    R = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
    rays = np.c_[(uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(uv))] @ R.T
    world = pose[:3] + rays * (-pose[2] / rays[:, 2])[:, None]
    center = world[:, :2].mean(0)
    _, axes = np.linalg.eigh(np.cov(world[:, :2].T))
    axes = axes[:, ::-1]
    if np.linalg.det(axes) < 0:
        axes[:, 1] *= -1
    local = (world[:, :2] - center) @ axes
    pixel = pose[2] / K[0, 0]
    lo, hi = (local.min(0), local.max(0))
    half = (hi - lo) / 2 + pixel * 0.5
    height = float(np.clip(2 * max(half), 0.008, 0.03))
    center += axes @ ((lo + hi) / 2)
    color = np.median(rgb[pixels[:, 0], pixels[:, 1]], axis=0)
    return {'center': np.r_[center, height / 2], 'half': np.r_[half, height / 2], 'axes': axes, 'table_z': 0.0, 'top_z': height, 'pixel_m': float(pixel), 'color': color, 'height_source': 'uncertain footprint-scale prior; not measured'}

class RobotVisibility:

    def __init__(self, urdf):
        self.parts = []
        self.query_count = 0
        grouped = {}
        for link in ET.parse(urdf).getroot().findall('link'):
            name = link.get('name')
            if 'fingereye_camera_' in name:
                continue
            for visual in link.findall('visual'):
                mesh = visual.find('geometry/mesh')
                if mesh is None:
                    continue
                path = Path(mesh.get('filename'))
                if not path.is_absolute():
                    path = Path(urdf).parent / path
                loaded = trimesh.load(path, force='mesh', process=False)
                loaded.apply_scale(vector(mesh, 'scale', '1 1 1'))
                loaded.apply_transform(origin(visual.find('origin')))
                grouped.setdefault(name, []).append(loaded)
        for name, meshes in grouped.items():
            mesh = trimesh.util.concatenate(meshes)
            intersector = RayMeshIntersector(mesh)
            _ = intersector._scene
            self.parts.append((name, mesh.bounds.copy(), intersector))

    def depth(self, poses, cameras):
        result = {}
        for name, (camera, rays) in cameras.items():
            depth = np.full(len(rays), 1.0)
            for link, bounds, intersect in self.parts:
                link_pose = poses[link]
                relative_r = link_pose[:3, :3].T @ camera[:3, :3]
                relative_t = (camera[:3, 3] - link_pose[:3, 3]) @ link_pose[:3, :3]
                directions = rays @ relative_r.T
                safe = np.where(abs(directions) < 1e-15, 1e-15, directions)
                a = (bounds[0] - relative_t) / safe
                b = (bounds[1] - relative_t) / safe
                enter = np.minimum(a, b).max(axis=1)
                leave = np.maximum(a, b).min(axis=1)
                keep = np.flatnonzero((leave >= np.maximum(enter, 0.005)) & (enter < depth))
                if len(keep) == 0:
                    continue
                query_d = directions[keep]
                origins = np.repeat(relative_t[None], len(keep), axis=0)
                locations, indices, _ = intersect.intersects_location(origins + query_d * 0.005, query_d, multiple_hits=False)
                self.query_count += 1
                if len(indices):
                    distances = np.linalg.norm(locations - origins[indices], axis=1)
                    indices = keep[indices]
                    depth[indices] = np.minimum(depth[indices], distances)
            result[name] = depth
        return result


class _R13_CHECKER:
    """Reuse full-mesh BVHs and derive only structural assembly exclusions."""

    def __init__(self, robot, info):
        import itertools
        import fcl
        import trimesh
        self.fcl = fcl
        self.robot = robot
        tree = ET.parse(robot.urdf_path).getroot()
        physical = sorted(n.get('name') for n in tree.findall('link') if n.find('inertial') is not None)
        # Fixed collision housings remain part of their rigid assembly even
        # when the source omits an inertial tag on the housing link.
        self.excluded = robot.description.structural_collision_exclusions(
            [link.get('name') for link in tree.findall('link')])
        self.physical_body_count = len(physical)
        self.retained_physical_pair_count = len(physical) * (len(physical) - 1) // 2 - sum(
            a in physical and b in physical for a, b in self.excluded)
        self.names = sorted(robot.surfaces)
        self.hulls = {name: v for name, v in robot.meshes}
        self.pairs = np.asarray([(i, j) for i, j in itertools.combinations(range(len(self.names)), 2) if (self.names[i], self.names[j]) not in self.excluded], dtype=int)

        def model(mesh):
            result = fcl.BVHModel()
            result.beginModel(len(mesh.vertices), len(mesh.faces))
            result.addSubModel(np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int32))
            result.endModel()
            return result
        # Refining the RGB object envelope does not change the hand meshes.
        # Keep one full-resolution BVH per link for this Robot's lifetime;
        # duplicating these large models can exhaust the worker at first refine.
        if not hasattr(robot, '_fcl_surface_models'):
            robot._fcl_surface_models = {name: model(robot.surfaces[name]) for name in self.names}
        self.models = robot._fcl_surface_models
        self.table_z = float(info['table_z'])
        rotation = np.eye(3)
        rotation[:2, :2] = np.asarray(info['axes'])
        center = np.r_[np.asarray(info['center'])[:2], self.table_z + float(info['half'][2])]
        half = np.maximum(np.asarray(info['half']) - 0.00065, 0.0005)
        box = trimesh.creation.box(extents=2 * half)
        self.object = fcl.CollisionObject(model(box), fcl.Transform(rotation, center))
        self.object_bounds = np.array([center - abs(rotation) @ half, center + abs(rotation) @ half])
        self.nodes_checked = 0

    def check(self, q, object_check=True):
        return _S6_BASE_CHECK(self, q, object_check)

def _S6_BASE_CHECK(self, q, object_check=True):
    fcl = self.fcl
    poses = self.robot.fk(q)
    bounds = np.asarray([[np.min(v @ poses[n][:3, :3].T + poses[n][:3, 3], axis=0), np.max(v @ poses[n][:3, :3].T + poses[n][:3, 3], axis=0)] for n in self.names for v in (self.hulls[n],)])
    a, b = (self.pairs[:, 0], self.pairs[:, 1])
    overlap = np.all(bounds[a, 1] >= bounds[b, 0], axis=1) & np.all(bounds[b, 1] >= bounds[a, 0], axis=1)
    objects = {}

    def obj(i):
        if i not in objects:
            pose = poses[self.names[i]]
            objects[i] = fcl.CollisionObject(self.models[self.names[i]], fcl.Transform(pose[:3, :3], pose[:3, 3]))
        return objects[i]
    self_hits = []
    for i, j in self.pairs[overlap]:
        if fcl.collide(obj(i), obj(j), fcl.CollisionRequest(), fcl.CollisionResult()):
            self_hits.append([self.names[i], self.names[j]])
    object_hits = []
    if object_check:
        overlap = np.all(bounds[:, 1] >= self.object_bounds[0], axis=1) & np.all(bounds[:, 0] <= self.object_bounds[1], axis=1)
        for i in np.flatnonzero(overlap):
            if fcl.collide(obj(i), self.object, fcl.CollisionRequest(), fcl.CollisionResult()):
                object_hits.append(self.names[i])
    self.nodes_checked += 1
    clearance = float(np.min(bounds[:, 0, 2]) - self.table_z)
    return {'table_clearance_m': clearance, 'table_clearance_link': self.names[int(np.argmin(bounds[:, 0, 2]))], 'thresholds': {'table_clearance_m': 0.00065, 'self_overlap_m': 0.0, 'object_overlap_m': 0.0}, 'self_collisions': self_hits, 'object_collisions': object_hits, 'passed': bool(clearance >= 0.00065 and (not self_hits) and (not object_hits))}


def coupled_opening_curve(robot, q, points, inward, opening, rise):
    """Reverse a checked opening: fingers open while the palm rises."""
    curve=[np.asarray(q).copy()]
    for fraction in np.linspace(0.,1.,13)[1:]:
        current=close_ik(robot,q,points-inward*(opening*fraction))
        current[robot.base_indices[2]]+=rise*fraction
        curve.append(current)
    return list(reversed(curve))


def clear_unused_digits(robot,q,*,object_check=True):
    """Release spare digits from actual source collisions without moving tips."""
    checker=robot.ik_checker;prior=np.asarray(q,float).copy()
    if checker.motion_check(prior,object_check=object_check)['passed']:return prior
    ii=robot.unused_finger_indices
    if not len(ii):return prior
    def decode(x):
        cur=prior.copy();cur[ii]=x;return cur
    def residual(x):
        checker.optimization_motion_margin_m=.001
        try:loss=checker.optimization_clearance(robot.fk(decode(x)),object_check)*3000
        finally:checker.optimization_motion_margin_m=0.
        return np.r_[loss,(x-prior[ii])*.04]
    for fraction in (None,.1,.7):
        seed=prior[ii] if fraction is None else robot.lo[ii]+fraction*(robot.hi[ii]-robot.lo[ii])
        fit=least_squares(residual,np.clip(seed,robot.lo[ii]+1e-7,robot.hi[ii]-1e-7),
            bounds=(robot.lo[ii]+1e-7,robot.hi[ii]-1e-7),diff_step=1e-4,max_nfev=60)
        candidate=decode(fit.x)
        if checker.motion_check(candidate,object_check=object_check)['passed']:return candidate
    return prior


def _S3_APPROACH(robot, q, points, inward, initial=None):
    try:
        from joint_path import plan_finger_rrt_connect, compress_collinear_path
    except ImportError:
        from joint_path import plan_finger_rrt_connect, compress_collinear_path
    initial = np.asarray(_ACTIVE_DESCRIPTION['initial_q']) if initial is None else np.array(initial)
    recovery = bool((STAGE3_RELEASE_TICKET or {}).get('ready'))
    class MotionChecker:
        reserve=False
        def check(self,q,object_check=True):
            geometry=robot.ik_checker
            return geometry.motion_check(q,object_check) if self.reserve else geometry.check(q,object_check)
        def diagnose(self,q,object_check=True):return self.check(q,object_check)
    checker=MotionChecker()
    raised=initial.copy();raised[2]=.35
    robot.approach_search=[];fallback=None
    surface=getattr(robot,'ik_surface_info',None)
    height=float(np.ptp(np.asarray(surface['collision_points'])[:,2])) if surface is not None else .045
    variants=[(opening,0.) for opening in (.006,.003,.0015)]
    variants += [(opening,height*fraction) for fraction in (.5,1.) for opening in (.003,.006,.0015)]
    for opening,rise in variants:
        checker.reserve=False
        opened=close_ik(robot,q,points-inward*opening)
        curve=coupled_opening_curve(robot,q,points,inward,opening,rise) if rise else None
        if curve is not None:opened=curve[0]
        opened=clear_unused_digits(robot,opened)
        if curve is not None:
            for node in curve:node[robot.unused_finger_indices]=opened[robot.unused_finger_indices]
        high=opened.copy();high[2]=.35
        near=opened.copy();near[2]+=.045
        report=dict(opening_m=opening,palm_rise_m=rise,rise_source='fraction of current RGB envelope height' if rise else 'fixed palm',opened_endpoint=checker.check(opened))
        robot.approach_search.append(report)
        # Keep a conventional failed path for the original diagnostic gate.
        if fallback is None:
            fallback=[]
            for a,b,n,label in ((initial,raised,120,'raise'),(raised,high,600,'orient'),(high,near,360,'translate'),(near,opened,360,'descend')):
                fallback+=smooth_segment(a,b,n,label)
            for amount in np.linspace(-opening,.0005,30):
                fallback.append([close_ik(robot,q,points+inward*amount).tolist(),24,'close'])
            fallback.append([fallback[-1][0],240,'probe_hold'])
        if not report['opened_endpoint']['passed']:continue
        finger_goal=raised.copy();finger_goal[robot.all_finger_indices]=opened[robot.all_finger_indices]
        route,stats=plan_finger_rrt_connect(robot,checker,raised,finger_goal,
            seed=17001,max_extensions=1000,max_collision_checks=5000,edge_resolution=.006,object_check=True)
        if route is None:
            sequential,orders=observation_digit_route(robot,checker,raised,finger_goal,max_orders=120)
            if sequential is not None:
                route=[raised[robot.all_finger_indices]]+[node[robot.all_finger_indices]for node in sequential]
                stats=dict(method='checked_sequential_digits',orders=orders,rrt=stats)
        if checker.reserve and route is None and stats.get('reason') in ('extension_budget_exhausted','collision_check_budget_exhausted','invalid_start','invalid_goal'):
            # A preferred reserve can reject the measured start or goal too.
            # Retry exact geometry on those endpoint refusals; full path and
            # measured tracking guards remain unchanged.
            # Extra cooking/tracking clearance is a route preference. A narrow
            # real corridor must still get the unchanged exact source-mesh test.
            # Keep every full-hand edge, joint limit, table and object check;
            # actual encoder deviation remains an execution stop condition.
            report['preferred_clearance_search']=stats
            checker.reserve=False
            route,stats=plan_finger_rrt_connect(robot,checker,raised,finger_goal,
                seed=17001,max_extensions=1000,max_collision_checks=5000,edge_resolution=.006,object_check=True)
            report['clearance_policy']='exact_full_hand_after_preferred_reserve_exhausted'
        else:
            report['clearance_policy']='strict_full_mesh_route; optional distance reserve does not replace original guards'
        report['joint_path']=stats
        if route is None:continue
        dense_count=len(route);route=compress_collinear_path(route)
        report['command_waypoint_compression']=dict(verified_sites=dense_count,polyline_knots=len(route),same_geometric_path=True)
        acts=smooth_segment(initial,raised,120,'raise');cur=raised.copy()
        for finger_q in route[1:]:
            nxt=cur.copy();nxt[robot.all_finger_indices]=finger_q
            duration=_s3_steps(nxt-cur,minimum=12,joint=.3)
            acts+=smooth_segment(cur,nxt,duration,'route_fingers');cur=nxt
        for a,b,n,label in ((cur,high,600,'orient'),(high,near,360,'translate'),(near,opened,360,'descend')):
            acts+=smooth_segment(a,b,n,label)
        if curve is not None:
            current=opened.copy()
            for target in curve[1:]:
                steps=_s3_steps(target-current,24,.04,.65)
                acts+=smooth_segment(current,target,steps,'route_close')
                current=target
        # Replanning can start near the table. Time the actual raised route
        # before applying its velocity gate, just as the executor does.
        timed_acts=_s3_retime_approach(acts,initial)
        report['full_path']=_s12_path_gate(robot,checker,initial,timed_acts)
        report['retimed_before_gate']=True
        if report['full_path']['passed']:
            report['selected']=True
            return timed_acts
    return fallback


def _s2v_rays(uv, row, size):
    if row.get('projection_type', 'fisheyePolynomial') == 'pinhole':
        rays = np.column_stack(((uv[:, 0] - row['cx']) / row['fx'], -(uv[:, 1] - row['cy']) / row['fy'], -np.ones(len(uv))))
        return rays / np.linalg.norm(rays, axis=1)[:, None]
    xy = (uv + 0.5) * [row['fisheye_nominal_width'] / size[0], row['fisheye_nominal_height'] / size[1]] - [row['fisheye_optical_centre_x'], row['fisheye_optical_centre_y']]
    radius = np.linalg.norm(xy, axis=1)
    angle = np.polynomial.polynomial.polyval(radius, row['fisheye_polynomial'])
    rays = np.column_stack((np.sin(angle)[:, None] * xy / np.maximum(radius[:, None], 1e-12), -np.cos(angle)))
    rays[:, 1] *= -1
    return rays


class SelfAwareGeometry(_R13_CHECKER):
    """Reuse full-mesh BVHs and derive only structural assembly exclusions."""

    def __init__(self, robot, info):
        super().__init__(robot, info)
        self.envelope_source = 'legacy_box'
        if 'collision_points' not in info:
            return
        import fcl, trimesh
        if 'contact_surface' in info:
            from observed_surface import model, voxel_boundary
            points=info.get('occupied_points')
            if points is not None:
                mesh=voxel_boundary(np.asarray(points),info['contact_surface']['pitch_m'],erosion=.00065)
            else:
                mesh=model(info).mesh
            b=fcl.BVHModel();b.beginModel(len(mesh.vertices),len(mesh.faces))
            b.addSubModel(np.asarray(mesh.vertices),np.asarray(mesh.faces,dtype=np.int32));b.endModel()
            self.object=fcl.CollisionObject(b);self.object_bounds=mesh.bounds
            self.envelope_source='local_public_RGB_occupied_surface'
            return
        points = np.asarray(info['collision_points'])
        h = ConvexHull(points)
        planes = np.unique(np.round(h.equations, 12), axis=0)
        planes[:, 3] += 0.00065
        fit = linprog([0, 0, 0, -1], A_ub=np.c_[planes[:, :3], np.ones(len(planes))], b_ub=-planes[:, 3], bounds=[(None, None)] * 3 + [(0, None)], method='highs')
        if not fit.success or fit.x[3] < 1e-06:
            return
        verts = HalfspaceIntersection(planes, fit.x[:3]).intersections
        mesh = trimesh.convex.convex_hull(verts)
        b = fcl.BVHModel()
        b.beginModel(len(mesh.vertices), len(mesh.faces))
        b.addSubModel(np.asarray(mesh.vertices), np.asarray(mesh.faces, dtype=np.int32))
        b.endModel()
        self.object = fcl.CollisionObject(b)
        self.object_bounds = mesh.bounds
        self.envelope_source = 'RGB_convex_envelope'

    def optimization_clearance(self, poses, object_check=True):
        """Metric source-mesh penalties; exact boolean gates remain decisive."""
        planning_progress(self.robot,"collision_objective")
        vertices=[self.hulls[name]@poses[name][:3,:3].T+poses[name][:3,3] for name in self.names]
        lower=np.array([v.min(0) for v in vertices]);upper=np.array([v.max(0) for v in vertices])
        objects=self.__dict__.setdefault('_optimization_objects',{});updated=set()
        def obj(i):
            if i not in updated:
                pose=poses[self.names[i]];transform=self.fcl.Transform(pose[:3,:3],pose[:3,3])
                if i not in objects:objects[i]=self.fcl.CollisionObject(self.models[self.names[i]],transform)
                else:objects[i].setTransform(transform)
                updated.add(i)
            return objects[i]
        def overlap(a,b,extent):
            result=self.fcl.CollisionResult()
            hit=self.fcl.collide(a,b,self.fcl.CollisionRequest(enable_contact=True,num_max_contacts=16),result)
            # Triangle intersections often report zero depth. Use a changing
            # conservative escape objective only after an exact mesh hit; this
            # never replaces the exact collision acceptance check.
            if not hit:return 0.
            if getattr(self,'escape_collisions',False) or getattr(self,'optimization_motion_margin_m',0.):
                return max(0.,float(np.min(extent)))+.0001
            return max([0.]+[float(c.penetration_depth) for c in result.contacts])+.0001
        pair_loss=np.zeros(len(self.pairs))
        margin=getattr(self,'optimization_motion_margin_m',0.)
        near=np.all(upper[self.pairs[:,0]]+margin>=lower[self.pairs[:,1]],axis=1)&np.all(upper[self.pairs[:,1]]+margin>=lower[self.pairs[:,0]],axis=1)
        for k in np.flatnonzero(near):
            i,j=self.pairs[k];pair_loss[k]=overlap(obj(i),obj(j),np.minimum(upper[i]-lower[j],upper[j]-lower[i]))
            if margin:
                distance=self.fcl.distance(obj(i),obj(j),self.fcl.DistanceRequest(),self.fcl.DistanceResult())
                pair_loss[k]=max(pair_loss[k],margin-distance if distance>=0 else margin)
        object_loss=np.zeros(len(vertices))
        if object_check:
            near=np.all(upper>=self.object_bounds[0],axis=1)&np.all(lower<=self.object_bounds[1],axis=1)
            for i in np.flatnonzero(near):object_loss[i]=overlap(obj(i),self.object,np.minimum(upper[i]-self.object_bounds[0],self.object_bounds[1]-lower[i]))
        return np.r_[np.minimum(lower[:,2]-self.table_z-.001,0),pair_loss,object_loss]

    def motion_check(self,q,object_check=True):
        key=(np.asarray(q,float).tobytes(),bool(object_check))
        cache=self.__dict__.setdefault('_motion_checks',{})
        if key in cache:return cache[key]
        report=dict(self.check(q,object_check))
        if report['passed']:
            poses=self.robot.fk(q);margin=.0008
            vertices=[self.hulls[n]@poses[n][:3,:3].T+poses[n][:3,3]for n in self.names]
            lower=np.array([v.min(0)for v in vertices]);upper=np.array([v.max(0)for v in vertices])
            close=np.all(upper[self.pairs[:,0]]+margin>=lower[self.pairs[:,1]],axis=1)&np.all(upper[self.pairs[:,1]]+margin>=lower[self.pairs[:,0]],axis=1)
            witnesses=[]
            for k in np.flatnonzero(close):
                aa,bb=self.pairs[k];names=[self.names[aa],self.names[bb]];objects=[]
                for n in names:
                    pose=poses[n];objects.append(self.fcl.CollisionObject(self.models[n],self.fcl.Transform(pose[:3,:3],pose[:3,3])))
                distance=float(self.fcl.distance(*objects,self.fcl.DistanceRequest(),self.fcl.DistanceResult()))
                if distance<margin-1e-6:witnesses.append(dict(links=names,clearance_m=distance,required_m=margin))
            report.update(passed=not witnesses,motion_clearance_failures=witnesses,self_motion_margin_m=margin,
                margin_source='two 0.2mm native contact offsets plus 0.4mm cooking/tracking reserve; 1um comparison tolerance')
        cache[key]=report
        return report

    def check(self, q, object_check=True):
        planning_progress(self.robot,"exact_geometry")
        cache = self.__dict__.setdefault('_s6_exact_checks', {})
        key = (np.asarray(q, dtype=float).tobytes(), bool(object_check))
        if key not in cache:
            cache[key] = _S6_BASE_CHECK(self, q, object_check)
        return cache[key]

    def diagnose(self, q, object_check=True):
        """Metric witnesses for the original triangle/clearance guard.

        This is called at candidate endpoints and the first refused path node,
        never used as an approximate replacement for ``check``. Intersecting
        triangle meshes can report zero penetration depth: the exact overlap
        boolean, rather than that depth, remains the rejection criterion.
        """
        report = dict(self.check(q, object_check))
        fcl, poses = (self.fcl, self.robot.fk(q))
        objects = {name: fcl.CollisionObject(self.models[name], fcl.Transform(poses[name][:3, :3], poses[name][:3, 3])) for name in self.names}
        witnesses = [dict(kind='table', links=[report['table_clearance_link'], 'table'], clearance_m=report['table_clearance_m'], threshold_m=0.00065, passed=report['table_clearance_m'] >= 0.00065, measurement='transformed full collision-mesh minimum z')]
        pairs = [('self_collision', pair) for pair in report['self_collisions']]
        pairs += [('object_collision', [name, 'RGB_envelope']) for name in report['object_collisions']]
        for kind, pair in pairs:
            other = self.object if kind == 'object_collision' else objects[pair[1]]
            result = fcl.CollisionResult()
            fcl.collide(objects[pair[0]], other, fcl.CollisionRequest(enable_contact=True, num_max_contacts=32), result)
            depths = [float(contact.penetration_depth) for contact in result.contacts]
            witnesses.append(dict(kind=kind, links=list(pair), clearance_m=-max([0.0] + depths), threshold_m=0.0, passed=False, exact_mesh_overlap=True, contacts_returned=len(depths), measurement='FCL triangle contact penetration; zero depth can still overlap'))
        report['clearance_witnesses'] = witnesses
        report['first_failed_guard'] = next((item for item in witnesses if not item['passed']), None)
        return report


def _s12_geometry_detail(checker, q, check=None, object_check=True):
    check = checker.check(q, object_check=object_check) if check is None else check
    if hasattr(checker, 'diagnose'):
        return checker.diagnose(q, object_check=object_check)
    detail = dict(check)
    detail.setdefault('thresholds', dict(table_clearance_m=0.00065, self_overlap_m=0.0, object_overlap_m=0.0))
    return detail

def _s12_endpoint_gate(robot, q, meta, checker, initial, refinement=False):
    """One ordered feasibility audit for two and three contacts."""
    checks = []

    def gate(name, passed, detail):
        checks.append(dict(gate=name, passed=bool(passed), **detail))
    gate('public_contact_patch_bounds', meta.get('region_patch_valid', True), dict(source='RGB convex-envelope surface hypothesis', regions=meta.get('contact_regions'), measurements=meta.get('region_patch_measurements')))
    fingers = list(robot.finger_names)
    errors = np.asarray(meta.get('per_finger_error_m', [meta['error_m']] * len(fingers)))
    normals = np.asarray(meta['normal_error_rad'])
    gate('per_finger_position', np.all(errors < 0.0008), dict(unit='m', threshold=0.0008, comparison='<', per_finger=[dict(finger=finger, link=robot.contact_links[i], value=float(value)) for i, (finger, value) in enumerate(zip(fingers, errors))]))
    gate('per_finger_normal', np.all(normals < 0.5), dict(unit='rad', threshold=0.5, comparison='<', per_finger=[dict(finger=finger, link=robot.contact_links[i], value=float(value)) for i, (finger, value) in enumerate(zip(fingers, normals))]))
    bad = np.flatnonzero((q < robot.lo) | (q > robot.hi))
    gate('joint_limits', not len(bad), dict(joints=[dict(index=int(i), name=robot.names[i], value=float(q[i]), lower=float(robot.lo[i]), upper=float(robot.hi[i])) for i in bad]))
    if hasattr(robot,'grasp_posture'):
        posture=robot.grasp_posture(q);meta['task_posture']=posture
        gate('vertical_grasp_task',posture['passed'],dict(posture=posture))
    endpoint = checker.check(q)
    meta['endpoint'] = _s12_geometry_detail(checker, q, endpoint)
    gate('endpoint_clearance_collision', endpoint['passed'], dict(geometry=meta['endpoint']))
    if refinement:
        angle = _s3_attitude_delta(np.asarray(initial)[3:6], q[3:6])
        meta['refinement_attitude_delta_rad'] = angle
        meta['refinement_attitude_scope'] = 'diagnostic only; task posture and complete 3D command path remain decisive'
    meta['feasibility_gates'] = checks
    failure = next((check for check in checks if not check['passed']), None)
    if failure is not None:
        meta.update(stage3_reject=failure['gate'], first_rejection=failure['gate'], first_rejection_detail=failure, feasibility_passed=False)
    return failure is None

def _s12_path_gate(robot, checker, initial, acts, *, object_check=True, rate_gate=True):
    """Audit each existing command-path node in temporal order, with witnesses.

    The interpolation schedule and native 120Hz denominator are unchanged.
    A close/probe intentionally retains the original object-overlap exemption;
    self, table, joint and velocity guards still apply there.
    """
    total_nodes = len(acts)
    checks, failures, previous = ([], [], np.asarray(initial))
    peak_translation, peak_joint = (0.0, 0.0)
    for index, (target, steps, phase) in enumerate(acts):
        q = np.asarray(target)
        inspect_object = bool(object_check and phase not in ('close', 'probe_hold'))
        geometry = checker.check(q, object_check=inspect_object)
        rate = abs(q - previous) / (steps / 120.0)
        peak_translation = max(peak_translation, float(rate[:3].max()))
        peak_joint = max(peak_joint, float(rate[3:].max()))
        bad = np.flatnonzero((q < robot.lo) | (q > robot.hi))
        failure = None
        if not geometry['passed']:
            failure = dict(gate='clearance_collision', geometry=geometry if failures else _s12_geometry_detail(checker, q, geometry, object_check=inspect_object))
        elif len(bad):
            failure = dict(gate='joint_limits', joints=[dict(index=int(i), name=robot.names[i], value=float(q[i]), lower=float(robot.lo[i]), upper=float(robot.hi[i])) for i in bad])
        elif hasattr(robot,'grasp_posture') and phase in ('translate','descend','route_close','close','probe_hold','s5_close','s5_preload_adjust','s5_preload_hold','s5_proof','s5_lift','s5_hold') and not robot.grasp_posture(q)['passed']:
            failure=dict(gate='vertical_grasp_task',posture=robot.grasp_posture(q))
        elif rate_gate and (rate[:3].max() >= 0.15 or rate[3:].max() >= 1.5):
            failure = dict(gate='commanded_velocity', peak_translation_m_s=float(rate[:3].max()), peak_joint_rad_s=float(rate[3:].max()), translation_threshold_m_s=0.15, joint_threshold_rad_s=1.5, comparison='<')
        if failure is not None:
            failures.append(dict(node=index, phase=phase, steps=int(steps), object_guard_enabled=inspect_object, commanded_q=q.tolist(), **failure))
        checks.append(geometry)
        previous = q
        # Refusal is decisive; an accepted path still checks every node.
        if failure is not None:
            break
    audit_complete = len(checks) == total_nodes
    return dict(passed=not failures and audit_complete, audit_complete=audit_complete, total_nodes=total_nodes, checked_nodes=len(checks), first_rejection=failures[0] if failures else None, failed_path_nodes=[failure['node'] for failure in failures], min_table_clearance_m=min((check['table_clearance_m'] for check in checks), default=float('inf')), commanded_peak_translation_m_s=peak_translation, commanded_peak_joint_rad_s=peak_joint, native_rate_hz=120, object_guard_scope='original close/probe exemption retained')

def _s12_complete_candidate(robot, checker, initial, q, inward, meta, retime):
    points = robot.tips(q)[0]
    prefix = stage3_approach(robot, q, points, inward, initial)
    if retime:
        prefix = _s3_retime_approach(prefix, initial)
    prefix = [node for node in prefix if node[2] not in ('close', 'probe_hold')]
    path = _s12_path_gate(robot, checker, initial, prefix)
    meta['approach_search']=getattr(robot,'approach_search',[])
    meta.update(path_passed=path['passed'], path_audit=path, failed_path_nodes=path['failed_path_nodes'], commanded_peak_translation_m_s=path['commanded_peak_translation_m_s'], commanded_peak_joint_rad_s=path['commanded_peak_joint_rad_s'], first_wrist_change_phase=next((phase for target, _, phase in prefix if _s3_attitude_delta(np.asarray(initial)[3:6], np.asarray(target)[3:6]) > 0.02), None))
    if not path['passed']:
        meta.update(stage3_reject='approach_close_path', first_rejection='approach_close_path', first_rejection_detail=path['first_rejection'], feasibility_passed=False)
        return None
    # Preview the closure that is actually dispatched, rather than four old
    # synthetic branches. Later RGB/encoder decisions can stop or squeeze
    # asymmetrically; their exact interpolated command is checked before send.
    tail, audit = _s5_servo_preview(robot, checker, prefix[-1][0], q, points, inward)
    meta['lift_tail_audits'] = {'servo': audit}
    if not audit['passed']:
        meta.update(stage3_reject='servo_close_lift', first_rejection='servo_close_lift',
            first_rejection_detail=audit, feasibility_passed=False)
        return None
    meta.update(feasibility_passed=True, verified_min_table_clearance_m=min(path['min_table_clearance_m'], audit['min_table_clearance_m']),
        feasibility_scope='public surface; IK; exact mesh approach and actual servo interpolation; bounded nominal squeeze and lift')
    close_route=[node for node in prefix if node[2]=='route_close']
    prefix=[node for node in prefix if node[2]!='route_close']
    meta['coupled_close_nodes']=len(close_route)
    candidate = dict(q=q, points=points, inward=inward, prefix=prefix, close_route=close_route, meta=meta, modes=['servo'])
    _s12_candidate_identity(candidate)
    return candidate

def _s12_candidate_identity(candidate):
    """Bind a plan to its geometry and commands, independent of ranking index."""
    import hashlib
    payload = dict(q=np.asarray(candidate['q']).tolist(), points=np.asarray(candidate['points']).tolist(), inward=np.asarray(candidate['inward']).tolist(), targets=candidate['meta'].get('targets'), prefix=[[np.asarray(q).tolist(), int(steps), phase] for q, steps, phase in candidate['prefix']], modes=list(candidate.get('modes', ())))
    payload['hand_contact_geometry']={k:candidate['meta'].get(k) for k in ('fingers','hand_contact_regions','hand_contact_points_local_m','hand_contact_cells_local_m')}
    payload['close_route']=[[np.asarray(q).tolist(),int(steps),phase] for q,steps,phase in candidate.get('close_route',[])]
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    candidate['meta'].update(planner_candidate_id='contacts' + str(len(candidate['points'])) + '-' + digest[:20], command_plan_sha256=digest)
    return digest

def axis_contact_candidates(robot, info, prior, checker, initial, axes, heights, shift, geometry_source, retime=False, refinement=False, surface_hint=None):
    """Search public envelope surfaces with hand-dependent point assignment."""
    import itertools
    results,rejected=[],[]
    sets=generate_contact_sets(info,len(robot.finger_names),axes=axes,heights=heights,max_sets=4096)
    robot.ik_surface_info=info
    variants=[];pruned=0;table_pruned=0;table_witnesses=[]
    cloud=np.asarray(info['collision_points'],float)
    facet_cache=robot.__dict__.setdefault('_rgb_facet_height_cache',{})
    cloud_key=(cloud.shape,cloud.tobytes())
    if cloud_key not in facet_cache:
        facet_cache.clear()  # Retain only the current public RGB envelope.
        facet_cache[cloud_key]=rgb_facet_height_bounds(cloud)
    facet_bounds=facet_cache[cloud_key]
    pad_distances=robot.pad_hull_distance_bounds()
    task=S11_CONFIG['task_wrench'];models=[p['contact_model'] for p in robot.selected_patches]
    friction=tuple(m['friction_coefficient'] for m in models)
    caps=tuple(m['normal_force_limit_n'] for m in models)
    mass=max(task['mass_range_kg'])
    force=-mass*(np.array([0.,0.,-9.81])-np.asarray(task.get('lift_acceleration_m_s2',[0.,0.,.5])))
    force_cache=robot.__dict__.setdefault('_surface_force_cache',{})
    for surface_number,region in enumerate(sets):
        for permutation in itertools.permutations(range(len(robot.finger_names))):
            normals=np.asarray(region['outward_normals'])[list(permutation)]
            witnesses=necessary_table_witnesses(facet_bounds,normals,pad_distances,
                table_z=checker.table_z,position_limit_m=.0008,
                table_clearance_m=.00065,standoff_m=.0003)
            if witnesses:
                table_pruned+=1
                if len(table_witnesses)<3:
                    table_witnesses.append(dict(surface_set_number=surface_number,
                        point_assignment=list(permutation),contacts=witnesses))
                continue
            key=(tuple(normals.round(9).ravel()),friction,caps,task['normal_uncertainty'],tuple(force))
            if key not in force_cache:
                force_cache[key]=force_support_possible(normals,friction=friction,
                    normal_uncertainty=task['normal_uncertainty'],max_normal_force=caps,required_force=force)
            if not force_cache[key]['possible']:
                pruned+=1;continue
            goals=np.asarray(region['points'])[list(permutation)]+normals*.0003
            inward=-normals
            seed=grasp_seed(robot,prior,goals,inward,.4)
            p,n,_,_=robot.tips(seed)
            score=float(np.mean(np.linalg.norm(p-goals,axis=1))/.01+np.mean(np.linalg.norm(n-inward,axis=1)))
            variants.append((score,surface_number,permutation,goals,inward,region))
    variants.sort(key=lambda v:v[0])
    # Finite-facet IK independently slides every contact over the whole face.
    # Repeated chords/heights on the same ordered planes are equivalent search
    # problems; one best start preserves budget for other normals and pad regions.
    preferred=None
    if surface_hint is not None:
        wanted=tuple(tuple(row) for row in surface_hint['ordered_outward_planes'])
        preferred=next((v for v in variants if
            v[1]==surface_hint.get('target_set') and
            tuple(v[2])==tuple(surface_hint.get('permutation',())) and
            ordered_surface_planes(v[3],v[4])==wanted),None)
    unique=[];seen=set()
    for variant in variants:
        goals,inward=variant[3:5]
        planes=ordered_surface_planes(goals,inward)
        if planes in seen:continue
        seen.add(planes);unique.append(variant)
    variants=interleave_surface_families(unique)
    if preferred is not None:
        planes=ordered_surface_planes(preferred[3],preferred[4])
        index=next((i for i,v in enumerate(variants)
            if ordered_surface_planes(v[3],v[4])==planes),None)
        if index is not None:variants[index]=preferred
    variants,surface_hint_report=prioritize_surface_hint(variants,surface_hint)
    surface_hint_report.update(slice_offset=getattr(robot,'surface_variant_offset',0),
        slice_limit=getattr(robot,'surface_variant_count',12),
        hint_in_current_slice=surface_hint_report['status']=='matched_surviving_plane_tuple' and
            getattr(robot,'surface_variant_offset',0)<=0<getattr(robot,'surface_variant_offset',0)+getattr(robot,'surface_variant_count',12))
    family_counts={}
    for variant in variants:
        family=variant[5]['provenance'].get('family','legacy_RGB_horizontal')
        family_counts[family]=family_counts.get(family,0)+1
    if hasattr(robot,'planning_note'):
        robot.planning_note('cross_surface_search',dict(fingers=list(robot.finger_names),
            regions=list(robot.contact_region_indices),surface_sets=len(sets),
            force_impossible_assignments=pruned,distinct_ordered_facet_problems=len(variants),
            catalog_allocation=sets[0]['provenance'].get('catalog_allocation') if sets else None,
            default_schedule_max_surfaces=12,
            unvisited_problems_outside_default_schedule=max(0,len(variants)-12),
            current_slice_problem_count=len(variants[getattr(robot,'surface_variant_offset',0):getattr(robot,'surface_variant_offset',0)+getattr(robot,'surface_variant_count',12)]),
            table_impossible_assignments=table_pruned,table_necessity_witnesses=table_witnesses,
            table_pruning_basis='finite facet max_z + existing outward standoff + existing position tolerance < existing table clearance - verified static pad/hull distance; unknown retained',
            surface_family_problem_counts=family_counts,surface_hint=surface_hint_report,
            filter='optimistic force balance under shared static assumptions; full task score follows IK'))
    # A group receives the same declared CPU slice regardless of topology;
    # all groups are announced by the caller before spending that slice.
    offset=getattr(robot,'surface_variant_offset',0)
    count=getattr(robot,'surface_variant_count',12)
    variants=variants[offset:offset+count]
    started=time.process_time();checked=0
    for _,surface_number,permutation,goals,inward,region in variants:
        if checked and time.process_time()-started>=getattr(robot,'candidate_cpu_budget_s',25.):break
        if checked>=12:break
        checked+=1
        seed=np.asarray(prior).copy()
        seed[robot.unused_finger_indices]=initial[robot.unused_finger_indices]
        robot.surface_search_start_cpu=time.process_time()
        if hasattr(robot,'planning_note'):
            robot.planning_note('cross_surface_ik_admission',dict(fingers=list(robot.finger_names),
                regions=list(robot.contact_region_indices),surface_set_number=surface_number,
                family=region['provenance'].get('family','legacy_RGB_horizontal'),
                point_assignment=list(permutation),slice_offset=offset,slice_limit=count,
                outward_normals=(-inward).tolist(),surface_hint=surface_hint_report))
        try:
            q,meta=optimize(robot,seed,goals,inward)
        except PadSurfaceError as error:
            rejected.append(dict(first_rejection='static_pad_source_coverage',
                first_rejection_detail=str(error),contact_fingers=list(robot.finger_names),
                hand_contact_regions=list(robot.contact_region_indices)))
            continue
        meta.update(surface_assignment_id=region['surface_assignment_id'],surface_start_id=region['surface_start_id'],
            surface_family=region['provenance'].get('family','legacy_RGB_horizontal'),
            height_fraction=region['height_fractions'][0],height_fractions=region['height_fractions'],
            along_fraction=0.,stage3_axis_world=(-inward[0]).tolist(),axis_index=surface_number,
            stage3_shift_m=shift,geometry_source=geometry_source,
            initial_surface_points_world_m=np.asarray(region['points'])[list(permutation)].tolist(),
            point_assignment=list(permutation),surface_provenance=region['provenance'])
        _s12_candidate_identity(dict(q=q,points=robot.tips(q)[0],inward=inward,prefix=[],meta=meta))
        alternatives=[(q,meta)]
        for other in meta.get('alternative_ik_solutions',[]):
            if all(np.max(abs(np.asarray(other['q'])-old_q))>1e-4 or not np.allclose(other['meta'].get('hand_contact_points_local_m',robot.contact_points),old_meta.get('hand_contact_points_local_m',robot.contact_points),rtol=0.,atol=1e-7) for old_q,old_meta in alternatives):
                other_meta=dict(meta,**other['meta']);other_meta.pop('alternative_ik_solutions',None)
                alternatives.append((np.asarray(other['q']),other_meta))
        for solution_number,(solution,detail) in enumerate(alternatives):
            detail.pop('alternative_ik_solutions',None)
            detail['endpoint_solution_number']=solution_number
            apply_contact_geometry(robot,detail)
            detail['s16_numerics']=s16_ik_terms(robot,solution,np.asarray(detail['solver_prior']),np.asarray(detail['targets']),inward,12.)
            if not _s12_endpoint_gate(robot,solution,detail,checker,initial,refinement):
                rejected.append(detail);continue
            candidate=_s12_complete_candidate(robot,checker,initial,solution,inward,detail,retime)
            if candidate is None:rejected.append(detail)
            else:results.append(candidate)
            if len(results)>=2:break
        if len(results)>=2:break
    return results,rejected


def _s3_retime_approach(acts, initial):
    last = np.asarray(initial, dtype=float).copy()
    out, i = ([], 0)
    while i < len(acts):
        phase = acts[i][2]
        j = i
        while j + 1 < len(acts) and acts[j + 1][2] == phase:
            j += 1
        target = np.asarray(acts[j][0], dtype=float)
        if phase in ('close', 'probe_hold') or phase.startswith('route_'):
            out += acts[i:j + 1]
        elif np.max(np.abs(target - last)) > 1e-10:
            near = phase == 'descend'
            n = _s3_steps(target - last, 360 if near else 24, 0.045 if near else 0.1, 0.7 if near else 1.0)
            out += smooth_segment(last, target, n, phase)
        last = target.copy()
        i = j + 1
    return out


def solve_close_ik(robot, q, targets, normal_weight=1.0, held_fingers=()):
    """Track pad targets with declared palm pose and selected finger joints.

    Preserve original target/normal/movement/clearance residual weights, solver
    evaluation ceilings and final source guard. Use physical bounded Euler
    coordinates so closure follows a continuous declared joint branch. The full
    path and measured posture guards enforce the common vertical task.
    """
    reference = np.asarray(q, float).copy()
    desired = robot.tips(reference)[1]
    selected = np.r_[robot.base_indices[:3], robot.active_finger_indices]
    if held_fingers:
        # Preserve the legal preload command on a resisted digit and the palm;
        # solve only the remaining digits. An infeasible increment is refused
        # by the same exact closure path check, never by moving the held side.
        groups={p.finger:[robot.description.index[n] for n in p.joint_names]
                for p in robot.description.pads}
        frozen=set(robot.base_indices)
        frozen.update(j for finger in held_fingers for j in groups[finger])
        selected=np.asarray([j for j in selected if j not in frozen],dtype=int)
        if not len(selected):return reference
    scale=np.asarray([.01 if j in robot.base_indices[:3] else .3 for j in selected])
    lower, upper = robot.lo + 1e-7, robot.hi - 1e-7
    radius = min(patch['support_radius_m'] for patch in robot.selected_patches)
    xyz = robot.base_indices[:3]
    lower[xyz] = np.maximum(lower[xyz], reference[xyz] - radius)
    upper[xyz] = np.minimum(upper[xyz], reference[xyz] + radius)
    lower, upper = lower[selected], upper[selected]

    def decode(x):
        cur = reference.copy()
        cur[selected] = x
        return cur

    def residual(x, collision=False):
        cur = decode(x)
        points, normals, _, poses = robot.tips(cur)
        terms = [(points - targets).ravel() * 1500,
                 (normals - desired).ravel() * normal_weight,
                 (cur[selected] - reference[selected]) * .03]
        if collision:
            terms.append(robot.ik_checker.optimization_clearance(poses, object_check=False) * 3000)
        return np.concatenate(terms)

    fit = least_squares(residual,
        np.clip(reference[selected], lower + 1e-7, upper - 1e-7),
        bounds=(lower, upper), max_nfev=45)
    base = decode(fit.x)
    checker = getattr(robot, 'ik_checker', None)
    if checker is None or checker.check(base, object_check=False)['passed']:
        return base
    fit = least_squares(lambda x: residual(x, True), fit.x,
        bounds=(lower, upper),
        x_scale=scale,
        diff_step=1e-4, max_nfev=45)
    coupled = decode(fit.x)
    if checker.check(coupled, object_check=False)['passed']:
        return coupled
    recovery=_recover_geometry_least_squares(lambda x:residual(x,True),base[selected],
        bounds=(lower,upper),x_scale=scale,
        max_nfev=45)
    recovered=decode(recovery.x)
    if checker.check(recovered,object_check=False)['passed']:return recovered
    return base

def close_ik(robot, q, targets, normal_weight=1.0, held_fingers=()):
    key = (id(robot), id(getattr(robot, 'ik_checker', None)), tuple(robot.contact_links), robot.contact_points.tobytes(), robot.contact_normals.tobytes(), np.asarray(q, dtype=float).tobytes(), np.asarray(targets, dtype=float).tobytes(), float(normal_weight), tuple(sorted(held_fingers)))
    if key not in _S6_IK_CACHE:
        _S6_IK_CACHE[key] = solve_close_ik(robot, q, targets, normal_weight, held_fingers)
    return _S6_IK_CACHE[key].copy()

class S9FrameInbox:

    def __init__(self, max_age_s=0.1):
        self.latest = None
        self.max_age_s = max_age_s
        self.counts = dict(new=0, duplicate=0, late=0, missing=0, future=0, stale_stop=0)

    def select(self, observation):
        o = dict(observation)
        c = o.get('image_state')
        frames = o.get('fingereye')
        valid = c is not None and frames and (len({v.get('frame_id') for v in frames.values()}) == 1)
        if not valid:
            self.counts['missing'] += 1
        elif c['step'] > o['step']:
            self.counts['future'] += 1
        elif self.latest is not None and c['step'] < self.latest[0]['step']:
            self.counts['late'] += 1
        elif self.latest is not None and c['step'] == self.latest[0]['step']:
            self.counts['duplicate'] += 1
        else:
            if any((f['capture_step'] != c['step'] for f in frames.values())):
                raise ValueError('unpaired image state')
            self.latest = (c, frames)
            self.counts['new'] += 1
        if self.latest is None or o['time_s'] - self.latest[0]['time_s'] > self.max_age_s + 1e-10:
            self.counts['stale_stop'] += 1
            raise RuntimeError('no valid image within maximum age; safe stop')
        o['image_state'], o['fingereye'] = self.latest
        return o

def s5_note(ctx, key, value):
    ctx.note(json.dumps({key: value}, allow_nan=False))

def initialize_state(ctx):
    obs = ctx.observe()
    robot = Robot()
    mode = ctx.robot_description.get('contact_mode',S11_CONFIG['fingers'])
    robot.configure_contacts(len(robot.finger_names))
    info = _S3_ESTIMATE(obs)
    checker = SelfAwareGeometry(robot, info)
    initial = np.clip(np.asarray(obs['actual_q']), robot.lo + 1e-7, robot.hi - 1e-7)
    if not checker.check(initial)['passed']:
        raise RuntimeError('declared initial hand pose fails original geometry guard')
    before = np.asarray(obs['actual_q'])
    obs = ctx.step(initial, steps=24, phase='hand_initialization')
    s5_note(ctx, 'cross_hand_initialization', dict(commanded_q=initial.tolist(), before_q=before.tolist(), actual_q=obs['actual_q'], actual_qvel=obs['actual_qvel'], step=obs['step'], check=checker.check(np.asarray(obs['actual_q'])), grasp_attempt=False))
    volume = _S3_VOLUME(robot, ctx.robot_description['fingereye_calibration'], info)
    rgb = np.load(obs['initial_overhead']['rgb_path'])
    hue = initial_hue(rgb)
    return dict(hand=robot.description, ctx=ctx, obs=obs, robot=robot, info=info, volume=volume, checker=checker, last=np.asarray(obs['actual_q']).copy(), hue=hue, attempt=1, squeeze=np.full(len(robot.contact_points), 0.0005), lift_reports=[], hold_reports=[], started=time.monotonic())


def measured_speed_limits(robot):
    """Palm task rates and digit actuator rates have different meanings."""
    description=robot.description
    declared=np.asarray(description.urdf_velocity,dtype=float)
    kinds=np.asarray(description.joint_types)
    if declared.shape!=robot.lo.shape or kinds.shape!=robot.lo.shape:
        raise ValueError('URDF velocity order does not match command order')
    fallback=np.where(kinds=='prismatic',.15,1.5)
    limits=np.where(np.isfinite(declared)&(declared>0.),declared,fallback)
    translation=np.asarray(robot.base_indices[:3],dtype=int)
    rotation=np.asarray(robot.base_indices[3:],dtype=int)
    limits[translation]=np.minimum(limits[translation],.15)
    limits[rotation]=np.minimum(limits[rotation],1.5)
    return limits


def dispatch_checked_step(s, q, n, phase, object_check=False):
    if not 1 <= n <= 24:
        raise ValueError('each dispatch must contain 1..24 physical steps')
    if s['obs']['step'] + n > 24000 or time.monotonic() - s['started'] > 2300:
        raise RuntimeError('finite episode budget')
    q = np.asarray(q)
    robot = s['robot']
    def measured_guard():
        actual = np.asarray(s['obs']['actual_q'], dtype=float)
        speed = np.asarray(s['obs']['actual_qvel'], dtype=float)
        shape_valid = actual.shape == speed.shape == robot.lo.shape
        finite = bool(shape_valid and np.isfinite(np.r_[actual, speed]).all())
        if not finite:
            s5_note(s['ctx'], 's5_measured_stop', dict(reason='nonfinite_or_invalid_measured_state', phase=phase, step=s['obs']['step']))
            raise RuntimeError('measured joint instability: invalid state')
        limits=measured_speed_limits(robot)
        excessive_speed=bool(np.any(abs(speed)>limits))
        if excessive_speed:
            s5_note(s['ctx'], 's5_measured_stop', dict(reason='measured_native_robot_speed', phase=phase, step=s['obs']['step'], actual_q=actual.tolist(), actual_qvel=speed.tolist(), max_translation_m_s=0.15, max_palm_angular_rad_s=1.5, per_joint_velocity_limits=limits.tolist(), digit_rate_source='URDF limit velocity in command order'))
            raise RuntimeError('measured joint instability: ' + phase)
    # Planning projection precision is not a physical servo-state tolerance.
    # Retain finite-state and existing speed protection in every phase.
    # Candidate recovery must never continue a numerically unstable robot.
    measured_guard()
    last = s['last']
    posture_phases=('s5_translate','s5_descend','s5_close','s5_close_observe','s5_preload_adjust','s5_preload_hold','s5_proof','s5_lift','s5_hold','s13_preload_recovery')
    if phase in posture_phases and hasattr(robot,'grasp_posture') and not robot.grasp_posture(q)['passed']:
        raise RuntimeError('vertical grasp task posture: '+phase)
    check = s['checker'].check(q, object_check=object_check)
    rate = np.abs(q - last) / (n / 120)
    if not check['passed'] or np.any(q < robot.lo) or np.any(q > robot.hi) or (rate[:3].max() > 0.14) or (rate[3:].max() > 1.4):
        s5_note(s['ctx'], 's5_guard', dict(phase=phase, check=check, rate=rate.tolist(), step=s['obs']['step']))
        raise RuntimeError('original geometry/joint/rate guard: ' + phase)
    while n:
        # The context already sends 6-step control commands. Inspect each
        # returned 20 Hz measured sample, rather than only the last of four.
        count = min(6, n)
        if s.get('pending_rgb_command_comparison') and np.max(abs(q-np.asarray(s['last'])))>1e-7:
            comparison=s.pop('pending_rgb_command_comparison')
            comparison.update(step=s['obs']['step'],phase=phase,first_different_command_q=q.tolist(),
                current_measured_q=s['obs']['actual_q'],actual_command_dispatched=True)
            s5_note(s['ctx'],'rgb_changed_command',comparison)
        s['obs'] = s['ctx'].step(q, steps=count, phase=phase)
        n -= count
        measured_guard()
        # Retain MOVING exposure-paired raw RGB before closure, rather than
        # just isolated stationary end views with large optical-flow jumps.
        if (phase.startswith('observe_') or phase in ('s5_descend','s5_translate')) and not s.get('actual_grasps',0):
            exposure=s['obs'].get('image_state') or {}
            last_capture=s.get('raw_motion_capture_step',-24)
            if exposure.get('step',-1)>=last_capture+12 and not s['obs'].get('rgb_temporarily_invalid'):
                from rgb_surface import retain_frames
                _,raw_frames=s['volume'].frames(s['obs'])
                retain_frames(s['volume'],raw_frames,exposure['step'])
                s['raw_motion_capture_step']=exposure['step']
        # A missing image must not hide the just-returned encoder state. Keep
        # the checked target fixed and acquire a fresh exposure before the
        # policy may use vision or send the next motion command.
        if s['obs'].get('rgb_temporarily_invalid'):
            wait_start=int(s['obs']['step'])
            while s['obs'].get('rgb_temporarily_invalid') and int(s['obs']['step'])-wait_start<240:
                hold_check=s['checker'].check(q,object_check=object_check)
                if not hold_check['passed']:raise RuntimeError('invalid RGB hold geometry')
                if int(s['obs']['step'])+6>24000:raise RuntimeError('finite episode budget')
                s['obs']=s['ctx'].step(q,steps=6,phase='s5_invalid_rgb_hold')
                measured_guard()
            s5_note(s['ctx'],'s5_invalid_rgb_reobservation',dict(
                started_step=wait_start,step=s['obs']['step'],
                recovered=not s['obs'].get('rgb_temporarily_invalid',False),
                target_q=q.tolist(),actual_q=s['obs']['actual_q']))
            if s['obs'].get('rgb_temporarily_invalid'):
                raise RuntimeError('RGB unavailable after bounded safe observation')
        if phase in posture_phases and hasattr(robot,'grasp_posture') and not robot.grasp_posture(np.asarray(s['obs']['actual_q']),measured=True)['passed']:
            s5_note(s['ctx'],'vertical_grasp_measured_stop',dict(step=s['obs']['step'],phase=phase,posture=robot.grasp_posture(np.asarray(s['obs']['actual_q']),measured=True)))
            raise RuntimeError('measured vertical grasp task posture: '+phase)
        if True and phase in ('s5_close', 's5_close_observe', 's5_preload_adjust', 's5_preload_hold', 's13_preload_recovery'):
            tracking = q - np.asarray(s['obs']['actual_q'])
            s.setdefault('servo_samples', []).append(dict(step=s['obs']['step'], phase=phase, frame_id=s9_frame(s['obs']), target_q=q.tolist(), actual_q=s['obs']['actual_q'], actual_qvel=s['obs']['actual_qvel'], tracking_error=tracking.tolist()))
    s['last'] = q.copy()
    return s['obs']

def _s5_motion_path(start, target, n, phase):
    """One interpolation/rate rule for planning and real closure commands."""
    start, target = np.asarray(start), np.asarray(target)
    if phase == 's5_close':
        delta = abs(target - start)
        duration = 1.875 * max(float(delta[:3].max()) / .06, float(delta[3:].max()) / .8)
        n = max(12, int(np.ceil(duration * 120 / 6)) * 6)
    elif phase == 's5_preload_adjust':
        n = _s3_steps(target - start, minimum=24, translation=.06, joint=.8)
    else:
        n = max(n, _s3_steps(target - start, minimum=n, translation=.06, joint=.8))
    return smooth_segment(start.copy(), target, n, phase)


def _s5_initial_close_motion(robot, checker, initial, q, points, inward):
    """Shared task-space resolution, original target and path guard.

    Half the smallest selected static pad radius sets numerical resolution;
    it is not a contact/success threshold. Preserve palm translation and the
    nominal q used by every original close_ik request. No hand identity branch.
    """
    initial = np.asarray(initial, float)
    start_points = robot.tips(initial)[0]
    resolution = .5 * min(patch['support_radius_m'] for patch in robot.selected_patches)
    refusals = []
    for amount in [.0005 / 2**i for i in range(8)] + [0.]:
        goal = points + inward * amount
        target = close_ik(robot, q, goal)
        count = max(1, int(np.ceil(np.max(np.linalg.norm(goal - start_points, axis=1)) / resolution)))
        nodes, previous = [], initial.copy()
        for index in range(1, count + 1):
            # The final target is the original exact close_ik result.
            node = target if index == count else close_ik(robot, q,
                start_points + (goal - start_points) * (index / count))
            nodes.extend(_s5_motion_path(previous, node, 24, 's5_close'))
            previous = node
        audit = _s12_path_gate(robot, checker, initial, nodes, object_check=False)
        # The first approach-to-contact ramp needs the same whole-hand freedom
        # as later increments. An idle finger cannot forbid a feasible pinch
        # solely because the old preview held all unused joints fixed.
        if (not audit['passed'] and len(robot.unused_finger_indices)
                and audit['first_rejection']['gate']=='clearance_collision'):
            repaired=[];current=initial.copy();protected=set();repairs=[]
            deadline=min(540.,time.process_time()+12.)
            for index in range(1,count+1):
                reference=_s5_close_reference(robot,q,current)
                contact_goal=start_points+(goal-start_points)*(index/count)
                endpoint=close_ik(robot,reference,contact_goal)
                segment,detail=_s5_incremental_close_plan(robot,checker,current,current,endpoint,
                    n=24,phase='s5_close',cpu_deadline=deadline,protected_idle_links=protected)
                repairs.append(detail)
                if not detail['passed']:break
                repaired.extend(segment);current=np.asarray(segment[-1][0])
                protected.update(detail.get('idle_links',()))
            else:
                final=_s5_close_path_audit(robot,checker,initial,initial,repaired,idle_links=protected)
                if final['passed']:
                    nodes,audit=repaired,dict(final,initial_unused_repair=repairs,
                        idle_links=sorted(protected))
        audit.update(task_space_resolution_m=resolution, task_space_segments=count,
            task_space_start_points_world_m=start_points.tolist(),
            task_space_goal_points_world_m=goal.tolist(),
            task_space_base='same nominal q; original palm attitude and variables')
        if audit['passed']:
            return nodes, amount, dict(audit, initial_squeeze_m=amount,
                backtracking_refusals=refusals)
        refusals.append(dict(squeeze_m=amount, audit=audit))
    return [], None, dict(audit, initial_squeeze_m=None, backtracking_refusals=refusals)


def _s5_unused_links(robot):
    _, paths = robot.description.discover_finger_chains()
    joints = {robot.names[i] for i in robot.unused_finger_indices}
    return {link for link, ancestors in paths.items() if joints.intersection(ancestors)}


def _s5_close_path_audit(robot, checker, actual, last_command, nodes,
                         *, idle_links=(), nominal=None):
    """Original full-node guards, both connections, and dispatch rate limits.

    Only a repaired path adds the idle-body RGB check; selected contacting
    chains retain the original closure exemption. Never modify cached reports.
    """
    audit = _s12_path_gate(robot, checker, last_command, nodes, object_check=False)
    if not audit['passed']:
        return audit
    measured = _s12_path_gate(robot, checker, actual, nodes, object_check=False)
    if not measured['passed']:
        return dict(measured, connection='current_measured_q')
    max_point, max_normal = 0., 0.
    for origin in (last_command, actual):
        previous = np.asarray(origin)
        for index, (q, steps, phase) in enumerate(nodes):
            q = np.asarray(q)
            rate = abs(q - previous) / (steps / 120.)
            if rate[:3].max() > .14 or rate[3:].max() > 1.4:
                return dict(audit, passed=False, first_rejection=dict(
                    node=index, gate='dispatch_velocity', phase=phase,
                    connection='command' if origin is last_command else 'measured',
                    rate=rate.tolist()))
            previous = q
    for index, (q, _, _) in enumerate(nodes):
        if idle_links:
            full = checker.check(q, object_check=True)
            hits = [hit for hit in full['object_collisions']
                    if hit in idle_links]
            if hits:
                return dict(audit, passed=False, first_rejection=dict(
                    node=index, gate='unused_RGB_object_collision', collisions=hits))
        if nominal is not None:
            p, n = robot.tips(q)[:2]
            p0, n0 = robot.tips(nominal[index][0])[:2]
            max_point = max(max_point, float(np.max(abs(p-p0))))
            max_normal = max(max_normal, float(np.max(abs(n-n0))))
    if max(max_point, max_normal) > 1e-10:
        return dict(audit, passed=False, first_rejection=dict(
            gate='unused_joint_changes_selected_pad', point_delta_m=max_point,
            normal_delta=max_normal))
    return dict(audit, measured_connection_passed=True,
                max_selected_pad_delta_m=max_point, max_selected_normal_delta=max_normal)


def _s5_incremental_close_plan(robot, checker, start, last_command, target,
                               n=60, phase='s5_preload_adjust', cpu_deadline=None,
                               protected_idle_links=()):
    """Repair a refused closure path using only URDF unused-joint freedom.

    Keep every active/base coordinate and original time slot. Optimize all
    idle joints together over all nodes, then apply exact guards. This is a
    geometric path proposal, not a contact or support assertion.
    """
    started = time.process_time()
    deadline = min(540., cpu_deadline if cpu_deadline is not None else 540.)
    nominal = _s5_motion_path(last_command, target, n, phase)
    original = (_s5_close_path_audit(robot, checker, start, last_command, nominal,
                                    idle_links=protected_idle_links)
                if protected_idle_links else
                _s12_path_gate(robot, checker, last_command, nominal, object_check=False))
    original.update(unused_repair=False, search_cpu_s=0.)
    if protected_idle_links:original['idle_links']=sorted(protected_idle_links)
    unused = np.asarray(robot.unused_finger_indices, int)
    if original['passed'] or not len(unused) or not nominal:
        return nominal, original
    if original['first_rejection']['gate'] not in ('clearance_collision','unused_RGB_object_collision'):
        return nominal, original
    if time.process_time() >= deadline:
        return nominal, dict(original, repair_status='cpu_reserve')
    idle_links = _s5_unused_links(robot)
    elapsed = np.cumsum([steps for _, steps, _ in nominal], dtype=float)
    t = elapsed / elapsed[-1]
    beta = 10*t**3 - 15*t**4 + 6*t**5
    values = np.asarray([q for q, _, _ in nominal])
    lower = np.max((robot.lo[unused] + 1e-7 - values[:, unused])/beta[:, None], axis=0)
    upper = np.min((robot.hi[unused] - 1e-7 - values[:, unused])/beta[:, None], axis=0)
    if np.any(lower >= upper):
        return nominal, dict(original, repair_status='no_unused_joint_interval')
    ranges = np.maximum(robot.hi[unused]-robot.lo[unused], 1e-7)

    def decode(offset):
        nodes = []
        for b, (q, steps, label) in zip(beta, nominal):
            cur = np.asarray(q).copy()
            cur[unused] += b*offset
            nodes.append((cur, steps, label))
        return nodes

    def residual(offset):
        if time.process_time() >= deadline:
            raise TimeoutError('existing closure search CPU reserve')
        nodes = decode(offset)
        terms = []
        previous = np.asarray(last_command)
        for q, steps, _ in nodes:
            if time.process_time() >= deadline:
                raise TimeoutError('existing closure search CPU reserve')
            poses = robot.fk(q)
            clearance = checker.optimization_clearance(poses, object_check=True).copy()
            # optimization_clearance orders table, self-pair and object terms.
            # Keep all table/self terms; only idle object terms are applicable.
            count = len(checker.names)
            mask = np.array([link in idle_links for link in checker.names])
            clearance[-count:] *= mask
            terms.append(clearance*3000)
            terms.append(np.maximum(abs(q-previous)/(steps/120.)-1.4, 0.)[unused])
            previous = q
        terms.append(.03*(offset/ranges)/np.sqrt(len(unused)))
        return np.concatenate(terms)

    try:
        fit = least_squares(residual, np.clip(np.zeros(len(unused)), lower+1e-9, upper-1e-9),
                            bounds=(lower, upper), diff_step=1e-4, max_nfev=30,
                            x_scale=np.minimum(ranges, .3))
        repaired = decode(fit.x)
        if time.process_time() >= deadline:
            raise TimeoutError('existing closure search CPU reserve')
        audit = _s5_close_path_audit(robot, checker, start, last_command, repaired,
                                    idle_links=idle_links, nominal=nominal)
        if time.process_time() >= deadline:
            raise TimeoutError('existing closure search CPU reserve')
    except TimeoutError:
        return nominal, dict(original, repair_status='cpu_reserve',
                             search_cpu_s=time.process_time()-started)
    audit.update(unused_repair=bool(audit['passed']), original_refusal=original,
        repair_status='accepted' if audit['passed'] else 'exact_path_refused',
        unused_joints=[robot.names[i] for i in unused], idle_links=sorted(idle_links),
        endpoint_offset_rad=fit.x.tolist(), search_cpu_s=time.process_time()-started,
        total_physics_steps=int(elapsed[-1]), original_physics_steps=int(elapsed[-1]),
        numerical_source='existing mesh clearance residual; normalized mean idle motion; 30 nfev',
        checked_scope='all original command nodes, not a continuous collision proof')
    return (repaired if audit['passed'] else nominal), audit


def _s5_close_reference(robot, nominal, current):
    reference = np.asarray(nominal).copy()
    reference[robot.unused_finger_indices] = np.asarray(current)[robot.unused_finger_indices]
    return reference


def _s5_servo_preview(robot, checker, initial, q, points, inward):
    """Preview the common servo ramp; stop before a forbidden squeeze.

    The cap and increments are inherited development assumptions. Geometry can
    shorten the admissible ramp but never license an intersection. Real feedback
    may choose a different per-finger vector, checked separately before dispatch.
    """
    current=np.asarray(initial).copy();stop=None
    tail,amount,first=_s5_initial_close_motion(robot,checker,current,q,points,inward)
    if not first['passed']:return [],first
    checks=[first];current=np.asarray(tail[-1][0]);protected_idle_links=set()
    for number in range(15):
        if amount >= S5_CAP:break
        previous_amount=amount
        amount=min(S5_CAP,amount+(.00025 if number == 0 else .00035))
        reference=_s5_close_reference(robot,q,current)
        target=close_ik(robot,reference,points+inward*amount)
        deadline=min(540.,getattr(robot,'surface_search_start_cpu',time.process_time())+
            getattr(robot,'candidate_cpu_budget_s',25.))
        nodes,audit=_s5_incremental_close_plan(robot,checker,current,current,target,
            n=24,cpu_deadline=deadline,protected_idle_links=protected_idle_links)
        if not audit['passed']:
            stop=dict(squeeze_m=amount,audit=audit)
            break
        checks.append(audit);tail+=nodes;current=np.asarray(nodes[-1][0])
        protected_idle_links.update(audit.get('idle_links',()))
    lift=_s5_height_target(robot, current, current, .03)
    nodes=_s5_motion_path(current,lift,300,'s5_lift')
    audit=_s12_path_gate(robot,checker,current,nodes,object_check=False)
    checks.append(audit);tail+=nodes
    return tail,dict(passed=all(c['passed'] for c in checks),
        min_table_clearance_m=min(c['min_table_clearance_m'] for c in checks),
        first_rejection=next((c['first_rejection'] for c in checks if not c['passed']),None),
        achievable_squeeze_m=float(amount if stop is None else previous_amount),
        squeeze_stop=stop,checked_nodes=sum(c['checked_nodes'] for c in checks),
        initial_close=first,
        source='same _s5_motion_path and close_ik as actual servo',
        uncertainty='nominal equal squeeze; every live asymmetric proposal checked before send')


S12_RESERVE_STRESS_FRACTION = .70

def _s12_post_contact_reserve(robot, candidate):
    """URDF-only directional command reserve at a declared closure stress.

    This ranks existing joint palm/contact solutions. It neither measures
    contact nor changes the per-digit nominal target cap or live guard.
    """
    import digit_motion as feedback
    checker=robot.ik_checker
    inward=np.asarray(candidate['inward']);q=np.asarray(candidate['q'])
    offset=S5_CAP*S12_RESERVE_STRESS_FRACTION
    stress=close_ik(robot,q,robot.tips(q)[0]+inward*offset)
    base=checker.check(stress,object_check=False)
    rows=[]
    for digit in range(len(inward)):
        state=dict(robot=robot,checker=checker,c=candidate,last=stress.copy(),
                   squeeze=np.full(len(inward),offset))
        points=robot.tips(stress)[0];accepted=0.;reason=None
        if base['passed']:
            for _ in range(16):
                target,report=feedback.correction(globals(),state,digit)
                if target is None:reason=report;break
                accepted+=report['desired_advance_m']
                state['squeeze'][digit]+=report['desired_advance_m'];state['last']=target
        advance=float((robot.tips(state['last'])[0][digit]-points[digit])@inward[digit])
        rows.append(dict(digit=digit,legal_requested_feed_m=accepted,
                         legal_FK_feed_m=advance,first_refusal=reason))
    return dict(stress_offset_m=offset,stress_fraction=S12_RESERVE_STRESS_FRACTION,
                base_geometry_passed=base['passed'],digits=rows,
                minimum_legal_FK_feed_m=min(r['legal_FK_feed_m']for r in rows),
                inputs='candidate palm/contact q, measured start used by existing IK, URDF collision meshes, online sidewall directions; no object truth',
                scope='planning preference at 70 percent nominal-offset cap; no contact or force certificate')

def s11_contact_quality(robot, candidate, initial):
    meta = candidate['meta']
    meta['post_contact_correction_reserve']=_s12_post_contact_reserve(robot,candidate)
    errors = np.asarray(meta.get('per_finger_error_m', [meta['error_m']] * len(candidate['points'])))
    normals = np.asarray(meta['normal_error_rad'])
    points = candidate['points']
    axis = candidate['inward'][0]
    tangent = np.cross([0.0, 0.0, 1.0], axis)
    span = float(np.ptp(points @ tangent))
    time_s = sum(n for _, n, _ in candidate['prefix'] + candidate.get('close_route', [])) / 120
    clearance = float(meta['endpoint']['table_clearance_m'])
    terms = dict(mean_position=float(np.mean(errors / 0.0008)), mean_normal=float(np.mean(normals / 0.5)), uncertainty_m=0.0015, tangent_span_m=span, min_table_clearance_m=clearance, planned_motion_s=time_s, per_finger_error_m=errors.tolist(), all_fingers_passed=bool(np.all(errors < 0.0008) and np.all(normals < 0.5)), support_scope='geometric spread only; friction and forces not measured')
    score = terms['mean_position'] + terms['mean_normal'] + 0.02 * time_s + 0.001 / max(clearance, 0.00065) - min(span / 0.01, 1.0) * 0.2
    return (score, terms)

def s12_task_quality(robot, candidate, info):
    """Same world-frame tasks/COM assumption for both groups, no private inputs."""
    from grasp_mechanics import task_wrench_margin
    q = candidate['q']
    count = len(candidate['points'])
    indices = robot.active_finger_indices
    jacobian = np.zeros((3 * count, len(indices)))
    for column, index in enumerate(indices):
        plus = q.copy()
        minus = q.copy()
        plus[index] += 1e-06
        minus[index] -= 1e-06
        jacobian[:, column] = ((robot.tips(plus)[0] - robot.tips(minus)[0]) / 2e-06).ravel()
    limits = {joint.get('name'): float(joint.find('limit').get('effort', 'inf')) for joint in ET.parse(robot.urdf_path).getroot().findall('joint') if joint.find('limit') is not None}
    effort = np.array([limits.get(robot.names[i], np.inf) for i in indices])
    actual_points,actual_normals,_,_=robot.tips(q)
    intent=ContactIntent(robot,candidate['meta']['targets'],candidate['inward'],info)
    points=intent.goals(actual_points)
    parameters = dict(S11_CONFIG['task_wrench'])
    sigma = parameters.pop('position_sigma_m', 0.00025)
    parameters.pop('margin_tolerance', None)
    models=[patch['contact_model'] for patch in robot.selected_patches]
    parameters.update(friction=[m['friction_coefficient'] for m in models],max_normal_force=[m['normal_force_limit_n'] for m in models],pad_radius_m=[r['support_radius_m'] for r in robot.selected_patches])
    parameters['pad_radius_m']=intent.support_radii(actual_points,parameters['pad_radius_m']).tolist()
    candidate['meta']['realized_contact_geometry']=dict(points_m=actual_points.tolist(),
        projected_points_m=points.tolist(),hand_normals=actual_normals.tolist(),
        object_normals=np.asarray(intent.normals).tolist(),support_radius_m=parameters['pad_radius_m'],
        ik_error_m=np.linalg.norm(actual_points-points,axis=1).tolist())
    if 'contact_supported_radius_m' in candidate['meta']:
        parameters['pad_radius_m']=np.minimum(parameters['pad_radius_m'],candidate['meta']['contact_supported_radius_m']).tolist()
    common = dict(reference=np.asarray(info.get('center_of_mass_world_m', info['center'])), torque_map=jacobian.T, effort_limits=effort, **parameters)
    nominal = task_wrench_margin(points, np.asarray(intent.normals), **common)
    robust = task_wrench_margin(points, np.asarray(intent.normals), covariances=np.tile(np.eye(3) * sigma ** 2, (count, 1, 1)), **common)
    return dict(nominal=nominal, robust=robust, contact_models=models, position_sigma_m=sigma, classification='conditional_load_model_not_physical_certificate', measured_force_available=False)

def s12_select_contacts(s, candidate):
    count = len(candidate['points'])
    s['robot'].select_pair(candidate['meta']['contact_fingers'],candidate['meta']['hand_contact_regions'])
    s['robot'].configure_contacts(count)
    apply_contact_geometry(s['robot'],candidate['meta'])
    s['hand'] = s['robot'].description
    s['squeeze'] = np.full(count, 0.0005)
    candidate['meta']['rgb_contact_pose']=np.asarray(s['info'].get('rgb_pose_matrix',np.eye(4))).tolist()
    s5_note(s['ctx'], 's12_candidate_command_binding', dict(attempt=s['attempt'], step=s['obs']['step'], frame_id=s9_frame(s['obs']), contact_count=count, candidate_id=candidate['meta'].get('candidate_id'), actual_q=s['obs']['actual_q'], planned_q=candidate['q'].tolist(), task_quality=candidate['meta'].get('task_quality'), selected_patches=s['robot'].selected_patches, approach_first_command=np.asarray(candidate['prefix'][0][0]).tolist() if candidate['prefix'] else None))

def s12_order_candidates(candidates, tolerance=.1):
    return sort_task_candidates(candidates,tolerance)


def prioritize_replan_surface_schedule(schedule, group, previous):
    """Revisit one prior patch/facet slot; retain every other search row.

    This is a scheduling hint on the new RGB envelope. The slot is an ordinal
    in the newly ranked surfaces, not permission to reuse old targets or paths.
    Missing or incompatible metadata leaves the original schedule unchanged.
    """
    rows=list(schedule)
    if not previous or tuple(previous.get('contact_fingers',()))!=tuple(group):
        return rows,False
    regions=previous.get('hand_contact_regions')
    offset=previous.get('surface_offset')
    if regions is None or offset is None:
        return rows,False
    for index,(_,ids,surface_offset) in enumerate(rows):
        if tuple(ids)==tuple(regions) and surface_offset==offset:
            return [rows[index]]+rows[:index]+rows[index+1:],True
    return rows,False


def expanded_contact_candidates(s, robot, info, prior, checker, initial, axes, heights, shift, geometry_source, **kwargs):
    import itertools
    preferred_static=kwargs.pop('preferred_static',False)
    planning_deadline=min(540.,float(kwargs.pop('planning_deadline_cpu',540.)))
    robot.region_normal_weight=12. if preferred_static else 2.5
    robot.region_max_sets=4096 if preferred_static else 48
    replanning=kwargs.pop('replanning',False)
    previous=s.get('c',{}).get('meta') if replanning and not kwargs.get('refinement') else None
    robot.ik_checker=checker
    robot.planning_note=lambda key,value:s5_note(s['ctx'],key,value)
    robot.rank_progress=lambda:planning_progress(robot,'contact_region_ranking')
    mode=s['ctx'].robot_description.get('contact_mode',S11_CONFIG['fingers'])
    counts={'two':(2,),'three':(3,),'auto':(2,3)}[mode]
    groups_by_count={n:[g for g in itertools.combinations(robot.catalog,n) if task_contact_group(g)] for n in counts}
    groups=[]
    for i in range(max(map(len,groups_by_count.values()),default=0)):
        for n in counts:
            if i<len(groups_by_count[n]):groups.append(groups_by_count[n][i])
    if s.get('group_priority') and not kwargs.get('refinement') and not preferred_static:
        priorities={tuple(group):i for i,group in enumerate(s['group_priority'])}
        groups.sort(key=lambda group:priorities.get(tuple(group),len(priorities)))
    if kwargs.get('refinement'):
        groups=[tuple(s['c']['meta']['contact_fingers'])]
    s5_note(s['ctx'],'cross_group_enumeration',dict(mode=mode,groups=[list(g) for g in groups],
        allowed_counts=list(counts),source='declared contact catalog; common two/three execution',actual_closures=s['attempt']-1))
    accepted,rejected=[],[]
    schedule_audits=[]
    started=time.process_time();started_wall=time.perf_counter()
    # Counts get equal budget, groups within one count share that allocation.
    group_budget={n:180./max(1,len(counts))/max(1,len(gs)) for n,gs in groups_by_count.items()}
    for group in groups:
        if time.process_time()>=planning_deadline:break
        robot.select_pair(group);robot.configure_contacts(len(group))
        group_start=time.process_time();robot.candidate_cpu_budget_s=group_budget[len(group)]
        region_hints={}
        if kwargs.get('refinement'):
            regions=[tuple(s['c']['meta']['hand_contact_regions'])]
        else:
            default=robot.contact_region_indices
            domains=[]
            for name,options in zip(robot.finger_names,robot.patch_options):
                static=[i for i,option in enumerate(options)if option.get('geometry_class')=='terminal_body_mesh_patch'] if robot.catalog[name].get('geometry_class')=='legacy_static_contact_surface' else []
                domains.append(static if preferred_static and static else list(range(len(options))))
            all_regions=itertools.product(*domains)
            regions=list(all_regions)
            regions.sort(key=lambda ids:-sum(float(robot.patch_options[i][k]['point']@robot.contact_distals[i]) for i,k in enumerate(ids)))
            robot.region_rank_deadline=min(520.,planning_deadline,time.process_time()+(90. if preferred_static else min(8.,group_budget[len(group)]/2)))
            regions,region_priority=rank_region_tuples(robot,prior,info,regions,axes,heights,task_wrench=S11_CONFIG['task_wrench'])
            if region_priority.get('region_scores'):
                corrected,source_domain=source_domain_corrected_rank(robot,prior,info,
                    region_priority['region_scores'][:12],axes,heights,grasp_seed=grasp_seed)
                polished={tuple(row['regions']) for row in corrected}
                regions=[tuple(row['regions']) for row in corrected]+[ids for ids in regions if ids not in polished]
                region_priority.update(region_scores=corrected+region_priority['region_scores'][12:],source_domain_correction=source_domain,
                    approximation='one finite-source projection and common upright+yaw palm refit at each retained static seed/target; original table/task priority classes; ranking only, original IK bank and hard guards unchanged')
            region_hints={tuple(row['regions']):row for row in region_priority.get('region_scores',[])}
            s5_note(s['ctx'],'cross_region_reachability',dict(fingers=list(group),**region_priority))
        schedule,promoted=prioritize_replan_surface_schedule(region_surface_schedule(regions),group,previous)
        if previous and tuple(previous.get('contact_fingers',()))==tuple(group):
            s5_note(s['ctx'],'cross_replan_schedule',dict(fingers=list(group),
                regions=previous.get('hand_contact_regions'),surface_offset=previous.get('surface_offset'),
                promoted=promoted,group_budget_cpu_s=group_budget[len(group)],
                scope='new RGB surface search and unchanged endpoint/full-path checks; no stale command reuse'))
        # A planning refusal spends search time, never a physical grasp. Resume
        # at the next static region/facet tuple on another search round, rather
        # than repeating the first expensive IK until the episode ends.
        progress=s.setdefault('contact_search_progress',{})
        progress_key=tuple(group)
        resume=not kwargs.get('refinement') and not replanning
        visited=progress.setdefault(progress_key,set()) if resume else set()
        visited_before=len(visited)
        admitted=0
        for slot,(region_number,region_ids,surface_offset) in enumerate(schedule):
            search_tuple=(tuple(region_ids),surface_offset)
            if search_tuple in visited:continue
            if time.process_time()>=planning_deadline:break
            remaining=min(planning_deadline-time.process_time(),group_budget[len(group)]-(time.process_time()-group_start))
            if remaining<=0:break
            if resume:visited.add(search_tuple)
            admitted+=1
            robot.select_regions(region_ids)
            robot.surface_variant_offset=surface_offset
            robot.surface_variant_count=1
            # One facet per pad assignment on this pass; preserve the same
            # group allocation while allowing other contact faces to be tried.
            robot.candidate_cpu_budget_s=max(.1,min(remaining,group_budget[len(group)]/max(1,min(len(regions),6))))
            choices,failures=_s3_candidates_on_axes(robot,info,prior,checker,initial,axes,heights,shift,geometry_source,surface_hint=region_hints.get(tuple(region_ids)),**kwargs)
            for f in failures:f.update(contact_count=len(group),contact_fingers=list(group),hand_contact_regions=list(region_ids))
            rejected+=failures
            s5_note(s['ctx'],'cross_region_search',dict(pair=list(group),regions=list(region_ids),surface_offset=surface_offset,accepted=len(choices),
                rejections=[f.get('first_rejection') for f in failures],first_failures=[dict(first_rejection=f.get('first_rejection'),
                detail=f.get('first_rejection_detail'),q=f.get('q'),error_m=f.get('error_m'),normal_error_rad=f.get('normal_error_rad')) for f in failures],
                cpu_s=time.process_time()-group_start,budget_cpu_s=group_budget[len(group)]))
            for index,candidate in enumerate(choices):
                apply_contact_geometry(robot,candidate['meta'])
                if s99_candidate_key(candidate) in s.get('rejected_candidate_keys',set()):
                    rejected.append(dict(contact_count=len(group),reason='previously_refused_candidate',
                        contact_fingers=list(group),hand_contact_regions=list(region_ids)))
                    continue
                if any(old.get('fingers')==list(group) and old.get('regions')==list(region_ids) and np.asarray(old.get('local',[])).shape==robot.contact_points.shape and np.allclose(old['local'],robot.contact_points,rtol=0.,atol=.0002) and len(old['points'])==len(candidate['points']) and np.mean(np.linalg.norm(np.asarray(old['points'])-candidate['points'],axis=1))<.001 for old in s.get('tried_contacts',[])):
                    rejected.append(dict(contact_count=len(group),reason='already_physically_tried_placement'));continue
                score,terms=s11_contact_quality(robot,candidate,initial)
                task=s12_task_quality(robot,candidate,info)
                candidate['meta'].update(hand_contact_regions=list(region_ids),surface_offset=surface_offset,contact_fingers=list(group),contact_count=len(group),
                    selected_patches=[dict(patch) for patch in robot.selected_patches],quality_score=score,quality_terms=terms,task_quality=task,candidate_id=f"{s['attempt']}-{'+'.join(group)}-{region_number}-s{surface_offset}-{index}")
                accepted.append(candidate)
                _remember_verified_candidate(robot,candidate)
            if preferred_static and accepted:break
            if any(c['meta']['task_quality']['robust'].get('gravity_feasible',False)
                   and c['meta']['task_quality']['robust']['minimum_task_margin']>=1.
                   for c in choices if c['meta'].get('task_quality')):break
        schedule_audits.append(dict(fingers=list(group),
            schedule_slots=len(schedule), previously_visited_slots=visited_before,
            admitted_this_call=admitted,
            remaining_unvisited_slots=max(0,len(schedule)-len(visited)) if resume else None,
            reason='CPU/allocation/acceptable candidate may stop admission; unvisited is not rejected',
            group_cpu_s=time.process_time()-group_start,group_budget_cpu_s=group_budget[len(group)]))
        if preferred_static and accepted:break
    robot.surface_variant_offset=0;robot.surface_variant_count=12
    accepted=s12_order_candidates(accepted,S11_CONFIG['task_wrench'].get('margin_tolerance',.1))
    if accepted:
        robot.select_pair(accepted[0]['meta']['contact_fingers'],accepted[0]['meta']['hand_contact_regions'])
        robot.configure_contacts(len(accepted[0]['points']))
        apply_contact_geometry(robot,accepted[0]['meta'])
    elif s.get('c'):
        apply_contact_geometry(robot,s['c']['meta'])
    s5_note(s['ctx'],'s11_finger_selection',dict(step=s['obs']['step'],frame_id=s9_frame(s['obs']),mode=mode,
        selected=len(accepted[0]['points']) if accepted else None,ordered_candidate_ids=[c['meta']['candidate_id'] for c in accepted],
        candidates=[c['meta'] for c in accepted],rejected=rejected,actual_attempts=s['attempt']-1,
        candidate_rejections=len(rejected),search_schedule_audits=schedule_audits,
        planning_cpu_s=time.process_time()-started,planning_wall_s=time.perf_counter()-started_wall,
        selection_reason='same task load; robust margin >=1, reserve, motion',rank_reasons=[c['meta']['rank_reason'] for c in accepted]))
    return accepted,rejected


def _s12_rgb_contact_regions(info, axis, height_fractions, tangent_angles):
    """Ray/facet intersections of the public RGB envelope, not object truth.

    The initial overhead height is a hypothesis; only live FingerEye geometry
    warrants a visibility claim. Surface normals are piecewise hull normals.
    """
    cloud = np.asarray(info['collision_points'], dtype=float)
    from observed_surface import model
    surface=model(info)
    planes=None if surface is not None else ConvexHull(cloud).equations
    center = np.asarray(info['center'], dtype=float).copy()
    axis = np.asarray(axis, dtype=float)
    tangent = np.cross([0.0, 0.0, 1.0], axis)
    table = float(info['table_z'])
    top = float(cloud[:, 2].max())
    regions = []
    for number, (h, angle) in enumerate(zip(height_fractions, tangent_angles)):
        finger = str(number)
        sign = -1.0 if number == 0 else 1.0
        direction = sign * np.cos(angle) * axis + np.sin(angle) * tangent
        origin = center.copy()
        origin[2] = table + max(0.004, h * (top - table))
        if surface is not None:
            from rgb_local import hit as local_rgb_hit
            hit=local_rgb_hit(info,origin,direction)
            if hit is None:hit=surface.hit(origin,direction)
            if hit is None:return []
            normal=hit['normal'];point=hit['point']+normal*S5_RGB_CONTACT_STANDOFF_M
            regions.append(dict(finger=finger,point_world_m=point.tolist(),outward_normal_world=normal.tolist(),
                surface_vertices_m=hit['vertices'].tolist(),visibility='local public RGB boundary; no global convexification',
                position_uncertainty_m=float(info.get('position_uncertainty_m',.0015)),normal_uncertainty_rad=.15,
                height_fraction=float(h),angular_offset_rad=float(angle),facet=hit['face'],height_source=info.get('height_source')))
            continue
        denom = planes[:, :3] @ direction
        distance = -(planes[:, :3] @ origin + planes[:, 3]) / np.where(abs(denom) > 1e-12, denom, np.nan)
        eligible = np.flatnonzero((denom > 1e-08) & (distance >= 0))
        if not len(eligible):
            return []
        facet = int(eligible[np.argmin(distance[eligible])])
        normal = planes[facet, :3]
        point = origin + direction * distance[facet] + normal * S5_RGB_CONTACT_STANDOFF_M
        regions.append(dict(finger=finger, point_world_m=point.tolist(), outward_normal_world=normal.tolist(), visibility='RGB envelope hypothesis; side visibility not certified', position_uncertainty_m=0.0015, normal_uncertainty_rad=0.15, height_fraction=float(h), angular_offset_rad=float(angle), facet=facet, height_source='public RGB envelope; initial overhead height may be footprint prior'))
    return regions


def _s12_pair_sufficient(meta):
    task=meta.get('task_quality',{})
    model=task.get('nominal',{})
    return bool(model.get('lift_feasible') and model.get('minimum_task_margin',0.)>=1.)


def _s12_load_repair_candidates(s,robot,info,initial,candidates,rejected,retime):
    """Repair a task-weak contact arrangement on its finite observed surfaces.

    Forces are bounded Coulomb hypotheses used only to find better geometry.
    Independent task LP, joint effort, original mesh/path and physical proof
    still decide admission; no estimated force is sent to the actuators.
    """
    if not candidates or any(_s12_pair_sufficient(c['meta'])for c in candidates):return candidates
    deadline=min(490.,time.process_time()+28.)
    for old in list(candidates)[:2]:
        if time.process_time()>=deadline:break
        saved=old['meta']
        if saved.get('load_repair_considered'):continue
        saved['load_repair_considered']=True
        robot.select_pair(saved['contact_fingers'],saved['hand_contact_regions']);apply_contact_geometry(robot,saved)
        q0=np.asarray(old['q']);inward=np.asarray(old['inward']);count=len(inward)
        intent=ContactIntent(robot,saved['targets'],inward,info)
        normals=-np.asarray(intent.normals)
        tangent=[];second=[]
        for normal in normals:
            u=np.eye(3)[np.argmin(abs(normal))];u-=normal*(u@normal);u/=np.linalg.norm(u)
            tangent.append(u);second.append(np.cross(normal,u))
        tangent=np.asarray(tangent);second=np.asarray(second)
        models=[p['contact_model']for p in robot.selected_patches];task=S11_CONFIG['task_wrench']
        mu=np.maximum(0.,np.tan(np.arctan([m['friction_coefficient']for m in models])-task['normal_uncertainty']))
        caps=np.asarray([m['normal_force_limit_n']for m in models])
        mass=max(task['mass_range_kg']);gravity=mass*(np.array([0.,0.,-9.81])-np.asarray(task.get('lift_acceleration_m_s2',[0.,0.,.5])))
        load=max(np.linalg.norm(gravity),1e-8);center=np.asarray(info['center'])
        length=max(float(np.linalg.norm(np.ptp(np.asarray(old['points']),axis=0))),.0015)
        selected=np.r_[robot.base_indices,robot.active_finger_indices];encoded=robot.encode_upright(q0)
        lo,hi=robot.upright_bounds();nq=len(selected)
        lower=np.r_[lo[selected],np.tile([0.,-1.,-1.],count)]
        upper=np.r_[hi[selected],np.tile([1.,1.,1.],count)]
        def decode(x):
            z=encoded.copy();z[selected]=x[:nq];return robot.decode_upright(z)
        def residual(x,collision=False):
            q=decode(x);points,n,_,poses=robot.tips(q);contact=intent.goals(points)
            a=x[nq:].reshape(count,3);uv=a[:,1:]/np.maximum(1.,np.linalg.norm(a[:,1:],axis=1))[:,None]
            force=(a[:,0]*caps)[:,None]*(normals+mu[:,None]*(uv[:,0,None]*tangent+uv[:,1,None]*second))
            balance=np.r_[(force.sum(0)+gravity)/load,np.cross(contact-center,force).sum(0)/(load*length)]
            vertices=robot.vertices(poses)
            clearance=(s['checker'].optimization_clearance(poses)*3000 if collision else
                np.minimum(vertices[:,2]-s['checker'].table_z-.00065,0.)*5000/np.sqrt(len(vertices)))
            return np.r_[intent.residual(points),(n-inward).ravel()*2.5,balance*8.,
                (x[:nq]-encoded[selected])*.15,clearance]
        start=time.process_time();x0=np.r_[encoded[selected],np.tile([.5,0.,0.],count)]
        fit=least_squares(residual,np.clip(x0,lower+1e-7,upper-1e-7),bounds=(lower,upper),
            x_scale=np.r_[np.where(np.isin(selected,robot.base_indices[:3]),.01,.3),np.ones(3*count)],
            max_nfev=75,ftol=1e-7,xtol=1e-7,gtol=1e-7)
        q=decode(fit.x);points,n,_,_=robot.tips(q)
        if not s['checker'].check(q)['passed'] and time.process_time()<deadline:
            fit=least_squares(lambda x:residual(x,True),fit.x,bounds=(lower,upper),
                diff_step=1e-4,max_nfev=35,ftol=1e-7,xtol=1e-7,gtol=1e-7)
            q=decode(fit.x);points,n,_,_=robot.tips(q)
        errors=intent.errors(points);angles=np.arccos(np.clip(np.sum(n*inward,axis=1),-1.,1.))
        meta=dict(saved);meta.update(candidate_id=str(saved['candidate_id'])+'-load-repair',
            q=q.tolist(),targets=intent.goals(points).tolist(),contact_intent=intent.report(points),source_clearance=s['checker'].check(q),
            error_m=float(errors.max()),per_finger_error_m=errors.tolist(),normal_error_rad=angles.tolist(),
            contact_target_method='finite_observed_surface_and_conditional_load_equilibrium',
            load_repair=dict(cpu_s=time.process_time()-start,nfev=int(fit.nfev),
                before_task_margin=saved['task_quality']['nominal']['minimum_task_margin'],
                assumptions='same public envelope center, task mass range, friction and normal-force bounds; auxiliary forces are not observations'))
        candidate=None
        if _s12_endpoint_gate(robot,q,meta,s['checker'],initial):
            candidate=_s12_complete_candidate(robot,s['checker'],initial,q,inward,meta,retime)
        if candidate is None:
            rejected.append(meta)
            s5_note(s['ctx'],'contact_load_repair',dict(passed=False,cpu_s=time.process_time()-start,first_rejection=meta.get('first_rejection'),per_finger_error_m=errors.tolist()))
            continue
        quality,terms=s11_contact_quality(robot,candidate,initial)
        meta.update(quality_score=quality,quality_terms=terms,task_quality=s12_task_quality(robot,candidate,info))
        meta['load_repair']['model_gain']=any(
            meta['task_quality'][kind].get(name,0.)>saved['task_quality'][kind].get(name,0.)+1e-8
            for kind in ('robust','nominal') for name in
            ('minimum_task_margin','lateral_margin','torque_margin','gravity_feasible'))
        candidates.append(candidate)
        _remember_verified_candidate(robot,candidate)
        s5_note(s['ctx'],'contact_load_repair',dict(passed=True,cpu_s=time.process_time()-start,
            before_task_margin=saved['task_quality']['nominal']['minimum_task_margin'],
            after_task_margin=meta['task_quality']['nominal']['minimum_task_margin'],
            before_points_m=old['points'].tolist(),after_points_m=points.tolist(),
            exact_endpoint_and_full_path=True,auxiliary_force_is_not_observed=True))
        if _s12_pair_sufficient(meta):break
    return candidates


def _s12_triad_extensions(s,robot,info,initial,candidates,rejected,retime):
    if S11_CONFIG.get('required_digit_roles'):return candidates
    """Bounded third-contact comparison, retaining every executable pair.

    Rank by current FK and a real moment arm before spending IK/path budget.
    A triad must pass the same independent endpoint, whole-hand path and lift
    preview; its three same-pose pair ablations are scored by task_wrench_margin.
    """
    candidates=supported_pair_alternatives(__import__('types').SimpleNamespace(**globals()),s,robot,info,initial,candidates,rejected,retime)
    candidates=_s12_load_repair_candidates(s,robot,info,initial,candidates,rejected,retime)
    if not candidates or s['ctx'].robot_description.get('contact_mode',S11_CONFIG['fingers'])!='auto':return candidates
    pair=next((c for c in s12_order_candidates(candidates) if len(c['points'])==2),None)
    if pair is None or _s12_pair_sufficient(pair['meta']):return candidates
    deadline=min(515.,time.process_time()+42.)
    if deadline-time.process_time()<8.:return candidates
    saved=pair['meta'];group=tuple(saved['contact_fingers']);regions=tuple(saved['hand_contact_regions'])
    robot.select_pair(group,regions);apply_contact_geometry(robot,saved)
    local=robot.contact_points.copy();cells=saved.get('hand_contact_cells_local_m',[[p.tolist()]for p in local])
    q0=np.asarray(pair['q']);goals=np.asarray(saved['targets']);inward=np.asarray(pair['inward'])
    line=pair['points'][1]-pair['points'][0];line/=max(np.linalg.norm(line),1e-12)
    cloud=np.asarray(info['collision_points']);hull=ConvexHull(cloud)
    facets=np.unique(np.round(hull.equations,8),axis=0)
    vertices=cloud[hull.vertices];surfaces=[]
    for plane in sorted(facets,key=lambda row:abs(row[2])):
        normal=plane[:3]
        if any(normal@old[0]>.995 for old in surfaces):continue
        face=vertices[abs(vertices@normal+plane[3])<3e-7]
        if len(face)<3:continue
        origin=face.mean(0);_,_,basis=np.linalg.svd(face-origin,full_matrices=False);basis=basis[:2]
        xy=(face-origin)@basis.T;boundary=ConvexHull(xy)
        surfaces.append((normal,origin,basis,xy[boundary.vertices],boundary.equations))
        if len(surfaces)>=16:break
    proposals=[]
    for finger in robot.catalog:
        if finger in group:continue
        options=robot.catalog[finger]['regions']
        for region_id in range(len(options)):
            names=group+(finger,);ids=regions+(region_id,)
            robot.select_pair(names,ids)
            binding=dict(contact_fingers=list(names),hand_contact_regions=list(ids),
                hand_contact_points_local_m=np.vstack([local,robot.contact_points[-1]]).tolist(),
                hand_contact_cells_local_m=list(cells)+[[robot.contact_points[-1].tolist()]])
            apply_contact_geometry(robot,binding)
            points,normals,_,_=robot.tips(q0)
            for normal,origin,basis,polygon,planes in surfaces:
                xy=(points[-1]-origin)@basis.T
                if np.max(planes[:,:2]@xy+planes[:,2])>0:
                    edge=np.roll(polygon,-1,axis=0)-polygon
                    t=np.clip(np.sum((xy-polygon)*edge,axis=1)/np.sum(edge*edge,axis=1),0,1)
                    nearest=polygon+t[:,None]*edge
                    xy=nearest[np.argmin(np.sum((nearest-xy)**2,axis=1))]
                target=origin+xy@basis+normal*.0003
                arm=float(np.linalg.norm(np.cross(target-pair['points'][0],line)))
                uncertainty=max(float(r.get('position_uncertainty_m',.0015))for r in saved.get('contact_regions',[]) or [{}])
                if arm<2.*uncertainty:continue
                distance=float(np.linalg.norm(points[-1]-target))
                alignment=float(normals[-1]@(-normal))
                # Normal disagreement and distance are order preferences only.
                score=distance/.01+2.*(1.-alignment)-min(arm/max(np.linalg.norm(pair['points'][1]-pair['points'][0]),1e-6),1.)
                proposals.append((score,names,ids,binding,np.vstack([goals,target]),np.vstack([inward,-normal]),arm))
    proposals.sort(key=lambda row:row[0]);tried=set();audits=[]
    for score,names,ids,binding,targets,directions,arm in proposals:
        signature=(names[-1],tuple(np.round(directions[-1],3)))
        if signature in tried:continue
        if len(tried)>=3 or time.process_time()>=deadline:break
        tried.add(signature);robot.select_pair(names,ids);apply_contact_geometry(robot,binding)
        robot.ik_surface_info=None;robot.ik_contact_info=info;robot.ik_checker=s['checker']
        robot.ik_seed_hints=[q0];robot.surface_search_start_cpu=time.process_time();robot.candidate_cpu_budget_s=max(.1,min(10.,deadline-time.process_time()))
        try:q,meta=solve_target_ik(robot,q0,targets,directions)
        finally:robot.ik_seed_hints=None
        meta.update(binding,contact_count=3,candidate_id=f"{s['attempt']}-third-{len(tried)}",
            contact_target_method='same_pair_surface_plus_reachable_exposed_third_surface',
            extension_of=saved.get('candidate_id'),third_point_moment_arm_m=arm,
            cheap_reachability_score=float(score),contact_regions=[dict(r)for r in saved.get('contact_regions',[])]+[dict(position_uncertainty_m=.0015,normal_uncertainty_rad=.15)])
        if not _s12_endpoint_gate(robot,q,meta,s['checker'],initial):
            rejected.append(meta);audits.append(dict(candidate_id=meta['candidate_id'],first_rejection=meta['first_rejection']));continue
        candidate=_s12_complete_candidate(robot,s['checker'],initial,q,directions,meta,retime)
        if candidate is None:
            rejected.append(meta);audits.append(dict(candidate_id=meta['candidate_id'],first_rejection=meta['first_rejection']));continue
        quality,terms=s11_contact_quality(robot,candidate,initial)
        meta.update(quality_score=quality,quality_terms=terms,task_quality=s12_task_quality(robot,candidate,info),selected_patches=[dict(p)for p in robot.selected_patches])
        if s99_candidate_key(candidate) in s.get('rejected_candidate_keys',set()):continue
        _remember_verified_candidate(robot,candidate)
        candidates.append(candidate);audits.append(dict(candidate_id=meta['candidate_id'],accepted=True,
            nominal_margin=meta['task_quality']['nominal']['minimum_task_margin'],
            robust_margin=meta['task_quality']['robust']['minimum_task_margin'],
            same_pose_pair_subsets=meta['task_quality']['robust'].get('same_pose_pair_subsets')))
        if _s12_pair_sufficient(meta):break
    robot.select_pair(group,regions);apply_contact_geometry(robot,saved)
    s5_note(s['ctx'],'third_contact_comparison',dict(proposals=len(proposals),full_solves=len(tried),
        audits=audits,pair_retained=True,deadline_cpu_s=deadline,
        scope='public RGB, source surfaces, measured limits, conditional load assumptions; no native contact input'))
    return candidates


def _s12_retry_near_contact(robot, prior, goals, inward, q, meta):
    """Refine a near miss from its own solution, on the same finite RGB face.

    Keep established successes unchanged. The existing 2mm bounded-correction
    domain selects work; every original endpoint and path gate still applies.
    No old trajectory or object identity enters the retry.
    """
    errors=np.asarray(meta['per_finger_error_m'])
    if not (.0008<=errors.max()<.002 and max(meta['normal_error_rad'])<.5
            and meta['source_clearance']['passed']):return q,meta
    before={key:meta.get(key) for key in ('per_finger_error_m','normal_error_rad','contact_intent','q')}
    old_hints=getattr(robot,'ik_seed_hints',None)
    old_defer=getattr(robot,'defer_finite_contact',False)
    robot.ik_seed_hints=[np.asarray(q).copy()];robot.defer_finite_contact=False
    started=time.process_time()
    try:updated,report=optimize(robot,prior,goals,inward)
    finally:robot.ik_seed_hints=old_hints;robot.defer_finite_contact=old_defer
    usable=bool(max(report['per_finger_error_m'])<.0008
        and max(report['normal_error_rad'])<.5 and report['source_clearance']['passed'])
    if usable:q,meta=updated,report
    meta['near_contact_retry']=dict(before=before,accepted=usable,cpu_s=time.process_time()-started,
        after_error_m=report['per_finger_error_m'],after_normal_error_rad=report['normal_error_rad'],
        source='own current IK solution, unchanged source patch and finite observed face; original strict gates')
    return q,meta


def _rank_contact_candidates_search(s, robot, info, prior, checker, initial, axes, heights, shift, geometry_source, **kwargs):
    """Try calibrated fixed patches and RGB chords before the expanded search.

    A cheap geometric screen orders all declared groups; no hand or object IDs.
    Give the actual IK/path solve its own slice, rather than starving it behind
    the Cartesian product of patch regions, facet permutations and seed banks.
    """
    import itertools
    refinement=kwargs.get('refinement',False)
    replanning=kwargs.get('replanning',False)
    robot.ik_checker=checker
    robot.ik_surface_info=None
    robot.ik_contact_info=info
    robot.planning_note=lambda key,value:s5_note(s['ctx'],key,value)
    mode=s['ctx'].robot_description.get('contact_mode',S11_CONFIG['fingers'])
    counts={'two':(2,),'three':(3,),'auto':(2,3)}[mode]
    groups=[tuple(s['c']['meta']['contact_fingers'])] if refinement else [g for n in counts for g in itertools.combinations(robot.catalog,n) if task_contact_group(g)]
    try:from kinematic_candidates import KinematicCandidateBank
    except ImportError:from kinematic_candidates import KinematicCandidateBank
    kinematic_bank=KinematicCandidateBank(robot,prior,checker)
    proposals=[];rejected=[];accepted=[];deferred=[];rgb_contacts={};default_regions={}
    started=time.process_time();wall=time.perf_counter()
    if getattr(robot,'_planning_comparison',None) is not None:robot._planning_comparison['rejected']=rejected
    recovery=bool(s.get('actual_grasps',0))
    direct_slice=30. if recovery else 100.
    search_ceiling=540. if recovery else 515.
    cloud=np.asarray(info['collision_points'])
    # Both principal axes and both assignments are cheap, and important for
    # asymmetric fingers. Triads use two separated points on the opposite side.
    directions=list(axes)
    if not refinement:
        directions += [np.cross([0.,0.,1.],axis) for axis in axes]
    for group in groups:
        robot.select_pair(group)
        regions=robot.contact_region_indices
        if refinement:
            regions=tuple(s['c']['meta']['hand_contact_regions'])
        default_regions[group]=regions
        region_sets=[regions]
        for regions in region_sets:
            robot.select_regions(regions)
            if refinement:apply_contact_geometry(robot,s['c']['meta'])
            for direction in directions:
                for sign in (1.,-1.):
                    axis=np.asarray(direction)*sign
                    for height in heights:
                        angles=(0.,0.) if len(group)==2 else (0.,-.45,.45)
                        contact_key=(len(group),tuple(np.round(axis,10)),float(height))
                        if contact_key not in rgb_contacts:
                            contacts=_s12_rgb_contact_regions(info,axis,[height]*len(group),angles)
                            rgb_contacts[contact_key]=(contacts,np.asarray([r['point_world_m']for r in contacts]),-np.asarray([r['outward_normal_world']for r in contacts]))
                        contacts,goals,inward=rgb_contacts[contact_key]
                        if not contacts:continue
                        score,hints=kinematic_bank.rank(goals,inward)
                        # Retain the small measured/default-articulation route as
                        # a seed, alongside the full coverage bank. Both use the
                        # same finite contact intent and strict geometry gates.
                        if regions==default_regions[group]:
                            direct_seed=grasp_seed(robot,prior,goals,inward,.4)
                            pp,nn,_,_=robot.tips(direct_seed)
                            score=float(np.mean(np.linalg.norm(pp-goals,axis=1))/.01+np.mean(np.linalg.norm(nn-inward,axis=1)))
                        # A tilted upper hull facet can fit FK while pushing down.
                        # Use balanced opposing normals as a soft grasp-quality
                        # preference. This replaces the blanket 75%-height gate;
                        # elevated/side contacts remain available if executable.
                        balance=float(np.linalg.norm(inward.sum(0))/len(group))
                        # Equivalent opposing force cones do not need further
                        # normal ranking: retain their original FK search order.
                        # Penalize only imbalance outside the declared friction
                        # cones plus the RGB normal-uncertainty model.
                        cone=(sum(np.arctan(p['contact_model']['friction_coefficient'])
                            for p in robot.selected_patches)/len(group)
                            +max(c['normal_uncertainty_rad']for c in contacts))
                        allowance=float(np.sin(min(np.pi/2,cone)))if len(group)==2 else 1.
                        score += 10.*max(0.,balance-allowance)
                        proposals.append((score,group,regions,goals,inward,contacts,height,hints))
    # Prefer the observed occupied-volume centroid, reducing gravity lever
    # arms and dependence on unconstrained upper silhouette extrusion.
    centroid=np.asarray(info.get('rgb_centroid_world_m',info['center']))
    proposals.sort(key=lambda row:(row[2]!=default_regions[row[1]],round(row[0],6),round(abs(float(np.mean(row[3][:,2]))-centroid[2]),6)))
    # Interleave groups, retaining their best geometry first. An unsuccessful
    # seed cannot exhaust the whole hand's candidate budget.
    bank={}
    for group in groups:
        pool=[p for p in proposals if p[1]==group]
        first=[];rest=[];seen=set()
        for proposal in pool:
            identity=ordered_surface_planes(proposal[3],proposal[4])
            if identity not in seen:
                first.append(proposal);seen.add(identity)
            else:rest.append(proposal)
        bank[group]=first+rest
    schedule=[]
    ranked=sorted(groups,key=lambda g:bank[g][0][0] if bank[g] else float('inf'))
    s['group_priority']=[list(group)for group in ranked]
    # Every finger group receives its first chance before a second RGB
    # assignment from another group can consume the direct-search budget.
    for index in range(max(map(len,bank.values()),default=0)):
        schedule += [bank[g][index]for g in ranked if index<len(bank[g])]
    s5_note(s['ctx'],'direct_candidate_schedule',dict(groups=[list(g)for g in ranked],proposals=len(schedule),source='whole-hand FK-ranked rigid surface features and shared cached public RGB facets',refinement=refinement,proposal_cpu_s=time.process_time()-started,unique_rgb_contact_sets=len(rgb_contacts)))
    for ordinal,(_,group,regions,goals,inward,contacts,height,hints) in enumerate(schedule):
        if time.process_time()-started>direct_slice or time.process_time()>search_ceiling:break
        robot.select_pair(group,regions)
        if refinement:apply_contact_geometry(robot,s['c']['meta'])
        # Fixed hand feature / finite observed object region first: fewer
        # variables, no facet logits. Source-region motion is a fallback.
        robot.ik_surface_info=None
        seed=np.asarray(prior).copy();seed[robot.unused_finger_indices]=initial[robot.unused_finger_indices]
        robot.ik_seed_hints=None if regions==default_regions[group] else hints
        robot.defer_finite_contact=False
        try:q,meta=optimize(robot,seed,goals,inward)
        finally:robot.ik_seed_hints=None;robot.defer_finite_contact=False
        q,meta=_s12_retry_near_contact(robot,seed,goals,inward,q,meta)
        meta.update(contact_regions=contacts,height_fraction=height,geometry_source=geometry_source,hand_contact_regions=list(regions),contact_fingers=list(group),contact_count=len(group),candidate_id=f"{s['attempt']}-direct-{ordinal}",contact_target_method='fixed_exposed_hand_feature_finite_public_RGB_region')
        if not _s12_endpoint_gate(robot,q,meta,checker,initial,refinement):
            rejected.append(meta);continue
        preview=close_ik(robot,q,robot.tips(q)[0]+inward*.0005)
        reserve=checker.check(preview,object_check=False)
        meta['closure_reserve_preview']=dict(squeeze_m=.0005,geometry=reserve,scope='initial closure preview; full checked closure with backtracking is decisive')
        candidate=_s12_complete_candidate(robot,checker,initial,q,inward,meta,kwargs.get('retime',False))
        if candidate is None:rejected.append(meta);continue
        if s99_candidate_key(candidate) in s.get('rejected_candidate_keys',set()):continue
        if any(old.get('fingers')==list(group) and len(old['points'])==len(candidate['points']) and np.mean(np.linalg.norm(np.asarray(old['points'])-candidate['points'],axis=1))<.001 for old in s.get('tried_contacts',[])):continue
        score,terms=s11_contact_quality(robot,candidate,initial)
        meta.update(quality_score=score,quality_terms=terms,task_quality=s12_task_quality(robot,candidate,info),selected_patches=[dict(p)for p in robot.selected_patches])
        uncertainty=max(c['position_uncertainty_m']for c in contacts)
        preview=close_ik(robot,q,robot.tips(q)[0]+inward*uncertainty)
        reserve=checker.check(preview,object_check=False)
        achievable=np.sum((robot.tips(preview)[0]-robot.tips(q)[0])*inward,axis=1)
        meta['uncertainty_closure_quality']=dict(requested_m=uncertainty,achieved_m=achievable.tolist(),geometry=reserve,source='declared RGB contact position uncertainty; quality preference only, original complete close/path gates remain')
        if not reserve['passed']:
            deferred.append(candidate)
            continue
        accepted.append(candidate)
        _remember_verified_candidate(robot,candidate)
        # Keep executable pairs, but a task-weak first solution must not hide
        # better contact geometry or every independent third-digit proposal.
        if _s12_pair_sufficient(meta) or len(accepted)>=3:break
    has_static=any(row.get('geometry_class')=='legacy_static_contact_surface' for row in robot.catalog.values())
    # First try the small finite-surface load correction. An executable pair
    # must not lose its execution/recovery budget to Cartesian enumeration.
    if not refinement and has_static and accepted:
        accepted=_s12_load_repair_candidates(s,robot,info,initial,accepted,rejected,kwargs.get('retime',False))
    if (not refinement and has_static and time.process_time()<min(490. if recovery else 375.,started+180.)
            and not any(_s12_pair_sufficient(c['meta']) for c in accepted)):
        robot.ik_surface_info=info
        choices,failures=expanded_contact_candidates(s,robot,info,prior,checker,initial,axes,heights,shift,geometry_source,preferred_static=True,planning_deadline_cpu=min(search_ceiling,started+240.),**kwargs)
        accepted+=choices;rejected+=failures
    if not accepted and not refinement and time.process_time()<min(490. if recovery else 375.,started+180.):
        try:from kinematic_candidates import joint_region_proposals
        except ImportError:from kinematic_candidates import joint_region_proposals
        joint=[];joint_started=time.process_time()
        pair_groups=[g for g in groups if len(g)==2]
        # Simultaneously select both physical source regions and articulation.
        # No calibrated/default region is required in this finite second pass.
        for group in pair_groups:
            robot.select_pair(group)
            for direction in directions:
                for sign in (1.,-1.):
                    axis=np.asarray(direction)*sign
                    for height in sorted(heights,key=lambda h:abs(float(h)-.5)):
                        contacts,goals,inward=rgb_contacts[(2,tuple(np.round(axis,10)),float(height))]
                        if not contacts:continue
                        for row in joint_region_proposals(kinematic_bank,goals,inward,limit=2):
                            row.update(group=group,goals=goals,inward=inward,contacts=contacts,height=height)
                            balance=float(np.linalg.norm(inward.sum(0))/2)
                            row['score']+=10.*balance
                            joint.append(row)
                        if time.process_time()-joint_started>55.:break
                    if time.process_time()-joint_started>55.:break
                if time.process_time()-joint_started>55.:break
            if time.process_time()-joint_started>55.:break
        # Prioritize proximity to the observed occupied-volume centroid.
        # Upper silhouette extrusion is uncertain; height remains a ranking
        # preference, never a rejection of an otherwise legal contact.
        joint.sort(key=lambda row:(round(abs(float(np.mean(row['goals'][:,2]))-float(centroid[2])),5),row['score']))
        s5_note(s['ctx'],'joint_region_schedule',dict(proposals=len(joint),proposal_cpu_s=time.process_time()-joint_started,source='simultaneous source-region SVD across measured/limit/Sobol articulations; full exact gates unchanged'))
        for ordinal,row in enumerate(joint):
            if time.process_time()>(525. if recovery else 430.) or time.process_time()-joint_started>170.:break
            group=row['group'];regions=row['regions'];goals=row['goals'];inward=row['inward']
            robot.select_pair(group,regions);robot.ik_surface_info=None
            robot.ik_seed_hints=[row['q']]
            try:q,meta=optimize(robot,prior,goals,inward)
            finally:robot.ik_seed_hints=None
            meta.update(contact_regions=row['contacts'],height_fraction=row['height'],geometry_source=geometry_source,hand_contact_regions=list(regions),contact_fingers=list(group),contact_count=len(group),candidate_id=f"{s['attempt']}-joint-regions-{ordinal}",contact_target_method='joint_rigid_source_regions',region_proposal={k:(v.tolist()if isinstance(v,np.ndarray)else v)for k,v in row.items()if k not in ('goals','inward','contacts')})
            if not _s12_endpoint_gate(robot,q,meta,checker,initial):rejected.append(meta);continue
            candidate=_s12_complete_candidate(robot,checker,initial,q,inward,meta,kwargs.get('retime',False))
            if candidate is None:rejected.append(meta);continue
            if s99_candidate_key(candidate) in s.get('rejected_candidate_keys',set()):continue
            if any(old.get('fingers')==list(group) and len(old['points'])==len(candidate['points']) and np.mean(np.linalg.norm(np.asarray(old['points'])-candidate['points'],axis=1))<.001 for old in s.get('tried_contacts',[])):continue
            score,terms=s11_contact_quality(robot,candidate,initial)
            meta.update(quality_score=score,quality_terms=terms,task_quality=s12_task_quality(robot,candidate,info),selected_patches=[dict(p)for p in robot.selected_patches])
            accepted.append(candidate)
            _remember_verified_candidate(robot,candidate)
            if _s12_pair_sufficient(meta) or len(accepted)>=3:break
    if not accepted and time.process_time()<(525. if recovery else 430.) and not refinement:
        s5_note(s['ctx'],'s106_direct_refusals',dict(rejected=rejected,
            planning_cpu_s=time.process_time()-started))
        robot.ik_surface_info=info
        choices,failures=expanded_contact_candidates(s,robot,info,prior,checker,initial,axes,heights,shift,geometry_source,**kwargs)
        if choices or not deferred:
            rejected+=failures
            choices=_s12_triad_extensions(s,robot,info,initial,choices,rejected,kwargs.get('retime',False))
            return s12_order_candidates(choices),rejected
        rejected+=failures
    if not accepted and deferred:
        accepted=[min(deferred,key=lambda c:c['meta']['quality_score'])]
    if not refinement:
        accepted=_s12_triad_extensions(s,robot,info,initial,accepted,rejected,kwargs.get('retime',False))
    accepted=s12_order_candidates(accepted,S11_CONFIG['task_wrench'].get('margin_tolerance',.1))
    if accepted:
        robot.select_pair(accepted[0]['meta']['contact_fingers'],accepted[0]['meta']['hand_contact_regions'])
        apply_contact_geometry(robot,accepted[0]['meta'])
    s5_note(s['ctx'],'s11_finger_selection',dict(mode=mode,selected=len(accepted[0]['points'])if accepted else None,candidates=[c['meta']for c in accepted],rejected=rejected,ordered_candidate_ids=[c['meta']['candidate_id']for c in accepted],planning_cpu_s=time.process_time()-started,planning_wall_s=time.perf_counter()-wall,actual_attempts=s['attempt']-1,selection_reason='direct calibrated RGB chords, full IK and checked motion before expanded search'))
    return accepted,rejected


def rank_contact_candidates(s,robot,info,prior,checker,initial,axes,heights,shift,geometry_source,**kwargs):
    """Keep executable plans when their bounded comparison slice is exhausted.

    The physical state stays fixed during CPU search. Every restored snapshot
    already passed the full original IK, approach, closure and lift preview.
    An interrupted proposal is untested, never a geometry rejection.
    """
    previous=getattr(robot,'_planning_comparison',None)
    guard=dict(active=True,choices={},first_verified_cpu_s=None,deadline_cpu_s=float('inf'),
               started_cpu_s=time.process_time(),rejected=[])
    robot._planning_comparison=guard
    try:
        return _rank_contact_candidates_search(s,robot,info,prior,checker,initial,axes,heights,shift,geometry_source,**kwargs)
    except _PlanningComparisonComplete:
        guard['active']=False
        choices=s12_order_candidates(list(guard['choices'].values()))
        if choices:
            meta=choices[0]['meta'];robot.select_pair(meta['contact_fingers'],meta['hand_contact_regions'])
            apply_contact_geometry(robot,meta)
        s5_note(s['ctx'],'planning_comparison_budget',dict(
            process_cpu_s=time.process_time(),first_verified_cpu_s=guard['first_verified_cpu_s'],
            deadline_cpu_s=guard['deadline_cpu_s'],comparison_slice_cpu_s=120.,
            stopped_stage=guard.get('stopped_stage'),complete_plans=len(choices),
            candidate_ids=[c['meta'].get('candidate_id')for c in choices],
            unfinished_proposal_is_not_rejected=True,restored_only_fully_verified_snapshots=True,
            physical_commands_sent_during_search=False))
        return choices,guard['rejected']
    finally:
        robot._planning_comparison=previous


def s5_plan(s, axis='short', height=None, shift=0.0):
    info = s['info']
    robot = s['robot']
    side = int(np.argmin(info['half'][:2]))
    direction = np.r_[info['axes'][:, side], 0.0]
    if axis == 'auto':axis = 'short'
    if axis == 'orthogonal':
        direction = np.cross([0.0, 0.0, 1.0], direction)
    if axis == 'previous_orthogonal':
        direction = np.cross([0.0, 0.0, 1.0], s['c']['inward'][0])
    if isinstance(axis, (list, tuple)):
        direction = np.asarray(axis)
    heights = (0.85, 0.6, 0.4) if height is None else (float(height),)
    initial = s13_legal_start(s)
    if initial is None:
        return False
    if s['attempt'] > 1:
        ticket = STAGE3_RELEASE_TICKET
        if not ticket or not ticket.get('ready') or ticket.get('source_attempt') != s['attempt'] - 1:
            s5_note(s['ctx'], 's5_orientation_refusal', dict(reason='no_completed_release_retreat_ticket'))
            return False
    candidates, rejected = s11_contact_candidates(s, robot, info, np.asarray(s['obs']['actual_q']), s['checker'], initial, [direction], heights, shift, 's5_current_rgb' if s['attempt'] > 1 else 's5_initial_rgb', retime=True)
    s5_note(s['ctx'], 's5_plan', dict(attempt=s['attempt'], step=s['obs']['step'], axis_world=direction.tolist(), accepted=len(candidates), rejected=rejected, info={k: np.asarray(info[k]).tolist() for k in ('center', 'half', 'axes', 'table_z', 'top_z', 'collision_points')}, candidates=[dict(meta=c['meta'], q=c['q'].tolist(), points=c['points'].tolist(), inward=c['inward'].tolist()) for c in candidates]))
    if not candidates:
        return False
    s['candidate_pool'] = list(candidates)
    s['axis'] = direction
    return s99_next_candidate(s, revalidate=False)


def s99_candidate_key(candidate):
    """Endpoint/contact identity; changing a route does not create a new grasp."""
    import hashlib
    meta=candidate['meta']
    payload=dict(fingers=meta.get('contact_fingers',meta.get('fingers')),regions=meta.get('hand_contact_regions'),
        q=np.asarray(candidate['q']).round(5).tolist(),
        local=np.asarray(meta.get('hand_contact_points_local_m',[])).round(6).tolist(),
        targets=np.asarray(meta.get('targets',candidate['points'])).round(5).tolist())
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()


def s99_candidate_ready(s, candidate):
    s['c']=candidate
    s12_select_contacts(s,candidate)
    s['lift_reports'] = []
    s['hold_reports'] = []
    s['refined'] = False
    s['early_rgb_restarts'] = 0
    s.pop('approach_blocked', None)
    return True


def s99_next_candidate(s, revalidate=True):
    """Rebuild each retained route from current encoders; never splice old paths."""
    import copy
    while s.get('candidate_pool'):
        candidate=s['candidate_pool'].pop(0)
        key=s99_candidate_key(candidate)
        if key in s.get('rejected_candidate_keys',set()):continue
        robot=s['robot']
        s['c']=candidate
        s12_select_contacts(s,candidate)
        if revalidate:
            initial=s13_legal_start(s)
            if initial is None:return False
            meta=copy.deepcopy(candidate['meta'])
            q=np.asarray(candidate['q'])
            if not _s12_endpoint_gate(robot,q,meta,s['checker'],initial):
                s99_refuse_candidate(s,'current_endpoint',detail=meta.get('first_rejection_detail'))
                continue
            replacement=_s12_complete_candidate(robot,s['checker'],initial,q,
                np.asarray(candidate['inward']),meta,True)
            if replacement is None:
                s99_refuse_candidate(s,'current_full_path',detail=meta.get('first_rejection_detail'))
                continue
            candidate=replacement
            # The physical first command must also be reachable from the last
            # servo target. The geometric route itself starts at measured q.
            command_path=_s12_path_gate(robot,s['checker'],s['last'],candidate['prefix'])
            if not command_path['passed']:
                s99_refuse_candidate(s,'current_command_connection',detail=command_path)
                continue
            s13_log(s,'candidate_path_revalidated',from_actual_q=initial.tolist(),
                command_q=s['last'].tolist(),path=candidate['meta']['path_audit'],
                previous_plan_sha256=s['c']['meta'].get('command_plan_sha256'),
                current_plan_sha256=candidate['meta'].get('command_plan_sha256'))
        return s99_candidate_ready(s,candidate)
    return False


def s99_refuse_candidate(s, reason, **details):
    candidate=s.get('c')
    if candidate:s.setdefault('rejected_candidate_keys',set()).add(s99_candidate_key(candidate))
    s.pop('s13_pending_grasp',None)
    s13_log(s,'candidate_refused',reason=reason,remaining_candidates=len(s.get('candidate_pool',[])),
        closure_budget_spent=False,**details)
    s.pop('approach_blocked',None)


def _s5_corridor_frames(s):
    key=int(s['obs']['image_state']['step'])
    cache=s.get('near_corridor_frames')
    if cache is None or cache[0]!=key:
        cache=(key,s['volume'].frames(s['obs'],include_empty=True)[1])
        s['near_corridor_frames']=cache
    return cache


def _s5_pixel_votes(volume,frames,points):
    """Unknown/robot occlusion is never a free-space vote."""
    free=[];support=[];directions=[];names=[]
    for name,frame in frames.items():
        uv,distance,valid=volume.project(name,points,frame['camera'])
        depth=map_coordinates(frame['robot_depth'],uv[:,::-1].T,order=0,mode='constant',cval=0.)
        sdf=map_coordinates(frame['sdf'],uv[:,::-1].T,order=1,mode='constant',cval=100.)
        visible=valid & (distance<depth-.0005) & color_projection_known(frame,uv)
        free.append(visible & (sdf>1.))
        support.append(visible & (sdf<=0.))
        rays=points-frame['camera'][:3,3]
        directions.append(rays/np.maximum(np.linalg.norm(rays,axis=1)[:,None],1e-12))
        names.append(name)
    # One reliable, unobstructed background ray already excludes occupancy.
    # Foreground rays only bound the object; they do not contradict free space
    # along another view. Requiring two background views kept visible gaps
    # occupied whenever the second camera saw the base behind the same voxel.
    certified=np.any(free,axis=0) if free else np.zeros(len(points),bool)
    return certified,np.sum(support,axis=0) if support else np.zeros(len(points),int),names


def _s5_partial_near_rgb(s):
    """Carve ONLY visible free space around the selected contact corridors.

    The prior is an outer search bound, not certified solid or a sidewall.
    Unseen samples remain unknown. This does not require three whole-object
    silhouettes and does not invent a normal from a single image edge.
    """
    if 'c' not in s:return None
    info=s['info'];volume=s['volume']
    source=info.get('occupied_points',volume.points)
    if source is None or len(source)<25:return None
    step,frames=_s5_corridor_frames(s)
    if s.get('near_partial_step')==step:return None
    s['near_partial_step']=step
    points=np.asarray(source);targets=np.asarray(s['c']['meta']['targets'])
    inward=np.asarray(s['c']['inward']);local=np.zeros(len(points),bool);side_ids=[]
    span=float(np.max(np.linalg.norm(targets-targets.mean(0),axis=1)))
    for target,direction,patch in zip(targets,inward,s['robot'].selected_patches):
        delta=points-target;along=delta@direction
        transverse=delta-along[:,None]*direction
        radius=patch['support_radius_m']+volume.resolution
        ids=(along>=-radius)&(along<=span)&(np.linalg.norm(transverse,axis=1)<=radius)
        side_ids.append(ids);local|=ids
    ids=np.flatnonzero(local)
    if not len(ids):return None
    free,support,names=_s5_pixel_votes(volume,frames,points[ids])
    removed=ids[free]
    side_reports=[dict(confirmed_free_voxels=int(np.sum(mask[removed])),
        observed_surface=None,normal=None,support_radius_m=None,
        unobserved='unknown; the retained outer bound is not a surface measurement')for mask in side_ids]
    report=dict(valid=bool(len(removed)>0),method='fresh_selected_corridor_free_space',
        step=step,exposure_q=s['obs']['image_state']['actual_q'],usable_views=len(frames),
        tested_voxels=len(ids),removed_voxels=len(removed),sides=side_reports,
        scope='same observed prior, fresh reliable background, a reliable unobstructed background ray excludes occupancy; untouched geometry remains an outer bound')
    s5_note(s['ctx'],'near_corridor_geometry',report)
    if not report['valid']:return None
    keep=np.ones(len(points),bool);keep[removed]=False
    if keep.sum()<25:return None
    from observed_surface import bind_occupancy
    refined=bind_occupancy(info,points[keep],volume.resolution)
    refined.update(occupied_points=points[keep],local_rgb_evidence=report)
    refined.pop('rgb_incremental_rotation',None)
    refined.pop('rgb_incremental_translation',None)
    # Keep the whole-object avoidance envelope conservative. ContactIntent
    # reads the newly unconvexified finite local faces, not that envelope.
    return refined,report


def _s5_live_corridor(s):
    if 'c' not in s:return None
    step,frames=_s5_corridor_frames(s)
    cache=s.get('near_live_report')
    if cache is not None and cache['exposure_step']==step:return cache
    robot=s['robot'];volume=s['volume'];exposure=s9_exposure(s['obs'])
    points=robot.tips(np.asarray(exposure['actual_q']))[0]
    rows=[]
    for point,direction,patch in zip(points,s['c']['inward'],robot.selected_patches):
        # This only changes the size of an already bounded protected probe.
        # A contour cone supplies an outer bound; it never proves contact.
        ts=np.arange(0.,.00036,.00005)
        query=point+ts[:,None]*direction
        free,support,names=_s5_pixel_votes(volume,frames,query)
        prefix=0
        while prefix<len(free) and free[prefix]:prefix+=1
        gap=float(ts[prefix-1]) if prefix>=2 else None
        rows.append(dict(free_prefix_m=gap,free_samples=free.tolist(),
            possible_occupancy_samples=(support>=2).tolist(),sample_distances_m=ts.tolist(),
            sidewall='unknown',normal=None,support_radius_m=None,
            contact_confirmed=False))
    result=dict(exposure_step=step,consumed_step=int(s['obs']['step']),
        exposure_q=exposure['actual_q'],fingers=rows,
        scope='fresh local RGB bounds, no object asset, truth, or cached pose')
    s['near_live_report']=result
    s5_note(s['ctx'],'near_closure_observation',result)
    return result


def s5_stationary_rgb(s, phase, max_wait_steps=240):
    """Retry transient visibility at the current checked motor target.

    Fresh RGB is projected at its measured exposure q, including while a
    joint tracks its held target. Settling is diagnostic for this geometry
    update, not a prerequisite for mapping. Physical instability is terminal;
    visibility timeout is a candidate refusal. Waiting authorizes no motion.
    """
    entry = int(s['obs']['step'])
    robot = s['robot']
    translations = np.asarray(robot.base_indices[:3], dtype=int)
    angular = np.setdiff1d(np.arange(len(robot.lo)), translations)
    report = None
    detail = {}
    for waited in range(0, max_wait_steps + 1, 6):
        actual = np.asarray(s['obs']['actual_q'], dtype=float)
        velocity = np.asarray(s['obs']['actual_qvel'], dtype=float)
        finite = (actual.shape == robot.lo.shape and velocity.shape == robot.lo.shape
                  and np.isfinite(np.r_[actual, velocity]).all())
        speed = bool(finite and np.max(abs(velocity[translations])) <= .15
                     and np.max(abs(velocity[angular])) <= 1.5)
        if not (finite and speed):
            s5_note(s['ctx'], 's5_reobserve_instability_stop', dict(
                step=s['obs']['step'], phase=phase, finite=finite,
                measured_speed_valid=speed,
                actual_q=actual.tolist(), actual_qvel=velocity.tolist()))
            raise RuntimeError('measured joint instability during stationary reobservation')
        current_settled, finger_velocity = stable_joint_response(velocity, s['hand'])
        base_velocity = abs(velocity[np.asarray(robot.base_indices, dtype=int)])
        current_settled = bool(current_settled and base_velocity[:3].max() < .005
                               and base_velocity[3:].max() < .05)
        fresh = int(s['obs']['image_state']['step']) >= entry
        exposure_settled = False
        image_error = None
        try:
            exposure = s9_exposure(s['obs'])
            exposure_velocity = np.asarray(exposure['actual_qvel'], dtype=float)
            exposure_settled, _ = stable_joint_response(exposure_velocity, s['hand'])
            exposure_base = abs(exposure_velocity[np.asarray(robot.base_indices, dtype=int)])
            exposure_settled = bool(exposure_settled and np.isfinite(exposure_velocity).all()
                                    and exposure_base[:3].max() < .005
                                    and exposure_base[3:].max() < .05)
            if fresh:
                if s.get('initial_observation_complete'):
                    refined,report=register_rgb_rigid(s['volume'],s['obs'],s['info'])
                    if (refined is None and waited==0
                            and phase in ('s5_early_rgb_settle','s5_near_rgb_settle')):
                        partial=_s5_partial_near_rgb(s)
                        if partial is not None:
                            local_info,local_report=partial
                            update=_s5_selected_surface_change(s,local_info,0.)
                            # A few irrelevant free voxels do not certify the
                            # old whole-object pose or cancel its observation
                            # wait. Only changed selected intent enters repair.
                            if update['material']:refined,report=local_info,local_report
                    if refined is not None:s['pending_registered_info']=refined
                else:
                    report = s['volume'].carve(s['obs'], fuse=True)
                if report.get('valid'):
                    s5_note(s['ctx'], 's5_stationary_rgb', dict(
                        phase=phase, entry_step=entry, step=s['obs']['step'],
                        waited_steps=waited, fresh=True, current_settled=current_settled,
                        exposure_settled=exposure_settled, exposure_step=exposure['step'],
                        exposure_q=np.asarray(exposure['actual_q']).tolist(),
                        exposure_qvel=exposure_velocity.tolist(), valid=True))
                    return report
        except RuntimeError as error:
            if str(error) != 'no fresh valid RGB; safe stop':
                raise
            image_error = str(error)
        detail = dict(phase=phase, entry_step=entry, step=s['obs']['step'],
                      waited_steps=waited, fresh=fresh,
                      current_settled=current_settled, exposure_settled=exposure_settled,
                      finger_velocity_rad_s=finger_velocity, image_error=image_error,
                      map=report, valid=False)
        if waited == max_wait_steps:
            s['stationary_rgb_state']=detail
            s5_note(s['ctx'], 's5_stationary_rgb', detail)
            return None
        s5_step(s, s['last'], 6, phase, object_check=True)


def _convex_polygon_distance(vertices, queries):
    if len(vertices)<3:return np.full(len(queries),100.)
    hull=ConvexHull(vertices);polygon=vertices[hull.vertices]
    edge=np.roll(polygon,-1,axis=0)-polygon
    offset=queries[:,None,:]-polygon[None,:,:]
    fraction=np.clip(np.sum(offset*edge[None,:,:],axis=2)/np.maximum(np.sum(edge*edge,axis=1),1e-20),0.,1.)
    nearest=polygon[None,:,:]+fraction[:,:,None]*edge[None,:,:]
    distance=np.linalg.norm(queries[:,None,:]-nearest,axis=2).min(1)
    inside=np.max(queries@hull.equations[:,:2].T+hull.equations[:,2],axis=1)<=1e-12
    return np.where(inside,0.,distance)


def _rgb_envelope_ray_distances(volume,name,frame,world,pixels):
    """Exact convex angular coverage in a local perspective plane.

    Convert calibrated fisheye pixels to rays BEFORE constructing the convex
    perspective silhouette. Image-space convexification would distort curved
    fisheye edges. A ray inside this cone intersects the finite observed hull;
    it need not be close to one of a sparse set of interior samples.
    """
    camera=frame['camera'];calibration=volume.calibration[name]
    local=(world-camera[:3,3])@camera[:3,:3]
    view=local.mean(0);view/=np.linalg.norm(view)
    side=np.cross(view,np.eye(3)[np.argmin(abs(view))]);side/=np.linalg.norm(side)
    up=np.cross(view,side);basis=np.stack([side,up])
    depth=local@view
    if np.any(depth<=1e-8):return np.full(len(pixels),100.)
    polygon=(local@basis.T)/depth[:,None]
    def project_rays(uv):
        rays=_s2v_rays(uv,calibration,volume.size)
        z=rays@view
        return (rays@basis.T)/np.maximum(z[:,None],1e-8),z
    query,z=project_rays(pixels)
    dx,_=project_rays(pixels+[1.,0.]);dy,_=project_rays(pixels+[0.,1.])
    # Per-pixel angular metric follows this actual camera calibration.
    scale=np.maximum(np.linalg.norm(dx-query,axis=1),np.linalg.norm(dy-query,axis=1))
    distance=_convex_polygon_distance(polygon,query)/np.maximum(scale,1e-10)
    distance[z<=0.]=100.
    return distance


def register_rgb_rigid(volume, obs, previous):
    """Move an observed outer envelope only when fresh pixels contradict it.

    Partial silhouettes may remove visible support but cannot reshape a rigid
    object. Containment within two pixels is ambiguous about motion; retain
    that hypothesis, not a freshly faceted hull. Contradicting pixels drive a
    minimum-motion planar registration with exposure FK and robot occlusion.
    """
    _,frames=volume.frames(s9_exposure(obs))
    if len(frames)<2:
        return None,dict(valid=False,reason='insufficient_current_pose_views',usable_views=len(frames))
    cloud=np.asarray(previous['collision_points']);hull=ConvexHull(cloud)
    points=cloud[hull.vertices]
    # Deterministic triangle samples cover the old silhouette as well as its interior.
    # Raw RGB reliability and measured-q hand depth exclude occluded/unknown pixels.
    samples=[]
    for face in hull.simplices:
        tri=cloud[face]
        for i in range(7):
            for j in range(7-i):
                samples.append(tri[0]*(i/6)+tri[1]*(j/6)+tri[2]*(1-(i+j)/6))
    samples=np.unique(np.round(samples,9),axis=0)
    if len(samples)>900:samples=samples[np.linspace(0,len(samples)-1,900,dtype=int)]
    center=np.asarray(previous['center']);pixels={}
    for name,f in frames.items():
        pix=np.argwhere(f['mask'])[:,::-1].astype(float)
        pixels[name]=pix[np.linspace(0,len(pix)-1,min(len(pix),240),dtype=int)]
    def transform(x,p):
        rot=Rotation.from_euler('z',x[2]).as_matrix()
        return (p-center)@rot.T+center+np.r_[x[:2],0.]
    def distances(x):
        world=transform(x,points);out={}
        for name,f in frames.items():
            if hasattr(volume, 'calibration'):
                out[name]=_rgb_envelope_ray_distances(volume,name,f,world,pixels[name])
            else:
                # Orthographic numerical fixtures use the same finite polygon.
                uv,_,valid=volume.project(name,world,f['camera'])
                out[name]=_convex_polygon_distance(uv[valid],pixels[name])
        return out
    def background_distances(x):
        world=transform(x,samples);out={}
        for name,f in frames.items():
            uv,depth,valid=volume.project(name,world,f['camera'])
            known=color_projection_known(f,uv)
            robot_depth=map_coordinates(f['robot_depth'],uv[:,::-1].T,order=0,mode='constant',cval=0.)
            visible=valid & known & (depth<robot_depth-.0005)
            # Signed image distance supplies continuous evidence outside the old foreground.
            distance=map_coordinates(f['sdf'],uv[:,::-1].T,order=1,mode='constant',cval=0.)
            # Keep residual size fixed across optimization; occlusion is never background evidence.
            out[name]=(np.where(visible,np.maximum(distance-1.,0.),0.),visible,distance)
        return out
    def residual(x):
        ds=distances(x)
        reverse=background_distances(x)
        return np.r_[np.concatenate([np.maximum(d-1.,0.)/np.sqrt(len(d)) for d in ds.values()]),
                     np.concatenate([d/np.sqrt(max(int(v.sum()),1)) for d,v,_ in reverse.values()]),
                     .05*x/np.array([.003,.003,.15])]
    def audit(x):
        back=background_distances(x)
        return {name:dict(explained_fraction=float((d<=2.).mean()),foreground_p90_px=float(np.quantile(d,.9)),
            visible_support_count=int(back[name][1].sum()),
            background_fraction=float(np.mean(back[name][2][back[name][1]]>2.)) if back[name][1].any() else 0.,
            background_p90_px=float(np.quantile(np.maximum(back[name][2][back[name][1]],0.),.9)) if back[name][1].any() else 0.) for name,d in distances(x).items()}
    def admitted(views):
        return all(v['explained_fraction']>=minimum_explained and v['background_fraction']<=.1 for v in views.values())
    minimum_explained=.9
    # A pose that already meets admission needs no outlier-driven correction.
    before=audit(np.zeros(3));consistent=admitted(before)
    x=np.zeros(3);termination='prior envelope explains fresh pixels; pose remains within RGB uncertainty'
    if not consistent:
        lower=np.array([-.025,-.025,-.6]);upper=-lower
        choices=[]
        for yaw in [0.,-.2,.2]:
            fit=_recover_geometry_least_squares(residual,np.array([0.,0.,yaw]),bounds=(lower,upper),
                x_scale=[.003,.003,.15],diff_step=1e-3,max_nfev=35)
            choices.append((float(residual(fit.x)@residual(fit.x)),fit))
        _,fit=min(choices,key=lambda row:row[0]);x=fit.x
        termination=str(fit.message)
    after=audit(x);passed=admitted(after)
    report=dict(valid=bool(passed),method='bidirectional_visible_rgb_rigid_registration',
        step=int(obs['image_state']['step']),usable_views=len(frames),truth_inputs=False,
        current_pose_from_fresh_RGB=True,shape_preserved=True,pose_ambiguous_within_envelope=consistent,
        parameters=x.tolist(),views_before=before,views=after,termination=termination,
        background_used=True,occlusion_from_measured_q=True,pixel_uncertainty=2.,minimum_explained_fraction=minimum_explained,
        reason=None if passed else 'fresh_pixels_not_explained_by_bounded_rigid_registration')
    if not passed:return None,report
    rot=Rotation.from_euler('z',x[2]).as_matrix();newcloud=cloud if not np.any(x) else transform(x,cloud)
    delta=np.eye(4);delta[:3,:3]=rot;delta[:3,3]=center-rot@center+np.r_[x[:2],0.]
    pose=delta@np.asarray(previous.get('rgb_pose_matrix',np.eye(4)))
    refined=dict(previous,center=center+np.r_[x[:2],0.],axes=rot[:2,:2]@previous['axes'],
        collision_points=newcloud,rgb_pose_matrix=pose,rgb_incremental_rotation=rot,rgb_incremental_translation=np.r_[x[:2],0.],
        rgb_previous_center=center.copy(),rgb_registration=report,
        height_source='observed rigid RGB envelope; current exposure masks constrain pose, not shape')
    if 'contact_surface' in previous:
        surface=previous['contact_surface']
        refined['contact_surface']=dict(surface,vertices=transform(x,np.asarray(surface['vertices'])).tolist())
        if 'occupied_points' in previous:refined['occupied_points']=transform(x,np.asarray(previous['occupied_points']))
    volume.points=transform(x,points);volume.boundary=volume.points
    volume.tree=cKDTree(volume.points);volume.center=refined['center'];volume.last_frames=frames;volume.last_report=report
    return refined,report


def s5_rgb_envelope(s, report):
    """The measured-exposure visual hull, retaining the public table frame."""
    if not report.get('valid'):
        return None, None
    s['valid_rgb_model_epoch'] = int(s.get('actual_grasps',0))
    s['valid_rgb_model_step'] = int(s['obs']['image_state']['step'])
    info = s['info']
    if 'pending_registered_info' in s:
        refined=s.pop('pending_registered_info')
        change=max(float(np.linalg.norm(refined['center']-info['center'])),
            float(np.max(abs(refined['half']-info['half']))))
        return refined,change
    points = np.asarray(s['volume'].points)
    local = points[:, :2] @ info['axes']
    lo, hi = local.min(0), local.max(0)
    table = float(info['table_z'])
    top = float(points[:, 2].max())
    refined = dict(info, center=np.r_[info['axes'] @ ((lo + hi) / 2), (top + table) / 2],
        half=np.r_[(hi - lo) / 2, (top - table) / 2], top_z=top,
        collision_points=np.concatenate([points + np.array([a, b, c])
            for a in [-0.0005, 0.0005] for b in [-0.0005, 0.0005] for c in [-0.0005, 0.0005]]),
        height_source='current public multiview RGB hull; finite visibility and search domain',
        rgb_centroid_world_m=report.get('center_world_m',np.mean(points,axis=0).tolist()))
    from observed_surface import bind_occupancy
    refined=bind_occupancy(refined,points,s['volume'].resolution)
    refined['rgb_local_patches']=getattr(s['volume'],'local_rgb_patches',[])
    refined['occupied_points']=points
    change = max(float(np.linalg.norm(refined['center'] - info['center'])),
                 float(np.max(abs(refined['half'] - info['half']))))
    return refined, change


def _s5_selected_surface_change(s,refined,extent_change):
    robot=s['robot'];meta=s['c']['meta']
    robot.select_pair(meta['contact_fingers'],meta['hand_contact_regions']);apply_contact_geometry(robot,meta)
    targets=np.asarray(meta['targets']);inward=np.asarray(s['c']['inward'])
    if 'rgb_incremental_rotation' in refined:
        pose=np.asarray(refined.get('rgb_pose_matrix',np.eye(4)))
        reference=np.asarray(meta.get('rgb_contact_pose',np.eye(4)))
        delta=pose@np.linalg.inv(reference);rot=delta[:3,:3]
        updated=targets@rot.T+delta[:3,3]
        normals=(-inward)@rot.T
    else:
        intent=ContactIntent(robot,targets,inward,refined)
        updated=intent.goals(targets);normals=np.asarray(intent.normals)
    normal_change=np.arccos(np.clip(np.sum(normals*(-inward),axis=1),-1.,1.))
    shifts=np.linalg.norm(updated-targets,axis=1)
    material=bool(extent_change>=S6_UPDATE_MM or shifts.max()>=S6_UPDATE_MM or normal_change.max()>=.15)
    report=dict(material=material,extent_change_m=extent_change,
        visual_target_change_m=shifts.tolist(),visual_normal_change_rad=normal_change.tolist(),
        previous_targets_m=targets.tolist(),updated_targets_m=updated.tolist(),
        previous_normals=(-inward).tolist(),updated_normals=normals.tolist(),
        ik_target_error_m=meta.get('per_finger_error_m'),
        command_actual_joint_error=(np.asarray(s['last'])-np.asarray(s['obs']['actual_q'])).tolist(),
        thresholds=dict(position_m=S6_UPDATE_MM,normal_rad=.15),
        source='fresh public RGB selected facets; independent of whole-object center displacement')
    s5_note(s['ctx'],'selected_surface_update',report)
    return report


def s5_approach_edge(s, q, n, phase):
    """Wait for measured tracking lag without changing the checked next edge.

    Only a rate refusal may wait. Both starts must admit holding the last
    target, and last-to-next must satisfy the original dispatch rate limits.
    Four control periods are a finite scheduling allowance, not calibration.
    Existing measured-state exceptions from s5_step remain terminal.
    """
    robot, checker = s['robot'], s['checker']
    edge = [(q, n, phase)]
    audit = _s12_path_gate(robot, checker,
        np.asarray(s['obs']['actual_q']), edge)
    if audit['passed'] or audit['first_rejection']['gate'] != 'commanded_velocity':
        return audit
    last = np.asarray(s['last']).copy()
    command = _s12_path_gate(robot, checker, last, edge)
    rate = abs(np.asarray(q) - last) / (n / 120.)
    if not command['passed'] or rate[:3].max() > .14 or rate[3:].max() > 1.4:
        s5_note(s['ctx'], 's5_approach_tracking_hold', dict(
            status='last_to_next_refused', phase=phase, step=s['obs']['step'],
            held_steps=0, path=audit, command_path=command, command_rate=rate.tolist()))
        return audit
    held = 0
    while held < 24 and not audit['passed'] and audit['first_rejection']['gate'] == 'commanded_velocity':
        actual = np.asarray(s['obs']['actual_q']).copy()
        hold = [(last, 6, phase)]
        from_actual = _s12_path_gate(robot, checker, actual, hold)
        from_last = _s12_path_gate(robot, checker, last, hold)
        fields = dict(phase=phase, step=s['obs']['step'], held_steps=held,
            actual_q=actual.tolist(), actual_qvel=s['obs']['actual_qvel'],
            last_q=last.tolist(), next_q=np.asarray(q).tolist(), path=audit,
            hold_from_actual=from_actual, hold_from_last=from_last)
        if not from_actual['passed'] or not from_last['passed']:
            s5_note(s['ctx'], 's5_approach_tracking_hold', dict(fields, status='hold_refused'))
            return audit
        s5_note(s['ctx'], 's5_approach_tracking_hold', dict(fields, status='hold_dispatch'))
        # Retain the original phase so translate/descend measured-posture
        # protection applies during the hold as it does during movement.
        before = int(s['obs']['step'])
        s5_step(s, last, 6, 's5_' + phase, object_check=True)
        held += 6
        audit = _s12_path_gate(robot, checker,
            np.asarray(s['obs']['actual_q']), edge)
        status = ('recovered' if audit['passed'] else
            'fresh_edge_refused' if audit['first_rejection']['gate'] != 'commanded_velocity' else
            'exhausted' if held == 24 else 'waiting')
        s5_note(s['ctx'], 's5_approach_tracking_hold', dict(
            status=status, phase=phase, started_step=before, step=s['obs']['step'],
            held_steps=held, physical_steps_elapsed=int(s['obs']['step'])-before,
            actual_q=s['obs']['actual_q'], actual_qvel=s['obs']['actual_qvel'],
            last_q=last.tolist(), next_q=np.asarray(q).tolist(), path=audit))
    return audit


def _s5_record_closure_reference(s):
    # Replace once per completed closure, never at proof or middle/full lift.
    s['closure_reference'] = dict(command_q=s['last'].tolist(),
        actual_q=list(s['obs']['actual_q']), step=int(s['obs']['step']),
        actual_grasps=s.get('actual_grasps', 0))
    s5_note(s['ctx'], 's5_closure_reference', s['closure_reference'])


def _s5_height_target(robot, closure_q, current_q, height):
    # Same absolute reference for preview, proof, middle and full lift. Preserve
    # present xy, attitude and fingers; a prior proof never adds to full height.
    target = np.asarray(current_q, dtype=float).copy()
    z_index = robot.base_indices[2]
    target[z_index] = float(closure_q[z_index]) + height
    return target


# Same angular command-tracking band as the existing protected preload probe.
# Raw velocity still gates resistance inference, not every small motion command.


_S13_ORIGINAL_STEP = dispatch_checked_step

def s13_log(s, event, **fields):
    frame=None if s['obs'].get('rgb_temporarily_invalid') else s9_frame(s['obs'])
    s5_note(s['ctx'], 's13_recovery', dict(event=event, step=int(s['obs']['step']), frame_id=frame, actual_grasps=s.get('actual_grasps', 0), candidate_id=s.get('c', {}).get('meta', {}).get('planner_candidate_id'), **fields))

def s13_legal_start(s, checker=None):
    actual = np.asarray(s['obs']['actual_q'], dtype=float)
    robot = s['robot']
    legal = np.clip(actual, robot.lo + 1e-07, robot.hi - 1e-07)
    projection = float(np.max(abs(legal - actual)))
    if not np.isfinite(actual).all() or projection > 1e-05:
        s13_log(s, 'guard_refused', branch='planning', reason='measured_joint_limit', projection=projection)
        return None
    checker = checker or s['checker']
    for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
        check = checker.check(actual + (legal - actual) * fraction)
        if not check['passed']:
            s13_log(s, 'guard_refused', branch='planning', reason='actual_to_legal_connection', fraction=fraction, check=check)
            return None
    s13_log(s, 'legal_command_seed', actual_q=actual.tolist(), legal_q=legal.tolist(), projection=projection)
    return legal

def s5_step(s, q, n, phase, object_check=False):
    pending = s.get('s13_pending_grasp')
    closure = phase in ('s5_close', 's13_preload_recovery')
    if pending and closure and (s.get('actual_grasps', 0) >= S5_ATTEMPTS):
        s13_log(s, 'guard_refused', branch=pending['branch'], reason='actual_grasp_limit')
        raise RuntimeError('actual grasp budget')
    before = int(s['obs']['step'])
    try:
        result=_S13_ORIGINAL_STEP(s, q, n, phase, object_check)
        if phase in ('s5_close','s5_close_observe','s5_preload_adjust','s5_preload_hold') and 'closure_travel' in s:
            s['closure_travel'].record(s['last'])
        # Consume fresh, measured-exposure local RGB through the micro-lift.
        # Unknown corridors do not authorize motion or overwrite a sidewall;
        # the existing independent visual support test decides lift/recovery.
        if phase in ('s5_proof','s5_lift','s5_hold') and 'c' in s:
            _s5_live_corridor(s)
        return result
    finally:
        # A real command still consumes its ticket when a post-step measured
        # guard stops execution. A refusal before physics consumes none.
        if pending and closure and (int(s['obs']['step']) > before):
            s['actual_grasps'] = s.get('actual_grasps', 0) + 1
            s['attempt'] = s['actual_grasps']
            s.pop('s13_pending_grasp', None)
            s13_log(s, 'grasp_dispatched', branch=pending['branch'], started_step=before, target_q=np.asarray(q).tolist(), actual_q=s['obs']['actual_q'], contact_count=len(s['c']['points']), points=s['c']['points'].tolist(), command_plan_sha256=s['c']['meta'].get('command_plan_sha256'), planned_q=s['c']['q'].tolist(), recovery_id=pending.get('recovery_id'))


_S9_IO = {'cycles': [], 'consumers': [], 'early': [], 'duplicate_cache_hits': 0, 'invalid_frames': 0}

def s9_frame(obs):
    c = obs['image_state']
    frames = obs['fingereye']
    ids = {f['frame_id'] for f in frames.values()}
    if len(ids) != 1 or c['step'] > obs['step'] or obs['time_s'] - c['time_s'] > S9_MAX_FRAME_AGE:
        _S9_IO['invalid_frames'] += 1
        raise RuntimeError('no fresh valid RGB; safe stop')
    return next(iter(ids))

def s9_exposure(obs):
    s9_frame(obs)
    c = obs['image_state']
    return dict(obs, step=c['step'], time_s=c['time_s'], actual_q=c['actual_q'], actual_qvel=c['actual_qvel'])


class _S9Context:

    def __init__(self, ctx):
        self.ctx = ctx
        self.robot_description = ctx.robot_description
        self.last_return = time.perf_counter()
        self.inbox = S9FrameInbox(S9_MAX_FRAME_AGE)
        _S9_IO['inbox'] = self.inbox.counts

    def select_observation(self, raw):
        try:
            obs=self.inbox.select(raw)
            s9_frame(obs)
            return obs
        except RuntimeError as error:
            if str(error) not in ('no valid image within maximum age; safe stop',
                                  'no fresh valid RGB; safe stop'):raise
            # Never return the pre-command q when only RGB was unavailable.
            # dispatch_checked_step now sees and checks the current encoders.
            return dict(raw,rgb_temporarily_invalid=True)

    def step(self, q, steps=1, phase=''):
        if steps % 6:
            raise ValueError('20Hz commands require multiples of6 physical steps')
        for _ in range(steps // 6):
            start = time.perf_counter()
            compute = start - self.last_return
            obs = self.select_observation(self.ctx.step(q, steps=6, phase=phase))
            done = time.perf_counter()
            image=obs.get('image_state') or {}
            _S9_IO['cycles'].append(dict(end_step=obs['step'], phase=phase, compute_between_dispatch_s=compute, components_s=dict(_S9_WORK), dispatch_rpc_s=done - start, frame_id=None if obs.get('rgb_temporarily_invalid') else s9_frame(obs), capture_step=image.get('step'), frame_age_s=obs['time_s']-image['time_s'] if image.get('time_s') is not None else None))
            _S9_WORK.clear()
            self.last_return = time.perf_counter()
        return obs

    def observe(self):
        obs = self.select_observation(self.ctx.observe())
        self.last_return = time.perf_counter()
        return obs

    def note(self, text):
        return self.ctx.note(text)
_S9_WORK = {}
_S9_STACK = []
_S9_SAMPLES = {}

def s9_timed(category, fn):

    def call(*a, **kw):
        start = time.perf_counter()
        frame = [start, 0.0]
        _S9_STACK.append(frame)
        try:
            return fn(*a, **kw)
        finally:
            elapsed = time.perf_counter() - start
            _S9_STACK.pop()
            exclusive = elapsed - frame[1]
            _S9_WORK[category] = _S9_WORK.get(category, 0.0) + exclusive
            _S9_SAMPLES.setdefault(category, []).append(exclusive)
            if _S9_STACK:
                _S9_STACK[-1][1] += elapsed
    return call
optimize = s9_timed('ik', solve_target_ik)
close_ik = s9_timed('ik', close_ik)
_S3_ESTIMATE = s9_timed('vision', _S3_ESTIMATE)
SelfAwareGeometry.check = s9_timed('path_checks', SelfAwareGeometry.check)

def main(ctx):
    global _ACTIVE_DESCRIPTION, CAMERAS, STAGE3_SUPPORT_CAMERAS
    supplied=ctx.robot_description['fingereye_calibration']
    roles=S11_CONFIG['required_digit_roles']
    modules=list(dict.fromkeys(c['finger_module'] for c in supplied.values()))
    if not all(any(role in module.lower() for module in modules) for role in roles):
        # URDFs without anatomical names use their first two camera-bearing
        # digit chains; the same shared planner and six-stream cap apply.
        roles=modules[:2]
        S11_CONFIG['required_digit_roles']=roles
    allowed=[name for name,c in supplied.items()
             if any(role.lower() in c['finger_module'].lower() for role in roles)][:6]
    ctx.set_camera_input(allowed)
    s5_note(ctx,'policy_camera_inputs',dict(names=allowed,count=len(allowed),
        allowed_digit_roles=roles,blocked_before_policy_observation=True))
    _ACTIVE_DESCRIPTION=ctx.robot_description
    CAMERAS=tuple(_ACTIVE_DESCRIPTION['fingereye_calibration'])
    STAGE3_SUPPORT_CAMERAS=CAMERAS
    start = time.perf_counter()
    try:
        from two_stage import run
        return run(globals(), _S9Context(ctx))
    finally:
        _S9_IO['component_samples_s'] = _S9_SAMPLES
        _S9_IO.update(total_wall_s=time.perf_counter() - start, early_settle=S9_EARLY_SETTLE, physics_hz=120, control_hz=20, camera_fps=30)
        ctx.note(json.dumps({'s9_io_audit': _S9_IO}, allow_nan=False))
S9_MAX_FRAME_AGE = 0.1
S9_EARLY_SETTLE = True
S5_ATTEMPTS = 3

def s5_init(ctx):
    return initialize_state(ctx)


def _s3_candidates_on_axes(robot, info, prior, checker, initial, axes, heights, shift, geometry_source, retime=False, refinement=False, surface_hint=None):
    # First grasp and continuous regrasp share all surface families and checks.
    return axis_contact_candidates(robot, info, prior, checker, initial, axes, heights,
                                   shift, geometry_source, retime, refinement, surface_hint)


def s11_contact_candidates(s, *args, **kwargs):
    return rank_contact_candidates(s, *args, **kwargs)


def observation_digit_route(robot,checker,start,target,*,max_orders=24):
 """Generic finite sequential digit orders; every edge <=.04rad is checked.
 Moving all digits simultaneously is not assumed collision-free. Every joint
 belonging to a discovered digit moves as a group. No hand-specific q saved.
 """
 import itertools
 groups=[(name,np.asarray([robot.description.index[n] for n in row['joint_names']],int)) for name,row in robot.catalog.items()]
 trials=[]
 for order in itertools.islice(itertools.permutations(range(len(groups))),max_orders):
  q=np.asarray(start,float).copy();waypoints=[];passed=True
  for index in order:
   goal=q.copy();goal[groups[index][1]]=target[groups[index][1]]
   count=max(1,int(np.ceil(np.linalg.norm(goal-q)/.04)))
   for amount in np.arange(1,count+1)/count:
    check=checker.check(q+(goal-q)*amount)
    if not check['passed']:passed=False;break
   if not passed:break
   q=goal;waypoints.append(q.copy())
  trials.append(dict(order=[groups[i][0] for i in order],passed=passed,last_check=check))
  if passed:return waypoints,trials
 return None,trials

def independent_observation(robot,calibration,info,initial,checker,volume,*,cpu_s=55):
 """Shared finite candidate search. Returns a path, not a grasp score.
 Derive all-finger candidates from measured q, neutral q and legal fractions;
 align the palm forward axis down using Robot.upright_reference. Place the
 full hand strictly above the existing RGB search grid, with extra 0.65mm.
 Candidate translation comes from static camera rays and geometry extent.
 Exact check all final path nodes. No saved hand-specific posture.
 """
 started=time.process_time();b=robot.base_indices;f=robot.all_finger_indices
 top=float(volume.axes[2][-1]+volume.resolution/2)
 safe_z=top+.00065
 center=np.r_[np.asarray(info['center'])[:2],(top+float(info['table_z']))/2]
 footprint=np.asarray(info['collision_points']);xy=np.unique(footprint[:,:2],axis=0)
 if len(xy)>12:xy=xy[np.linspace(0,len(xy)-1,12,dtype=int)]
 points=np.r_[center[None],np.c_[xy,np.full(len(xy),info['table_z']+.0005)],np.c_[xy,np.full(len(xy),top)]]
 visibility=volume.visibility
 candidates=[];seeds=[]
 actual=np.clip(np.asarray(initial,float),robot.lo+1e-7,robot.hi-1e-7)
 for label,fingerq in [('actual',actual[f]),('neutral',np.clip(np.zeros(len(f)),robot.lo[f]+1e-7,robot.hi[f]-1e-7))]+[(f'fraction{v}',robot.lo[f]+v*(robot.hi[f]-robot.lo[f])) for v in (.1,.25,.45,.65)]:
  if any(np.allclose(fingerq,v[1]) for v in seeds):continue
  seeds.append((label,fingerq))
 def metric(q,occlusion=False):
  poses=robot.fk(q);views={};rays={}
  for name,c in calibration.items():
   camera=poses[c['camera_link']];uv,dist,valid=volume.project(name,points,camera)
   delta=points-camera[:3,3];length=np.linalg.norm(delta,axis=1)
   rays[name]=(camera,(delta/length[:,None])@camera[:3,:3])
   views[name]=dict(center_valid=bool(valid[0]),all_domain_valid=bool(valid.all()),valid_fraction=float(valid.mean()),uv=uv.tolist(),distance_m=dist.tolist(),valid=valid.tolist())
  if occlusion:
   depths=visibility.depth(poses,rays)
   for name,v in views.items():
    free=np.asarray(v['distance_m'])<depths[name]-.0005
    valid=np.asarray(v['valid'])&free;v.update(center_unoccluded=bool(valid[0]),all_domain_unoccluded=bool(valid.all()),unoccluded_fraction=float(valid.mean()),robot_depth_m=depths[name].tolist())
  n=sum(v['center_valid'] for v in views.values());alln=sum(v['all_domain_valid'] for v in views.values());frac=sum(v['valid_fraction'] for v in views.values())
  return (alln,n,frac),views
 for label,fs in seeds:
  for yaw in (0.,np.pi/2,np.pi,-np.pi/2):
   q=actual.copy();q[b]=0;q[f]=fs
   q[b[3:]]=Rotation.from_matrix(Rotation.from_euler('z',yaw).as_matrix()@robot.upright_reference).as_euler('ZYX')
   poses=robot.fk(q);low=robot.vertices(poses)[:,2].min();cams=[poses[c['camera_link']] for c in calibration.values()]
   for lift in (0.,.015,.04):
    q[b[2]]=safe_z-low+lift
    mean=np.mean([c[:2,3] for c in cams],axis=0)
    offsets=[center[:2]-mean]
    axes=[]
    for c in cams:
     d=-c[:3,2]
     if abs(d[2])>.08:
      travel=(center[2]-q[b[2]]-c[2,3])/d[2]
      if .005<travel<.5:axes.append(center[:2]-c[:2,3]-travel*d[:2])
    offsets+=axes
    # Rays almost parallel to the table still need a bounded lateral view.
    span=np.ptp(robot.vertices(poses)[:,:2],axis=0);radius=float(np.clip(max(span)*.35,.025,.08))
    offsets+=[center[:2]-mean+radius*np.array([np.cos(a),np.sin(a)]) for a in np.arange(0,2*np.pi,np.pi/4)]
    for xybase in offsets:
     qq=q.copy();qq[b[:2]]=xybase
     if np.any(qq<robot.lo) or np.any(qq>robot.hi):continue
     score,views=metric(qq)
     if score[1]>=3:candidates.append((score,label,yaw,lift,qq,views))
  if time.process_time()-started>cpu_s*.5:break
 candidates.sort(key=lambda x:x[0],reverse=True)
 summary=dict(seed_labels=[x[0] for x in seeds],safe_minimum_world_z_m=safe_z,search_grid_top_world_z_m=top,domain_points=points.tolist(),candidate_count=len(candidates),rows=[])
 # Check distinct strong poses; rank on unoccluded domain first.
 ranked=[];seen=[]
 for score,label,yaw,lift,q,views in candidates:
  if time.process_time()-started>cpu_s*.72:break
  if any(np.linalg.norm(q-v)<.015 for v in seen):continue
  seen.append(q)
  endpoint=checker.check(q)
  if not endpoint['passed']:continue
  score2,views=metric(q,True)
  unoccluded=sum(v['center_unoccluded'] for v in views.values());full=sum(v['all_domain_unoccluded'] for v in views.values())
  coverage=np.sum([np.asarray(v['valid']) & (np.asarray(v['distance_m'])<np.asarray(v['robot_depth_m'])-.0005) for v in views.values()],axis=0)
  row=dict(seed=label,yaw_rad=yaw,lift_m=lift,q=q.tolist(),static_score=list(score),unoccluded_center_cameras=unoccluded,unoccluded_domain_cameras=full,minimum_domain_camera_coverage=int(coverage.min()),views=views,endpoint=endpoint)
  ranked.append((full,unoccluded,sum(v['unoccluded_fraction'] for v in views.values()),row))
 # Preserve the original four-pose priority when it works. If those poses
 # are occluded, consider the remaining finite seeds rather than stopping.
 # Different domain points may be seen by different camera triples.
 ranked=(sorted(ranked[:4],key=lambda x:x[:3],reverse=True)+
         sorted(ranked[4:],key=lambda x:(x[3]['minimum_domain_camera_coverage'],*x[:3]),reverse=True))
 for _,_,_,row in ranked:
  if time.process_time()-started>cpu_s:break
  if row['unoccluded_center_cameras']<3:summary['rows'].append(row);continue
  target=np.array(row['q']);nodes=[];cur=actual.copy()
  # Retreat vertically first. Open/reorient only at a conservative high z;
  # translate at altitude and then descend to safe observation height.
  safehigh=max(actual[b[2]],target[b[2]]+.08,.3)
  stages=[];high=cur.copy();high[b[2]]=safehigh;stages.append((high,'observe_retreat'))
  open_nodes,route_trials=observation_digit_route(robot,checker,high,target)
  row['route_trials']=route_trials
  if open_nodes is None:summary['rows'].append(row);continue
  stages.extend((node,'observe_open') for node in open_nodes)
  oriented=open_nodes[-1].copy();oriented[b[3:]]=target[b[3:]];stages.append((oriented,'observe_reorient'))
  translated=oriented.copy();translated[b[:2]]=target[b[:2]];stages.append((translated,'observe_translate'))
  stages.append((target,'observe_descend'))
  for end,phase in stages:
   steps=_s3_steps(end-cur,minimum=24)
   nodes+=smooth_segment(cur,end,steps,phase);cur=end
  path=_s12_path_gate(robot,checker,actual,nodes)
  row['path_audit']=path;row['path_steps']=sum(n[1] for n in nodes);row['full_path_nodes']=len(nodes)
  # Dedicated high-volume exclusion at every temporal node, including retreat.
  lowest=min(float(robot.vertices(robot.fk(np.asarray(n[0])))[:,2].min()) for n in nodes)
  row['minimum_path_world_z_m']=lowest;row['search_volume_exclusion_passed']=lowest>=safe_z-1e-12
  summary['rows'].append(row)
  if path['passed'] and row['search_volume_exclusion_passed'] and row['minimum_domain_camera_coverage']>=3:
   summary.update(passed=True,selected=row,path=nodes,planning_cpu_s=time.process_time()-started);return summary
 summary.update(passed=False,planning_cpu_s=time.process_time()-started)
 return summary

def install_initial_rgb_geometry(s, live_info):
    """Consume a common public perception fixture once; retain real live volume."""
    declaration=s['obs'].get('initial_rgb_geometry')
    if declaration is None or s.get('initial_rgb_geometry_applied'):
        return live_info
    from initial_rgb_geometry import read_public_geometry, canonical_sha256, GEOMETRY_KEYS
    public=Path(s['obs']['initial_overhead']['rgb_path']).parent
    payload=read_public_geometry(declaration,public,live_info['table_z'],s['obs']['initial_overhead'])
    geometry=payload['geometry']
    common=dict(live_info,**{k:np.asarray(v).copy() if isinstance(v,list) else v for k,v in geometry.items()},
        height_source='initial archived public RGB shape; current pose updated with fresh measured-exposure RGB')
    s['initial_rgb_geometry_applied']=declaration['sha256']
    live={k:np.asarray(live_info[k]).tolist() for k in GEOMETRY_KEYS}
    s5_note(s['ctx'],'initial_rgb_geometry_installed',dict(
        step=s['obs']['step'],fixture_sha256=declaration['sha256'],
        geometry_sha256=canonical_sha256(geometry),live_geometry_sha256=canonical_sha256(live),
        live_top_z_m=float(live_info['top_z']),common_top_z_m=float(common['top_z']),
        source_step=payload['provenance']['source_step'],
        current_exposure_step=s['obs']['image_state']['step'],
        scope='initial observed shape prior; fresh RGB updates rigid pose before closure; cached perception is not a current exposure'))
    return common


S5_OBSERVATION_CPU_CEILING_S = 150.
S5_OBSERVATION_REFINEMENT_STEPS = 2400


def resolve_small_rgb_surfaces(s,report):
    """Resolve sub-pad features with a checked closer, azimuth-separated view.

    The whole hand stays above the current observed occupied volume. No object
    asset or exact pose enters the view selection. Stop after two refinements.
    """
    robot=s['robot'];volume=s['volume'];b=robot.base_indices
    needs_side=False
    entry_step=int(s['obs']['step'])
    def observation_admitted(action):
        admitted=(time.process_time()<S5_OBSERVATION_CPU_CEILING_S and
                  int(s['obs']['step'])-entry_step<S5_OBSERVATION_REFINEMENT_STEPS)
        s5_note(s['ctx'],'observation_budget',dict(action=action,admitted=admitted,
            step=int(s['obs']['step']),process_cpu_s=time.process_time(),
            cpu_ceiling_s=S5_OBSERVATION_CPU_CEILING_S,
            refinement_steps=int(s['obs']['step'])-entry_step,
            refinement_step_limit=S5_OBSERVATION_REFINEMENT_STEPS,
            reason='reserve original episode budget for IK, execution and recovery'))
        return admitted
    for round_number in range(2):
        if not (report or {}).get('valid'):break
        if not observation_admitted('closer_resolution'):break
        poses,frames=volume.frames(s['obs']);center=np.asarray(report['center_world_m'])
        feature=2*min(p['support_radius_m']for p in robot.selected_patches)
        sizes={}
        for name,frame in frames.items():
            uv,_,valid=volume.project(name,np.r_[center[None],center[None]+np.eye(3)*feature],frame['camera'])
            if valid.all():sizes[name]=float(np.linalg.svd((uv[1:]-uv[0]).T,compute_uv=False)[-1])
        # Three pixels across a nominal footprint separates a contour from its
        # one-pixel segmentation allowance. This is a sensing trigger only.
        by_digit={}
        for name,size in sizes.items():
            digit=volume.calibration[name]['finger_module'];by_digit[digit]=max(by_digit.get(digit,0.),size)
        if sum(size>=3. for size in by_digit.values())>=2:
            needs_side=False;break
        needs_side=True
        low=float(robot.vertices(robot.fk(np.asarray(s['obs']['actual_q'])))[:,2].min())
        floor=float(report['bounds_world_m'][1][2])+3*volume.resolution
        current=np.asarray(s['last']).copy();target=current.copy();target[b[2]]+=min(0.,floor-low)
        if abs(target[b[2]]-current[b[2]])<volume.resolution:break
        nodes=smooth_segment(current,target,_s3_steps(target-current,minimum=60),'observe_resolve')
        audit=_s12_path_gate(robot,s['checker'],current,nodes)
        if not audit['passed']:break
        for q,n,phase in nodes:s5_step(s,q,n,phase,object_check=True)
        updated=s5_stationary_rgb(s,'observe_resolve_settle',max_wait_steps=48)
        if updated is not None:report=updated
        s5_note(s['ctx'],'local_surface_view',dict(round=round_number,step=s['obs']['step'],pixel_footprint=sizes,
            minimum_hand_world_z_m=floor,map=report,action='closer_full_hand_above_observed_volume'))
        refined,_=s5_rgb_envelope(s,report)
        if refined is not None:s['info']=refined;s['checker']=SelfAwareGeometry(robot,refined);robot.ik_checker=s['checker']
        # Rotate the camera assembly around the observed center at safe height.
        # Rigid yaw preserves self distances; the complete interpolated route
        # is still checked, including object and table.
        if not observation_admitted('azimuth_resolution'):break
        current=np.asarray(s['last']).copy();target=current.copy();rotation=Rotation.from_euler('z',np.pi/2).as_matrix()
        target[b[:2]]=center[:2]+rotation[:2,:2]@(current[b[:2]]-center[:2])
        target[b[3:]]=Rotation.from_matrix(rotation@Rotation.from_euler('ZYX',current[b[3:]]).as_matrix()).as_euler('ZYX')
        nodes=smooth_segment(current,target,_s3_steps(target-current,minimum=120),'observe_azimuth')
        audit=_s12_path_gate(robot,s['checker'],current,nodes)
        safe=min(float(robot.vertices(robot.fk(np.asarray(node[0])))[:,2].min())for node in nodes)>=float(report['bounds_world_m'][1][2])+.00065
        if audit['passed'] and safe:
            for q,n,phase in nodes:s5_step(s,q,n,phase,object_check=True)
            updated=s5_stationary_rgb(s,'observe_azimuth_settle',max_wait_steps=48)
            if updated is not None:report=updated
            s5_note(s['ctx'],'local_surface_view',dict(round=round_number,step=s['obs']['step'],map=report,action='azimuth_separated_exposure'))
    if needs_side and (report or {}).get('valid') and observation_admitted('low_angle_resolution'):
        from surface_observation import propose
        refined,_=s5_rgb_envelope(s,report)
        if refined is not None:s['info']=refined;s['checker']=SelfAwareGeometry(robot,refined);robot.ik_checker=s['checker']
        initial=s13_legal_start(s)
        proposal=propose(__import__('types').SimpleNamespace(**globals()),robot,volume,s['info'],s['checker'],initial)
        s5_note(s['ctx'],'side_surface_observation_plan',{k:v for k,v in proposal.items()if k!='path'})
        if proposal['passed']:
            for q,n,phase in proposal['path']:s5_step(s,q,n,phase,object_check=True)
            updated=s5_stationary_rgb(s,'observe_side_settle',max_wait_steps=48)
            if updated is not None:report=updated
            s5_note(s['ctx'],'local_surface_view',dict(step=s['obs']['step'],action='low_angle_side',map=report))
            refined,_=s5_rgb_envelope(s,report)
            if refined is not None:s['info']=refined;s['checker']=SelfAwareGeometry(robot,refined);robot.ik_checker=s['checker']
            # Opposite azimuth tests the other half of the local cross section.
            if not observation_admitted('opposite_low_angle_resolution'):return report
            current=s13_legal_start(s);target=np.asarray(s['last']).copy();center=np.asarray(s['info']['center'])
            rotation=Rotation.from_euler('z',np.pi).as_matrix()
            target[b[:2]]=center[:2]+rotation[:2,:2]@(target[b[:2]]-center[:2])
            target[b[3:]]=Rotation.from_matrix(rotation@Rotation.from_euler('ZYX',target[b[3:]]).as_matrix()).as_euler('ZYX')
            high=current.copy();high[b[2]]=.45;oriented=target.copy();oriented[b[:3]]=high[b[:3]]
            across=target.copy();across[b[2]]=.45;acts=[];cur=current.copy()
            for end,phase in [(high,'observe_side_raise'),(oriented,'observe_side_orient'),(across,'observe_side_translate'),(target,'observe_side_down')]:
                acts+=smooth_segment(cur,end,_s3_steps(end-cur,minimum=48),phase);cur=end
            audit=_s12_path_gate(robot,s['checker'],current,acts)
            s5_note(s['ctx'],'opposite_surface_observation_path',audit)
            if audit['passed']:
                for q,n,phase in acts:s5_step(s,q,n,phase,object_check=True)
                updated=s5_stationary_rgb(s,'observe_opposite_settle',max_wait_steps=48)
                if updated is not None:report=updated
                s5_note(s['ctx'],'local_surface_view',dict(step=s['obs']['step'],action='opposite_low_angle_side',map=report))
    return report


def s5_observe_initial(s):
    """Acquire live RGB before any grasp search; sensing never spends a closure."""
    robot=s['robot'];initial=s13_legal_start(s)
    if initial is None:return False
    proposal=independent_observation(robot,s['volume'].calibration,s['info'],initial,s['checker'],s['volume'])
    s5_note(s['ctx'],'initial_rgb_observation_plan',{k:v for k,v in proposal.items() if k!='path'})
    if not proposal['passed']:return False
    for q,n,phase in proposal['path']:
        s5_step(s,q,n,phase,object_check=True)
    entry=int(s['obs']['step']);report=None
    for wait in range(11):
        settled,_=stable_joint_response(s['obs']['actual_qvel'],s['hand'])
        velocity=np.abs(np.asarray(s['obs']['actual_qvel'])[robot.base_indices])
        fresh=int(s['obs']['image_state']['step'])>=entry
        if settled and velocity[:3].max()<.005 and velocity[3:].max()<.05 and fresh:
            report=s['volume'].carve(s['obs'],fuse=True)
            if report.get('valid'):break
        if wait<10:s5_step(s,s['last'],6,'observe_settle',object_check=True)
    # Several lenses at one hand pose need not resolve a narrow raised feature.
    # Fuse one checked translational baseline before treating a valid hull as
    # contact geometry; retain the existing whole-hand altitude/collision guard.
    if not (report or {}).get('valid'):
        # Repeated stationary images add no parallax. Keep the complete hand
        # above the search domain and use bounded lateral views before closure.
        home=np.asarray(s['last']).copy()
        baseline=float(np.clip(1.5*max(s['info']['half'][:2]),.012,.035))
        for axis,sign in ((0,1),(0,-1),(1,1),(1,-1)):
            current=np.asarray(s['last']).copy();target=home.copy()
            target[robot.base_indices[axis]]+=sign*baseline
            nodes=smooth_segment(current,target,_s3_steps(target-current,minimum=24),'observe_parallax')
            audit=_s12_path_gate(robot,s['checker'],current,nodes)
            safe=min(float(robot.vertices(robot.fk(np.asarray(node[0])))[:,2].min()) for node in nodes)>=proposal['safe_minimum_world_z_m']
            if not audit['passed'] or not safe:continue
            for q,n,phase in nodes:s5_step(s,q,n,phase,object_check=True)
            updated=s5_stationary_rgb(s,'observe_parallax_settle',max_wait_steps=24)
            report=updated or getattr(s['volume'],'last_report',report)
            s5_note(s['ctx'],'initial_rgb_active_view',dict(step=s['obs']['step'],axis=axis,sign=sign,baseline_m=baseline,map=report,actual_closures=0))
            if updated is not None:break
    report=resolve_small_rgb_surfaces(s,report)
    refined,change=s5_rgb_envelope(s,report or {})
    s5_note(s['ctx'],'initial_rgb_observation_result',dict(step=s['obs']['step'],exposure_step=s['obs']['image_state']['step'],exposure_q=s['obs']['image_state']['actual_q'],map=report,change_m=change,actual_closures=s.get('actual_grasps',0)))
    if refined is None:return False
    if s['obs'].get('initial_rgb_geometry') is not None:
        refined=install_initial_rgb_geometry(s,refined)
    s['info']=refined;s['checker']=SelfAwareGeometry(robot,refined)
    robot.ik_checker=s['checker']
    s['initial_observation_complete']=True
    return s13_legal_start(s) is not None

S11_CONFIG = {'required_digit_roles': ['thumb','index'], 'fast_close': True, 'local_retry': False, 'profile': 'fast', 'fingers': 'auto', 'task_ranking': True, 'evidence_recovery': True, 'task_wrench': {'mass_range_kg': [0.005, 0.015], 'friction': 0.3, 'normal_uncertainty': 0.15, 'max_normal_force': 1.0, 'lateral_force_n': 0.02, 'torque_nm': 0.0001, 'position_sigma_m': 0.0015, 'margin_tolerance': 0.1, 'pad_radius_m': 0.0012}}

def s16_ik_terms(robot, q, prior, targets, inward, normal_weight):
    q = np.asarray(q)
    prior = np.asarray(prior)
    targets = np.asarray(targets)
    inward = np.asarray(inward)
    p, n, _, poses = robot.tips(q)
    vertices = robot.vertices(poses)
    count = len(targets)
    scale = float(np.sqrt(2 / count))
    errors = np.linalg.norm(p - targets, axis=1)
    angles = np.arccos(np.clip(np.sum(n * inward, axis=1), -1, 1))
    position = (p - targets) * 1500 * scale
    normal = (n - inward) * normal_weight * scale
    table = np.minimum(vertices[:,2]-robot.ik_checker.table_z-.001,0.)*5000/np.sqrt(len(vertices))
    wrist = Rotation.from_matrix(Rotation.from_euler('ZYX',q[3:6]).as_matrix() @ Rotation.from_euler('ZYX',prior[3:6]).as_matrix().T).as_rotvec() * .25
    fingers = (q[robot.all_finger_indices] - prior[robot.all_finger_indices]) * .08 * np.sqrt(6/len(robot.all_finger_indices))
    components = dict(position=float(np.sum(position ** 2)), normal=float(np.sum(normal ** 2)), table=float(np.sum(table ** 2)), wrist_regularizer=float(np.sum(wrist ** 2)), finger_regularizer=float(np.sum(fingers ** 2)))
    joint_margin = np.minimum(q - robot.lo, robot.hi - q)
    return dict(contact_count=count, units=dict(position='m', angle='rad', wrist_translation='m', wrist_rotation_and_finger_joints='rad', residual='dimensionless weighted mixed objective'), position_weight_per_m=1500.0, normal_chord_weight=float(normal_weight), contact_count_normalization=scale, per_finger_position_error_m=errors.tolist(), max_position_error_m=float(errors.max()), rms_position_error_m=float(np.sqrt(np.mean(errors ** 2))), per_finger_normal_error_rad=angles.tolist(), max_normal_error_rad=float(angles.max()), rms_normal_error_rad=float(np.sqrt(np.mean(angles ** 2))), per_finger_position_squared_residual=np.sum(position ** 2, axis=1).tolist(), per_finger_normal_squared_residual=np.sum(normal ** 2, axis=1).tolist(), squared_residual_contributions=components, reconstructed_scipy_cost=0.5 * sum(components.values()), per_coordinate_limit_margin=joint_margin.tolist(), minimum_translation_limit_margin_m=float(joint_margin[:3].min()), minimum_angular_limit_margin_rad=float(joint_margin[3:].min()), table_clearance_m=float(vertices[:, 2].min()), q=q.tolist(), prior_q=prior.tolist(), targets_world_m=targets.tolist(), desired_inward_world=inward.tolist(), actual_pad_points_world_m=p.tolist(), actual_pad_normals_world=n.tolist(), hard_gate_scope='each finger position and normal plus full endpoint/path checker; RMS never replaces these gates')
_S16_ORIGINAL_OPTIMIZE = optimize

def optimize(robot, prior, targets, inward, normal_weight=2.5, seed_index=0):
    requested = float(normal_weight)
    common = None
    used = requested if common is None else float(common)
    q, meta = _S16_ORIGINAL_OPTIMIZE(robot, prior, targets, inward, normal_weight=used, seed_index=seed_index)
    used=float(meta.get('normal_weight',used))
    meta['s16_numerics'] = s16_ik_terms(robot, q, np.asarray(meta.get('solver_prior',prior)), np.asarray(meta.get('targets',targets)), inward, used)
    height=meta.get('height_excess_m',meta.get('contact_intent',{}).get('height_excess_m'))
    if height is not None:
        numerics=meta['s16_numerics'];scale=np.sqrt(2/len(height))
        squared=float(np.sum((np.asarray(height)*1500*scale)**2))
        numerics['squared_residual_contributions']['height_search_window']=squared
        numerics['reconstructed_scipy_cost']+=.5*squared
        numerics['admission_per_finger_error_m']=meta['per_finger_error_m']
        numerics['height_search_window_source']='same public 1.5mm position-uncertainty hypothesis around each proposed contact height'
    if meta.get('collision_refined'):
        terms=meta['s16_numerics']
        contributions=terms['squared_residual_contributions']
        contributions.pop('table')
        collision=robot.ik_checker.optimization_clearance(robot.fk(q))*3000
        contributions['source_mesh_clearance']=float(collision@collision)
        terms['reconstructed_scipy_cost']=.5*sum(contributions.values())
    meta['s16_numerics'].update(objective_phase=meta.get('objective_phase'),requested_normal_weight=requested, used_normal_weight=used, nfev=meta['nfev'], max_nfev=120, solver_success=meta['solver_success'], termination_detail_available=False, search_scope='final fixed-target IK only; region IK is a distinct preceding solver')
    return (q, meta)


def _slice_least_squares(robot,fun,x0,**kwargs):
    from scipy.optimize import OptimizeResult
    class SliceFinished(Exception):pass
    last={}
    def bounded(x):
        if last and time.process_time()>=robot.ik_call_deadline:raise SliceFinished()
        value=fun(x);last.update(x=np.asarray(x).copy(),fun=np.asarray(value).copy())
        return value
    try:return least_squares(bounded,x0,**kwargs)
    except SliceFinished:
        return OptimizeResult(x=last['x'],fun=last['fun'],cost=float(last['fun']@last['fun']/2),
            optimality=None,nfev=0,success=False,status=0,message='per-candidate CPU slice exhausted; current iterate retained for unchanged strict admission')


_UNBOUNDED_LEAST_SQUARES=least_squares

def least_squares(fun,x0,*args,**kwargs):
    """Every local basin shares a finite slice of the original worker budget."""
    from scipy.optimize import OptimizeResult
    deadline=time.process_time()+18.
    class BasinFinished(Exception):pass
    last={}
    def bounded(x):
        if last and time.process_time()>=deadline:raise BasinFinished()
        value=fun(x);last.update(x=np.asarray(x).copy(),fun=np.asarray(value).copy())
        return value
    try:return _UNBOUNDED_LEAST_SQUARES(bounded,x0,*args,**kwargs)
    except BasinFinished:
        return OptimizeResult(x=last['x'],fun=last['fun'],cost=float(last['fun']@last['fun']/2),
            optimality=None,nfev=0,success=False,status=0,message='finite local CPU budget; unchanged strict endpoint and whole-hand path still required')


def _recover_geometry_least_squares(fun,x0,**kwargs):
    lower,upper=kwargs.get('bounds',(-np.inf,np.inf))
    relative_step=kwargs.pop('diff_step',1e-4)
    def geometry_jacobian(x):
        x=np.asarray(x);value=fun(x);columns=[]
        lo=np.broadcast_to(lower,x.shape);hi=np.broadcast_to(upper,x.shape)
        for j in range(len(x)):
            step=max(abs(float(x[j]))*float(relative_step),1e-5)
            plus=float(hi[j]-x[j]);minus=float(x[j]-lo[j])
            if min(plus,minus)>=step:
                ahead=x.copy();behind=x.copy();ahead[j]+=step;behind[j]-=step
                columns.append((fun(ahead)-fun(behind))/(2.*step))
            else:
                h=min(step,plus)if plus>=min(step,minus)else -min(step,minus)
                trial=x.copy();trial[j]+=h
                columns.append((fun(trial)-value)/h)
        return np.column_stack(columns)
    return least_squares(fun,x0,jac=geometry_jacobian,**kwargs)


def task_contact_group(group):
    roles=S11_CONFIG.get("required_digit_roles")
    return roles is None or len(group)==len(roles) and all(any(role in name.lower() for name in group) for role in roles)
