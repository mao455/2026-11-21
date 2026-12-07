#!/usr/bin/env python3
"""Browse the audited success collection using measured, synchronized physics states.

No simulator or policy is started. Pickles are trusted local experiment artifacts.
The 10 mm rule selects a display frame; it never determines success membership.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import pickle
import threading
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation
import trimesh
import viser

from geometry import matrix
from hand_description import HandDescription, resolve_mesh, _origin

ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = ROOT / 'validation/viser_replay/combined_collection.json'
OBJECT_COLOR = (201, 198, 192)


def add_matte_mesh(scene, name, mesh, color):
    view = mesh.copy()
    view.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
        baseColorFactor=tuple(color)+(255,), metallicFactor=0.0, roughnessFactor=1.0,
        alphaMode='OPAQUE', doubleSided=True))
    # Explicit normals are necessary for lit GLB rendering in the Viser client.
    return scene.add_glb(name, view.export(file_type='glb', include_normals=True),
                         cast_shadow=False, receive_shadow=False)


def object_sort_key(value):
    suffix = value.rsplit('_', 1)[-1]
    return (0, int(suffix), value) if suffix.isdigit() else (1, 0, value)


def resolve_path(value, parent):
    p = Path(value).expanduser()
    return p if p.is_absolute() else parent / p


def joint_indices(recorded_names, model_names):
    if len(recorded_names) != len(set(recorded_names)):
        raise ValueError('Duplicate recorded joint names')
    if set(recorded_names) != set(model_names):
        raise ValueError('Recorded joint names do not match the episode URDF')
    return np.array([recorded_names.index(n) for n in model_names], dtype=int)


def first_lift_frame(poses, initial_pose, bottom_z, table_z):
    eligible = np.flatnonzero((poses[:, 2] - initial_pose[2] >= .010)
                             & (np.asarray(bottom_z) > table_z))
    return int(eligible[0]) if len(eligible) else None


def bottom_heights(vertices, poses):
    """Same world-mesh minimum used by geometry.Audit; hull only reduces vertices.

    Linear height extrema over the hull and the original mesh are identical.
    The displayed object retains its original, non-convex geometry.
    """
    vertices = np.unique(np.asarray(vertices), axis=0)
    try:
        vertices = vertices[ConvexHull(vertices).vertices]
    except QhullError:
        pass
    z_axes = Rotation.from_quat(poses[:, [4, 5, 6, 3]]).as_matrix()[:, 2, :]
    result = np.empty(len(poses))
    for start in range(0, len(poses), 256):
        end = min(start + 256, len(poses))
        result[start:end] = (z_axes[start:end] @ vertices.T).min(axis=1) + poses[start:end, 2]
    return result


@dataclass
class Episode:
    entry: dict
    path: Path
    data: dict
    mesh: trimesh.Trimesh
    urdf: Path
    bottom_z: np.ndarray
    default_frame: int | None
    source: str

    @property
    def label(self):
        return f"{self.entry['hand']} · {self.entry['name']}"

    def report(self):
        i = self.default_frame
        scene = self.data['scene']
        return dict(name=self.entry['name'], object_id=self.entry['object_id'],
                    hand=self.entry['hand'], frames=len(self.data['actual_q']),
                    default_frame=i, default_step=None if i is None else int(self.data['step'][i]),
                    default_time_s=None if i is None else float(self.data['time_s'][i]),
                    lift_mm=None if i is None else float((self.data['object_pose'][i, 2] - scene['initial_object_pose'][2])*1000),
                    bottom_clearance_mm=None if i is None else float((self.bottom_z[i]-scene['robot_description']['table_z'])*1000),
                    trajectory_source=self.source, urdf=str(self.urdf), mesh=str(scene['mesh']),
                    original_success=self.entry.get('success'),
                    object_color=list(OBJECT_COLOR),
                    original_protocol=self.entry.get('score', {}).get('protocol_id'))


def load_episode(entry, manifest_parent):
    path = resolve_path(entry['episode'], manifest_parent)
    pkl = resolve_path(entry.get('motion_pkl', str(path/'motion.pkl')), manifest_parent)
    if pkl.is_file():
        with pkl.open('rb') as stream:
            data = pickle.load(stream)
        if 'trajectory' in data:
            # Delivered XHand PKLs contain the complete measured episode inside
            # trajectory; batch_samples alone is only the final held state.
            scene = json.loads((path/'scene.json').read_text())
            scene['mesh'] = entry.get('mesh', scene['mesh'])
            data = {key: data['trajectory'][key] for key in
                    ('step', 'time_s', 'actual_q', 'object_pose', 'phase')}
            data.update(scene=scene, joint_names=scene['robot_description']['joint_names'])
        source = str(pkl)
    elif (path/'steps.jsonl').is_file() and (path/'scene.json').is_file():
        scene = json.loads((path/'scene.json').read_text())
        keys = ('step', 'time_s', 'actual_q', 'object_pose', 'phase')
        data = {key: [] for key in keys}
        with (path/'steps.jsonl').open() as stream:
            for line in stream:
                row = json.loads(line)
                for key in keys:
                    data[key].append(row[key])
        data.update(scene=scene, joint_names=scene['robot_description']['joint_names'])
        source = str(path/'steps.jsonl')
    else:
        raise FileNotFoundError(f'TRAJECTORY_MISSING: {pkl}; {path / "steps.jsonl"}')
    for key in ('step', 'time_s', 'actual_q', 'object_pose'):
        data[key] = np.asarray(data[key])
    n = len(data['step'])
    names = list(data['joint_names'])
    if (n == 0 or data['actual_q'].shape != (n, len(names))
            or data['object_pose'].shape != (n, 7) or data['time_s'].shape != (n,)):
        raise ValueError('Empty or mismatched measured trajectory arrays')
    for key in ('actual_q', 'object_pose', 'time_s'):
        if not np.isfinite(data[key]).all():
            raise ValueError(f'Non-finite measured {key}')
    if np.any(np.diff(data['step']) <= 0) or np.any(np.diff(data['time_s']) <= 0):
        raise ValueError('Physics steps/timestamps must increase strictly')
    scene = data['scene']
    urdf = resolve_path(scene['robot_description']['urdf_path'], path)
    if not urdf.is_file():
        raise FileNotFoundError(f'MODEL_MISSING: {urdf}')
    model = HandDescription(urdf)
    joint_indices(names, model.joint_names)
    mesh_path = resolve_path(scene['mesh'], path)
    mesh = trimesh.load(mesh_path, force='mesh', process=False)
    bottom = bottom_heights(mesh.vertices, data['object_pose'])
    default = first_lift_frame(data['object_pose'], scene['initial_object_pose'],
                               bottom, scene['robot_description']['table_z'])
    return Episode(entry, path, data, mesh, urdf, bottom, default, source)


def load_catalog(manifest):
    manifest = Path(manifest).resolve()
    collection = json.loads(manifest.read_text())
    # This list is the existing audited success membership, not a new score.
    entries = [e for e in collection['successes'] if e.get('success') is True]
    playable, unavailable = [], []
    for entry in entries:
        try:
            playable.append(load_episode(entry, manifest.parent))
        except (OSError, ValueError, KeyError, pickle.UnpicklingError, EOFError) as exc:
            unavailable.append(dict(object_id=entry['object_id'], name=entry['name'],
                                    hand=entry['hand'], reason=str(exc)))
    return entries, playable, unavailable


@lru_cache(maxsize=128)
def visual_mesh(path, face_budget):
    """Cache normalized presentation meshes by content."""
    with open(path, 'rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    cache = Path.home()/'.cache/fingereye_replay'
    cache.mkdir(parents=True, exist_ok=True)
    cached = cache/f'{digest}_v3_{face_budget}.npz'
    if cached.exists():
        with np.load(cached) as data:
            return trimesh.Trimesh(data['vertices'], data['faces'], process=False)
    mesh = trimesh.load(path, force='mesh', process=True)
    target = face_budget
    if len(mesh.faces) > target:
        # QEM stopping thresholds are scale dependent. Normalize meter-sized CAD
        # parts before simplification, then restore their exact units/origin.
        extent = float(mesh.extents.max())
        center = mesh.bounds.mean(axis=0)
        mesh.vertices = (mesh.vertices-center)/extent
        mesh = mesh.simplify_quadric_decimation(face_count=target, aggression=3)
        mesh.vertices = mesh.vertices*extent+center
    # Cache only display geometry, never physics, trajectory, or model inputs.
    tmp = cached.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, vertices=mesh.vertices, faces=mesh.faces)
    tmp.replace(cached)
    return mesh


class HandRenderer:
    """Reuse the experiment's named-joint FK and URDF asset resolver."""
    def __init__(self, scene, urdf, recorded_names, face_budget):
        self.model = HandDescription(urdf)
        self.indices = joint_indices(list(recorded_names), self.model.joint_names)
        self.parts = []
        tree = ET.parse(urdf).getroot()
        materials = {m.get('name'): m.find('color') for m in tree.findall('material')}
        for link in tree.findall('link'):
            # URDF visual geometry, with collision as an explicit per-link fallback.
            for j, visual in enumerate(link.findall('visual') or link.findall('collision')):
                material = visual.find('material')
                # CameraBlue is an optical field-of-view pyramid, not hand
                # geometry. Keep the physical camera housings and their colors.
                if material is not None and material.get('name') == 'CameraBlue':
                    continue
                g = visual.find('geometry')
                if g is None:
                    continue
                mesh_spec = g.find('mesh')
                if mesh_spec is not None:
                    filename = str(resolve_mesh(urdf, mesh_spec.get('filename')))
                    mesh = visual_mesh(filename, face_budget).copy()
                    mesh.apply_scale(np.fromstring(mesh_spec.get('scale', '1 1 1'), sep=' '))
                elif g.find('box') is not None:
                    mesh = trimesh.creation.box(np.fromstring(g.find('box').get('size'), sep=' '))
                elif g.find('sphere') is not None:
                    mesh = trimesh.creation.icosphere(radius=float(g.find('sphere').get('radius')))
                elif g.find('cylinder') is not None:
                    spec = g.find('cylinder')
                    mesh = trimesh.creation.cylinder(float(spec.get('radius')), float(spec.get('length')))
                else:
                    raise ValueError(f'Unsupported visual geometry: {link.get("name")}')
                material = visual.find('material')
                color = None
                if material is not None:
                    color = material.find('color')
                    if color is None:
                        color = materials.get(material.get('name'))
                rgb = (155, 165, 177) if color is None else tuple(
                    int(round(v*255)) for v in np.fromstring(color.get('rgba'), sep=' ')[:3])
                node = add_matte_mesh(scene, f'/hand/{link.get("name")}/{j}', mesh, rgb)
                self.parts.append((link.get('name'), _origin(visual.find('origin')), node, mesh.bounds))
        if not self.parts:
            raise ValueError('Episode URDF contains no renderable hand geometry')

    def update(self, actual_q):
        fk = self.model.fk(actual_q[self.indices])
        for link, origin, node, _ in self.parts:
            transform = fk[link] @ origin
            node.position = transform[:3, 3]
            node.wxyz = Rotation.from_matrix(transform[:3, :3]).as_quat()[[3, 0, 1, 2]]

    def bounds(self, actual_q):
        fk = self.model.fk(actual_q[self.indices])
        points = []
        for link, origin, _, bounds in self.parts:
            t = fk[link] @ origin
            corners = trimesh.bounds.corners(bounds)
            points.append(corners @ t[:3, :3].T + t[:3, 3])
        return np.concatenate(points)

    def remove(self):
        for _, _, node, _ in self.parts:
            node.remove()


class ReplayViewer:
    def __init__(self, episodes, unavailable, host, port, face_budget=20000):
        self.episodes = episodes
        self.unavailable = unavailable
        self.groups = {}
        for episode in episodes:
            self.groups.setdefault(episode.entry['object_id'], []).append(episode)
        self.objects = sorted(self.groups, key=object_sort_key)
        self.lock = threading.RLock()
        self.face_budget = face_budget
        self.hand = None
        self.object_node = None
        self.episode = None
        self.frame = 0
        self.playing = False
        self.anchor_wall = self.anchor_time = 0.
        self.server = viser.ViserServer(host=host, port=port, label='成功抓取回放')
        self.server.scene.world_axes.visible = False
        self.server.scene.set_up_direction('+z')
        self.server.scene.configure_environment_map(None, background=False)
        self.server.scene.configure_default_lights(enabled=True, cast_shadow=False)
        self.server.scene.add_light_ambient('/lighting/ambient', intensity=0.35)
        self.server.scene.add_light_hemisphere('/lighting/fill', intensity=0.65,
            position=(0.0, 0.0, 3.0),
            sky_color=(255, 255, 255), ground_color=(225, 230, 238))
        self.server.gui.configure_theme(control_layout='floating', control_width='medium',
                                        show_logo=False, show_share_button=False)
        # Viser's WebGL canvas already has alpha; remove the enclosing white CSS
        # backgrounds using the public HTML API. No installed client is modified.
        self.server.gui.add_html('''<style>
html,body,#root,#root div:has(canvas) {background:transparent !important;}
</style>''')
        self.server.gui.add_markdown(f'**{len(self.objects)} 个物体 · {len(episodes)} 条成功轨迹**\n\n原实验评分：success')
        self.object_slider = self.server.gui.add_slider('物体', min=1, max=max(2, len(self.objects)),
            step=1, initial_value=1, disabled=len(self.objects)==1)
        self.object_text = self.server.gui.add_text('当前物体 ID', initial_value='', disabled=True)
        self.episode_select = self.server.gui.add_dropdown('成功回合', options=['加载中'])
        self.frame_slider = self.server.gui.add_slider('轨迹帧', min=0, max=1, step=1, initial_value=0)
        self.play = self.server.gui.add_checkbox('播放', initial_value=False)
        self.restart = self.server.gui.add_button('从头播放')
        self.default_button = self.server.gui.add_button('跳到首次抬升 10 mm')
        self.reframe = self.server.gui.add_button('重置视角')
        self.status = self.server.gui.add_markdown('加载中…')
        self.server.gui.add_markdown('逐帧显示仿真实测状态。播放到末帧自动暂停。\n\n首次抬升 10 mm 且底部离桌，仅用于选择默认展示帧。')
        if unavailable:
            self.server.gui.add_markdown('**无法回放的成功样本**\n\n'+'\n'.join(
                f"- {e['object_id']} / {e['name']}: {e['reason']}" for e in unavailable))
        else:
            self.server.gui.add_markdown('缺少轨迹的成功样本：**无**')
        self.object_slider.on_update(self._object_changed)
        self.episode_select.on_update(self._episode_changed)
        self.frame_slider.on_update(self._frame_changed)
        self.play.on_update(self._play_changed)
        self.restart.on_click(self._restart)
        self.default_button.on_click(self._default)
        self.reframe.on_click(lambda _: self.reset_camera())
        self.server.on_client_connect(self._client_connected)
        self.select_object(0)

    async def _object_changed(self, event):
        if event.client_id is not None:
            self.select_object(int(self.object_slider.value)-1)

    async def _episode_changed(self, event):
        if event.client_id is not None:
            with self.lock:
                options = self.groups[self.object_text.value]
                selected = next((e for e in options if e.label == self.episode_select.value), None)
                if selected is not None:
                    self.select_episode(selected)

    async def _frame_changed(self, event):
        if event.client_id is not None:
            with self.lock:
                self.play.value = False
                self.playing = False
                self.show_frame(int(self.frame_slider.value))

    async def _play_changed(self, event):
        if event.client_id is not None:
            with self.lock:
                if self.play.value and self.frame == len(self.episode.data['step'])-1:
                    self.show_frame(0)
                self._anchor()
                self.playing = self.play.value

    def _client_connected(self, client):
        with self.lock:
            if self.episode is None:
                return
            self.playing = False
            self.play.value = False
            self.show_frame(self.episode.default_frame or 0)
            self.reset_camera(client)

    def _anchor(self):
        self.anchor_wall = time.monotonic()
        self.anchor_time = float(self.episode.data['time_s'][self.frame])

    async def _restart(self, _):
        with self.lock:
            self.show_frame(0)
            self.reset_camera(fit_trajectory=True)
            self._anchor()
            self.playing = True
            self.play.value = True

    async def _default(self, _):
        with self.lock:
            self.play.value = False
            self.playing = False
            self.show_frame(self.episode.default_frame or 0)

    def select_object(self, index):
        with self.lock:
            object_id = self.objects[index]
            self.object_text.value = object_id
            episodes = self.groups[object_id]
            self.episode_select.options = [e.label for e in episodes]
            self.episode_select.value = episodes[0].label
            self.episode_select.disabled = len(episodes)==1
            self.select_episode(episodes[0])

    def select_episode(self, episode):
        with self.lock, self.server.atomic():
            self.play.value = False
            self.playing = False
            if self.hand:
                self.hand.remove()
                self.object_node.remove()
            self.episode = episode
            self.hand = HandRenderer(self.server.scene, episode.urdf,
                                     episode.data['joint_names'], self.face_budget)
            self.object_node = add_matte_mesh(self.server.scene, '/object', episode.mesh,
                OBJECT_COLOR)
            self.frame_slider.max = len(episode.data['step'])-1
            self.frame_slider.disabled = len(episode.data['step'])==1
            self.default_button.disabled = episode.default_frame is None
            self.show_frame(episode.default_frame or 0)
            self.reset_camera()

    def show_frame(self, index):
        with self.lock, self.server.atomic():
            ep = self.episode
            i = max(0, min(int(index), len(ep.data['step'])-1))
            self.frame = i
            self.frame_slider.value = i
            self.hand.update(ep.data['actual_q'][i])
            pose = ep.data['object_pose'][i]
            self.object_node.position = pose[:3]
            self.object_node.wxyz = pose[3:]
            lift = (pose[2]-ep.data['scene']['initial_object_pose'][2])*1000
            clearance = (ep.bottom_z[i]-ep.data['scene']['robot_description']['table_z'])*1000
            default_text = str(ep.default_frame) if ep.default_frame is not None else '无符合帧，展示首帧'
            phase = ep.data['phase'][i] if 'phase' in ep.data else ''
            self.status.content = (f"**{ep.entry['hand']} · {ep.entry['object_id']}**\n\n"
                f"帧 **{i} / {len(ep.data['step'])-1}** · {ep.data['time_s'][i]:.3f} s\n\n"
                f"实际抬升 **{lift:.3f} mm** · 底部离桌 **{clearance:.3f} mm**\n\n"
                f"默认帧：{default_text} · 阶段：{phase}")

    def reset_camera(self, client=None, fit_trajectory=False):
        with self.lock:
            if self.episode is None or self.hand is None:
                return
            ep = self.episode
            q = ep.data['actual_q'][self.frame]
            p = matrix(ep.data['object_pose'][self.frame])
            obj = ep.mesh.vertices @ p[:3, :3].T + p[:3, 3]
            points = np.concatenate((self.hand.bounds(q), obj))
            if fit_trajectory:
                indices = np.unique(np.linspace(0, len(ep.data['step'])-1, 128).astype(int))
                points = np.concatenate([points] + [self.hand.bounds(ep.data['actual_q'][i])
                                                   for i in indices])
            lo, hi = points.min(axis=0), points.max(axis=0)
            center = (lo+hi)/2
            # Reuse the batch's offline presentation view when it exists.
            selection = ep.path.parents[2]/'camera_selection.json'
            azimuth = 35.
            if selection.is_file():
                choices = json.loads(selection.read_text())
                name = ep.entry['name'].replace('_visible','')
                azimuth = choices.get(name, {}).get('best', {}).get('azimuth_deg', azimuth)
            a, elev = np.deg2rad([azimuth, 20.])
            direction = np.array([np.cos(elev)*np.cos(a), np.cos(elev)*np.sin(a), np.sin(elev)])
            distance = max(.22, float(np.linalg.norm(hi-lo))*1.55)
            clients = [client] if client is not None else self.server.get_clients().values()
            for c in clients:
                c.camera.up_direction = (0.,0.,1.)
                c.camera.position = center+distance*direction
                c.camera.look_at = center
                c.camera.fov = np.deg2rad(42.)
                c.camera.near = .001
                c.camera.far = 20.

    def run(self):
        while True:
            with self.lock:
                if self.playing:
                    times = self.episode.data['time_s']
                    current_time = self.anchor_time + time.monotonic()-self.anchor_wall
                    frame = min(len(times)-1, int(np.searchsorted(times, current_time, side='right')-1))
                    if frame != self.frame:
                        self.show_frame(frame)
                    if frame == len(times)-1:
                        self.play.value = False
                        self.playing = False
            time.sleep(1/60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8088)
    parser.add_argument('--hand-faces-per-mesh', type=int, default=20000)
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--report', type=Path, default=ROOT/'validation/viser_replay/catalog.json')
    args = parser.parse_args()
    entries, episodes, unavailable = load_catalog(args.manifest)
    report = dict(manifest=str(args.manifest.resolve()), original_success_count=len(entries),
                  playable_count=len(episodes), object_ids=sorted({e.entry['object_id'] for e in episodes}),
                  missing_trajectories=[e for e in unavailable if 'TRAJECTORY_MISSING' in e['reason']],
                  unavailable=unavailable, episodes=[e.report() for e in episodes])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if args.audit_only:
        return
    if not episodes:
        raise SystemExit('No playable success trajectories; see report for IDs and reasons')
    viewer = ReplayViewer(episodes, unavailable, args.host, args.port, args.hand_faces_per_mesh)
    print(f'READY http://{args.host}:{viewer.server.get_port()}', flush=True)
    try:
        viewer.run()
    except KeyboardInterrupt:
        viewer.server.stop()


if __name__ == '__main__':
    main()
