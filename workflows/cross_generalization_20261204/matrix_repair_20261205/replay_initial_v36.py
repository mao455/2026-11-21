"""Offline diagnosis using archived public RGB and measured exposure joints only."""
from pathlib import Path
import sys, json, time
import numpy as np

ROOT = Path(__file__).resolve().parent
SRC = Path('/home/CNS2025331827/docs/fingereye_cross_generalization_20261204/FingerEyeLab/experiments/rax_dexbin_tinyobj')
sys.path.insert(0, str(SRC))
import strategy as s


def replay(case):
    ep = ROOT / case / 'episode'
    initial = json.loads((ep / 'public/initial.json').read_text())
    s._ACTIVE_DESCRIPTION = initial['robot_description']
    s.CAMERAS = tuple(s._ACTIVE_DESCRIPTION['fingereye_calibration'])
    s.STAGE3_SUPPORT_CAMERAS = s.CAMERAS
    robot = s.Robot()
    step = 0
    needed = set()
    plan = None
    last_descend = None
    for line in (ep / 'agent_trace.jsonl').open():
        event = json.loads(line)
        if event.get('op') == 'step':
            step += event['steps']
            if event['phase'] == 'observe_descend':
                last_descend = step
            if event['phase'] in ('observe_settle', 'observe_parallax_settle'):
                needed.add(step)
        if event.get('op') != 'note':
            continue
        note = json.loads(event['text'])
        if 'initial_rgb_observation_plan' in note:
            plan = note['initial_rgb_observation_plan']
        for key in ('initial_rgb_active_view', 's5_stationary_rgb'):
            if key in note:
                needed.add(note[key]['step'])
        if 'initial_rgb_observation_result' in note:
            finish = note['initial_rgb_observation_result']
            needed.add(finish['step'])
            break
    if last_descend is not None:
        needed.add(last_descend)
    observations = {}
    for line in (ep / 'public_responses.jsonl').open():
        obs = json.loads(line).get('observation', {})
        if obs.get('step', 0) > finish['step']:
            break
        if obs.get('step') in needed or obs.get('step') == 0:
            observations[obs['step']] = obs
    info = s._S3_ESTIMATE(observations[0])
    volume = s._S3_VOLUME(robot, s._ACTIVE_DESCRIPTION['fingereye_calibration'], info)
    original_frames = volume.frames
    extra_cameras = {}
    def with_background(obs):
        poses, frames = original_frames(obs)
        exposure = s.s9_exposure(obs)
        missing = {}
        for name, f in exposure['fingereye'].items():
            if name in frames:
                continue
            rgb = np.load(f['rgb_path'], allow_pickle=False)
            mask = s.color_foreground(rgb, volume.hue)
            camera = poses[volume.calibration[name]['camera_link']]
            missing[name] = (camera, volume.rays[name])
            sdf = (s.distance_transform_edt(~mask)-s.distance_transform_edt(mask)
                   if mask.any() else np.full(mask.shape, np.hypot(*mask.shape)))
            frames[name] = dict(mask=mask, reliable=s.color_reliability(rgb),
                                sdf=sdf, camera=camera)
        depths = volume.visibility.depth(poses, missing)
        for name in missing:
            frames[name]['robot_depth'] = depths[name].reshape(volume.size[::-1])
        extra_cameras[obs['step']] = list(missing)
        return poses, frames
    results = {}
    for mode in ('original', 'include_background'):
        volume.reset_fusion()
        volume.frames = original_frames if mode == 'original' else with_background
        started = time.perf_counter()
        history = []
        for step in sorted(needed):
            if step not in observations:
                continue
            report = volume.carve(observations[step], fuse=True)
            history.append({k: report.get(k) for k in
                ('step','valid','truncated','occupied_voxels','bounds_world_m','usable_views')})
        results[mode] = dict(final=history[-1], history=history,
                             wall_s=time.perf_counter()-started)
    target = np.array(plan['selected']['q'])
    actual_low = float(robot.vertices(robot.fk(target))[:, 2].min())
    results['parallax_clearance'] = dict(low_m=actual_low,
        required_m=plan['safe_minimum_world_z_m'],
        direct_comparison=actual_low >= plan['safe_minimum_world_z_m'],
        same_tolerance_as_observation_route=actual_low >= plan['safe_minimum_world_z_m']-1e-12)
    results['extra_cameras'] = extra_cameras
    (ROOT / (case+'_rgb_v36.json')).write_text(json.dumps(results, indent=2))
    print(case, json.dumps({k:v['final'] for k,v in results.items() if 'final' in v}),
          results['parallax_clearance'], flush=True)


if __name__ == '__main__':
    for case in sys.argv[1:]:
        replay(case)
