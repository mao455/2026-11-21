"""Replay checked closure travel from public episode records, without physics.

Legacy traces omitted voxel centres. Recover them only when every recorded
corner verifies the exact ordered eight-corner encoding; never fill a hull.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def public_voxel_info(info):
    info = {k: np.asarray(v) if isinstance(v, list) else v for k, v in info.items()}
    if 'rgb_occupied_points' in info:
        return info, dict(source='recorded public occupied points')
    cloud = np.asarray(info['collision_points'], float)
    if cloud.ndim != 2 or cloud.shape[1] != 3 or not len(cloud) or len(cloud) % 8:
        raise ValueError('No recorded occupancy or complete eight-corner encoding')
    blocks = cloud.reshape(8, -1, 3)
    centers = blocks.mean(0)
    edges = np.array([(blocks[i]-blocks[0]).mean(0) for i in (4, 2, 1)])
    sizes = np.linalg.norm(edges, axis=1)
    if not np.isfinite(cloud).all() or sizes.min() <= 0 or np.ptp(sizes) > 1e-10:
        raise ValueError('Recorded corners do not encode equal finite voxel edges')
    axes = (edges / sizes[:, None]).T
    if np.max(abs(axes.T @ axes-np.eye(3))) > 1e-10 or np.linalg.det(axes) <= 0:
        raise ValueError('Recorded voxel axes are not a proper rigid frame')
    half = float(sizes.mean()/2)
    offsets = np.array([[a, b, c] for a in (-half, half)
                        for b in (-half, half) for c in (-half, half)]) @ axes.T
    error = float(np.max(abs(blocks-centers[None, :, :]-offsets[:, None, :])))
    if error > 1e-10:
        raise ValueError('Recorded cloud does not exactly reproduce all eight corner blocks')
    pose = np.eye(4)
    pose[:3, :3] = axes
    info.update(rgb_occupied_points=centers, rgb_voxel_m=2*half, rgb_pose_matrix=pose)
    return info, dict(source='validated ordered public voxel-corner blocks',
                      count=len(centers), voxel_m=2*half,
                      maximum_reconstruction_error_m=error)


def replay(episode):
    import strategy
    from contact_intent import ObservedContactSupport
    from closure_task import probe_coverage
    from contact_regions import sort_task_candidates

    strategy._ACTIVE_DESCRIPTION = json.loads(
        (episode/'public/initial.json').read_text())['robot_description']
    robot = strategy.Robot()
    plans = []
    with (episode/'agent_trace.jsonl').open() as stream:
        for line in stream:
            event = json.loads(line)
            if event.get('op') != 'note':
                continue
            plan = json.loads(event['text']).get('s5_plan')
            if plan is None:
                continue
            info, encoding = public_voxel_info(plan['info'])
            support = ObservedContactSupport(info)
            candidates = plan['candidates']
            previous = [c['meta']['candidate_id'] for c in candidates]
            rows = []
            for candidate in candidates:
                meta = candidate['meta']
                robot.select_pair(meta['contact_fingers'], meta['hand_contact_regions'])
                strategy.apply_contact_geometry(robot, meta)
                points = robot.tips(np.asarray(candidate['q']))[0]
                preview = meta['lift_tail_audits']['servo']
                travel = preview.get('achievable_squeeze_per_contact_m',
                                     preview['achievable_squeeze_m'])
                entry = support.ray_entries(points, candidate['inward'])
                coverage = probe_coverage(travel, entry,
                    [r['position_uncertainty_m'] for r in meta['contact_regions']])
                meta['closure_coverage'] = coverage
                rows.append(dict(candidate_id=meta['candidate_id'], coverage=coverage,
                    actual_fk_points_m=points.tolist(),
                    conservative_minimum_travel_used='achievable_squeeze_per_contact_m' not in preview))
            ordered = sort_task_candidates(candidates)
            plans.append(dict(step=plan['step'], attempt=plan['attempt'],
                previous_order=previous, new_order=[c['meta']['candidate_id'] for c in ordered],
                voxel_encoding=encoding, candidates=rows))
    if not plans:
        raise ValueError(f'No recorded candidate plan in {episode}')
    return dict(episode=str(episode.resolve()), plans=plans)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent
    sources = ['strategy.py', 'closure_task.py', 'contact_intent.py', 'contact_regions.py']
    result = dict(scope='public same-input ranking replay; no solver rerun, physical contact or success claim',
        source_sha256={name: hashlib.sha256((directory/name).read_bytes()).hexdigest() for name in sources},
        cases=[replay(path) for path in args.episode])
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    for case in result['cases']:
        for plan in case['plans']:
            print(case['episode'], plan['previous_order'], '->', plan['new_order'])
