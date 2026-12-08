"""URDF articulation defines a preferred closing face, not material properties."""
import numpy as np


def distal_closing_direction(hand, chain, centroid_local):
    """Find the terminal hinge branch which curls the digit toward its root.

    Joint signs, mesh charts and hand names are irrelevant. Probe legal joint
    travel and compare root-to-terminal reach, then express its instantaneous
    velocity in the terminal frame. Ambiguous geometry returns no preference.
    """
    q = np.clip(np.zeros(len(hand.joint_names)), hand.lower, hand.upper)
    poses = hand.fk(q)
    joints = [j for j in hand.joints if j[5] is not None
              and hand.joint_names[j[5]] in chain['joint_names']]
    if not joints:
        return None
    parent, child, origin, axis, kind, index = joints[-1]
    if kind != 'revolute' or not np.isfinite([hand.lower[index], hand.upper[index]]).all():
        return None
    terminal = chain['terminal_link']
    T = poses[terminal]
    point = T[:3, :3] @ centroid_local + T[:3, 3]
    root = poses[joints[0][1]][:3, 3]
    reach = np.linalg.norm(point-root)
    choices = []
    for bound in (hand.lower[index], hand.upper[index]):
        delta = bound-q[index]
        if abs(delta) < 1e-8:
            continue
        for fraction in (.25, .5, .75):
            trial = q.copy(); trial[index] += delta*fraction
            moved = hand.fk(trial)[terminal]
            distance = np.linalg.norm(moved[:3, :3] @ centroid_local + moved[:3, 3]-root)
            choices.append((distance, np.sign(delta)))
    if not choices:
        return None
    distance, sign = min(choices)
    if reach-distance < 1e-6:
        return None
    hinge = poses[parent] @ origin
    velocity = sign*np.cross(hinge[:3, :3] @ axis, point-hinge[:3, 3])
    speed = np.linalg.norm(velocity)
    if speed < 1e-8:
        return None
    return T[:3, :3].T @ (velocity/speed)


def preferred_closing_region(regions, direction, distal):
    """Choose a distal region with the largest available supported footprint.

    First require an inward face when one exists. Among regions supporting
    the same maximal disc, prefer distal reach; a flat proximal housing cannot
    win merely by matching a reference normal more closely. Small edge discs
    remain alternatives, but do not displace a fully supported default.
    This ranks geometry only; IK, actual normals and all path guards remain.
    """
    points=np.asarray([r['point'] for r in regions]);distal=np.asarray(distal)
    span=max(float(np.ptp(points@distal)),1e-6)
    alignment=np.asarray([np.dot(r['normal'],direction) for r in regions])
    eligible=np.flatnonzero(alignment>=.5).tolist() or list(range(len(regions)))
    radii=np.asarray([r.get('radius_m',0.) for r in regions])
    maximum=max(radii[i] for i in eligible)
    supported=[i for i in eligible if radii[i]>=maximum-1e-12]
    return max(supported,key=lambda i:(round(float(points[i]@distal)/span,8),
        round(float(alignment[i]),8),
        -round(float(np.linalg.norm(points[i]-points.mean(0)))/span,8)))
