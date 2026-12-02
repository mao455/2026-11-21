"""Bounded single-digit IK with original nominal-offset and collision guards."""
import numpy as np
from scipy.optimize import least_squares
PARAMETERS = {"advance_m": .0001}

def correction(api, s, digit):
    robot = s['robot']; current = s['last'].copy()
    remaining = api['S5_CAP']-np.asarray(s['squeeze'])
    amount = min(PARAMETERS['advance_m'], remaining[digit])
    if amount < 1e-7:
        return None, dict(reason='nominal_target_offset_exhausted', remaining_m=remaining.tolist())
    points, normals, _, _ = robot.tips(current)
    desired = points.copy(); desired[digit] += np.asarray(s['c']['inward'][digit])*amount
    # Fix the palm and every other finger. The command changes a real digit.
    finger = robot.finger_names[digit]
    indices = np.asarray(robot.description.finger_joint_indices[finger], int)
    lower = np.maximum(robot.lo[indices]+1e-7, current[indices]-.065)
    upper = np.minimum(robot.hi[indices]-1e-7, current[indices]+.065)
    def decode(x):
        q = current.copy(); q[indices] = x; return q
    def residual(x):
        p, n, _, _ = robot.tips(decode(x))
        return np.r_[(p[digit]-desired[digit])*2000,
                     (n[digit]-normals[digit])*.5, (x-current[indices])*.02]
    fit = least_squares(residual, np.clip(current[indices], lower+1e-9, upper-1e-9),
                        bounds=(lower, upper), max_nfev=35)
    target = decode(fit.x)
    actual_advance = float((robot.tips(target)[0][digit]-points[digit]) @ s['c']['inward'][digit])
    checks = [s['checker'].check(current+(target-current)*v, object_check=False)
              for v in (0., .25, .5, .75, 1.)]
    passed = (all(c['passed'] for c in checks) and actual_advance > amount*.5
              and np.max(abs(target-current)) <= .07)
    report = dict(finger=finger, digit=digit, desired_advance_m=amount,
                  commanded_FK_advance_m=actual_advance, passed=bool(passed),
                  remaining_m=remaining.tolist(), checks=checks)
    return (target if passed else None), report
