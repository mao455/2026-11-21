"""Physical closure targets and bounded IK progress, independent of hand ID.

These functions certify commanded FK only. The caller must still audit the
whole motion path and observe physical response before inferring resistance.
"""
import numpy as np


def probe_coverage(available, visual_entry, uncertainty):
    """Reserve uncertain contact search AFTER reaching the visual support.

    The interval before a ray first reaches occupancy consumes actuator travel.
    It cannot simultaneously count as reserve for the unknown physical surface.
    This ranks geometric hypotheses; it does not certify physical contact.
    """
    available, entry, sigma = np.broadcast_arrays(np.asarray(available, float),
        np.asarray(visual_entry, float), np.asarray(uncertainty, float))
    if (not np.isfinite(np.r_[available, sigma]).all() or np.any(available < 0.)
            or np.any(sigma <= 0.) or np.isnan(entry).any() or np.any(entry < 0.)):
        raise ValueError('Invalid physical probe travel/uncertainty')
    fraction = np.clip((available-entry)/sigma, 0., 1.)
    return dict(available=True, all_budgeted=bool(np.all(fraction >= 1.-1e-9)),
        minimum_fraction=float(fraction.min()), fraction_per_contact=fraction.tolist(),
        achievable_travel_m=available.tolist(),
        visual_entry_m=[float(x) if np.isfinite(x) else None for x in entry],
        required_travel_m=[float(x) if np.isfinite(x) else None for x in entry+sigma],
        uncertainty_m=sigma.tolist(), contact_confirmed=False,
        source='commanded FK reserve after exact rays into public occupied voxels')


def closure_target_report(robot, q, points, inward, requested):
    requested = np.broadcast_to(np.asarray(requested, float), (len(points),))
    actual = robot.tips(q)[0]
    goals = np.asarray(points) + np.asarray(inward) * requested[:, None]
    errors = np.linalg.norm(actual-goals, axis=1)
    travel = np.sum((actual-points)*inward, axis=1)
    return dict(passed=bool(np.all(errors <= .0001)), threshold_m=.0001,
        requested_squeeze_m=requested.tolist(), commanded_squeeze_m=travel.tolist(),
        target_error_m=errors.tolist(), source='actual commanded FK; not physical contact')


def solve_bounded_probe(robot, reference, points, inward, current, proposed, solve):
    """Backtrack a refused increment without changing its task or hard gate.

    Failure at s+delta does not imply failure at s+alpha*delta. Keep the
    original full increment when valid. Smaller proposals must retain the
    existing 50 um per-driven-pad motion resolution and achieve that progress
    in FK, so a saturated optimizer cannot manufacture another probe.
    """
    current, proposed = np.broadcast_arrays(np.asarray(current, float),
                                            np.asarray(proposed, float))
    delta = proposed-current
    if not np.isfinite(np.r_[current, proposed]).all() or np.any(delta < -1e-12):
        raise ValueError('Closure probe requires finite, nondecreasing squeeze')
    driven = delta > 1e-12
    refusals = []
    fraction = 1.
    while True:
        amount = current + fraction*delta
        q = solve(robot, reference, np.asarray(points)+np.asarray(inward)*amount[:, None])
        report = closure_target_report(robot, q, points, inward, amount)
        progress = np.asarray(report['commanded_squeeze_m'])-current
        meaningful = fraction == 1. or bool(np.all(progress[driven] >= .00005))
        report.update(probe_fraction=fraction, progress_resolution_m=.00005,
                      meaningful_progress=meaningful, backtracking_refusals=list(refusals))
        if report['passed'] and meaningful:
            return q, amount, report
        refusals.append(dict(fraction=fraction, requested_squeeze_m=amount.tolist(),
            target_error_m=report['target_error_m'], meaningful_progress=meaningful))
        fraction *= .5
        if not driven.any() or np.min(fraction*delta[driven]) < .00005-1e-12:
            report.update(passed=False, backtracking_refusals=refusals)
            return q, amount, report
