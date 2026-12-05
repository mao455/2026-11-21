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


def tangent_tracking_proposal(nominal, commanded, measured, inward, radii, uncertainty,
                              stable, tracking_band=.0003):
    """Correct measured tangential drift without adding normal squeeze.

    J K^-1 J^T generally couples normal load to tangential deflection. A fixed
    Cartesian command does not keep a loaded pad at that Cartesian position.
    Keep every correction inside the existing contact uncertainty ball, and
    use the existing per-pad probe resolution. Stability is independently
    established from a fresh fixed-command encoder window, never from force.
    """
    nominal, commanded, measured, inward = [np.asarray(x, float) for x in
                                            (nominal, commanded, measured, inward)]
    if (nominal.ndim != 2 or nominal.shape[1] != 3
            or any(x.shape != nominal.shape for x in (commanded, measured, inward))
            or not np.isfinite(np.r_[nominal, commanded, measured, inward]).all()):
        raise ValueError('Expected finite matching contact triples')
    count = len(nominal)
    radii, sigma = [np.broadcast_to(np.asarray(x, float), (count,)) for x in (radii, uncertainty)]
    stable = np.broadcast_to(np.asarray(stable, bool), (count,))
    lengths = np.linalg.norm(inward, axis=1)
    if (np.any(lengths <= 1e-12) or np.any(radii <= 0) or np.any(sigma <= 0)
            or not np.isfinite(np.r_[radii, sigma]).all()):
        raise ValueError('Positive contact radii, uncertainty and directions required')
    normals = inward / lengths[:, None]
    def tangent(x):
        return x - np.sum(x*normals, axis=1)[:, None]*normals
    # Track the original contact task, not the already compensated command.
    # With a constant deflection d, commanded-measured stays -d even after
    # measured reaches nominal; integrating that residual would keep drifting.
    error = tangent(nominal-measured)
    length = np.linalg.norm(error, axis=1)
    active = stable & (length > tracking_band)
    step = np.minimum(.00035, radii/3.)
    correction = error*np.minimum(1., step/np.maximum(length, 1e-12))[:, None]
    previous = tangent(commanded-nominal)
    desired = previous+correction
    desired *= np.minimum(1., sigma/np.maximum(np.linalg.norm(desired, axis=1), 1e-12))[:, None]
    correction = desired-previous
    # A correction must remain tangential and exceed the existing resolution.
    active &= np.linalg.norm(correction, axis=1) >= .00005
    correction[~active] = 0.
    return commanded+correction, dict(active=active.tolist(),
        tangential_error_m=error.tolist(), correction_m=correction.tolist(),
        uncertainty_limit_m=sigma.tolist(), tracking_band_m=tracking_band,
        normal_squeeze_added_m=np.sum(correction*normals, axis=1).tolist(),
        contact_confirmed=False, force_observable=False)


def solve_bounded_task_correction(robot, reference, current_targets, proposed_targets, solve):
    """Backtrack a Cartesian correction under the unchanged 100 um IK gate."""
    current = np.asarray(current_targets, float)
    delta = np.asarray(proposed_targets, float)-current
    lengths = np.linalg.norm(delta, axis=1)
    driven = lengths > 1e-12
    refusals = []
    fraction = 1.
    while driven.any() and np.min(fraction*lengths[driven]) >= .00005-1e-12:
        targets = current+fraction*delta
        q = solve(robot, reference, targets)
        actual = robot.tips(q)[0]
        errors = np.linalg.norm(actual-targets, axis=1)
        progress = np.sum((actual-current)*delta, axis=1)/np.maximum(lengths, 1e-12)
        passed = bool(np.max(errors) <= .0001 and np.all(progress[driven] >= .00005))
        report = dict(passed=passed, fraction=fraction, target_error_m=errors.tolist(),
            achieved_progress_m=progress.tolist(), target_tolerance_m=.0001,
            progress_resolution_m=.00005, refusals=list(refusals), contact_confirmed=False)
        if passed:
            return q, report
        refusals.append(dict(fraction=fraction, target_error_m=errors.tolist()))
        fraction *= .5
    return None, dict(passed=False, reason='no_resolved_cartesian_correction', refusals=refusals)
