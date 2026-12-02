"""Observation-only program worker. Physics and scoring live outside this process."""
from __future__ import annotations

import importlib.util
import json
import resource
import sys
import traceback


class Context:
    def __init__(self, incoming, outgoing, initial):
        self._incoming, self._outgoing = incoming, outgoing
        self._observation = initial['observation']
        self.robot_description = initial['robot_description']
        self.visual_enabled = True
        self.camera_allowlist = None
        self.visual_dropped_responses = 0

    def set_camera_input(self, names):
        """Restrict policy-visible cameras before acquiring any policy image."""
        names = tuple(names)
        calibration = self.robot_description['fingereye_calibration']
        if not names or len(set(names)) != len(names) or not set(names) <= set(calibration):
            raise ValueError('invalid policy camera allowlist')
        self.camera_allowlist = frozenset(names)
        self.robot_description = dict(self.robot_description,
            fingereye_calibration={n: calibration[n] for n in names})
        self._observation = self._filter(self._observation)

    def set_visual_input(self, enabled):
        self.visual_enabled = bool(enabled)
        if not enabled:
            self._observation = self._filter(self._observation)

    def _filter(self, observation):
        if self.visual_enabled:
            if self.camera_allowlist is not None:
                frames = observation.get('fingereye')
                return dict(observation, fingereye=None if frames is None else
                    {n: f for n, f in frames.items() if n in self.camera_allowlist})
            return observation
        self.visual_dropped_responses += 1
        # The blind policy never receives image paths, exposure caches, model
        # updates or evaluator diagnostics. Raw transport may still record RGB.
        return {k: observation[k] for k in ('step', 'time_s', 'actual_q', 'actual_qvel')}

    def _rpc(self, request):
        self._outgoing.write(json.dumps(request, allow_nan=False) + '\n')
        self._outgoing.flush()
        line = self._incoming.readline()
        if not line:
            raise RuntimeError('host disconnected')
        response = json.loads(line)
        if not response.get('ok', True):
            raise RuntimeError(response.get('error', 'request rejected'))
        return response

    def observe(self):
        response = self._rpc({'op': 'observe'})
        self._observation = self._filter(response['observation'])
        return self._observation

    def step(self, target_q, steps=1, phase='move'):
        request = {'op': 'step', 'target_q': [float(v) for v in target_q],
                   'steps': int(steps), 'phase': str(phase)}
        self._observation = self._filter(self._rpc(request)['observation'])
        return self._observation

    def note(self, text):
        self._rpc({'op': 'note', 'text': str(text)})


def main():
    # Prevent a generated controller from consuming unbounded CPU/memory/files.
    resource.setrlimit(resource.RLIMIT_AS, (16 * 1024**3, 16 * 1024**3))
    resource.setrlimit(resource.RLIMIT_CPU, (600, 600))
    resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024**2, 32 * 1024**2))
    incoming, outgoing = sys.stdin, sys.stdout
    sys.stdout = sys.stderr
    initial = json.loads(incoming.readline())
    ctx = Context(incoming, outgoing, initial)
    try:
        spec = importlib.util.spec_from_file_location('submitted_controller', sys.argv[1])
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.main(ctx)
        ctx._rpc({'op': 'complete'})
    except BaseException:
        error = traceback.format_exc()
        print(error, file=sys.stderr, flush=True)
        outgoing.write(json.dumps({'op': 'controller_error', 'error': error}) + '\n')
        outgoing.flush()
        raise SystemExit(1)


if __name__ == '__main__':
    main()
