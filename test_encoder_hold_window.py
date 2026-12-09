"""Sampled stability is fresh position evidence, never a force measurement."""
import unittest
import numpy as np
from motor_feedback import pad_interval_feedback, pad_hold_stability
from test_task_space_closure import SliderHand, observation

class EncoderWindowTests(unittest.TestCase):
    def samples(self, gear=1., moving=False):
        command=np.array([0.,.0003/gear,.0003/gear])
        rows=[dict(step=i,target_q=command.tolist(),actual_q=[0.,(i*1e-5 if moving else .0001)/gear,.0001/gear]) for i in range(0,31,6)]
        return command,rows

    def test_stationary_positions_despite_reported_velocity(self):
        for gear in (1.,.02,3.):
            command,rows=self.samples(gear)
            after=dict(observation(rows[-1]['actual_q'],[0,.01/gear,.01/gear]),step=30)
            report=pad_interval_feedback(SliderHand(gear),observation([0,0,0]),after,
                [0,0,0],command,hold_samples=rows)
            for row in report['fingers'].values():
                self.assertFalse(row['instantaneous_settled']);self.assertTrue(row['position_window_stable'])
                self.assertEqual(row['evidence_state'],'settled_resistance_proxy')
                self.assertFalse(row['contact_confirmed']);self.assertFalse(row['force_observable'])

    def test_position_drift_is_not_settled(self):
        command,rows=self.samples(moving=True)
        report=pad_hold_stability(SliderHand(),rows,command,rows[-1])
        self.assertTrue(report['available']);self.assertFalse(report['stable'][0])

    def test_full_window_bounds_oscillation_not_only_endpoints(self):
        command,rows=self.samples();rows[3]['actual_q'][1]+=.0001
        report=pad_hold_stability(SliderHand(),rows,command,rows[-1])
        self.assertFalse(report['stable'][0])

    def test_stale_sparse_or_changing_commands_are_rejected(self):
        for kind in ['stale','sparse','changed','short']:
            command,rows=self.samples();terminal=dict(rows[-1])
            if kind=='stale':terminal['step']+=12
            if kind=='sparse':rows=rows[::2]
            if kind=='changed':rows[3]['target_q']=[0,0,0]
            if kind=='short':rows=rows[-3:]
            report=pad_hold_stability(SliderHand(),rows,command,terminal)
            self.assertFalse(report['available'],kind)

    def test_zero_command_cannot_create_contact_evidence(self):
        command,rows=self.samples()
        after=dict(observation(rows[-1]['actual_q'],[0,.01,.01]),step=30)
        report=pad_interval_feedback(SliderHand(),after,after,command,command,hold_samples=rows)
        self.assertTrue(report['fingers']['a']['settled'])
        self.assertIsNone(report['fingers']['a']['drive_deficit'])
        self.assertEqual(report['fingers']['a']['evidence_state'],'information_insufficient_small_pad_command')

    def test_camera_exposure_between_control_samples(self):
        command,rows=self.samples();terminal=dict(rows[-1],step=28)
        report=pad_hold_stability(SliderHand(),rows,command,terminal)
        self.assertTrue(report['available']);self.assertEqual(report['steps'],[0,28])

if __name__=='__main__':unittest.main()


class MotorExposureSeparationTests(unittest.TestCase):
    def test_current_hold_uses_all24steps_without_mutating_exposure_evidence(self):
        import copy
        import strategy as s
        command=np.array([0.,.0003,.0003])
        rows=[dict(step=i,target_q=command.tolist(),actual_q=[0.,.0001,.0001]) for i in range(6,31,6)]
        before=dict(observation([0.,0.,0.]),step=0,groups={'a':[1],'b':[2]},prismatic_indices=[])
        after=dict(observation([0.,.0001,.0001],[0.,.01,.01]),step=30,groups=before['groups'],prismatic_indices=[])
        exposure=dict(after,step=28)
        self.assertFalse(pad_hold_stability(SliderHand(),rows,command,exposure)['available'])
        views={'camera':{'classification':'unknown','capture_step':28}}
        evidence=dict(motor=dict(fingers={},interval_steps=[-2,28]),views=copy.deepcopy(views),step_before=-2,step_after=28)
        s._s5_task_motor(SliderHand(),evidence,before,after,np.zeros(3),command,rows)
        self.assertEqual(evidence['views'],views)
        self.assertEqual(evidence['step_after'],28)
        self.assertEqual(evidence['exposure_joint_motor_diagnostic']['interval_steps'],[-2,28])
        self.assertEqual(evidence['joint_motor_diagnostic']['interval_steps'],[0,30])
        self.assertEqual(evidence['pad_motor']['interval_steps'],[0,30])
        self.assertEqual(evidence['pad_motor']['hold_window']['steps'],[6,30])
        for m in evidence['motor']['fingers'].values():
            self.assertTrue(m['position_window_stable']);self.assertFalse(m['instantaneous_settled'])
            self.assertFalse(m['contact_confirmed']);self.assertFalse(m['force_observable'])

    def test_stationary_reobservation_passes_current_control_endpoints(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        import strategy as s
        hand=SimpleNamespace(pads=[],joint_types=['prismatic']*3)
        state=dict(hand=hand,robot=object(),ctx=object(),obs=dict(step=30,actual_q=np.zeros(3),actual_qvel=np.zeros(3)),last=np.zeros(3))
        evidence=dict(wrist_fixed=False,views={str(i):dict(status='ok',visible_before=True,visible_after=True) for i in range(2)})
        snapshots=[dict(step=28),dict(step=52)]
        fresh=dict(motor={'fingers':{}})
        def step(st,q,n,phase):
            self.assertEqual(n,24);st['obs']['step']+=n;st['obs']['actual_q'][:]=.1
        with patch.object(s,'s5_static',return_value={}), patch.object(s,'capture_preload_snapshot',side_effect=snapshots), patch.object(s,'s5_step',side_effect=step), patch.object(s,'s5_note'), patch.object(s,'compare_preload',return_value=fresh) as visual, patch.object(s,'_s5_task_motor') as motor:
            result,changed=s._s5_stationary_closure_evidence(state,evidence)
        self.assertTrue(changed);self.assertIs(result,fresh)
        self.assertEqual([v['step']for v in visual.call_args.args[:2]],[28,52])
        self.assertEqual([v['step']for v in motor.call_args.args[2:4]],[30,54])
        np.testing.assert_array_equal(motor.call_args.args[2]['actual_q'],np.zeros(3))
        np.testing.assert_array_equal(motor.call_args.args[3]['actual_q'],np.full(3,.1))
