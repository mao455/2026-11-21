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
