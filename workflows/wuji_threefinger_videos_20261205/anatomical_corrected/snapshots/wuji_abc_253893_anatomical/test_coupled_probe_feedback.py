import unittest
from motor_feedback import held_pad_coupling_guard


class CoupledProbeTests(unittest.TestCase):
    def check(self, *, command=1e-7, moved=.00012, error=.001,
              increments=(0.,.0002), seen=(True,False)):
        motors={'held':dict(commanded_pad_increment_m=command,
            measured_pad_increment_m=[moved,0.,0.],pad_tracking_error_m=error)}
        return held_pad_coupling_guard(motors,['held','probing'],increments,seen)

    def test_displaced_held_digit_stops_the_other_digit(self):
        r=self.check()
        self.assertTrue(r['hold_all'])
        self.assertFalse(r['contact_confirmed'])
        self.assertFalse(r['force_observable'])

    def test_stable_preload_and_actual_requested_motion_are_preserved(self):
        self.assertFalse(self.check(moved=1e-6)['hold_all'])
        self.assertFalse(self.check(command=.0002)['hold_all'])
        self.assertFalse(self.check(error=.0001)['hold_all'])

    def test_no_new_probe_and_no_prior_resistance_are_not_contact_evidence(self):
        self.assertFalse(self.check(increments=(0.,0.))['hold_all'])
        self.assertFalse(self.check(seen=(False,False))['hold_all'])

    def test_missing_evidence_is_not_synthesized(self):
        self.assertFalse(held_pad_coupling_guard({},['a','b'],[0.,.001],[True,False])['hold_all'])


if __name__=='__main__':unittest.main()
