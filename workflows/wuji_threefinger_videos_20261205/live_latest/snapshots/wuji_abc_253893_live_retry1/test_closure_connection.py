"""Retiming preserves endpoints and every existing path rejection."""
import unittest
from unittest.mock import patch
import numpy as np
import strategy as s

class ConnectionTests(unittest.TestCase):
    def run_connection(self, check, steps=6):
        target=np.ones(6)*.01
        with patch.object(s,'_s5_close_path_audit',side_effect=check):
            node,report=s._s5_close_connection(None,None,np.zeros(6),np.zeros(6),
                (target,steps,'s5_preload_adjust'),idle_links={'idle'})
        np.testing.assert_array_equal(node[0],target)
        return node,report

    def test_measured_lag_retains_endpoint_and_velocity_limits(self):
        durations=[]
        def check(robot,checker,actual,last,nodes,**kw):
            n=nodes[0][1];durations.append(n)
            self.assertEqual(kw['idle_links'],{'idle'})
            return dict(passed=n>=12,first_rejection=None if n>=12 else {'gate':'commanded_velocity'})
        node,report=self.run_connection(check)
        self.assertEqual(durations,[6,12]);self.assertEqual(node[1],12)
        self.assertTrue(report['retimed'])

    def test_valid_original_duration_is_preserved(self):
        node,report=self.run_connection(lambda *a,**k:dict(passed=True,first_rejection=None))
        self.assertEqual(node[1],6);self.assertFalse(report['retimed'])

    def test_geometry_cannot_be_retimed_away(self):
        for gate in ['clearance_collision','unused_RGB_object_collision','unused_joint_changes_selected_pad']:
            with self.subTest(gate=gate):
                calls=[]
                def check(*a,**k):
                    calls.append(True);return dict(passed=False,first_rejection={'gate':gate})
                _,report=self.run_connection(check)
                self.assertFalse(report['passed']);self.assertEqual(len(calls),1)

    def test_retry_remains_bounded(self):
        durations=[]
        def check(*a,**k):
            durations.append(a[4][0][1]);return dict(passed=False,first_rejection={'gate':'dispatch_velocity'})
        _,report=self.run_connection(check)
        self.assertEqual(durations,[6,12,18,24]);self.assertFalse(report['passed'])

if __name__=='__main__':unittest.main()
