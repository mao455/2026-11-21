"""An idle digit cannot inherit the contacting digits' closure exemption."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import strategy


def robot_and_checker(collisions):
    description = SimpleNamespace(discover_finger_chains=lambda: ([], {
        'idle_link': ['idle_joint'], 'active_link': ['active_joint']}))
    robot = SimpleNamespace(description=description,
        names=['x','y','z','yaw','pitch','active_joint','idle_joint'],
        unused_finger_indices=np.array([6]))
    checker = SimpleNamespace(check=lambda q, object_check=True:
        dict(passed=not collisions, object_collisions=collisions))
    return robot, checker


def nominal_audit(module, collisions):
    robot, checker = robot_and_checker(collisions)
    q = np.zeros(7)
    nodes = [(q, 24, 's5_close')]
    with patch.object(module, '_s5_motion_path', return_value=nodes), \
         patch.object(module, '_s12_path_gate', return_value=dict(
             passed=True, checked_nodes=1, min_table_clearance_m=.01,
             first_rejection=None)):
        return module._s5_incremental_close_plan(robot, checker, q, q, q,
                                                 cpu_deadline=0.)[1]


class IdleClosureTests(unittest.TestCase):
    def test_first_nominal_increment_rejects_idle_object_collision(self):
        report = nominal_audit(strategy, ['idle_link'])
        self.assertFalse(report['passed'])
        self.assertEqual(report['first_rejection']['gate'], 'unused_RGB_object_collision')
        self.assertEqual(report['repair_status'], 'cpu_reserve')
        self.assertEqual(report['idle_links'], ['idle_link'])

    def test_active_contact_exemption_and_clear_idle_fingers_are_retained(self):
        for collisions in [[], ['active_link']]:
            with self.subTest(collisions=collisions):
                self.assertTrue(nominal_audit(strategy, collisions)['passed'])

    def test_initial_contact_ramp_also_checks_idle_fingers(self):
        robot, checker = robot_and_checker(['idle_link'])
        robot.selected_patches = [dict(support_radius_m=.0012)]
        robot.tips = lambda q: (np.zeros((1,3)),)
        robot.unused_finger_indices = np.array([], dtype=int)
        q = np.zeros(7)
        with patch.object(strategy, '_s5_unused_links', return_value={'idle_link'}), \
             patch.object(strategy, 'close_ik', return_value=q), \
             patch.object(strategy, 'pregrasp_open_ik', return_value=q), \
             patch.object(strategy, '_s12_path_gate', return_value=dict(
                 passed=True, checked_nodes=1, min_table_clearance_m=.01,
                 first_rejection=None)):
            nodes, amount, report = strategy._s5_initial_close_motion(
                robot, checker, q, q, np.zeros((1,3)), np.ones((1,3)))
        self.assertFalse(report['passed'])
        self.assertEqual(nodes, [])
        self.assertIsNone(amount)


if __name__ == '__main__':
    unittest.main()
