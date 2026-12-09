"""A clearance fallback must retain contact error and exact collision gates."""
import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import strategy as s

class LocalClearanceTests(unittest.TestCase):
    def setup_case(self):
        inward=np.array([[1.,0,0],[-1.,0,0]])
        q=np.array([-.0095,0,.02,.01,0,.02])
        targets=np.array([[-.01,0,.02],[.01,0,.02]])
        robot=SimpleNamespace(contact_links=('left','right'),finger_names=('a','b'),
            names=tuple(str(i)for i in range(6)),lo=np.full(6,-1.),hi=np.ones(6),
            selected_patches=[{},{}],tips=lambda x:(np.asarray(x).reshape(2,3),inward,None,{}),
            vertices=lambda poses:np.array([[0,0,.02]]))
        def check(x):
            hit=float(x[0])>-.0096
            return dict(passed=not hit,object_collisions=['left']if hit else [],
                self_collisions=[],table_clearance_m=.02)
        checker=SimpleNamespace(table_z=0.,check=check)
        meta=dict(contact_target_method='precontact_opposition',
            first_rejection='endpoint_clearance_collision',endpoint=check(q),
            targets=targets.tolist(),inward=inward.tolist(),normal_limit_rad=np.pi/2)
        return robot,q,meta,checker

    def test_corrected_endpoint_retains_original_targets(self):
        r,q,meta,checker=self.setup_case();before=copy.deepcopy(meta)
        with patch.object(s,'solve_close_ik',side_effect=lambda r,q,t,**kw:t.reshape(-1)):
            new,result,passed=s._s5_precontact_clearance_repair(r,q,meta,checker,q)
        self.assertTrue(passed)
        self.assertTrue(checker.check(new)['passed'])
        self.assertLess(max(result['per_finger_error_m']),.0008)
        self.assertEqual(result['targets'],before['targets'])
        self.assertEqual(meta,before)

    def test_a_solver_that_misses_targets_cannot_pass(self):
        r,q,meta,checker=self.setup_case();bad=q.copy();bad[0]=-.012
        with patch.object(s,'solve_close_ik',return_value=bad):
            new,result,passed=s._s5_precontact_clearance_repair(r,q,meta,checker,q)
        self.assertFalse(passed)
        np.testing.assert_array_equal(new,q)
        self.assertEqual(result['local_clearance_repair']['trials'][0]['first_rejection'],'per_finger_position')

    def test_unused_link_or_self_collision_is_not_a_pad_retreat(self):
        for kind in ('unused','self'):
            r,q,meta,checker=self.setup_case()
            if kind=='unused':meta['endpoint']['object_collisions']=['palm']
            else:meta['endpoint']['self_collisions']=[['left','right']]
            with patch.object(s,'solve_close_ik') as solve:
                new,result,passed=s._s5_precontact_clearance_repair(r,q,meta,checker,q)
            self.assertFalse(passed);solve.assert_not_called()

if __name__=='__main__':unittest.main()
