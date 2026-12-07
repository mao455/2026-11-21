"""Measured encoder drift must not become an illegal command waypoint."""
from contextlib import ExitStack
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import strategy as s

class LegalRepairTests(unittest.TestCase):
    def fixture(self, overshoot):
        actual=np.zeros(7);actual[-1]=-1.-overshoot
        robot=SimpleNamespace(lo=np.full(7,-1.),hi=np.full(7,1.),
            select_pair=lambda *a:None,tips=lambda q:(np.zeros((2,3)),None))
        meta=dict(contact_fingers=['a','b'],hand_contact_regions=[0,0],
                  contact_target_method='precontact_opposition',height_fraction=.4,
                  planner_candidate_id='test',candidate_id='test')
        return dict(robot=robot,obs=dict(actual_q=actual,step=1),last=np.clip(actual,-1,1),
                    info=dict(collision_points=np.zeros((1,3))),c=dict(meta=meta,q=np.zeros(7)),
                    checker=SimpleNamespace(check=lambda q:dict(passed=True)),ctx=None)

    def test_encoder_roundoff_is_projected_only_in_the_command_path(self):
        state=self.fixture(3.73e-8);measured=state['obs']['actual_q'].copy();prefixes=[]
        def complete(*args,command_prefix=None,**kw):
            if command_prefix is not None:prefixes.append(command_prefix)
            return None
        with ExitStack() as ctx:
            for name in ('s5_note','apply_contact_geometry','s13_log'):
                ctx.enter_context(patch.object(s,name))
            solve=ctx.enter_context(patch.object(s,'solve_target_ik',return_value=(np.zeros(7),{})))
            ctx.enter_context(patch.object(s,'_s12_endpoint_gate',return_value=True))
            local=ctx.enter_context(patch.object(s,'_s5_local_approach_prefix',
                side_effect=lambda robot,start,q,*a:[(q.copy(),120,'descend')]))
            ctx.enter_context(patch.object(s,'_s12_complete_candidate',side_effect=complete))
            s._s5_local_rgb_repair(state,dict(updated_normals=np.zeros((2,3)),updated_targets_m=np.zeros((2,3))))
        self.assertTrue(prefixes)
        for prefix in prefixes:
            for q,_,_ in prefix:
                self.assertTrue(np.all(q>=state['robot'].lo))
                self.assertTrue(np.all(q<=state['robot'].hi))
        self.assertGreater(local.call_args.args[1][-1],-1.)
        np.testing.assert_array_equal(solve.call_args.args[1],measured)
        np.testing.assert_array_equal(state['obs']['actual_q'],measured)

    def test_substantial_limit_violation_is_not_hidden(self):
        state=self.fixture(.001)
        with patch.object(s,'s13_log'),patch.object(s,'s5_note'),patch.object(s,'solve_target_ik') as solve:
            self.assertFalse(s._s5_local_rgb_repair(state,{}))
        solve.assert_not_called()

    def test_measured_to_legal_connection_still_checks_geometry(self):
        state=self.fixture(3.73e-8)
        state['checker'].check=lambda q:dict(passed=bool(q[-1]<-1.))
        with patch.object(s,'s13_log'),patch.object(s,'s5_note'),patch.object(s,'solve_target_ik') as solve:
            self.assertFalse(s._s5_local_rgb_repair(state,{}))
        solve.assert_not_called()

if __name__=='__main__':unittest.main()
