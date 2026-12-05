"""Expanded ranking must leave CPU for IK within the declared group slice."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import strategy as s


class RankingObserved(Exception):pass


class RegionSearchBudgetTests(unittest.TestCase):
    def inspect(self,preferred_static,planning_deadline):
        catalog={str(i):dict(geometry_class='legacy_static_contact_surface') for i in range(5)}
        robot=SimpleNamespace(catalog=catalog,configure_contacts=lambda n:None)
        def select(group):
            robot.finger_names=group
            robot.contact_region_indices=tuple(0 for _ in group)
            robot.patch_options=[[dict(geometry_class='terminal_body_mesh_patch',point=np.zeros(3))] for _ in group]
            robot.contact_distals=[np.array([0.,0.,1.]) for _ in group]
        robot.select_pair=select
        ctx=SimpleNamespace(robot_description={'contact_mode':'auto'},note=lambda text:None)
        observed={}
        def rank(*args,**kwargs):
            observed.update(deadline=robot.region_rank_deadline,budget=robot.candidate_cpu_budget_s)
            raise RankingObserved()
        with patch.object(s.time,'process_time',return_value=100.), \
             patch.object(s,'rank_region_tuples',side_effect=rank), \
             self.assertRaises(RankingObserved):
            s.expanded_contact_candidates(dict(ctx=ctx,attempt=1),robot,{},np.zeros(6),None,np.zeros(6),[],[],0.,'test',preferred_static=preferred_static,planning_deadline_cpu=planning_deadline)
        return observed

    def test_static_and_general_ranking_leave_half_of_five_digit_group_budget(self):
        for preferred in [True,False]:
            with self.subTest(preferred_static=preferred):
                row=self.inspect(preferred,540.)
                self.assertEqual(row['budget'],9.)
                self.assertEqual(row['deadline'],104.5)
                self.assertGreater(100.+row['budget']-row['deadline'],0.)

    def test_global_deadline_can_shorten_ranking(self):
        self.assertEqual(self.inspect(True,102.)['deadline'],102.)


if __name__=='__main__':unittest.main()
