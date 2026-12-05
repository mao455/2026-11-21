"""Actuator travel to visual backing cannot also be uncertainty reserve."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from contact_intent import ObservedContactSupport
from closure_task import probe_coverage
from contact_regions import sort_task_candidates

class RayEntryTests(unittest.TestCase):
    def setUp(self):
        self.points=np.array([[-.01,0.,.004],[.01,0.,.004]])
        self.origins=np.array([[-.013,0.,.004],[.013,0.,.004]])
        self.directions=np.array([[1.,0.,0.],[-1.,0.,0.]])
    def test_exact_entries_do_not_fill_convex_gap(self):
        model=ObservedContactSupport(dict(rgb_occupied_points=self.points))
        np.testing.assert_allclose(model.ray_entries(self.origins,self.directions),[.0025,.0025])
        self.assertTrue(np.isinf(model.ray_entries([[0.,-.01,.004]],[[0.,1.,0.]])[0]))
    def test_rigid_frame_and_finger_order_invariance(self):
        rot=Rotation.from_euler('xyz',[.4,.5,.6]).as_matrix();shift=np.array([.2,-.1,.3]);pose=np.eye(4);pose[:3,:3]=rot
        model=ObservedContactSupport(dict(rgb_occupied_points=self.points@rot.T+shift,rgb_pose_matrix=pose))
        values=model.ray_entries((self.origins@rot.T+shift)[::-1],(self.directions@rot.T)[::-1])
        np.testing.assert_allclose(values,[.0025,.0025],atol=1e-12)
    def test_missing_and_invalid_rays(self):
        self.assertIsNone(ObservedContactSupport().ray_entries(self.origins,self.directions))
        model=ObservedContactSupport(dict(rgb_occupied_points=self.points))
        with self.assertRaises(ValueError):model.ray_entries(self.origins,np.zeros((2,3)))
    def test_inside_and_away_rays(self):
        model=ObservedContactSupport(dict(rgb_occupied_points=self.points))
        np.testing.assert_allclose(model.ray_entries(self.points,self.directions),[0.,0.])
        self.assertTrue(np.isinf(model.ray_entries(self.origins,-self.directions)).all())

class CoverageTests(unittest.TestCase):
    def test_standoff_consumes_the_same_travel_budget(self):
        result=probe_coverage(.0025,[.0023,.0003],.0015)
        self.assertFalse(result['all_budgeted']);self.assertAlmostEqual(result['minimum_fraction'],.2/1.5)
        np.testing.assert_allclose(result['required_travel_m'],[.0038,.0018])
    def test_scale_and_permutation_invariance(self):
        expected=probe_coverage([.0025,.0055],[.0023,.0003],.0015)
        scaled=probe_coverage(np.array([.0055,.0025])*3,np.array([.0003,.0023])*3,.0015*3)
        np.testing.assert_allclose(expected['fraction_per_contact'],scaled['fraction_per_contact'][::-1])
    def test_no_visual_entry_is_not_full_coverage(self):
        result=probe_coverage(.0055,[np.inf,.0003],.0015)
        self.assertFalse(result['all_budgeted']);self.assertIsNone(result['visual_entry_m'][0])
    def candidate(self,name,margin,coverage):
        return dict(points=[[0,0,0],[1,0,0]],meta=dict(candidate_id=name,closure_coverage=coverage,
            task_quality={k:dict(minimum_task_margin=margin,gravity_feasible=True)for k in ['nominal','robust']}))
    def test_conditional_force_score_cannot_hide_missing_travel(self):
        partial=self.candidate('partial',10.,probe_coverage(.0025,[.0023,.0003],.0015))
        complete=self.candidate('complete',.8,probe_coverage(.0055,[.0023,.0003],.0015))
        self.assertIs(sort_task_candidates([partial,complete])[0],complete)
    def test_force_ranking_is_preserved_when_both_have_reserve(self):
        coverage=probe_coverage(.0055,[.0023,.0003],.0015)
        a=self.candidate('a',1.2,coverage);b=self.candidate('b',1.8,coverage)
        self.assertIs(sort_task_candidates([a,b])[0],b)

    def pair_and_triple(self, pair_margin=0., triple_margin=0.):
        pair=self.candidate('pair',pair_margin,probe_coverage(.003,[.001]*2,.0015))
        triple=self.candidate('triple',triple_margin,probe_coverage(.0055,[.001]*3,.0015))
        triple['points'].append([0,1,0])
        for c,travel,normals in [(pair,.003,[[1,0,0],[-.8,.6,0]]),
                                (triple,.0055,[[1,0,0],[-.5,.866,0],[-.5,-.866,0]])]:
            c['meta']['lift_tail_audits']={'servo':{'achievable_squeeze_m':travel}}
            c['meta']['task_quality']['nominal']['outward_normals']=normals
            for task in c['meta']['task_quality'].values():
                task['gravity_feasible']=task['minimum_task_margin']>0.
        return pair,triple

    def test_unsupported_third_digit_cannot_win_by_balance_and_excess_travel(self):
        pair,triple=self.pair_and_triple()
        for bank in ([triple,pair],[pair,triple]):
            self.assertIs(sort_task_candidates(bank)[0],pair)

    def test_additional_contact_with_real_load_gain_still_wins(self):
        pair,triple=self.pair_and_triple(1.2,1.8)
        self.assertIs(sort_task_candidates([pair,triple])[0],triple)

    def test_additional_contact_with_torque_gain_still_wins(self):
        pair,triple=self.pair_and_triple(1.2,1.2)
        triple['meta']['task_quality']['robust']['torque_margin']=.2
        self.assertIs(sort_task_candidates([pair,triple])[0],triple)

    def test_contact_count_does_not_override_missing_closure_reserve(self):
        pair,triple=self.pair_and_triple()
        pair['meta']['closure_coverage']=probe_coverage(.001,[.001]*2,.0015)
        self.assertIs(sort_task_candidates([pair,triple])[0],triple)

if __name__=='__main__':unittest.main()
