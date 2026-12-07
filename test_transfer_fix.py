import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
import strategy as s
from contact_intent import observed_height_fractions

class TransferTests(unittest.TestCase):
    def test_oblique_wrist_is_reachable_and_down_remains_preferred(self):
        r=object.__new__(s.Robot);r.base_indices=np.arange(6);r.maximum_tilt=np.pi/2
        r.upright_reference=np.eye(3);r.palm_link='p';r.palm_forward_axis=np.array([0.,0.,-1.])
        r.fk=lambda q:{'p':np.block([[Rotation.from_euler('ZYX',q[3:6]).as_matrix(),np.zeros((3,1))],[np.zeros((1,3)),np.ones((1,1))]])}
        q=np.array([0,0,.1,0,np.deg2rad(65),0.])
        decoded=r.decode_upright(r.encode_upright(q))
        np.testing.assert_allclose(decoded,q,atol=1e-10)
        self.assertTrue(r.grasp_posture(decoded)['passed'])
        self.assertGreater(r.downward_preference(q,r.fk(q))[0],r.downward_preference(np.zeros(6),r.fk(np.zeros(6)))[0])
        q[4]=np.deg2rad(100)
        self.assertFalse(r.grasp_posture(q)['passed'])
    def test_high_silhouette_does_not_set_first_contact_height(self):
        points=np.array([[0,0,z] for z in np.linspace(.0005,.0185,19)])
        side=np.array([[0,0,z] for z in [.0035,.0045,.0045,.0055]])
        info=dict(table_z=0.,half=[.01,.01,.00925],rgb_occupied_points=points,rgb_side_supported_points=side)
        h=observed_height_fractions(info)
        self.assertAlmostEqual(h[0]*.0185,.0045)
        self.assertIn(.85,h)
    def test_auto_final_entry_cannot_override_load_order_for_three_fingers(self):
        pair=dict(points=np.zeros((2,3)),meta={});triad=dict(points=np.zeros((3,3)),meta={})
        with patch.object(s,'sort_task_candidates',return_value=[pair,triad]),patch.object(s,'_ACTIVE_DESCRIPTION',{'task_frame':{'version':'flexion_side_v1'}},create=True):
            self.assertIs(s.s12_order_candidates([triad,pair])[0],pair)
    def test_selected_patch_radius_reaches_feedback_model(self):
        r=object.__new__(s.Robot);r.finger_names=('a','b');r.contact_links=('x','y')
        r.contact_distals=np.array([[0,0,1.]]*2)
        r.patch_options=[[dict(point=np.zeros(3),normal=np.array([1.,0,0]),radius_m=.0004)] for _ in range(2)]
        r.catalog={n:dict(joint_names=[n],support_radius_m=.003,contact_model={'support_radius_m':.003}) for n in r.finger_names}
        r.description=SimpleNamespace()
        r.select_regions([0,0])
        for pad in r.description.pads:self.assertAlmostEqual(pad.support_radius_m,.0004)
        for patch in r.selected_patches:self.assertAlmostEqual(patch['contact_model']['support_radius_m'],.0004)
        self.assertEqual(r.catalog['a']['contact_model']['support_radius_m'],.003)

if __name__=='__main__':unittest.main()

class ExpandedPostureIntegrationTests(unittest.TestCase):
    def test_joint_region_generator_keeps_oblique_pose(self):
        from kinematic_candidates import joint_region_proposals
        q=np.zeros(6);rotation=Rotation.from_euler('y',65,degrees=True).as_matrix()
        points=np.array([[-.01,0,0],[.01,0,0]])
        normals=np.array([[1.,1,0],[-1.,-1,0]])/np.sqrt(2)
        def fk(q):
            t=np.eye(4);t[:3,:3]=Rotation.from_euler('ZYX',q[3:6]).as_matrix();t[:3,3]=q[:3]
            return {'p':t,'a':t,'b':t}
        r=SimpleNamespace(finger_names=['a','b'],contact_links=['a','b'],palm_link='p',
            palm_forward_axis=np.array([0,0,-1.]),base_indices=np.arange(6),maximum_tilt=np.pi/2,
            lo=np.array([-1.,-1,-1,-np.pi,-np.pi,-np.pi]),hi=np.array([1.,1,1,np.pi,np.pi,np.pi]),
            patch_options=[[dict(point=p,normal=n)]for p,n in zip(points,normals)],fk=fk,
            vertices=lambda poses:np.array([poses['p'][:3,3]]))
        bank=SimpleNamespace(robot=r,checker=SimpleNamespace(table_z=0.),group_bank=lambda:([q],[fk(q)],None,[0.]))
        rows=joint_region_proposals(bank,points@rotation.T+[0,0,.1],normals@rotation.T)
        self.assertTrue(rows)
        found=Rotation.from_euler('ZYX',rows[0]['q'][3:6]).as_matrix()
        np.testing.assert_allclose(found,rotation,atol=1e-8)
        r.maximum_tilt=np.pi/4
        self.assertEqual(joint_region_proposals(bank,points@rotation.T+[0,0,.1],normals@rotation.T),[])

class ClosureCacheTests(unittest.TestCase):
    def test_patch_radius_changes_invalidate_closure_solution(self):
        r=SimpleNamespace(contact_links=('a','b'),contact_points=np.zeros((2,3)),contact_normals=np.ones((2,3)),selected_patches=[{'support_radius_m':.001},{'support_radius_m':.001}])
        q=np.zeros(7);targets=np.zeros((2,3))
        with patch.object(s,'solve_close_ik',return_value=q) as solve:
            s.close_ik(r,q,targets)
            r.selected_patches[0]['support_radius_m']=.0004
            s.close_ik(r,q,targets)
            self.assertEqual(solve.call_count,2)

class PrecontactDirectionTests(unittest.TestCase):
    def test_oblique_inward_pad_is_allowed_but_outward_pad_is_refused(self):
        r=SimpleNamespace(finger_names=('a','b'),contact_links=('x','y'),names=['joint'],lo=np.array([-1.]),hi=np.array([1.]),anatomical_task=False)
        checker=SimpleNamespace(check=lambda q:dict(passed=True))
        with patch.object(s,'_s12_geometry_detail',return_value=dict(passed=True)):
            meta=dict(error_m=.0001,normal_error_rad=[.622,.622],normal_limit_rad=np.pi/2,normal_constraint='inward_facing_precontact')
            self.assertTrue(s._s12_endpoint_gate(r,np.array([0.]),meta,checker,np.array([0.])))
            meta=dict(meta,normal_error_rad=[.622,1.6])
            self.assertFalse(s._s12_endpoint_gate(r,np.array([0.]),meta,checker,np.array([0.])))
            self.assertEqual(meta['first_rejection'],'per_finger_normal')

class ClosureAdmissionTests(unittest.TestCase):
    def test_task_margin_does_not_stop_search_before_reaching_visual_backing(self):
        meta=dict(task_quality=dict(nominal=dict(lift_feasible=True,minimum_task_margin=2.)),closure_coverage=dict(all_budgeted=False))
        self.assertFalse(s._s12_pair_sufficient(meta))
        meta['closure_coverage']['all_budgeted']=True
        self.assertTrue(s._s12_pair_sufficient(meta))
    def test_unreachable_contact_does_not_start_short_comparison_deadline(self):
        guard=dict(active=True,choices={},first_verified_cpu_s=None,deadline_cpu_s=float('inf'))
        robot=SimpleNamespace(_planning_comparison=guard,anatomical_task=True)
        candidate=dict(meta=dict(feasibility_passed=True,task_quality={},closure_coverage=dict(all_budgeted=False)))
        with patch.object(s,'s99_candidate_key',return_value='test'):
            s._remember_verified_candidate(robot,candidate)
            self.assertIsNone(guard['first_verified_cpu_s'])
            self.assertEqual(len(guard['choices']),1)
            candidate['meta']['closure_coverage']['all_budgeted']=True
            s._remember_verified_candidate(robot,candidate)
            self.assertIsNotNone(guard['first_verified_cpu_s'])
