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



    def test_candidate_count_is_independent_of_palm_tilt_limit(self):
        from kinematic_candidates import joint_region_proposals
        poses={k:np.eye(4) for k in ['a','b','palm']}
        robot=SimpleNamespace(
            patch_options=[[dict(point=np.array([x,y,0.]),normal=np.array([n,0.,0.]))
                for y in [0.,.001]] for x,n in [(-.01,1),(.01,-1)]],
            contact_links=['a','b'],palm_link='palm',palm_forward_axis=np.array([0.,0.,-1.]),
            maximum_tilt=np.pi/4,base_indices=np.arange(6),lo=np.full(6,-10.),hi=np.full(6,10.),
            fk=lambda q:poses,vertices=lambda fk:np.array([[0.,0.,.01]]))
        bank=SimpleNamespace(robot=robot,checker=SimpleNamespace(table_z=0.),
            group_bank=lambda:([np.zeros(6)],[poses],np.array([.01]),np.array([0.])))
        for limit in [1,2,4]:
            with self.subTest(limit=limit):
                rows=joint_region_proposals(bank,np.array([[-.01,0.,.02],[.01,0.,.02]]),
                    np.array([[1.,0.,0.],[-1.,0.,0.]]),limit=limit)
                self.assertEqual(len(rows),limit)
                self.assertEqual(len({x['regions'] for x in rows}),limit)

if __name__=='__main__':unittest.main()


class SourceOppositionTests(unittest.TestCase):
    def robot(self,rotation=None):
        from scipy.spatial.transform import Rotation
        rotation=np.eye(3)if rotation is None else rotation
        a=np.array([.866025403784,0.,-.5]);b=np.array([-.866025403784,0.,-.5])
        points=np.array([[-.02,0.,.02],[.02,0.,.02]])
        transforms={}
        for i,name in enumerate(['a','b']):
            t=np.eye(4);t[:3,:3]=rotation;t[:3,3]=points[i]@rotation.T;transforms[name]=t
        options=[[dict(point=np.zeros(3),normal=a,radius_m=.001)],
            [dict(point=np.zeros(3),normal=b,radius_m=.001),
             dict(point=np.array([0.,.002,0.]),normal=-a,radius_m=.001),
             dict(point=np.array([0.,.001,0.]),normal=-a,radius_m=.0002),
             dict(point=np.array([0.,.004,0.]),normal=-a,radius_m=.001)]]
        return SimpleNamespace(tips=lambda q:(points@rotation.T,np.array([a,b])@rotation.T,None,None),
            fk=lambda q:transforms,contact_region_indices=(0,0),contact_links=['a','b'],
            selected_patches=[{'support_radius_m':.001}]*2,patch_options=options)
    def test_opposed_surface_has_priority_without_shrinking_patch(self):
        from surface_repair import opposed_source_regions
        rows=opposed_source_regions(self.robot(),np.zeros(1))
        self.assertEqual(rows[0]['regions'],[0,1]);self.assertEqual(rows[1]['regions'],[0,3])
        self.assertEqual(len(rows),2)
    def test_rigid_frame_and_region_permutation_do_not_change_geometry_choice(self):
        from scipy.spatial.transform import Rotation
        from surface_repair import opposed_source_regions
        rotation=Rotation.from_euler('xyz',[.4,-.8,.2]).as_matrix();r=self.robot(rotation)
        before=opposed_source_regions(r,np.zeros(1))[0]
        r.patch_options[1][1],r.patch_options[1][3]=r.patch_options[1][3],r.patch_options[1][1]
        after=opposed_source_regions(r,np.zeros(1))[0]
        self.assertEqual(after['regions'],[0,3])
        self.assertAlmostEqual(before['opposition_error_rad'],after['opposition_error_rad'])
        self.assertAlmostEqual(before['displacement_m'],after['displacement_m'])
    def pair(self):
        from copy import deepcopy
        inward=np.array([[1.,0,0],[-1.,0,0]])
        def normals(a):return np.array([[np.cos(a),0,-np.sin(a)],[-np.cos(a),0,-np.sin(a)]])
        parent=dict(inward=inward,meta=dict(candidate_id='parent',feasibility_passed=True,
            closure_coverage=dict(all_budgeted=True),contact_regions=[dict(normal_uncertainty_rad=.15)]*2,
            task_quality=dict(robust=dict(minimum_task_margin=0.,gravity_feasible=False)),
            realized_contact_geometry=dict(hand_normals=normals(.6))))
        child=deepcopy(parent);child['meta'].update(candidate_id='child',
            source_surface_alternative=dict(parent_candidate_id='parent'),
            realized_contact_geometry=dict(hand_normals=normals(.2)))
        return parent,child
    def test_original_plan_retained_and_only_its_checked_alternative_promoted(self):
        from surface_repair import prefer_source_alternatives
        parent,child=self.pair();unrelated=dict(meta={})
        ordered=prefer_source_alternatives([unrelated,parent,child])
        self.assertIs(ordered[0],unrelated);self.assertIs(ordered[1],child);self.assertIs(ordered[2],parent)
    def test_realized_geometry_rechecked_and_coverage_or_load_loss_not_promoted(self):
        from surface_repair import prefer_source_alternatives
        for reason in ['coverage','margin','normal','path']:
            parent,child=self.pair()
            if reason=='coverage':child['meta']['closure_coverage']['all_budgeted']=False
            if reason=='margin':parent['meta']['task_quality']['robust']['minimum_task_margin']=1.
            if reason=='normal':child['meta']['realized_contact_geometry']=parent['meta']['realized_contact_geometry']
            if reason=='path':child['meta']['feasibility_passed']=False
            with self.subTest(reason=reason):self.assertIs(prefer_source_alternatives([parent,child])[0],parent)

    def test_interrupted_source_solve_restores_binding_and_solver_attributes(self):
        from surface_repair import opposed_source_alternative
        r=self.robot();r.contact_points=np.zeros((2,3));r.ik_seed_hints=['retained']
        def select(names,regions):
            r.contact_region_indices=tuple(regions)
            r.contact_points=np.array([r.patch_options[k][j]['point']for k,j in enumerate(regions)])
        r.select_pair=select
        parent,child=self.pair();parent.update(points=np.zeros((2,3)),q=np.zeros(1))
        parent['meta'].update(contact_fingers=['a','b'],hand_contact_regions=[0,0],targets=np.zeros((2,3)))
        bindings=[]
        def apply(robot,meta):
            self.assertEqual(meta['contact_fingers'],['a','b'])
            self.assertEqual(len(meta['hand_contact_regions']),2)
            bindings.append(meta['hand_contact_regions'])
        def interrupted(*args):raise RuntimeError('interrupted')
        calls=SimpleNamespace(apply_contact_geometry=apply,
            optimize=interrupted,
            s5_note=lambda *args:None)
        with self.assertRaises(RuntimeError):
            opposed_source_alternative(calls,dict(checker=None,ctx=None),r,{},np.zeros(1),[parent],[],False)
        self.assertEqual(bindings[1],[0,1]);self.assertEqual(r.contact_region_indices,(0,0))
        self.assertEqual(r.ik_seed_hints,['retained']);self.assertFalse(hasattr(r,'ik_deadline_ceiling'))

    def test_parent_interval_target_and_retreat_survive_source_rebinding(self):
        from surface_repair import opposed_source_alternative
        r=self.robot();r.contact_points=np.zeros((2,3))
        def select(names,regions):
            r.contact_region_indices=tuple(regions)
            r.contact_points=np.array([r.patch_options[k][j]['point']for k,j in enumerate(regions)])
        r.select_pair=select;parent,_=self.pair();parent.update(points=np.zeros((2,3)),q=np.zeros(1))
        interval={'targets_m':[[0.,.01,.004],[0.,-.01,.004]],'approach_retreat_m':[.0005,.0007]}
        parent['meta'].update(contact_fingers=['a','b'],hand_contact_regions=[0,0],
            targets=interval['targets_m'],target_interval=interval,approach_retreat_m=interval['approach_retreat_m'])
        observed=[]
        def endpoint(robot,q,meta,*args):
            observed.append(meta)
            self.assertEqual(meta['target_interval'],interval)
            self.assertEqual(meta['approach_retreat_m'],interval['approach_retreat_m'])
            self.assertIsNot(meta['target_interval'],interval)
            return False
        def retry(*args):self.fail('An already retreated target cannot acquire a second offset')
        calls=SimpleNamespace(apply_contact_geometry=lambda *args:None,
            optimize=lambda robot,q,goals,inward:(q,dict(targets=goals.tolist())),
            _s12_endpoint_gate=endpoint,_s12_retry_target_interval=retry,s5_note=lambda *args:None)
        choices=[parent];rejected=[]
        result=opposed_source_alternative(calls,dict(checker=None,ctx=None),r,{},np.zeros(1),choices,rejected,False)
        self.assertIs(result,choices);self.assertEqual(len(result),1);self.assertTrue(observed)
        self.assertEqual(parent['meta']['target_interval'],interval)



class JointSourceArticulatedProposalTests(unittest.TestCase):
    def robot(self):
        from types import SimpleNamespace
        names=['root','tx','ty','tz','rz','ry','palm'];joints=[]
        axes=[(1,0,0),(0,1,0),(0,0,1),(0,0,1),(0,1,0),(1,0,0)]
        for i,axis in enumerate(axes):
            joints.append((names[i],names[i+1],np.eye(4),np.asarray(axis,float),'prismatic'if i<3 else'revolute',i))
        options=[];meshes=[]
        for i,sign in enumerate([-1.,1.]):
            T=np.eye(4);T[0,3]=sign*.02
            joints.append(('palm','digit'+str(i),T,np.array([0.,1.,0.]),'prismatic',6+i))
            options.append([dict(point=np.array([0.,0.,0.]),normal=np.array([-sign,0.,0.]),radius_m=.002),
                dict(point=np.array([0.,sign*.004,0.]),normal=np.array([-sign,0.,0.]),radius_m=.002),
                dict(point=np.array([0.,sign*.002,0.]),normal=np.array([-sign,0.,0.]),radius_m=.0001)])
            meshes.append(('digit'+str(i),np.array([[-.001,-.006,-.001],[.001,.006,.001]])))
        return SimpleNamespace(description=SimpleNamespace(root='root'),joints=joints,
            contact_links=['digit0','digit1'],patch_options=options,meshes=meshes,
            base_indices=np.arange(6),active_finger_indices=np.array([6,7]),palm_link='palm',
            palm_forward_axis=np.array([0.,0.,-1.]),maximum_tilt=np.pi/4,
            lo=np.array([-.5,-.5,-.5,-3.1,-3.1,-3.1,-.01,-.01]),
            hi=np.array([.5,.5,.5,3.1,3.1,3.1,.01,.01]))
    def call(self,r,**kw):
        from kinematic_candidates import local_joint_region_proposals
        prior=np.zeros(8);prior[2]=.02
        return local_joint_region_proposals(r,prior,np.array([[-.02,0.,.02],[.02,0.,.02]]),
            np.array([[1.,0.,0.],[-1.,0.,0.]]),SimpleNamespace(table_z=0.),[.001,.001],[0,0],**kw)
    def test_both_regions_and_articulation_change_under_original_limits(self):
        r=self.robot();rows=self.call(r,check_jacobian=True,iterations=40)
        self.assertEqual(len(rows),1);row=rows[0]
        self.assertEqual(row['regions'],[1,1]);self.assertLess(max(row['position_error_m']),.0008)
        self.assertLess(row['jacobian_max_abs_error'],1e-5)
        self.assertTrue(np.all(row['q']>=r.lo));self.assertTrue(np.all(row['q']<=r.hi))
        self.assertLess(abs(row['q'][6]-.004),.0008);self.assertLess(abs(row['q'][7]+.004),.0008)
    def test_expired_deadline_cannot_start_ranking(self):
        self.assertEqual(self.call(self.robot(),deadline=-1.),[])
    def test_region_permutation_changes_only_identifiers(self):
        r=self.robot();before=self.call(r,iterations=40)[0]
        for options in r.patch_options:options[1],options[2]=options[2],options[1]
        after=self.call(r,iterations=40)[0]
        self.assertEqual(after['regions'],[2,2]);np.testing.assert_allclose(after['q'],before['q'],atol=1e-10)




class SharedSourceAllocationTests(unittest.TestCase):
    robot=SourceOppositionTests.robot
    pair=SourceOppositionTests.pair
    def test_two_parents_share_attempts_and_elapsed_cpu(self):
        from surface_repair import opposed_source_alternative
        r=self.robot();r.contact_points=np.zeros((2,3));clock=[100.]
        def select(names,regions):
            r.contact_region_indices=tuple(regions)
            r.contact_points=np.array([r.patch_options[k][j]['point']for k,j in enumerate(regions)])
        r.select_pair=select;parent,_=self.pair();parent.update(points=np.zeros((2,3)),q=np.zeros(1))
        parent['meta'].update(contact_fingers=['a','b'],hand_contact_regions=[0,0],
            targets=np.zeros((2,3)),target_interval={'targets_m':np.zeros((2,3)).tolist()})
        limits=[]
        def solve(robot,q,goals,inward):
            limits.append(robot.ik_deadline_ceiling);clock[0]+=7.
            return q,dict(targets=goals.tolist())
        calls=SimpleNamespace(apply_contact_geometry=lambda *args:None,optimize=solve,
            _s12_endpoint_gate=lambda *args:False,s5_note=lambda *args:None)
        allocation=dict(used=0,spent=0.)
        with patch('surface_repair.time.process_time',side_effect=lambda:clock[0]):
            for i in range(3):
                choices=[parent];result=opposed_source_alternative(calls,dict(checker=None,ctx=None),r,{},
                    np.zeros(1),choices,[],False,allocation=allocation)
                self.assertIs(result,choices);self.assertIs(result[0],parent)
                self.assertEqual(r.contact_region_indices,(0,0))
                clock[0]+=2.
        self.assertEqual(allocation['used'],2);self.assertEqual(allocation['spent'],14.)
        self.assertEqual(limits,[128.,130.])

    def test_comparison_deadline_prevents_a_new_parent_solve(self):
        from surface_repair import opposed_source_alternative
        r=self.robot();r.contact_points=np.zeros((2,3));r._planning_comparison={'deadline_cpu_s':102.}
        r.select_pair=lambda *args:None
        parent,_=self.pair();parent.update(points=np.zeros((2,3)),q=np.zeros(1))
        parent['meta'].update(contact_fingers=['a','b'],hand_contact_regions=[0,0],targets=np.zeros((2,3)))
        calls=SimpleNamespace(apply_contact_geometry=lambda *args:None,optimize=lambda *args:self.fail('expired budget'))
        allocation=dict(used=1,spent=1.)
        with patch('surface_repair.time.process_time',return_value=100.):
            choices=[parent]
            self.assertIs(opposed_source_alternative(calls,dict(checker=None,ctx=None),r,{},
                np.zeros(1),choices,[],False,allocation=allocation),choices)
        self.assertEqual(allocation,dict(used=1,spent=1.))
