"""Approach failures must not consume high-palm search or alter contact q."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import strategy as s


def fixture(block_descent=False):
    closed=np.zeros(7);closed[2]=.1;closed[6]=.3
    initial=closed.copy();initial[2]=.35
    def check(q,object_check=True):
        margin=.001+10*(q[2]-.1)-max(0.,q[6]-.3)
        return dict(passed=bool(margin>=.00065 and not (block_descent and q[2]<.112)),
                    table_clearance_m=float(margin),self_collisions=[],object_collisions=[])
    checker=SimpleNamespace(check=check,motion_check=check,diagnose=check)
    robot=SimpleNamespace(ik_checker=checker,base_indices=np.arange(6),
        all_finger_indices=np.array([6]),unused_finger_indices=np.array([6]),
        lo=np.full(7,-2.),hi=np.full(7,2.),names=[str(i) for i in range(7)])
    def clear(robot,q):
        q=q.copy();q[6]=.45;return q
    def route(robot,checker,start,goal,**kwargs):
        return [start[6:].copy(),goal[6:].copy()],dict(reason='direct_path')
    return robot,closed,initial,clear,route


class ApproachPreflightTests(unittest.TestCase):
    def run_approach(self,blocked):
        robot,closed,initial,clear,route=fixture(blocked)
        with patch.object(s,'close_ik',side_effect=lambda r,q,p:q.copy()), \
             patch.object(s,'pregrasp_open_ik',side_effect=lambda r,q,p:q.copy()), \
             patch.object(s,'clear_unused_digits',side_effect=clear), \
             patch('joint_path.plan_finger_rrt_connect',side_effect=route) as rrt:
            acts=s._S3_APPROACH(robot,closed,np.zeros((1,3)),np.zeros((1,3)),initial)
        return robot,closed,initial,acts,rrt

    def test_coupled_approach_returns_to_verified_idle_posture(self):
        robot,closed,initial,acts,rrt=self.run_approach(False)
        self.assertTrue(any(a.get('selected') for a in robot.approach_search))
        self.assertTrue(s._s12_path_gate(robot,robot.ik_checker,initial,acts)['passed'])
        np.testing.assert_allclose(acts[-1][0],closed)
        self.assertEqual(rrt.call_count,1)

    def test_rejected_openings_return_only_approach_diagnostic(self):
        robot,closed,initial,_,_=fixture(True)
        refusal=dict(passed=False,table_clearance_m=-.001,self_collisions=[],object_collisions=[])
        robot.ik_checker=SimpleNamespace(check=lambda *a,**k:refusal,motion_check=lambda *a,**k:refusal)
        with patch.object(s,'pregrasp_open_ik',side_effect=lambda r,q,p:q.copy()), \
             patch.object(s,'coupled_opening_curve',return_value=None), \
             patch.object(s,'clear_unused_digits',side_effect=lambda r,q:q), \
             patch.object(s,'close_ik',side_effect=AssertionError('Discarded closure must not be solved')):
            acts=s._S3_APPROACH(robot,closed,np.zeros((1,3)),np.zeros((1,3)),initial)
        self.assertTrue(acts)
        self.assertEqual({phase for _,_,phase in acts},{'raise','orient','translate','descend'})
        self.assertFalse(any(a.get('selected')for a in robot.approach_search))

    def test_impossible_descent_is_rejected_before_rrt(self):
        robot,closed,initial,acts,rrt=self.run_approach(True)
        rrt.assert_not_called()
        suffixes=[a['approach_suffix'] for a in robot.approach_search if 'approach_suffix' in a]
        self.assertEqual(len(suffixes),6)
        self.assertTrue(all(not a['passed'] for a in suffixes))
        self.assertFalse(any(a.get('selected') for a in robot.approach_search))


class PrecontactObservationTests(unittest.TestCase):
    def run_case(self, *, starts_open=True, blocked=False, changed_path=False):
        # Six palm coordinates and millimetre moves keep this fixture within
        # the real command-rate contract while testing observation order.
        nodes=[(np.array([i*.001,0.,0.,0.,0.,0.]),6,'descend') for i in range(1,11)]
        robot=SimpleNamespace(tips=lambda q:(np.zeros((2,3)),None))
        state=dict(c=dict(prefix=nodes,points=np.zeros((2,3))),robot=robot,checker=object(),
            last=np.zeros(6),obs=dict(step=0,actual_q=np.zeros(6)),ctx=None,
            rgb_static_fusion_open=starts_open)
        events=[];revalidated=False
        def predict(state,q):
            if q[0]>=.004-1e-12:state['rgb_static_fusion_open']=False
        def dispatch(state,q,n,*args,**kw):
            events.append(('move',int(round(q[0]*1000))));state['last']=q;state['obs'].update(step=state['obs']['step']+n,actual_q=q)
            predict(state,q)
        def refine(state):
            events.append(('observe',int(round(state['last'][0]*1000))))
            return dict(status='blocked' if blocked else 'unchanged')
        def path(*args,**kw):return dict(passed=not(changed_path and any(e[0]=='observe' for e in events)))
        with patch.object(s,'s5_early_rgb_checkpoint',return_value=dict(status='unchanged')), \
             patch.object(s,'_s5_track_static_fusion_clearance',side_effect=predict), \
             patch.object(s,'s5_approach_edge',return_value=dict(passed=True)), \
             patch.object(s,'_s12_path_gate',side_effect=path), \
             patch.object(s,'s5_step',side_effect=dispatch),patch.object(s,'s5_refine',side_effect=refine), \
             patch.object(s,'s5_note'),patch.object(s,'s5_vision_block'):
            passed=s.s5_approach(state)
        return passed,events

    def test_observes_before_first_buffer_entry_and_retains_original_commands(self):
        passed,events=self.run_case()
        self.assertTrue(passed);self.assertEqual([e for e in events if e[0]=='observe'],[('observe',3)])
        self.assertLess(events.index(('observe',3)),events.index(('move',4)))
        self.assertEqual([e[1] for e in events if e[0]=='move'],list(range(1,11)))

    def test_closed_fusion_keeps_original_near_checkpoint(self):
        passed,events=self.run_case(starts_open=False)
        self.assertTrue(passed);self.assertEqual([e for e in events if e[0]=='observe'],[('observe',9)])

    def test_invalid_observation_or_new_geometry_never_dispatches_buffer_entry(self):
        for flags in [dict(blocked=True),dict(changed_path=True)]:
            with self.subTest(flags=flags):
                passed,events=self.run_case(**flags)
                self.assertFalse(passed);self.assertNotIn(('move',4),events)


if __name__=='__main__':unittest.main()


class ExactSourceBoundsTests(unittest.TestCase):
    def test_same_pose_cache_tracks_moving_meshes_and_remains_bounded(self):
        checker=s.SelfAwareGeometry.__new__(s.SelfAwareGeometry)
        checker.robot=SimpleNamespace(names=('joint0','joint1'))
        checker.names=['a','b'];checker.hulls={name:np.array([[-.01,-.01,-.01],[.01,.01,.01]])for name in checker.names}
        checker.pairs=np.empty((0,2),int);checker.table_z=0.
        poses={name:np.eye(4)for name in checker.names};poses['a'][2,3]=.0105;poses['b'][2,3]=.02
        with patch.object(s,'planning_progress')as progress:
            initial=checker.optimization_clearance(poses,False)
            for i in range(12):
                poses['b'][0,3]=i*.001
                actual=checker.optimization_clearance(poses,False)
                expected=np.r_[[min((checker.hulls[name]@poses[name][:3,:3].T+poses[name][:3,3])[:,2].min()-.001,0.)for name in checker.names],np.zeros(2)]
                np.testing.assert_array_equal(actual,expected)
            self.assertEqual(progress.call_count,13)
        self.assertEqual(len(checker._optimization_link_bounds['a'][1]),1)
        self.assertLessEqual(len(checker._optimization_link_bounds['b'][1]),len(checker.robot.names)+1)
        checker.hulls['a']=checker.hulls['a']*2.
        changed=checker.optimization_clearance(poses,False)
        self.assertLess(changed[0],initial[0]);self.assertEqual(len(checker._optimization_link_bounds['a'][1]),1)
