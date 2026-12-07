"""URDF-coordinate invariance and selected-digit free-motion reserves."""
import tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import trimesh
import strategy as s
from hand_description import HandDescription
from anatomical_grasp import pregrasp_reserve_profiles,pregrasp_joint_reserves

class PregraspReserveTests(unittest.TestCase):
    def robot(self, widths=(1.5708,1.5708), stops=(0.,0.), gap=.000138, reverse_order=True):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        names=['alpha_bend','alpha_tip','beta_bend','beta_tip'];signs=[1.,-1.]
        xml=['<robot name="renamed_fixture"><link name="palm"/>'];catalog={};surfaces={}
        for k,(stem,sign)in enumerate(zip(['alpha','beta'],signs)):
            for suffix in ['housing','middle','terminal']:xml.append(f'<link name="{stem}_{suffix}"/>')
            xml.append(f'<joint name="mount_{stem}" type="fixed"><parent link="palm"/><child link="{stem}_housing"/><origin xyz="0 {k*.1} 0"/></joint>')
            pair=names[2*k:2*k+2]
            for j,(parent,child)in enumerate([(stem+'_housing',stem+'_middle'),(stem+'_middle',stem+'_terminal')]):
                a,b=sorted([stops[k],stops[k]+sign*widths[k]])
                xml.append(f'<joint name="{pair[j]}" type="revolute"><parent link="{parent}"/><child link="{child}"/><origin xyz="{.0287 if j else 0} 0 0"/><axis xyz="0 0 1"/><limit lower="{a}" upper="{b}" effort="1" velocity="2"/></joint>')
            catalog[pair[0]]=dict(joint_names=pair,link=stem+'_terminal')
        xml.append('</robot>');path=Path(tmp.name)/'hand.urdf';path.write_text(''.join(xml))
        order=list(reversed(names))if reverse_order else names
        hand=HandDescription(path,joint_names=order)
        q=np.clip(np.zeros(4),hand.lower,hand.upper);poses=hand.fk(q)
        for k,stem in enumerate(['alpha','beta']):
            parent=trimesh.creation.box(extents=[.06,.01,.01]);surfaces[stem+'_housing']=parent
            terminal=trimesh.creation.box(extents=[.01,.01,.01]);terminal.apply_translation([.035+gap,k*.1,0]);terminal.apply_transform(np.linalg.inv(poses[stem+'_terminal']));surfaces[stem+'_terminal']=terminal
        return SimpleNamespace(description=hand,names=tuple(order),catalog=catalog,surfaces=surfaces,active_finger_indices=np.arange(4),lo=hand.lower.copy(),hi=hand.upper.copy())
    def configuration(self,r,alpha=(1e-7,.105),beta=(.116,.065)):
        q=np.zeros(4)
        for stem,values,sign in [('alpha',alpha,1),('beta',beta,-1)]:
            for suffix,value in zip(['bend','tip'],values):q[r.names.index(stem+'_'+suffix)]=sign*value
        return q
    def test_renamed_reordered_positive_digit(self):
        r=self.robot();q=self.configuration(r);rows=pregrasp_joint_reserves(r,q)
        self.assertEqual([r.names[i]for i,_,_ in rows],['alpha_bend','alpha_tip'])
        np.testing.assert_allclose([x[2]for x in rows],[.031416,.035343])
    def test_negative_digit_and_only_selected_chain(self):
        r=self.robot();q=self.configuration(r,alpha=(1e-7,.131),beta=(1e-7,.131))
        r.active_finger_indices=np.array([r.names.index('beta_bend'),r.names.index('beta_tip')])
        np.testing.assert_allclose([x[2]for x in pregrasp_joint_reserves(r,q)],[-.031416,-.035343])
    def test_joint_range_scaling_and_nonzero_stop(self):
        r=self.robot(widths=(2.,3.),stops=(.4,-.6));q=np.zeros(4)
        for stem,stop,sign,width in [('alpha',.4,1,2.),('beta',-.6,-1,3.)]:
            for suffix,fraction in [('bend',.001),('tip',.08)]:q[r.names.index(stem+'_'+suffix)]=stop+sign*width*fraction
        rows=pregrasp_joint_reserves(r,q)
        expected={'alpha_bend':.44,'alpha_tip':.445,'beta_bend':-.66,'beta_tip':-.6675}
        self.assertEqual(len(rows),4)
        for i,_,bound in rows:self.assertAlmostEqual(bound,expected[r.names[i]])
    def test_well_separated_geometry_is_unaffected(self):
        r=self.robot(gap=.02);self.assertEqual(pregrasp_reserve_profiles(r),[])
    def test_arbitrary_finger_count_does_not_disable(self):
        r=self.robot();self.assertEqual(len(r.catalog),2)
        self.assertEqual(len(pregrasp_reserve_profiles(r)),2)
    def test_both_bounds_restored_on_solver_error(self):
        r=self.robot();q=self.configuration(r);lo,hi=r.lo.copy(),r.hi.copy()
        with patch.object(s,'close_ik',return_value=q),patch.object(s,'solve_close_ik',side_effect=RuntimeError('diagnostic')):
            with self.assertRaises(RuntimeError):s.pregrasp_open_ik(r,q,np.zeros((2,3)))
        np.testing.assert_array_equal(r.lo,lo);np.testing.assert_array_equal(r.hi,hi)
    def test_targets_and_nonselected_bounds_preserved(self):
        r=self.robot();q=self.configuration(r);lo,hi=r.lo.copy(),r.hi.copy();targets=np.arange(6).reshape(2,3)
        def solve(robot,reference,goal):
            np.testing.assert_array_equal(goal,targets)
            self.assertAlmostEqual(robot.lo[r.names.index('alpha_bend')],.031416)
            self.assertAlmostEqual(robot.lo[r.names.index('alpha_tip')],.035343)
            np.testing.assert_array_equal(robot.hi,hi)
            return reference
        with patch.object(s,'close_ik',return_value=q),patch.object(s,'solve_close_ik',side_effect=solve):s.pregrasp_open_ik(r,q,targets)
        np.testing.assert_array_equal(r.lo,lo);np.testing.assert_array_equal(r.hi,hi)

    def test_resolve_cannot_move_risk_to_another_selected_digit(self):
        r=self.robot();start=self.configuration(r,alpha=(.199,1e-7),beta=(1e-7,.109))
        lo,hi=r.lo.copy(),r.hi.copy();calls=[]
        first=self.configuration(r,alpha=(1e-7,.147),beta=(.031417,.090))
        final=self.configuration(r,alpha=(.031417,.100),beta=(.031417,.090))
        def solve(robot,reference,targets):
            calls.append((robot.lo.copy(),robot.hi.copy()))
            self.assertLessEqual(robot.hi[r.names.index('beta_bend')],-.031416)
            if len(calls)==1:return first
            self.assertGreaterEqual(robot.lo[r.names.index('alpha_bend')],.031416)
            return final
        with patch.object(s,'close_ik',return_value=start),patch.object(s,'solve_close_ik',side_effect=solve):
            result=s.pregrasp_open_ik(r,start,np.zeros((2,3)))
        self.assertEqual(len(calls),2);np.testing.assert_array_equal(result,final)
        np.testing.assert_array_equal(r.lo,lo);np.testing.assert_array_equal(r.hi,hi)

    def test_second_selected_digit_solver_failure_restores_all_bounds(self):
        r=self.robot();start=self.configuration(r,alpha=(.199,1e-7),beta=(1e-7,.109))
        transferred=self.configuration(r,alpha=(1e-7,.147),beta=(.031417,.090))
        lo,hi=r.lo.copy(),r.hi.copy()
        with patch.object(s,'close_ik',return_value=start),patch.object(s,'solve_close_ik',side_effect=[transferred,RuntimeError('second solve')]):
            with self.assertRaises(RuntimeError):s.pregrasp_open_ik(r,start,np.zeros((2,3)))
        np.testing.assert_array_equal(r.lo,lo);np.testing.assert_array_equal(r.hi,hi)

if __name__=='__main__':unittest.main()
