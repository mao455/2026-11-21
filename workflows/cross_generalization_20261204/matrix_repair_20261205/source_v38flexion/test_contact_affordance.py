import tempfile
import unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from hand_description import HandDescription
from contact_affordance import distal_closing_direction, preferred_closing_region


class ClosingFaceTests(unittest.TestCase):
    def hand(self, sign=1, chart=None):
        rotation = np.eye(3) if chart is None else chart
        rpy = ' '.join(map(str, Rotation.from_matrix(rotation).as_euler('xyz')))
        urdf = f'''<robot name="test"><link name="root"/><link name="knuckle"/>
        <link name="tip"/><link name="surface"/>
        <joint name="root_hinge" type="revolute"><parent link="root"/><child link="knuckle"/>
        <axis xyz="0 1 0"/><limit lower="0" upper="1"/></joint>
        <joint name="terminal_hinge" type="revolute"><parent link="knuckle"/><child link="tip"/>
        <origin xyz="1 0 0"/><axis xyz="0 0 {sign}"/><limit lower="{0 if sign==1 else -1.5}" upper="{1.5 if sign==1 else 0}"/></joint>
        <joint name="chart" type="fixed"><parent link="tip"/><child link="surface"/><origin rpy="{rpy}"/></joint></robot>'''
        tmp = tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        path = Path(tmp.name)/'hand.urdf';path.write_text(urdf)
        return HandDescription(path), dict(joint_names=['root_hinge','terminal_hinge'],terminal_link='surface'), rotation.T@np.array([1.,0,0])

    def test_flexion_facing_surface_is_advanced_by_closing(self):
        hand,chain,center=self.hand()
        np.testing.assert_allclose(distal_closing_direction(hand,chain,center),[0,1,0],atol=1e-12)

    def test_negative_joint_convention_preserves_the_physical_face(self):
        a,c,p=self.hand();b,d,q=self.hand(sign=-1)
        np.testing.assert_allclose(distal_closing_direction(a,c,p),distal_closing_direction(b,d,q),atol=1e-12)

    def test_terminal_frame_rotation_does_not_change_the_physical_face(self):
        rotation=Rotation.from_rotvec([.3,-.8,.6]).as_matrix()
        a,c,p=self.hand();b,d,q=self.hand(chart=rotation)
        np.testing.assert_allclose(distal_closing_direction(a,c,p),rotation@distal_closing_direction(b,d,q),atol=1e-12)

    def test_dorsal_and_lateral_faces_cannot_win_by_being_distal(self):
        regions=[dict(point=[1,0,0],normal=[0,-1,0]),dict(point=[1,0,0],normal=[0,0,1]),dict(point=[.7,0,0],normal=[0,1,0])]
        self.assertEqual(preferred_closing_region(regions,[0,1,0],[1,0,0]),2)

    def test_no_fabricated_direction_for_zero_terminal_lever(self):
        hand,chain,_=self.hand()
        self.assertIsNone(distal_closing_direction(hand,chain,np.zeros(3)))
