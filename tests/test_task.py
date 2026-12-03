"""Negative cases for task scoring, independent of the robot controller."""

import math
import unittest
import numpy as np

from edl_advanced.task import TaskMonitor, entire_supporting_face_in_goal, supporting_face_vertices


def yaw(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class TaskTests(unittest.TestCase):
    def state(self, monitor, time, **updates):
        values = dict(time_s=time, center=[.39, 0, .00765], rotation=np.eye(3),
                      bottom_clearance_m=0., both_jaws_loaded=False,
                      floor_contact=True, robot_contact=False, gripper_released=True)
        values.update(updates)
        return monitor.observe(**values)

    def lift(self, monitor):
        self.state(monitor, .5, both_jaws_loaded=True, robot_contact=True, gripper_released=False)
        self.state(monitor, 1., both_jaws_loaded=True, robot_contact=True,
                   gripper_released=False, floor_contact=False, bottom_clearance_m=.03)

    def test_rotated_cube_center_inside_is_insufficient(self):
        self.assertTrue(entire_supporting_face_in_goal([.39, 0, .01], yaw(math.pi/4)))
        self.assertFalse(entire_supporting_face_in_goal([.400, 0, .01], yaw(math.pi/4)))

    def test_exact_goal_boundary(self):
        self.assertTrue(entire_supporting_face_in_goal([.4025, 0, .01], np.eye(3)))
        self.assertFalse(entire_supporting_face_in_goal([.402501, 0, .01], np.eye(3)))

    def test_push_cannot_succeed(self):
        m = TaskMonitor()
        self.state(m, 1.)
        self.assertFalse(self.state(m, 4.)['success'])

    def test_holding_at_goal_cannot_succeed(self):
        m = TaskMonitor(); self.lift(m)
        self.state(m, 2., both_jaws_loaded=True, robot_contact=True, gripper_released=False)
        self.assertFalse(self.state(m, 5., both_jaws_loaded=True, robot_contact=True, gripper_released=False)['success'])

    def test_release_requires_two_continuous_seconds(self):
        m = TaskMonitor(); self.lift(m)
        self.state(m, 2.)
        self.assertFalse(self.state(m, 3.999)['success'])
        self.assertTrue(self.state(m, 4.)['success'])

    def test_contact_interrupts_hold(self):
        m = TaskMonitor(); self.lift(m)
        self.state(m, 2.); self.state(m, 3., robot_contact=True)
        self.state(m, 4.)
        self.assertFalse(self.state(m, 5.)['success'])
        self.assertTrue(self.state(m, 6.)['success'])

    def test_deadline_includes_hold_time(self):
        m = TaskMonitor(); self.lift(m)
        self.state(m, 29.)
        self.assertFalse(self.state(m, 31.)['success'])
        m = TaskMonitor(); self.lift(m)
        self.state(m, 28.)
        self.assertTrue(self.state(m, 30.)['success'])

    def test_cube_can_rest_on_another_face(self):
        rotation = np.array([[1.,0,0],[0,0,-1],[0,1,0]])
        vertices = supporting_face_vertices([.39,0,.0125], rotation)
        self.assertTrue(np.allclose(vertices[:,2], 0.))
        self.assertTrue(entire_supporting_face_in_goal([.39,0,.0125], rotation))

    def test_nonfinite_and_invalid_pose_rejected(self):
        with self.assertRaises(ValueError):
            entire_supporting_face_in_goal([math.nan,0,0], np.eye(3))
        with self.assertRaises(ValueError):
            entire_supporting_face_in_goal([.39,0,0], np.zeros((3,3)))
        with self.assertRaises(ValueError):
            self.state(TaskMonitor(), math.nan)


if __name__ == '__main__':
    unittest.main()
