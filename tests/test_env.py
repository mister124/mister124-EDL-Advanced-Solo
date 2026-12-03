"""Physics-backed API checks; these are not policy-performance tests."""

import unittest
import numpy as np

from edl_advanced.env import AdvancedEnv


class EnvironmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env=AdvancedEnv()

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def test_seeded_reset_and_noncontact_start(self):
        a,info_a=self.env.reset(seed=1234)
        b,info_b=self.env.reset(seed=1234)
        np.testing.assert_array_equal(a,b)
        self.assertEqual(info_a['initial_cube_pose'],info_b['initial_cube_pose'])
        self.assertFalse(self.env._state()['robot_contact'])
        self.assertEqual(self.env.model.nq,13)

    def test_spaces_reward_and_physical_clock(self):
        obs,_=self.env.reset(seed=1234)
        self.assertTrue(self.env.observation_space.contains(obs))
        obs,reward,term,trunc,info=self.env.step(np.array([0,0,0,0,0,1],dtype=np.float32))
        self.assertTrue(self.env.observation_space.contains(obs))
        self.assertTrue(np.isfinite(reward))
        self.assertAlmostEqual(reward,sum(info['reward_terms'].values()))
        self.assertAlmostEqual(info['elapsed_s'],.05)
        self.assertFalse(term or trunc)

    def test_invalid_action_does_not_advance_simulation(self):
        self.env.reset(seed=1234)
        before=self.env.data.time
        for action in [np.zeros(5),np.full(6,np.nan)]:
            with self.assertRaises(ValueError):self.env.step(action)
        self.assertEqual(self.env.data.time,before)

    def test_task_deadline_is_terminal_failure_and_step_requires_reset(self):
        self.env.reset(seed=1234)
        # Position the physical clock one control interval before the deadline.
        self.env.physics_steps=self.env.max_physics_steps-25
        self.env.data.time=29.95
        _,_,term,trunc,info=self.env.step(np.array([0,0,0,0,0,1],dtype=np.float32))
        self.assertTrue(term);self.assertFalse(trunc)
        self.assertAlmostEqual(info['elapsed_s'],30.)
        self.assertEqual(info['termination_reason'],'time_limit')
        self.assertTrue(info['is_failure'])
        self.assertEqual(info['reward_terms']['failure'],-25.)
        with self.assertRaises(RuntimeError):self.env.step(np.zeros(6))

    def test_sac_vector_wrapper_does_not_bootstrap_past_deadline(self):
        from stable_baselines3.common.vec_env import DummyVecEnv
        env=AdvancedEnv()
        wrapped=DummyVecEnv([lambda:env])
        try:
            wrapped.reset()
            env.physics_steps=env.max_physics_steps-25
            env.data.time=29.95
            _,_,done,infos=wrapped.step(np.array([[0,0,0,0,0,1]],dtype=np.float32))
            self.assertTrue(done[0])
            self.assertFalse(infos[0]['TimeLimit.truncated'])
            self.assertEqual(infos[0]['termination_reason'],'time_limit')
        finally:wrapped.close()

    def test_reward_variants_have_identical_dynamics(self):
        other=AdvancedEnv(reward_variant='improved')
        try:
            a,_=self.env.reset(seed=2345);b,_=other.reset(seed=2345)
            np.testing.assert_array_equal(a,b)
            action=np.array([.1,-.1,.1,.1,0,1],dtype=np.float32)
            a,_,at,ax,_=self.env.step(action);b,_,bt,bx,_=other.step(action)
            np.testing.assert_array_equal(a,b)
            self.assertEqual((at,ax),(bt,bx))
            self.assertEqual(self.env.interface_signature,other.interface_signature)
        finally:other.close()


if __name__=='__main__':unittest.main()
