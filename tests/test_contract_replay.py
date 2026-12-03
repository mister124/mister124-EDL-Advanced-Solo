"""External record replay must agree with the model and reject absent evidence."""

import copy
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from edl_advanced.contract_replay import ContractReplay, simulation_snapshot
from edl_advanced.env import AdvancedEnv


class ContractReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.replay = ContractReplay()
        cls.snapshot = simulation_snapshot()

    @classmethod
    def tearDownClass(cls):
        cls.replay.close()

    def test_named_external_observation_matches_simulation_without_stepping(self):
        env = AdvancedEnv()
        try:
            expected, _ = env.reset(seed=1203)
            sample = copy.deepcopy(self.snapshot)
            for field in ["name", "position"]:
                sample["joint_state"][field].reverse()
            with patch("mujoco.mj_step", side_effect=AssertionError("must not step physics")):
                report = self.replay.inspect(sample)
            np.testing.assert_array_equal(np.array(report["observation"], dtype=np.float32), expected)
            np.testing.assert_allclose(report["eef_base_xyz_m"], env.data.site_xpos[env.eef], atol=1e-12)
            self.assertFalse(report["motor_commands_sent"])
            self.assertEqual(report["observation_dtype"], "float32")
        finally:
            env.close()

    def test_rejects_unknown_duplicate_missing_or_degree_joints(self):
        for mode in ["unknown", "duplicate", "missing", "degree", "nan", "limit"]:
            with self.subTest(mode=mode):
                sample = copy.deepcopy(self.snapshot)
                joints = sample["joint_state"]
                if mode == "unknown": joints["name"][0] = "other_joint"
                if mode == "duplicate": joints["name"][0] = joints["name"][1]
                if mode == "missing": joints["position"].pop()
                if mode == "degree": joints["angle_unit"] = "degree"
                if mode == "nan": joints["position"][0] = float("nan")
                if mode == "limit": joints["position"][0] = 10.
                with self.assertRaises(ValueError): self.replay.inspect(sample)

    def test_rejects_stale_future_missing_pixels_and_false_detection(self):
        for mode in ["stale_joint", "stale_cube", "future", "no_yaw", "no_xyz", "pixel", "undetected", "no_previous", "deadline"]:
            with self.subTest(mode=mode):
                sample = copy.deepcopy(self.snapshot)
                if mode == "stale_joint": sample["joint_state"]["stamp_s"] = 99.
                if mode == "stale_cube": sample["cube"]["stamp_s"] = 99.
                if mode == "future": sample["cube"]["stamp_s"] = 101.
                if mode == "no_yaw": del sample["cube"]["yaw_rad"]
                if mode == "no_xyz": del sample["cube"]["xyz_m"]
                if mode == "pixel": sample["cube"]["frame_id"] = "top_camera_pixel"
                if mode == "undetected": sample["cube"]["detected"] = False
                if mode == "no_previous": del sample["previous_action"]
                if mode == "deadline": sample["elapsed_s"] = 30.
                with self.assertRaises(ValueError): self.replay.inspect(sample)

    def test_absolute_gripper_endpoints_and_no_accumulation(self):
        sample = copy.deepcopy(self.snapshot)
        sample["action"] = [.1, -.1, .1, .2, -.2, -1.]
        first = self.replay.inspect(sample)
        second = self.replay.inspect(sample)
        self.assertEqual(first, second)
        self.assertAlmostEqual(first["action_intent"]["gripper_target_rad"], -.05)
        sample["action"][-1] = 1.
        self.assertAlmostEqual(self.replay.inspect(sample)["action_intent"]["gripper_target_rad"], .6)

    def test_candidate_preview_is_distinct_and_final_fk_matches_target(self):
        report = self.replay.inspect(self.snapshot, candidate_ik=True)
        preview = report["candidate_ik"]
        self.assertTrue(preview["accepted"])
        self.assertNotEqual(preview["interface_signature"], report["reference_interface_signature"])
        env = self.replay.env
        data = mujoco.MjData(env.model)
        data.qpos[env.qadr] = preview["joint_target_preview"]["position"]
        mujoco.mj_forward(env.model, data)
        error = np.linalg.norm(data.site_xpos[env.eef] - preview["accepted_eef_target_xyz_m"])
        self.assertAlmostEqual(error, preview["final_fk_error_m"], places=12)
        self.assertLessEqual(error, env.control["ik_max_error_m"])

    def test_ik_rejection_does_not_expose_gripper_only_command(self):
        sample = copy.deepcopy(self.snapshot)
        sample["joint_state"]["position"] = [0.] * 6
        sample["action"] = [1.] * 6
        # Inject an FK acceptance failure: no partial gripper target may escape.
        with patch("edl_advanced.control_candidate.BoundedControlCandidate._command_fk_error",
                   return_value=.01):
            report = self.replay.inspect(sample, candidate_ik=True)
        self.assertFalse(report["candidate_ik"]["accepted"])
        self.assertIsNone(report["candidate_ik"]["joint_target_preview"])


if __name__ == "__main__":
    unittest.main()
