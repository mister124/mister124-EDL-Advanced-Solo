"""Candidate selection must survive reload and keep legacy runs separate."""

import copy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from edl_advanced.env import AdvancedEnv
from edl_advanced.environment_factory import (
    BOUNDED_VERSION, controller_from_snapshot, make_environment,
)
from edl_advanced.evaluate import check_policy_interface, verify_run_sources


class TrainingEnvironmentTests(unittest.TestCase):
    def test_policy_trace_reconstructs_default_and_bounded_saved_controllers(self):
        from scripts.diagnose_policy import environment_for_trace

        for controller in ("default", "bounded"):
            with self.subTest(controller=controller):
                original = make_environment(controller)
                snapshot = {"config": original.config, "interface": original.interface_spec(),
                            "effective": {"controller": controller, "reward_variant": "baseline"},
                            "interface_signature": original.interface_signature}
                traced = environment_for_trace(snapshot)
                try:
                    self.assertIs(type(traced), type(original))
                    self.assertEqual(traced.interface_signature, original.interface_signature)
                finally:
                    original.close(); traced.close()

    def test_policy_trace_rejects_inconsistent_snapshot_signature(self):
        from scripts.diagnose_policy import environment_for_trace

        env = make_environment("bounded")
        snapshot = {"config": env.config, "interface": env.interface_spec(),
                    "effective": {"controller": "bounded", "reward_variant": "baseline"},
                    "interface_signature": "wrong"}
        env.close()
        with self.assertRaisesRegex(ValueError, "Saved run interface"):
            environment_for_trace(snapshot)

    def test_default_interface_is_unchanged_and_candidate_is_distinct(self):
        default, candidate = make_environment(), make_environment("bounded")
        try:
            self.assertIs(type(default), AdvancedEnv)
            self.assertEqual(default.interface_signature,
                             "b22fdfa1ce9273d76511ebd9bb145ea1bd8ff51c937f12ab1a8227838cc000d6")
            self.assertNotEqual(default.interface_signature, candidate.interface_signature)
            model = SimpleNamespace(environment_version=default.interface_spec()["environment_version"],
                                    interface_signature=default.interface_signature,
                                    observation_space=default.observation_space, action_space=default.action_space)
            check_policy_interface(model, default)
            with self.assertRaises(ValueError): check_policy_interface(model, candidate)
        finally:
            default.close(); candidate.close()

    def test_legacy_and_bounded_snapshot_selection(self):
        self.assertEqual(controller_from_snapshot({"interface": {}, "effective": {}}), "default")
        candidate = {"interface": {"control_candidate": BOUNDED_VERSION}, "effective": {"controller": "bounded"}}
        self.assertEqual(controller_from_snapshot(candidate), "bounded")
        for key in ["controller", "candidate"]:
            altered = copy.deepcopy(candidate)
            if key == "controller": altered["effective"]["controller"] = "default"
            else: altered["interface"]["control_candidate"] = "unknown_candidate"
            with self.assertRaises(ValueError): controller_from_snapshot(altered)
        with self.assertRaises(ValueError): make_environment("unknown")

    def _source_fixture(self, root, *, candidate=True):
        names = ["env", "observation", "reward", "task", "control_candidate", "environment_factory"]
        source = root / "edl_advanced"; source.mkdir()
        hashes = {}
        for name in names:
            p = source / f"{name}.py"; p.write_text(name, encoding="utf-8")
            hashes[f"edl_advanced/{name}.py"] = hashlib.sha256(p.read_bytes()).hexdigest()
        run = root / "run"; run.mkdir()
        snapshot = {"interface": {"control_candidate": BOUNDED_VERSION} if candidate else {},
                    "effective": {"controller": "bounded" if candidate else "default"}}
        (run / "run_config.json").write_text(json.dumps(snapshot), encoding="utf-8")
        (run / "source_sha256.json").write_text(json.dumps(hashes), encoding="utf-8")
        (run / "model_sha256.json").write_text("{}", encoding="utf-8")
        return run, hashes

    def test_changed_candidate_source_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix="edl-source-check-") as directory:
            root = Path(directory); run, _ = self._source_fixture(root)
            with patch("edl_advanced.evaluate.ROOT", root):
                verify_run_sources(run)
                (root / "edl_advanced/control_candidate.py").write_text("changed", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Training source differs"):
                    verify_run_sources(run)

    def test_missing_candidate_hash_cannot_bypass_source_verification(self):
        for name in ["control_candidate", "environment_factory"]:
            with self.subTest(name=name), tempfile.TemporaryDirectory(prefix="edl-source-check-") as directory:
                root = Path(directory); run, hashes = self._source_fixture(root)
                del hashes[f"edl_advanced/{name}.py"]
                (run / "source_sha256.json").write_text(json.dumps(hashes), encoding="utf-8")
                with patch("edl_advanced.evaluate.ROOT", root):
                    with self.assertRaisesRegex(ValueError, "Missing training source hash"):
                        verify_run_sources(run)

    def test_legacy_default_does_not_depend_on_unused_candidate_source(self):
        with tempfile.TemporaryDirectory(prefix="edl-source-check-") as directory:
            root = Path(directory); run, hashes = self._source_fixture(root, candidate=False)
            del hashes["edl_advanced/environment_factory.py"]
            (run / "source_sha256.json").write_text(json.dumps(hashes), encoding="utf-8")
            (root / "edl_advanced/control_candidate.py").write_text("unused_change", encoding="utf-8")
            with patch("edl_advanced.evaluate.ROOT", root):
                verify_run_sources(run)
