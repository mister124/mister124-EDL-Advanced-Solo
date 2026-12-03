"""Train baseline/improved SAC with identical shared budgets and validation seeds."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from .env import AdvancedEnv, ENVIRONMENT_VERSION, ROOT, load_config
from .evaluate import evaluate_model, check_policy_interface, verify_run_sources
from .environment_factory import CONTROLLERS, make_environment, controller_from_snapshot


def main():
    import torch
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import BaseCallback, CallbackList
    from stable_baselines3.common.env_checker import check_env
    from stable_baselines3.common.monitor import Monitor
    from .checkpoint import RecoverableSAC, RecoveryWriter, WarmupRecoveryCallback, read_recovery, restore_random_state

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reward", choices=("baseline", "improved"), default="baseline")
    parser.add_argument("--controller", choices=CONTROLLERS, help="Explicit opt-in controller; default is unchanged, resume inherits the parent")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--run-name")
    parser.add_argument("--smoke", action="store_true", help="Connection check; default 96 steps, 32 warmup steps")
    parser.add_argument("--validation-frequency", type=int, help="Override checkpoint validation interval; 0 disables it")
    parser.add_argument("--checkpoint-frequency", type=int, help="Override recovery/checkpoint interval")
    parser.add_argument("--resume-from", type=Path, help="Trusted run/resume/latest.json; creates a new run and resets the interrupted episode")
    args = parser.parse_args()
    if args.run_name and (Path(args.run_name).name != args.run_name or args.run_name in (".", "..")):
        parser.error("run-name must be a single directory name")
    config = load_config(args.config)
    training = dict(config["training"])
    steps = args.steps if args.steps is not None else (96 if args.smoke else training["total_timesteps"])
    if not 1 <= steps <= 10000000:
        parser.error("steps must be 1..10000000")
    seed = args.seed if args.seed is not None else training["seed"]
    if seed < 10:
        parser.error("Use training seeds >=10; 0..9 are reserved for final evaluation")
    if args.smoke:
        training.update(buffer_size=1000, learning_starts=32, batch_size=32, net_arch=[64,64],
                        checkpoint_frequency=32, validation_frequency=0)
    if args.validation_frequency is not None:
        if args.validation_frequency < 0:
            parser.error("validation-frequency must be nonnegative")
        training["validation_frequency"] = args.validation_frequency
    if args.checkpoint_frequency is not None:
        if args.checkpoint_frequency < 1: parser.error("checkpoint-frequency must be positive")
        training["checkpoint_frequency"] = args.checkpoint_frequency
    recovery = None
    parent_snapshot = None
    controller = args.controller or "default"
    if args.resume_from:
        directory, state = read_recovery(args.resume_from)
        parent_run = args.resume_from.resolve().parent.parent
        verify_run_sources(parent_run)
        parent_snapshot = json.loads((parent_run / "run_config.json").read_text(encoding="utf-8"))
        parent_controller = controller_from_snapshot(parent_snapshot)
        if args.controller is not None and args.controller != parent_controller:
            parser.error("Resume controller must match the parent run")
        controller = parent_controller
        if state["variant"] != args.reward or state["smoke"] != args.smoke:
            parser.error("Resume must use the same reward variant and smoke/full mode")
        if parent_snapshot["effective"]["seed"] != seed:
            parser.error("Resume seed must match the parent run")
        if state["timesteps"] >= steps:
            parser.error("Requested total steps must exceed the saved step count")
        for key in ("learning_rate", "buffer_size", "learning_starts", "batch_size", "gamma", "tau", "ent_coef", "net_arch"):
            if training[key] != parent_snapshot["effective"]["training"][key]:
                parser.error(f"Resume training parameter changed: {key}")
        recovery = (directory, state)
    torch.set_num_threads(1)
    run_name = args.run_name or f"{args.reward}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    run = ROOT / "runs" / run_name
    if run.exists():
        parser.error(f"Run already exists: {run}")
    raw = make_environment(controller, config=config, reward_variant=args.reward)
    evaluation = None; wrapped = None
    try:
        check_env(raw, warn=True, skip_render_check=True)
        raw.reset(seed=seed)
        run.mkdir(parents=True)
        effective = {"steps": steps, "seed": seed, "reward_variant": args.reward, "smoke": args.smoke, "controller": controller,
                     "device": "cpu", "torch_threads": 1, "training": training}
        snapshot = {"config": config, "effective": effective, "interface": raw.interface_spec(),
                    "interface_signature": raw.interface_signature, "simulation_only": True}
        if recovery:
            if recovery[1]["interface_signature"] != raw.interface_signature:
                raise ValueError("Recovery interface mismatch")
            snapshot["resume"] = {"pointer": str(args.resume_from.resolve()), "parent_steps": recovery[1]["timesteps"],
                                  "partial_episode_restored": False, "note": "Weights, optimizers, replay and RNG restored; episode resets"}
        (run / "run_config.json").write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
        sources = sorted((ROOT / "edl_advanced").glob("*.py"))
        source_dir = run / "source_snapshot"; source_dir.mkdir()
        hashes = {}
        for path in sources:
            shutil.copy2(path, source_dir / path.name)
            hashes[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
        (run / "source_sha256.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
        shutil.copy2(ROOT / "starter/source_manifest.json", run / "model_source_manifest.json")
        model_hashes = {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in sorted((ROOT / "starter/week12/models").rglob("*")) if path.is_file()}
        (run / "model_sha256.json").write_text(json.dumps(model_hashes, indent=2), encoding="utf-8")
        freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
        (run / "requirements.lock.txt").write_text(freeze, encoding="utf-8")
        wrapped = Monitor(raw, filename=str(run / "training.monitor.csv"),
                          info_keywords=("is_success", "termination_reason", "grasped", "lifted", "hold_elapsed_s"))
        evaluation = make_environment(controller, config=config, reward_variant=args.reward)

        class ValidationCallback(BaseCallback):
            def __init__(self):
                super().__init__(); self.best = (-1., -float("inf")); self.history = []

            def _on_step(self):
                interval = training["validation_frequency"]
                if interval and self.num_timesteps % interval == 0:
                    seeds = range(training["validation_seed"], training["validation_seed"] + training["validation_episodes"])
                    result = evaluate_model(self.model, evaluation, seeds)
                    result["timesteps"] = self.num_timesteps
                    self.history.append(result)
                    (run / "validation_history.json").write_text(json.dumps(self.history, indent=2), encoding="utf-8")
                    score = (result["success_rate"], -result["mean_final_goal_distance_m"])
                    if score > self.best:
                        self.best = score; self.model.save(str(run / "policy_best"))
                    print(f"Validation step={self.num_timesteps}, success={result['success_rate']:.1%}", flush=True)
                return True

        class ProgressCallback(BaseCallback):
            def __init__(self):
                super().__init__(); self.started = time.monotonic()

            def write_progress(self, phase):
                elapsed = time.monotonic() - self.started
                rate = self.num_timesteps / max(elapsed, 1e-9)
                value = {"pid": os.getpid(), "phase": phase, "timesteps": self.num_timesteps, "requested_steps": steps,
                         "percent": 100. * self.num_timesteps / steps,
                         "elapsed_wall_seconds": elapsed, "observed_steps_per_second": rate,
                         "estimated_remaining_seconds": (steps - self.num_timesteps) / rate if rate > 0 else None}
                temporary = run / "progress.tmp"
                temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
                temporary.replace(run / "progress.json")

            def _on_training_start(self):
                self.write_progress("training")

            def _on_step(self):
                if self.num_timesteps % (32 if args.smoke else 1000) == 0:
                    self.write_progress("training")
                    print(f"SAC {args.reward}: {self.num_timesteps}/{steps}", flush=True)
                return True

            def _on_training_end(self):
                self.write_progress("verifying_saved_policy")

        model = RecoverableSAC(
            "MlpPolicy", wrapped, learning_rate=training["learning_rate"],
            buffer_size=training["buffer_size"], learning_starts=training["learning_starts"],
            batch_size=training["batch_size"], gamma=training["gamma"], tau=training["tau"],
            ent_coef=training["ent_coef"], train_freq=1, gradient_steps=1,
            policy_kwargs={"net_arch": training["net_arch"]}, seed=seed,
            device="cpu", tensorboard_log=str(run / "tensorboard"), verbose=1,
        )
        parent_steps = 0
        if recovery:
            directory, state = recovery
            model = RecoverableSAC.load(str(directory / "policy.zip"), env=wrapped, device="cpu", force_reset=True,
                                        tensorboard_log=str(run / "tensorboard"))
            model.load_replay_buffer(str(directory / "replay_buffer.pkl"))
            check_policy_interface(model, raw)
            restore_random_state(directory, raw, model)
            parent_steps = int(model.num_timesteps)
            if parent_steps != state["timesteps"] or int(model._n_updates) != state["gradient_updates"]:
                raise ValueError("Recovery counters mismatch")
        model.environment_version = ENVIRONMENT_VERSION
        model.interface_signature = raw.interface_signature
        recovery_writer = RecoveryWriter(run, raw, training["checkpoint_frequency"], args.reward, args.smoke)
        model._recovery_writer = recovery_writer
        validation_callback = ValidationCallback()
        callbacks = CallbackList([
            ProgressCallback(), validation_callback,
            WarmupRecoveryCallback(recovery_writer),
        ])
        started = time.monotonic()
        print(f"Run directory: {run}", flush=True)
        model.learn(total_timesteps=steps - parent_steps, callback=callbacks, log_interval=1,
                    tb_log_name="sac", reset_num_timesteps=not bool(recovery))
        learn_seconds = time.monotonic() - started
        recovery_writer.save(model, force=True)
        model.save(str(run / "policy_final"))
        # Exercise actual serialization and the inference->environment link.
        reloaded = SAC.load(str(run / "policy_final.zip"), device="cpu")
        check_policy_interface(reloaded, evaluation)
        obs, _ = evaluation.reset(seed=20000)
        action, _ = reloaded.predict(obs, deterministic=True)
        _, _, _, _, reload_info = evaluation.step(action)
        metrics = {
            "requested_steps": steps, "steps_completed": int(model.num_timesteps),
            "parent_steps": parent_steps, "new_steps": int(model.num_timesteps) - parent_steps,
            "gradient_updates": int(model._n_updates), "training_wall_seconds": learn_seconds,
            "learn_and_verification_wall_seconds": time.monotonic() - started,
            "policy_saved_and_reloaded": True, "inference_environment_step_verified": True,
            "reload_step_elapsed_s": reload_info["elapsed_s"], "smoke": args.smoke,
            "validation_runs": len(validation_callback.history), "final_task_success_rate_evaluated": False,
        }
        (run / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(json.dumps(metrics, indent=2), flush=True)
        print(f"Saved policy: {run / 'policy_final.zip'}", flush=True)
    except BaseException as error:
        if run.exists():
            (run / "run_error.json").write_text(json.dumps({"type": type(error).__name__, "error": str(error)}, indent=2), encoding="utf-8")
        raise
    finally:
        if wrapped is not None: wrapped.close()
        else: raw.close()
        if evaluation is not None: evaluation.close()


if __name__ == "__main__":
    main()
