"""Two-slot SAC recovery snapshots; an interrupted episode starts anew on resume."""

import hashlib
import json
import pickle
import random
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback


class RecoverableSAC(SAC):
    def _excluded_save_params(self):
        return super()._excluded_save_params() + ["_recovery_writer"]

    def train(self, gradient_steps, batch_size=64):
        super().train(gradient_steps=gradient_steps, batch_size=batch_size)
        writer = getattr(self, "_recovery_writer", None)
        if writer is not None:
            writer.save(self)


class RecoveryWriter:
    def __init__(self, run, raw_env, interval, variant, smoke):
        self.run = Path(run)
        self.raw_env = raw_env
        self.interval = interval
        self.variant = variant
        self.smoke = smoke
        self.last_saved = -1

    def save(self, model, force=False):
        step = int(model.num_timesteps)
        if step == self.last_saved or (not force and step % self.interval):
            return
        root = self.run / "resume"
        root.mkdir(exist_ok=True)
        pointer = root / "latest.json"
        previous = json.loads(pointer.read_text()) if pointer.exists() else {}
        slot = "b" if previous.get("slot") == "a" else "a"
        directory = root / slot
        directory.mkdir(exist_ok=True)
        model.save(str(directory / "policy"))
        model.save_replay_buffer(str(directory / "replay_buffer.pkl"))
        rng = {"python": random.getstate(), "numpy": np.random.get_state(),
               "torch_cpu": torch.get_rng_state().numpy(),
               "environment": self.raw_env.np_random.bit_generator.state,
               "action_space": model.action_space.np_random.bit_generator.state}
        with (directory / "rng.pkl").open("wb") as stream:
            pickle.dump(rng, stream, protocol=pickle.HIGHEST_PROTOCOL)
        files = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                 for name in ("policy.zip", "replay_buffer.pkl", "rng.pkl")}
        state = {"timesteps": step, "gradient_updates": int(model._n_updates),
                 "variant": self.variant, "smoke": self.smoke,
                 "interface_signature": self.raw_env.interface_signature,
                 "files": files, "partial_episode_restored": False}
        state_path = directory / "state.json"
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        manifest = {"slot": slot, "state_sha256": hashlib.sha256(state_path.read_bytes()).hexdigest()}
        temporary = root / "latest.tmp"
        temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        temporary.replace(pointer)
        archive = self.run / "checkpoints"
        archive.mkdir(exist_ok=True)
        model.save(str(archive / f"sac_{step}_steps"))
        self.last_saved = step


class WarmupRecoveryCallback(BaseCallback):
    def __init__(self, writer):
        super().__init__(); self.writer = writer

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        # During warmup there is no train() call. After warmup, snapshots are
        # taken after optimizer updates by RecoverableSAC.train().
        if self.model.num_timesteps <= self.model.learning_starts:
            self.writer.save(self.model)


def read_recovery(pointer):
    pointer = Path(pointer).resolve()
    manifest = json.loads(pointer.read_text(encoding="utf-8"))
    slot = manifest["slot"]
    if slot not in ("a", "b"):
        raise ValueError("Invalid recovery slot")
    directory = (pointer.parent / slot).resolve()
    directory.relative_to(pointer.parent)
    state_path = directory / "state.json"
    if hashlib.sha256(state_path.read_bytes()).hexdigest() != manifest["state_sha256"]:
        raise ValueError("Recovery state hash mismatch")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if set(state["files"]) != {"policy.zip", "replay_buffer.pkl", "rng.pkl"}:
        raise ValueError("Unexpected recovery file set")
    for name, expected in state["files"].items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Recovery file hash mismatch: {name}")
    return directory, state


def restore_random_state(directory, raw_env, model):
    # Only load locally generated, hash-verified trusted recovery files.
    with (directory / "rng.pkl").open("rb") as stream:
        rng = pickle.load(stream)
    model.get_env().reset()  # Consume the seed queued by SAC.load before restore.
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(torch.from_numpy(np.asarray(rng["torch_cpu"], dtype=np.uint8)))
    raw_env.np_random.bit_generator.state = rng["environment"]
    model.action_space.np_random.bit_generator.state = rng["action_space"]
