"""Explicit controller selection; default training behavior stays unchanged."""

from .env import AdvancedEnv

CONTROLLERS = ("default", "bounded")
BOUNDED_VERSION = "bounded_ik_post_fk_candidate_v1"


def make_environment(controller="default", **kwargs):
    if controller == "default":
        return AdvancedEnv(**kwargs)
    if controller == "bounded":
        from .control_candidate import BoundedControlCandidate
        return BoundedControlCandidate(**kwargs)
    raise ValueError(f"Unknown controller: {controller}")


def controller_from_snapshot(snapshot):
    """Read legacy default runs and reject inconsistent candidate metadata."""
    candidate = snapshot["interface"].get("control_candidate")
    if candidate is None:
        inferred = "default"
    elif candidate == BOUNDED_VERSION:
        inferred = "bounded"
    else:
        raise ValueError(f"Unsupported saved control candidate: {candidate}")
    explicit = snapshot["effective"].get("controller", inferred)
    if explicit not in CONTROLLERS or explicit != inferred:
        raise ValueError("Saved controller and interface metadata mismatch")
    return inferred
