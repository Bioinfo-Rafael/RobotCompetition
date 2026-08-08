"""Passive, local-only diagnostics for PARC rollouts.

This package deliberately lives outside the competition pipeline.  It records
what a policy and simulator already produce; it never changes observations or
actions sent to the policy.
"""

from .recorder import EpisodeTrace, RunRecorder, load_episode

__all__ = ["EpisodeTrace", "RunRecorder", "load_episode"]
