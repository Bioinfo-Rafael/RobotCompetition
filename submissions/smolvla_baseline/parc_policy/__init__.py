import os
from pathlib import Path
import sys


# The evaluator installs requirements in an isolated Python 3.10 environment.
# LeRobot itself is vendored because its full wheel pulls robot/keyboard extras
# that need system development headers which the official image does not ship.
_VENDOR = Path(__file__).resolve().parent.parent / "vendor"
if os.environ.get("PARC_USE_INSTALLED_LEROBOT") != "1" and _VENDOR.is_dir() and str(_VENDOR) not in sys.path:
    sys.path.insert(0, str(_VENDOR))

from .action_queue import ActionQueue
from .config import PolicyConfig, load_policy_config
from .mock_backend import MockBackend
from .observation_adapter import AdaptedObservation, ObservationAdapter
from .smolvla_backend import SmolVLABackend

__all__ = [
    "ActionQueue",
    "AdaptedObservation",
    "MockBackend",
    "ObservationAdapter",
    "PolicyConfig",
    "SmolVLABackend",
    "load_policy_config",
]
