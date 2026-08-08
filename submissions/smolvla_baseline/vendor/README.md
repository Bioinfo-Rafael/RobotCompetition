# Vendored LeRobot runtime

This directory contains the unmodified contents of the PyPI wheel
`lerobot==0.4.4` (`lerobot-0.4.4-py3-none-any.whl`). It is bundled so the
PARC Python 3.10 evaluator can run SmolVLA inference without installing
LeRobot's unrelated robot and keyboard dependencies. In particular, the
official evaluator image does not include the Python development headers
needed to build the transitive `evdev` package.

LeRobot is Copyright 2024 The Hugging Face team and is distributed under the
Apache License 2.0. The wheel's complete license text is retained at
`lerobot-0.4.4.dist-info/licenses/LICENSE`.
