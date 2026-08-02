# SmolVLA LoRA baseline design

## Scope

This baseline translates `examples/smolvla_libero_spatial_lora.ipynb` into a
repeatable CLI workflow. It does not invent a new policy architecture. Local
macOS work is limited to configuration checks, deterministic mock inference,
submission validation, and a one-step integration smoke test. Model/data
downloads and training are deferred to Linux/NVIDIA.

The notebook was inspected together with the exact LeRobot `v0.6.0` source
(tag commit `30da8e687a6dfc617fcd94afc367ac7071c376ce`).

## Notebook-derived inputs

| Item | Value |
|---|---|
| LeRobot | `v0.6.0` |
| Base model | `lerobot/smolvla_libero_plus` |
| Base revision | `7bb70aa5bc92b82c9239142775d3a173103567ff` |
| VLM | `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` |
| VLM revision in notebook | not pinned |
| VLM revision pinned by this CLI | `7b375e1b73b11138ff12fe22c8f2822d8fe03467` |
| Dataset | `lerobot/libero_plus` |
| Dataset revision | `f3f49f426d75030177b18778374005bc12ccd588` |
| LIBERO-plus evaluation commit | `4976dc3` |

The CLI pins the inspected VLM revision because clean-cache, offline inference
cannot be reproduced from an unversioned tokenizer/processor reference. This
is an additional reproducibility decision, not a value stored by the notebook.

## Dataset and episode selection

The notebook selects these ten LIBERO Spatial instructions:

1. `pick up the black bowl from table center and place it on the plate`
2. `pick up the black bowl next to the cookie box and place it on the plate`
3. `pick up the black bowl next to the plate and place it on the plate`
4. `pick up the black bowl next to the ramekin and place it on the plate`
5. `pick up the black bowl on the cookie box and place it on the plate`
6. `pick up the black bowl on the ramekin and place it on the plate`
7. `pick up the black bowl on the stove and place it on the plate`
8. `pick up the black bowl on the wooden cabinet and place it on the plate`
9. `pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate`
10. `pick up the black bowl between the plate and the ramekin and place it on the plate`

Task strings are lowercased, underscores are replaced with spaces, non-ASCII
alphanumeric punctuation is removed, and repeated whitespace is collapsed.
For each task, five episodes are selected at equally spaced positions:

```python
round(i * (len(task_episode_indices) - 1) / 4)  # i = 0..4
```

This produces 50 episodes. Concrete indices are intentionally resolved from
the pinned metadata at runtime; they are not stored in the notebook output.
The pinned dataset metadata reports 40 tasks, 14,347 episodes, 2,238,036
frames, and 20 fps. `training/inspect_dataset.py` records the values observed
on the remote host.

## Training schema

The training command sets `policy.input_features=null`,
`policy.output_features=null`, and `policy.empty_cameras=0`. LeRobot therefore
infers the training schema from the pinned dataset rather than retaining the
base model's older six-dimensional/extra-camera schema.

| Meaning | Dataset key | Training shape |
|---|---|---|
| Front image | `observation.images.front` | `(B, 3, 256, 256)` float32 |
| Wrist image | `observation.images.wrist` | `(B, 3, 256, 256)` float32 |
| State | `observation.state` | `(B, 8)` float32 |
| Action chunk | `action` | `(B, 50, 7)` float32 |
| Instruction | `task` | string/list of strings |
| Language tokens | `observation.language.tokens` | tokenizer output |
| Attention mask | `observation.language.attention_mask` | tokenizer output |

Images are converted from HWC uint8 to BCHW float32 `[0,1]`. SmolVLA then
aspect-preserving resizes/pads to 512×512 and maps `[0,1]` to `[-1,1]`.
Instructions receive a trailing newline, right padding, truncation, and a
maximum token length of 48.

The competition adapter mirrors LeRobot v0.6.0 `LiberoProcessorStep`:

- `agentview_image` → `observation.images.front`
- `robot0_eye_in_hand_image` → `observation.images.wrist`
- flip both H and W axes (180-degree rotation)
- state order: end-effector position `(3)`, XYZW quaternion converted to
  axis-angle `(3)`, gripper qpos `(2)`
- `robot0_joint_pos` is validated but is not part of this eight-element state

The final exported `config.json` and normalizer state remain authoritative.
`state_layout_verified` is deliberately false in the submission config until
a real exported checkpoint and dataset sample are checked remotely.

## LoRA and optimizer conditions

| Item | Notebook-equivalent value |
|---|---|
| Training steps | 3,000 |
| Batch size | 1 |
| Gradient accumulation | none/effective 1 |
| Optimizer | AdamW |
| Learning rate | `3e-4` |
| Betas | `(0.9, 0.95)` |
| Epsilon | `1e-8` |
| Weight decay | `1e-10` |
| Gradient clip norm | `10` |
| Scheduler | cosine decay with warmup |
| Warmup | 100 steps |
| Final LR | `3e-5` |
| Scheduler decay | 3,000 steps |
| Seed | 42 |
| Workers | 0 |
| Mixed precision | BF16 if supported, otherwise FP16 |
| LoRA rank | 16 |
| LoRA alpha | 16 |
| LoRA dropout | notebook unspecified; PEFT default made explicit as 0.0 |
| Vision encoder | frozen |
| Expert-only training | enabled |

LeRobot v0.6.0 supplies the default LoRA target expression:

```text
(model\.vlm_with_expert\.lm_expert\..*\.(q|v)_proj|model\.(state_proj|action_in_proj|action_out_proj|action_time_mlp_in|action_time_mlp_out))
```

This covers action-expert Q/V projections plus state/action/time projections.
LeRobot's v0.6.0 loop performs backward, optimizer step, zero-grad, and
scheduler step for every batch; the notebook has no accumulation option.

## Temporal behavior

- `chunk_size=50`
- `n_action_steps=50`
- `n_obs_steps=1`
- `observation_delta_indices=[0]`
- `action_delta_indices=[0..49]`

There is no observation history. The reusable `ActionQueue` accepts only a
finite numeric `(50,7)` chunk, stores float32 copies, returns one `(7,)` action
per request, clears on reset, and can discard the remainder at a configured
replan interval.

## CLI mapping

Primary entry point:

```bash
python training/train_smolvla_lora.py \
  --config training/configs/smolvla_lora_baseline.yaml
```

`--dry-run` reads and validates YAML, resolves paths, reports Python/PyTorch/
CUDA/LeRobot compatibility, and prints the exact planned `lerobot-train`
command without touching Hugging Face or creating output. `--max-steps`,
`--max-episodes`, `--batch-size`, and `--output-dir` provide a remote smoke run.
`--save-frequency` can add recoverable intermediate checkpoints; omitting it
preserves the notebook's final-only checkpoint schedule.

`inspect_dataset.py` resolves the same episode selection, verifies keys,
shapes, dtypes, ranges, missing/non-finite values, timestamp/index fields, and
action statistics, then writes JSON. A limit of zero scans every selected
frame; a positive `--sample-limit` is an explicitly sampled report.

## Checkpoint and merge format

The final adapter is expected at:

```text
outputs/smolvla_libero_plus_spatial_lora/
└── checkpoints/003000/
    ├── pretrained_model/
    │   ├── adapter_model.safetensors
    │   ├── adapter_config.json
    │   ├── config.json
    │   └── policy_*processor*
    └── training_state/
```

`training/export_model.py` follows the notebook's exact merge path:

1. load checkpoint `PreTrainedConfig` on CPU;
2. load the pinned base `SmolVLAPolicy` with `strict=False`;
3. attach the adapter with `PeftModel.from_pretrained`;
4. call `merge_and_unload(safe_merge=True)`;
5. save a normal `model.safetensors` and config;
6. copy pre/postprocessor JSON and normalizer states;
7. reject any remaining `lora_` tensor key;
8. bundle the pinned VLM config/tokenizer/processor assets without its weights.

The submission backend supports merged checkpoints only. It rejects an
unmerged LoRA with an export instruction instead of silently combining an
unknown base/adapter pair.

## Verified inference API

The implementation uses the API present in both inspected LeRobot v0.6.0 and
v0.4.4 sources:

```python
policy = SmolVLAPolicy.from_pretrained(...).eval()
preprocessor, postprocessor = make_pre_post_processors(...)
processed = preprocessor(frame)
with torch.inference_mode():
    normalized_chunk = policy.predict_action_chunk(processed)
action_chunk = postprocessor(normalized_chunk)
```

The backend postprocesses each timestep before stacking because that is the
v0.6.0 async inference behavior. Imports are lazy, so LeRobot is not needed for
mock tests. Unknown versions and changed signatures produce actionable errors.

## Local mock path

The mock backend hashes the instruction, converted images, and state. It
expands that digest into a deterministic finite float32 `(50,7)` chunk. It is
not a random policy and never downloads data. Real mode never falls back to
mock mode.

The candidate submission keeps the official `/health`, `/reset`, `/act`,
msgpack observation decoding, and float32 action serialization contract.
`reset` clears instruction, backend state, queue, and timing state. Heavy chunk
generation time is recorded as `last_inference_seconds` without noisy logging.

## Open items intentionally not claimed as working

- exact v0.6.0 merged checkpoint loading under the Python 3.10/v0.4.4 candidate;
- exported checkpoint state/normalizer schema agreement with the adapter;
- clean-cache, network-disabled real model startup;
- L4 memory and cold/warm end-to-end latency;
- real model Track 1 behavior and score;
- Notebook's originally resolved exact dependency set (no `pip freeze` exists).
