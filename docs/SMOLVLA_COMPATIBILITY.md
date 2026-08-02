# SmolVLA training/submission compatibility

## Current decision

Training and evaluation must remain separate environments.

- Notebook reproduction: Python 3.12+, LeRobot v0.6.0, Linux/NVIDIA.
- PARC evaluation image: Python 3.10.12 and its existing competition packages.
- Local macOS: configuration/mock tests only.

LeRobot v0.6.0 declares `requires-python >=3.12`, so it cannot be installed
directly into the current Python 3.10 evaluator. LeRobot v0.4.4 is the latest
inspected release supporting Python 3.10 and retains the relevant SmolVLA
class/method names, but loading a v0.6.0-produced merged checkpoint has not
been demonstrated. The real submission therefore remains gated and does not
pretend to be production-ready.

Primary sources:

- [LeRobot v0.6.0 pyproject](https://github.com/huggingface/lerobot/blob/v0.6.0/pyproject.toml)
- [LeRobot v0.6.0 lock](https://github.com/huggingface/lerobot/blob/v0.6.0/uv.lock)
- [LeRobot v0.4.4 pyproject](https://github.com/huggingface/lerobot/blob/v0.4.4/pyproject.toml)
- [LeRobot v0.4.4 Python 3.10 requirements](https://github.com/huggingface/lerobot/blob/v0.4.4/requirements-ubuntu.txt)
- [SmolVLA v0.6.0 implementation](https://github.com/huggingface/lerobot/blob/v0.6.0/src/lerobot/policies/smolvla/modeling_smolvla.py)
- [Official LIBERO processor](https://github.com/huggingface/lerobot/blob/v0.6.0/src/lerobot/processor/env_processor.py)

## Training environment versions

The notebook did not save `pip freeze`. The following are v0.6.0's official
declared ranges and lock values, not a claim about the exact packages in the
saved Colab runtime.

| Package | v0.6.0 declaration | official v0.6.0 lock |
|---|---|---|
| Python | `>=3.12` | 3.12+ |
| torch | `>=2.7,<2.12` | `2.11.0+cu128` on Linux |
| torchvision | `>=0.22,<0.27` | `0.26.0+cu128` |
| numpy | `>=2,<2.3` | `2.2.6` |
| transformers | `>=5.4,<5.6` | `5.5.4` |
| PEFT | `>=0.18,<1` | `0.19.1` |
| accelerate | `>=1.14,<2` | `1.14.0` |
| huggingface-hub | `>=1,<2` | `1.22.0` |
| safetensors | `>=0.4.3,<1` | `0.8.0` |
| tokenizers | transitive | `0.22.2` |

The notebook removes `torchao`. It patches a hardcoded SmolVLM BF16 dtype to
FP16 on GPUs without BF16 support and sets Accelerate mixed precision. L4
supports BF16, so that source patch should not be applied there unless the
runtime check says otherwise.

## Python 3.10 candidate

The official v0.4.4 Python 3.10 requirements include:

| Package | Candidate pin |
|---|---|
| LeRobot | `0.4.4` |
| torch | `2.7.1` |
| torchvision | `0.22.1` |
| transformers | `4.57.1` |
| accelerate | `1.11.0` |
| huggingface-hub | `0.35.3` |
| safetensors | `0.6.2` |
| tokenizers | `0.22.1` |
| numpy | `2.2.6` in the generated lock |

Important conflicts remain:

- the competition image currently has CPU `torch 2.11.0` and NumPy 1.26.4;
- v0.4.4 expects torch `<2.11`;
- submission installation must obtain a CUDA-compatible wheel without relying
  on a forbidden custom package index;
- Transformers 5.5 (training) to 4.57 (candidate inference) crosses a major
  version boundary;
- processor serialization compatibility and numerical equivalence are not
  proven.

The backend has explicit import branches for `PreTrainedConfig` in v0.4.4 and
v0.6.0 and rejects every other version. v0.4.4 is disabled by default until the
remote checks pass. No LeRobot source is vendored.

## Why requirements.txt is not sufficient

Python packages alone cannot reconstruct a submission. A merged export needs:

```text
config.json
model.safetensors
policy_preprocessor.json
policy_preprocessor*.safetensors
policy_postprocessor.json
policy_postprocessor*.safetensors
vlm_assets/
```

The base checkpoint is about 0.91GB (450,046,176 parameters, primarily BF16).
The submission builder hashes every exported file and records the aggregate in
`build_manifest.json`.

Even with `load_vlm_weights=False`, LeRobot constructs `AutoConfig`,
`AutoProcessor`, and `AutoTokenizer`. The notebook's merged export does not
include those assets. `export_model.py` therefore copies these files from
`HuggingFaceTB/SmolVLM2-500M-Video-Instruct` revision
`7b375e1b73b11138ff12fe22c8f2822d8fe03467`:

```text
added_tokens.json
chat_template.json
config.json
generation_config.json
merges.txt
preprocessor_config.json
processor_config.json
special_tokens_map.json
tokenizer.json
tokenizer_config.json
vocab.json
```

They total approximately 4.85MB; the VLM's roughly 2GB weight and ONNX files
are not needed by the merged policy and are not copied.

## Offline contract

The final remote test must use all of the following at once:

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME="$(mktemp -d)"
```

Then launch from an unpacked submission with networking disabled. The backend
points both `config.vlm_model_name` and the tokenizer processor override to the
absolute bundled `vlm_assets/` directory. Missing local assets are a hard
error; a warm Hugging Face cache is never an accepted fallback.

## L4 24GB and latency expectation

[NVIDIA's L4 specification](https://www.nvidia.com/ja-jp/data-center/l4/)
lists 24GB memory and BF16 Tensor Core support. A roughly 0.91GB static model
should fit with substantial headroom, and SmolVLA is a 450M-parameter policy.
The model uses a 50-action chunk and ten flow-matching steps.

It is reasonable to expect an L4 to fit the model and produce a warm chunk in
under the competition's ten-second limit. This is an engineering expectation,
not a measurement. The exact merged checkpoint has not been benchmarked on an
L4, so neither VRAM nor latency is marked verified.

Remote measurements required:

- cold first `/act`;
- warm median, p95, and max over at least 20 chunk generations;
- `torch.cuda.max_memory_allocated()` and `max_memory_reserved()`;
- end-to-end HTTP/msgpack/adapter time, not model-only time;
- `torch.cuda.is_bf16_supported()`;
- every `/act` and `/reset` below ten seconds.

## Compatibility acceptance gate

Set `state_layout_verified: true` and `allow_legacy_lerobot: true` only after:

1. `inspect_dataset.py` confirms the pinned schema and a real sample;
2. the merged export reports state `(8,)`, action `(7,)`, two expected views,
   and loads without missing/unexpected critical keys;
3. v0.4.4 and v0.6.0 produce acceptably close chunks for the same saved input,
   or the evaluator is moved to a separate Python 3.12 policy service;
4. an empty-cache, offline startup passes;
5. validator and Track 1 smoke evaluation pass with real weights;
6. L4 latency and VRAM are recorded.

Alternative ONNX/TorchScript export is not implemented because no official
whole-policy export path was found. A large custom vendoring/reimplementation
would add unverified behavior and is intentionally out of scope.
